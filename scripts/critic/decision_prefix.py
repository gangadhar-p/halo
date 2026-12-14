"""Single-forward-pass shared-prefix attention & typed decision model loss for plain causal Gemma 4.

Every trajectory prefix `P` is encoded ONCE through Gemma 4's base layers, while `M` independent decision model
queries `Q_1..Q_M` (`noul` Yes/No, `choice` A..P) share `P` (and multiple independent traces `[T_0, ..., T_{G-1}]`
can be bin-packed into ONE forward pass with ZERO cross-trace attention) with:
  1. Fixed `PREFIX_MAX = 6144` independent of question count (so train, eval, and stock vLLM Automatic
     Prefix Caching share byte-identical `prefix_ids`),
  2. Exact branch-reset `position_ids` (`|P|, |P|+1, ...` for every query `j`),
  3. Exact block-diagonal 4D boolean masks `{"full_attention": ..., "sliding_attention": ...}` (each query sees
     its own trace's `P` + itself, NEVER any sibling query or other trace) plus compiled 2-interval FlexAttention
     `BlockMask` for sliding layers and per-group sliced global attention,
  4. `logits_to_keep = answer_pred_indices` (1D tensor of length `sum_g M_g`) with `enable_tensor_kv_shared_slice`
     (on models with `num_kv_shared_layers > 0`, e.g. E4B's final 18 KV-shared layers `24..41`), zero-copy
     TensorCore `mm_fp32` `lm_head` (`enable_head32`, saving 5.25 GiB VRAM on 31B), and Halo's native
     `F.rms_norm` + Triton `GluCombine.gelu_tanh()` (`enable_fused_gemma4`).

Mathematical invariants verified by `test_decision_prefix.py`:
  - Forward logits match `M` standalone `[P, Q_j]` forward passes to `< 1e-5` (fp32).
  - Backward gradients match the sum of `M` standalone backward passes to `< 1e-4` (fp32).
  - Packing `G >= 2` traces into ONE forward/backward pass matches running them separately to `< 1e-5` / `< 1e-4`
    with literally `0.0` cross-trace leakage.
  - Perturbing any sibling query `k != j` changes query `j`'s logits by literally `0.0`.
  - Tokenizing the same trace with 5 vs 20 questions yields identical `prefix_ids`.
"""

from __future__ import annotations

import math
import types
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from transformers import AutoConfig, Gemma4ForConditionalGeneration

SYSTEM_PROMPT = (
    "You are a coding-agent trajectory decision model. Read the trajectory record, "
    "then answer the decision question with exactly one option token."
)
PREFIX_BRANCH_SEP = "\n\n---\n\n"
DEFAULT_MAX_PREFIX_TOKENS = 6144
DEFAULT_MAX_TOTAL_TOKENS = 8192
DEFAULT_HEAD_FRAC = 0.35


@dataclass(frozen=True)
class SharedPrefixBatch:
    """One shared-prefix multi-question batch ready for a single plain-causal Gemma 4 forward pass."""

    input_ids: torch.Tensor  # [1, L] long
    position_ids: torch.Tensor  # [1, L] long
    attention_mask: dict[str, torch.Tensor]  # {"full_attention": [1,1,L,L], "sliding_attention": [1,1,L,L]} bool
    logits_to_keep: torch.Tensor  # [M] long (indices into 0..L-1)
    option_id_lists: tuple[tuple[int, ...], ...]  # length M, each K_j valid single-token IDs
    targets: tuple[tuple[int, ...], ...]  # length M, each non-empty tuple of valid target indices in 0..K_j-1
    weights: tuple[float, ...]  # length M
    qids: tuple[str, ...]
    tiers: tuple[str, ...]
    forms: tuple[str, ...]
    branch_lens: tuple[int, ...]
    prefix_tokens: int
    total_tokens: int


def load_gemma4_model(
    model_path: str,
    *,
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
    experts_implementation: str | None = None,
    device_map: str | dict[str, Any] | None = None,
) -> Gemma4ForConditionalGeneration:
    """Load stock Gemma 4 (E4B / 26B-A4B / 31B) with `attn_implementation` on text, `sdpa` on vision, default on audio.

    For Gemma 4 MoE (`26B-A4B`), passes `experts_implementation` (default `"grouped_mm"` on CUDA when
    `F.grouped_mm` is available, which is 5.6x-8.4x faster per layer than HF's default `eager` loop on B200!).
    """
    cfg = AutoConfig.from_pretrained(model_path)
    sub_configs = getattr(cfg, "sub_configs", None) or {}
    if sub_configs and attn_implementation != "eager":
        vision_attn = "sdpa" if attn_implementation == "sdpa_decision_prefix" else attn_implementation
        attn_arg: str | dict[str, str | None] = {
            "": vision_attn,
            **{
                name: (
                    None
                    if name == "audio_config"
                    else (attn_implementation if name == "text_config" else vision_attn)
                )
                for name in sub_configs
                if getattr(cfg, name, None) is not None
            },
        }
    else:
        attn_arg = attn_implementation
    load_kwargs: dict[str, Any] = {
        "torch_dtype": dtype,
        "attn_implementation": attn_arg,
    }
    if device_map is not None:
        load_kwargs["device_map"] = device_map
    text_cfg = getattr(cfg, "text_config", None)
    is_moe = bool(getattr(text_cfg, "enable_moe_block", False))
    if is_moe:
        if experts_implementation is None:
            experts_implementation = "grouped_mm" if (torch.cuda.is_available() and hasattr(F, "grouped_mm")) else "eager"
        if experts_implementation:
            load_kwargs["experts_implementation"] = experts_implementation
    return Gemma4ForConditionalGeneration.from_pretrained(model_path, **load_kwargs)


def get_language_model(model: Any) -> Any:
    """Unwrap DDP / PeftModel / Gemma4ForConditionalGeneration to reach `Gemma4TextModel`."""
    cur = model
    if hasattr(cur, "module"):
        cur = cur.module
    if hasattr(cur, "get_base_model"):
        cur = cur.get_base_model()
    elif hasattr(cur, "base_model") and hasattr(cur.base_model, "model"):
        cur = cur.base_model.model
    if hasattr(cur, "model") and hasattr(cur.model, "language_model"):
        return cur.model.language_model
    if hasattr(cur, "language_model"):
        return cur.language_model
    raise AttributeError(f"Cannot locate language_model inside {type(model).__name__}")


def enable_fused_gemma4(base_model: Any, *, fuse_rms_norm: bool = False) -> dict[str, Any]:
    """Apply Halo Triton `GluCombine.gelu_tanh()` (and optional `F.rms_norm`) to Gemma 4 text modules.

    Matches Halo's `gemma4_text` LigerFamilySpec without requiring `fla` or `liger_kernel`, so it works
    identically on Ampere/Ada A6000 and Hopper/Blackwell images. Composes cleanly with PEFT LoRA
    and `lora_bf16c` (the fused MLP forward still invokes `self.gate_proj`, `self.up_proj`, `self.down_proj`).

    `fuse_rms_norm` defaults to `False` so stock HuggingFace `Gemma4RMSNorm` (exact fp32 `pow(-0.5)`) is
    preserved: on Gemma 4 31B, residual stream magnitudes reach `|h| ~ 430` in middle layers and bf16
    `F.rms_norm` caused 20x-1000x backward gradient spikes in practice (observed during 31B training),
    so keeping stock fp32 RMSNorm is strictly safer across both dense 31B and 26B-A4B MoE.
    """
    import functools  # noqa: PLC0415

    lm = get_language_model(base_model)
    n_norms = 0
    n_mlps = 0

    if fuse_rms_norm:
        def _native_gemma_rms_norm_forward(self: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor:
            weight = self.weight if getattr(self, "with_scale", True) else None
            eps = getattr(self, "variance_epsilon", None)
            if eps is None:
                eps = getattr(self, "eps", 1e-6)
            shape = (hidden_states.shape[-1],)
            if weight is not None and weight.dtype != hidden_states.dtype:
                return F.rms_norm(hidden_states.float(), shape, weight.float(), eps).type_as(hidden_states)
            return F.rms_norm(hidden_states, shape, weight, eps)

        for mod in lm.modules():
            if type(mod).__name__ == "Gemma4RMSNorm":
                mod.forward = functools.partial(_native_gemma_rms_norm_forward, mod)  # type: ignore[method-assign]
                n_norms += 1

    glu_backend = "eager"
    try:
        from halo.kernels.fused_glu import resolve_fused_glu_mul  # noqa: PLC0415
    except ImportError:
        resolve_fused_glu_mul = None

    if resolve_fused_glu_mul is not None:
        def _fused_glu_mlp_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
            if x.is_cuda:
                with torch.cuda.device(x.device):
                    return self.down_proj(self._halo_decision_glu_mul(self.gate_proj(x), self.up_proj(x)))
            return self.down_proj(self._halo_decision_glu_mul(self.gate_proj(x), self.up_proj(x)))

        for mod in lm.modules():
            if type(mod).__name__ == "Gemma4TextMLP":
                fused_mul = resolve_fused_glu_mul(getattr(mod, "act_fn", None))
                if fused_mul is not None:
                    mod._halo_decision_glu_mul = fused_mul  # type: ignore[attr-defined]
                    mod.forward = functools.partial(_fused_glu_mlp_forward, mod)  # type: ignore[method-assign]
                    n_mlps += 1
                    glu_backend = fused_mul.name

    return {"enabled": (n_norms > 0 or n_mlps > 0), "rms_norms": n_norms, "glu_mlps": n_mlps, "glu": glu_backend}


def enable_host_embed(base_model: Any, device: torch.device) -> tuple[list[str], float]:
    """Keep frozen `embed_tokens_per_layer` & unused vision/audio towers in host RAM (~6.14 GiB saved on E4B).

    Must be called BEFORE moving `base_model` to `device`; moves everything else to `device` and reattaches
    the host-resident modules with a transparent CPU-lookup forward wrapper (safe for 31B/26B without PLE/audio).
    """
    if device.type != "cuda":
        base_model.to(device)
        return [], 0.0

    held: list[tuple[nn.Module, str, nn.Module]] = []
    for path in (
        "model.language_model.embed_tokens_per_layer",
        "model.vision_tower",
        "model.audio_tower",
        "model.embed_vision",
        "model.embed_audio",
    ):
        parent_path, _, child_name = path.rpartition(".")
        try:
            parent = base_model.get_submodule(parent_path)
        except AttributeError:
            continue
        mod = parent._modules.get(child_name)
        if mod is not None:
            held.append((parent, child_name, mod))
            parent._modules[child_name] = None

    base_model.to(device)
    for parent, child_name, mod in held:
        parent._modules[child_name] = mod

    for _, child_name, mod in held:
        if child_name == "embed_tokens_per_layer":
            orig_fwd = mod.forward

            def _host_ple_forward(ids: torch.Tensor, _orig: Any = orig_fwd) -> torch.Tensor:
                return _orig(ids.to("cpu")).to(ids.device, non_blocking=True)

            mod.forward = _host_ple_forward  # type: ignore[method-assign]

    host_bytes = sum(p.numel() * p.element_size() for _, _, m in held for p in m.parameters())
    return [cn for _, cn, _ in held], round(host_bytes / (1024**3), 2)


def dispatch_gemma4_text_balanced(
    model: Any,
    *,
    host_embed: bool = True,
) -> tuple[dict[str, int | str], float]:
    """Shard a Gemma 4 text model (plain or PeftModel) evenly across all visible CUDA GPUs.

    Keeps unused vision/audio towers (and optionally E4B's `embed_tokens_per_layer`) on host CPU,
    preserves `tie_word_embeddings` by placing `embed_tokens` and `lm_head` on GPU 0, and splits
    `language_model.layers` proportionally across GPU `0..N-1` (reserving ~12% on GPU 0 for tied
    embeddings/head). Enables exact BF16 training of 26B-A4B / 31B on 2x 48 GiB or E4B on 2x 12 GiB.
    """
    from accelerate import dispatch_model  # noqa: PLC0415

    n_gpu = torch.cuda.device_count()
    if n_gpu < 2:
        raise RuntimeError(f"dispatch_gemma4_text_balanced requires >=2 visible CUDA GPUs, found {n_gpu}")

    # Resolve module prefix from `model` down to `Gemma4ForConditionalGeneration`
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        top_prefix = "base_model.model"
        gemma_top = model.base_model.model
    else:
        top_prefix = ""
        gemma_top = model

    def _join(base: str, child: str) -> str:
        return f"{base}.{child}" if base else child

    lm = get_language_model(model)
    n_layers = len(lm.layers)

    # Optionally hold `embed_tokens_per_layer` off-hook on CPU with transparent CPU->GPU lookup
    held_ple: nn.Module | None = None
    if host_embed and "embed_tokens_per_layer" in lm._modules and lm._modules["embed_tokens_per_layer"] is not None:
        held_ple = lm._modules["embed_tokens_per_layer"]
        lm._modules["embed_tokens_per_layer"] = None

    # Compute VRAM-weighted layer split (GPU 0 reserves ~12% for embed_tokens + lm_head)
    caps = [float(torch.cuda.get_device_properties(i).total_memory) for i in range(n_gpu)]
    caps[0] *= 0.88
    tot_cap = sum(caps)
    counts = [max(1, int(round(n_layers * c / tot_cap))) for c in caps]
    while sum(counts) > n_layers:
        idx = max(range(n_gpu), key=lambda i: counts[i])
        counts[idx] -= 1
    while sum(counts) < n_layers:
        idx = max(range(n_gpu), key=lambda i: caps[i] / max(1, counts[i]))
        counts[idx] += 1

    device_map: dict[str, int | str] = {}
    has_inner_model = "model" in gemma_top._modules and gemma_top._modules["model"] is not None
    inner_prefix = _join(top_prefix, "model") if has_inner_model else top_prefix
    inner_mod = gemma_top._modules["model"] if has_inner_model else gemma_top

    if has_inner_model:
        for child_name, child_mod in gemma_top._modules.items():
            if child_mod is None or child_name == "model":
                continue
            # Keep `lm_head` on GPU 0 alongside tied `embed_tokens`
            device_map[_join(top_prefix, child_name)] = 0

    for child_name, child_mod in inner_mod._modules.items():
        if child_mod is None:
            continue
        if child_name == "language_model":
            lm_prefix = _join(inner_prefix, "language_model")
            for lm_child, lm_mod in lm._modules.items():
                if lm_mod is None:
                    continue
                if lm_child == "layers":
                    cur = 0
                    for gpu_idx, cnt in enumerate(counts):
                        for li in range(cur, cur + cnt):
                            device_map[f"{lm_prefix}.layers.{li}"] = gpu_idx
                        cur += cnt
                elif lm_child == "norm":
                    device_map[f"{lm_prefix}.norm"] = n_gpu - 1
                else:
                    device_map[f"{lm_prefix}.{lm_child}"] = 0
        else:
            # Unused vision/audio towers stay on host CPU
            device_map[_join(inner_prefix, child_name)] = "cpu"

    dispatch_model(model, device_map=device_map)

    host_bytes = 0
    for k, v in device_map.items():
        if v == "cpu":
            try:
                sub = model.get_submodule(k)
                host_bytes += sum(p.numel() * p.element_size() for p in sub.parameters())
            except AttributeError:
                pass

    if held_ple is not None:
        lm._modules["embed_tokens_per_layer"] = held_ple
        orig_fwd = held_ple.forward

        def _host_ple_forward(ids: torch.Tensor, _orig: Any = orig_fwd) -> torch.Tensor:
            return _orig(ids.to("cpu")).to(ids.device, non_blocking=True)

        held_ple.forward = _host_ple_forward  # type: ignore[method-assign]
        host_bytes += sum(p.numel() * p.element_size() for p in held_ple.parameters())

    return device_map, round(host_bytes / (1024**3), 2)


class _FrozenHeadFp32(torch.autograd.Function):
    """Zero-copy TensorCore bf16->fp32 matmul for frozen `lm_head` (saves 5.25 GiB VRAM on 31B!)."""

    @staticmethod
    def forward(ctx: Any, h: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight)
        ctx.in_dtype = h.dtype
        orig_shape = h.shape
        h2d = h.reshape(-1, orig_shape[-1]).to(weight.dtype)
        out = torch.mm(h2d, weight.t(), out_dtype=torch.float32)
        return out.view(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None]:
        (weight,) = ctx.saved_tensors
        orig_shape = grad_out.shape
        g2d = grad_out.reshape(-1, orig_shape[-1]).to(weight.dtype)
        gh = torch.mm(g2d, weight)
        return gh.view(*orig_shape[:-1], weight.shape[1]).to(ctx.in_dtype), None


def enable_head32(base_model: Any) -> dict[str, Any]:
    """Compute `lm_head` AND Gemma 4's `30 * tanh(z / 30)` softcap in fp32 (prevents bf16 softcap collapse).

    Uses zero-copy TensorCore `torch.mm(..., out_dtype=torch.float32)` when `head.weight` is frozen bf16/fp16
    on CUDA (6e-8 relerr, saves 5.25 GiB VRAM on 31B and halves `lm_head` HBM bandwidth), with exact fp32
    fallback on CPU or when `head.weight` is trainable.
    """
    head = base_model.get_output_embeddings()
    if not isinstance(head, nn.Linear) or head.bias is not None:
        raise RuntimeError(f"enable_head32 expected bias-free nn.Linear lm_head, got {type(head).__name__}")

    def _head32_forward(h: torch.Tensor) -> torch.Tensor:
        w = head.weight
        if h.device != w.device:
            h = h.to(w.device)
        if w.is_cuda and w.dtype in (torch.bfloat16, torch.float16) and not w.requires_grad:
            return _FrozenHeadFp32.apply(h, w)
        return F.linear(h.float(), w.float())

    head.forward = _head32_forward  # type: ignore[method-assign]
    zero_copy = bool(head.weight.is_cuda and head.weight.dtype in (torch.bfloat16, torch.float16))
    return {"shape": list(head.weight.shape), "zero_copy_mm_fp32": zero_copy}


def enable_tensor_kv_shared_slice(model: Any) -> bool:
    """Slice Gemma 4's KV-shared tail layers (`24..41` on E4B) to the `M` answer tokens for 1D tensor `logits_to_keep`.

    Returns `False` cleanly on models with `num_kv_shared_layers == 0` (such as `google/gemma-4-31B-it` and `26B-A4B`).
    """
    lm = get_language_model(model)
    n_shared = int(getattr(lm.config, "num_kv_shared_layers", 0) or 0)
    if n_shared <= 0:
        return False
    orig = getattr(lm, "_maybe_slice_kv_shared_inputs", None)
    if orig is None:
        return False

    def _patched_slice(
        self: Any,
        hidden_states: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
        position_embeddings: dict[str, tuple[torch.Tensor, torch.Tensor]],
        causal_mask_mapping: dict[str, torch.Tensor | None],
        logits_to_keep: int | torch.Tensor,
        cache: Any,
        **kwargs: Any,
    ) -> tuple[Any, Any, Any, Any]:
        if isinstance(logits_to_keep, torch.Tensor) and logits_to_keep.ndim == 1:
            seq_len = hidden_states.shape[1]
            record_keys = ("output_hidden_states", "output_attentions", "output_router_logits")
            if (
                seq_len > 1
                and not any(kwargs.get(k) or getattr(self.config, k, False) for k in record_keys)
                and all(mask is not None for mask in causal_mask_mapping.values())
            ):
                idx = logits_to_keep.to(device=hidden_states.device, dtype=torch.long)
                hidden_states = hidden_states.index_select(1, idx)
                if per_layer_inputs is not None:
                    per_layer_inputs = per_layer_inputs.index_select(1, idx)
                position_embeddings = {
                    k: (cos.index_select(1, idx), sin.index_select(1, idx))
                    for k, (cos, sin) in position_embeddings.items()
                }
                causal_mask_mapping = {
                    k: (v.index_select(2, idx) if v is not None else None)
                    for k, v in causal_mask_mapping.items()
                }
                return hidden_states, per_layer_inputs, position_embeddings, causal_mask_mapping
        return orig(
            hidden_states,
            per_layer_inputs,
            position_embeddings,
            causal_mask_mapping,
            logits_to_keep,
            cache,
            **kwargs,
        )

    lm._maybe_slice_kv_shared_inputs = types.MethodType(_patched_slice, lm)
    return True


def enable_lora_bf16c(model: Any) -> int:
    """Run LoRA matmuls in `xin.dtype` (bf16) with fused `addmm` while keeping fp32 master weights & AdamW moments.

    Requires `lora_dropout == 0.0` (single active fp32 adapter).
    """
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415

    def _bf16c_forward(self: Any, xin: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        res = self.base_layer(xin, *args, **kwargs)
        if self.disable_adapters or self.merged:
            return res
        an = self.active_adapters[0]
        h = F.linear(xin, self.lora_A[an].weight.to(xin.dtype))
        bs = (self.lora_B[an].weight * self.scaling[an]).to(xin.dtype)
        shp = res.shape
        return torch.addmm(res.reshape(-1, shp[-1]), h.reshape(-1, h.shape[-1]), bs.t()).view(shp)

    count = 0
    for mod in model.modules():
        if isinstance(mod, LoraLinear):
            an = mod.active_adapters
            if (
                len(an) != 1
                or mod.merged
                or mod.disable_adapters
                or an[0] in getattr(mod, "lora_variant", {})
                or not isinstance(mod.lora_dropout[an[0]], nn.Identity)
                or mod.lora_A[an[0]].weight.dtype != torch.float32
            ):
                raise RuntimeError(
                    f"enable_lora_bf16c requires single active fp32 adapter with lora_dropout=0.0 ({type(mod).__name__})"
                )
            mod.forward = types.MethodType(_bf16c_forward, mod)
            count += 1
    return count


_FP8_E4M3_MAX = 448.0


def _quantize_rowwise_fp8(x2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Rowwise dynamic FP8 (`float8_e4m3fn`) quantization returning `(q_fp8 [M, K], scale [M, 1] fp32)`."""
    amax = x2d.abs().amax(dim=-1, keepdim=True).float().clamp_min(1e-12)
    scale = amax / _FP8_E4M3_MAX
    inv_scale = _FP8_E4M3_MAX / amax
    q = (x2d.float() * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scale


def _scale_and_quantize_rowwise_fp8(g2d: torch.Tensor, row_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused channel-scale multiply + rowwise FP8 quantization for backward `dy @ W`."""
    g_scaled = g2d.float() * row_scale.view(1, -1)
    amax = g_scaled.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / _FP8_E4M3_MAX
    inv_scale = _FP8_E4M3_MAX / amax
    q = (g_scaled * inv_scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q, scale


_COMPILED_QUANT_FWD: Any = None
_COMPILED_QUANT_BWD: Any = None


def _get_fp8_quantizers(emulate: bool) -> tuple[Any, Any]:
    """Return TorchInductor-fused Triton FP8 quantizers on CUDA (zero FP32 HBM temp tensors) or eager on CPU/emulate."""
    global _COMPILED_QUANT_FWD, _COMPILED_QUANT_BWD
    if emulate:
        return _quantize_rowwise_fp8, _scale_and_quantize_rowwise_fp8
    if _COMPILED_QUANT_FWD is None:
        _COMPILED_QUANT_FWD = torch.compile(_quantize_rowwise_fp8, dynamic=True)
        _COMPILED_QUANT_BWD = torch.compile(_scale_and_quantize_rowwise_fp8, dynamic=True)
    return _COMPILED_QUANT_FWD, _COMPILED_QUANT_BWD


def _pad_rows_mult16(x2d: torch.Tensor) -> tuple[torch.Tensor, int]:
    m = x2d.shape[0]
    pad = (-m) % 16
    if pad == 0:
        return x2d, m
    return F.pad(x2d, (0, 0, 0, pad)), m


class _Fp8FrozenMatmul(torch.autograd.Function):
    """Rowwise FP8 Blackwell/Hopper TensorCore matmul for frozen linear base weights (`1 byte/param`).

    Exact identity in both directions with a single `q_weight [N, K]` FP8 tensor + `row_scale [N]` fp32:
      - Forward:  `x @ W.T = (q_x @ q_W.T) * (s_x[:, None] * row_scale[None, :])`
      - Backward: `dy @ W  = ((dy * row_scale) @ q_W)` using fused rowwise quant of `dy * row_scale` and unit weight scale.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        q_weight: torch.Tensor,
        q_weight_t: torch.Tensor | None,
        row_scale: torch.Tensor,
        ones_in: torch.Tensor,
        emulate: bool,
        use_fast_accum: bool,
    ) -> torch.Tensor:
        ctx.save_for_backward(q_weight, row_scale, ones_in)
        ctx.q_weight_t = q_weight_t
        ctx.in_dtype = x.dtype
        ctx.emulate = emulate
        ctx.use_fast_accum = use_fast_accum
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        x_pad, m_orig = _pad_rows_mult16(x2d)
        q_fwd, _ = _get_fp8_quantizers(emulate)
        qx, sx = q_fwd(x_pad)
        if emulate:
            out_pad = (qx.float() @ q_weight.float().t()) * (sx * row_scale.view(1, -1))
            out = out_pad[:m_orig].to(x.dtype)
        else:
            out_pad = torch._scaled_mm(
                qx,
                q_weight.t(),
                scale_a=sx,
                scale_b=row_scale.view(1, -1),
                out_dtype=torch.bfloat16,
                use_fast_accum=use_fast_accum,
            )
            out = out_pad[:m_orig].to(x.dtype)
        return out.view(*orig_shape[:-1], q_weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None, None, None, None]:
        q_weight, row_scale, ones_in = ctx.saved_tensors
        q_weight_t = ctx.q_weight_t
        orig_shape = grad_out.shape
        g2d = grad_out.reshape(-1, orig_shape[-1])
        g_pad, m_orig = _pad_rows_mult16(g2d)
        _, q_bwd = _get_fp8_quantizers(ctx.emulate)
        qg, sg = q_bwd(g_pad, row_scale)
        if ctx.emulate:
            dx_pad = (qg.float() @ q_weight.float()) * sg
            dx = dx_pad[:m_orig].to(ctx.in_dtype)
        else:
            w_col_bwd = q_weight_t.t() if q_weight_t is not None else q_weight.t().contiguous().t()
            dx_pad = torch._scaled_mm(
                qg,
                w_col_bwd,
                scale_a=sg,
                scale_b=ones_in,
                out_dtype=torch.bfloat16,
                use_fast_accum=ctx.use_fast_accum,
            )
            dx = dx_pad[:m_orig].to(ctx.in_dtype)
        return dx.view(*orig_shape[:-1], q_weight.shape[1]), None, None, None, None, None, None


class _Fp8FrozenLinear(nn.Module):
    """Drop-in replacement for a frozen bias-free `nn.Linear` base inside PEFT LoRA (`-50%` weight VRAM, `2x` SM90/100)."""

    def __init__(
        self,
        weight: torch.Tensor,
        *,
        emulate: bool = False,
        cache_transpose: bool = False,
        use_fast_accum: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = int(weight.shape[1])
        self.out_features = int(weight.shape[0])
        self.emulate = bool(emulate)
        self.use_fast_accum = bool(use_fast_accum)
        with torch.no_grad():
            q_w, s_w = _quantize_rowwise_fp8(weight.detach())
        self.register_buffer("q_weight", q_w.contiguous())
        self.register_buffer("q_weight_t", q_w.t().contiguous() if cache_transpose else None)
        self.register_buffer("row_scale", s_w.squeeze(-1).contiguous())
        self.register_buffer("ones_in", torch.ones((1, self.in_features), dtype=torch.float32, device=weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _Fp8FrozenMatmul.apply(
            x, self.q_weight, self.q_weight_t, self.row_scale, self.ones_in, self.emulate, self.use_fast_accum
        )


def enable_fp8_frozen_base(
    model: Any,
    *,
    allow_emulation: bool = False,
    cache_transpose: bool = False,
    use_fast_accum: bool = False,
) -> dict[str, Any]:
    """Quantize frozen LoRA `base_layer` Linear weights to rowwise FP8 (`float8_e4m3fn`) on Hopper/Blackwell (`cc >= 9.0`).

    Saves ~50% of frozen base weight VRAM (~28.5 GiB on Gemma 4 31B -> far less activation checkpointing!) and uses
    native `torch._scaled_mm` TensorCores in both forward and backward while keeping LoRA A/B, RMSNorm, attention, and
    `lm_head` in BF16/FP32. Saved PEFT checkpoints remain 100% standard BF16 LoRA adapters for stock vLLM.
    """
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415

    emulate = False
    if not allow_emulation:
        if not torch.cuda.is_available():
            return {"enabled": False, "reason": "no_cuda", "layers": 0, "saved_gib": 0.0}
        major, _minor = torch.cuda.get_device_capability()
        if major < 9:
            return {"enabled": False, "reason": f"cc_{major}_requires_sm90_plus", "layers": 0, "saved_gib": 0.0}
    else:
        emulate = True

    layers = 0
    bytes_before = 0
    bytes_after = 0
    for mod in model.modules():
        if not isinstance(mod, LoraLinear):
            continue
        base = getattr(mod, "base_layer", None)
        if not isinstance(base, nn.Linear) or base.bias is not None or base.weight.requires_grad:
            continue
        out_f, in_f = base.weight.shape
        if out_f % 16 != 0 or in_f % 16 != 0:
            continue
        bytes_before += base.weight.numel() * base.weight.element_size()
        fp8_mod = _Fp8FrozenLinear(
            base.weight, emulate=emulate, cache_transpose=cache_transpose, use_fast_accum=use_fast_accum
        )
        bytes_after += (
            fp8_mod.q_weight.numel()
            + (fp8_mod.q_weight_t.numel() if fp8_mod.q_weight_t is not None else 0)
            + fp8_mod.row_scale.numel() * 4
            + fp8_mod.ones_in.numel() * 4
        )
        mod.base_layer = fp8_mod
        layers += 1

    if torch.cuda.is_available() and layers > 0:
        torch.cuda.empty_cache()
    saved_gib = round(max(0, bytes_before - bytes_after) / (1024**3), 2)
    return {
        "enabled": layers > 0,
        "layers": layers,
        "emulate": emulate,
        "cache_transpose": cache_transpose,
        "use_fast_accum": use_fast_accum,
        "saved_gib": saved_gib,
    }


def enable_compiled_mlp(model: Any) -> int:
    """Compile each `Gemma4TextMLP` module with `torch.compile(dynamic=True)` to fuse dense MLP ops on Hopper/Blackwell."""
    lm = get_language_model(model)
    compiled = 0
    for layer in lm.layers:
        mlp = getattr(layer, "mlp", None)
        if mlp is not None and type(mlp).__name__ == "Gemma4TextMLP":
            layer.mlp = torch.compile(mlp, dynamic=True)
            compiled += 1
    return compiled


def estimate_act_gib_per_ktok(model: Any, *, fused_gemma4: bool = True) -> float:
    """Conservative uncheckpointed activation estimate (GiB per 1,000 tokens across non-KV-shared layers).

    Accounts for Gemma 4's sandwich RMSNorms (input/q/k/post-attn/pre-ffn/post-ffn), QKV+O LoRA inputs,
    and GeGLU saved activations (`gate` + `up` + `down_proj` input = 3*inter fused, 5*inter eager).
    """
    lm = get_language_model(model)
    cfg = lm.config
    n_layers = len(lm.layers)
    n_shared = int(getattr(cfg, "num_kv_shared_layers", 0) or 0)
    active_layers = max(1, n_layers - n_shared)
    h = int(getattr(cfg, "hidden_size", 2048))
    inter = int(getattr(cfg, "intermediate_size", h * 4))
    per_tok_elems = 16 * h + (3 if fused_gemma4 else 5) * inter
    raw_gib = active_layers * per_tok_elems * 2 * 1000 / (1024**3)
    # Calibrated empirically on Gemma 4 31B B200 (1.15x matches measured 2.18 GiB/layer @ 8k, +8% tok/s vs 1.35x)
    return round(raw_gib * 1.15, 3)


def set_dynamic_ckpt_k(
    model: Any,
    total_tokens: int,
    *,
    max_group_tokens: int | None = None,
    ckpt_budget_gib: float = 0.0,
    base_gib: float = 0.0,
    act_gib_per_ktok: float = 0.0,
    ckpt_global_above: int = 3072,
) -> int:
    """Enable gradient checkpointing ONLY on the minimum layers needed for this micro-batch.

    Two modes:
      1. Budget mode (`ckpt_budget_gib > 0`, recommended for 141 GiB H200 / 180 GiB B200 on 31B/26B):
         - Checkpoints `full_attention` global layers whenever `max_group_tokens > ckpt_global_above` so
           multiple wide-head (`d=512`) global layers never retain score matrices simultaneously.
         - Applies the remaining VRAM budget `ckpt_budget_gib - base_gib` across the `sliding_attention`
           layers so most or all sliding layers skip recompute!
      2. Legacy 48 GiB A6000 E4B ladder (`ckpt_budget_gib <= 0`):
         - `L <= 4096`: 0, `L <= 6144`: 14, `L <= 8192`: 16, else `first_shared`.
    KV-shared tail layers (`>= first_kv_shared`) ALWAYS have `gradient_checkpointing = False` (only `M` rows!).
    """
    lm = get_language_model(model)
    layers = lm.layers
    n_layers = len(layers)
    n_shared = int(getattr(lm.config, "num_kv_shared_layers", 0) or 0)
    first_shared = max(0, n_layers - n_shared)
    layer_types = list(getattr(lm.config, "layer_types", None) or ())
    max_grp = total_tokens if max_group_tokens is None else max_group_tokens

    if ckpt_budget_gib > 0.0 and act_gib_per_ktok > 0.0:
        global_indices = [
            i
            for i in range(first_shared)
            if i < len(layer_types) and layer_types[i] == "full_attention"
        ]
        sliding_indices = [i for i in range(first_shared) if i not in set(global_indices)]

        # Always checkpoint wide global layers once single-trace length exceeds threshold (avoids O(L^2) score spikes).
        ckpt_globals = set(global_indices) if max_grp > ckpt_global_above else set()
        # Causal-cropped global attention (tile=1024) peaks at ~11 GiB uncheckpointed, ~5-6 GiB when globals are checkpointed
        transient_reserve = (6.0 if ckpt_globals else 10.0) if global_indices else 6.0
        avail = max(0.0, ckpt_budget_gib - base_gib - transient_reserve)

        # Account for ALL uncheckpointed layers (including global layers when multi-trace FFD packing keeps
        # `max_grp <= ckpt_global_above` while `total_tokens` approaches 8k-10k!).
        need_all = (total_tokens / 1000.0) * act_gib_per_ktok
        if not ckpt_globals and need_all <= avail:
            ckpt_set = set()
        else:
            # Checkpoint global layers first when total demand exceeds `avail` (saves both activations AND O(L^2) scores),
            # then checkpoint the minimum number of sliding layers needed to keep activations strictly within `avail`.
            if need_all > avail and global_indices:
                ckpt_globals = set(global_indices)
            sliding_share = len(sliding_indices) / max(1, first_shared)
            need_sliding = need_all * sliding_share
            if need_sliding <= avail or not sliding_indices:
                n_ckpt_sliding = 0
            else:
                frac = max(0.0, min(1.0, 1.0 - (avail / max(1e-6, need_sliding))))
                n_ckpt_sliding = min(len(sliding_indices), int(math.ceil(len(sliding_indices) * frac)))
            ckpt_set = ckpt_globals | set(sliding_indices[:n_ckpt_sliding])

        for i, layer in enumerate(layers):
            layer.gradient_checkpointing = i in ckpt_set
        return len(ckpt_set)

    # E4B 48 GiB calibrated ladder
    if total_tokens <= 4096:
        ckpt_k = 0
    elif total_tokens <= 6144:
        ckpt_k = min(14, first_shared)
    elif total_tokens <= 8192:
        ckpt_k = min(16, first_shared)
    else:
        ckpt_k = first_shared
    for i, layer in enumerate(layers):
        layer.gradient_checkpointing = i < ckpt_k
    return ckpt_k


def resolve_option_token_map(tokenizer: Any, tokens: Sequence[str]) -> dict[str, int]:
    """Verify every decision option string encodes to one identical token right after `<|turn>model\\n`."""
    real_tok = getattr(tokenizer, "tokenizer", tokenizer)
    probe_prefix = real_tok.apply_chat_template(
        [{"role": "user", "content": "Q?"}], tokenize=False, add_generation_prompt=True
    )
    probe_ids = real_tok.encode(probe_prefix, add_special_tokens=False)
    mapping: dict[str, int] = {}
    for w in tokens:
        full_ids = real_tok.encode(probe_prefix + w, add_special_tokens=False)
        tail = full_ids[len(probe_ids) :]
        bare = real_tok.encode(w, add_special_tokens=False)
        if len(tail) != 1 or bare != tail:
            raise ValueError(f"Option {w!r} is not a context-invariant single token: bare={bare}, tail={tail}")
        mapping[w] = int(tail[0])
    return mapping


def _render_prefix_and_branches(
    tokenizer: Any,
    prefix_text: str,
    question_prompts: Sequence[str],
    system_prompt: str = SYSTEM_PROMPT,
) -> tuple[list[int], list[list[int]]]:
    """Encode shared prefix + M question suffixes with exact chat-template boundary parity."""
    real_tok = getattr(tokenizer, "tokenizer", tokenizer)
    if not question_prompts:
        raise ValueError("question_prompts must be non-empty")

    sentinel = "<<<HALO_DECISION_BRANCH_SPLIT>>>"
    template = real_tok.apply_chat_template(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prefix_text + PREFIX_BRANCH_SEP + sentinel},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    split_at = template.index(sentinel)
    prefix_str = template[:split_at]
    branch_suffix = template[split_at + len(sentinel) :]  # "<turn|>\n<|turn>model\n"

    prefix_ids = real_tok.encode(prefix_str, add_special_tokens=False)
    branch_ids = [real_tok.encode(qp + branch_suffix, add_special_tokens=False) for qp in question_prompts]
    return prefix_ids, branch_ids


def truncate_prefix_ids(
    prefix_ids: list[int],
    max_prefix_tokens: int,
    *,
    head_frac: float = DEFAULT_HEAD_FRAC,
    keep_start_tokens: int = 64,
    keep_end_tokens: int = 16,
) -> list[int]:
    """Trim only the middle of the trajectory prefix so system header, task start, recent steps, and separator stay intact."""
    if len(prefix_ids) <= max_prefix_tokens:
        return prefix_ids
    if max_prefix_tokens < keep_start_tokens + keep_end_tokens + 4:
        return prefix_ids[:max_prefix_tokens]
    head_n = max(keep_start_tokens, int(max_prefix_tokens * head_frac))
    tail_n = max(keep_end_tokens, max_prefix_tokens - head_n)
    head_n = max_prefix_tokens - tail_n
    return prefix_ids[:head_n] + prefix_ids[-tail_n:]


def _question_targets(q: Mapping[str, Any], n_opts: int) -> tuple[int, ...]:
    raw_targets = q.get("targets")
    if isinstance(raw_targets, (list, tuple)) and raw_targets:
        out = tuple(sorted({int(t) for t in raw_targets}))
    else:
        out = (int(q["target"]),)
    for t in out:
        if not (0 <= t < n_opts):
            raise ValueError(f"{q.get('qid')}: invalid target {t} for {n_opts} options")
    return out


def pack_row_tokens(
    row: Mapping[str, Any],
    tokenizer: Any,
    option_token_map: Mapping[str, int],
    *,
    max_prefix_tokens: int = DEFAULT_MAX_PREFIX_TOKENS,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Encode one `decision_pack.py` row with fixed `max_prefix_tokens` (F4: invariant to question count!)."""
    questions = row.get("questions") or ()
    if not questions:
        raise ValueError(f"Row {row.get('id')!r} has no questions")

    q_prompts = [str(q["prompt"]) for q in questions]
    prefix_ids, all_branch_ids = _render_prefix_and_branches(
        tokenizer, str(row["prefix"]), q_prompts, system_prompt=system_prompt
    )

    # F4 invariant: ALWAYS truncate prefix using fixed `max_prefix_tokens`, completely independent of questions!
    prefix_ids = truncate_prefix_ids(prefix_ids, max_prefix_tokens)

    # Fit as many questions as possible within `max_total_tokens` without ever re-truncating `prefix_ids`
    branch_budget = max(0, max_total_tokens - len(prefix_ids))
    kept_indices: list[int] = []
    used = 0
    for i, b in enumerate(all_branch_ids):
        if kept_indices and used + len(b) > branch_budget:
            break
        kept_indices.append(i)
        used += len(b)

    branch_ids = [all_branch_ids[i] for i in kept_indices]
    kept_questions = [questions[i] for i in kept_indices]

    flat_ids = list(prefix_ids)
    for b in branch_ids:
        flat_ids.extend(b)

    opt_lists: list[tuple[int, ...]] = []
    multi_targets: list[tuple[int, ...]] = []
    weights: list[float] = []
    qids: list[str] = []
    tiers: list[str] = []
    forms: list[str] = []
    soft_targets: list[float | None] = []
    for q in kept_questions:
        opts = tuple(option_token_map[str(tok)] for tok in q["options"])
        opt_lists.append(opts)
        multi_targets.append(_question_targets(q, len(opts)))
        weights.append(float(q.get("weight", 1.0)))
        qids.append(str(q["qid"]))
        tiers.append(str(q.get("tier", "unknown")))
        forms.append(str(q.get("form", "unknown")))
        raw_st = q.get("soft_target")
        soft_targets.append(float(raw_st) if raw_st is not None else None)

    return {
        "id": str(row.get("id", "")),
        "source": str(row.get("source", "unknown")),
        "hook": str(row.get("hook", "stop")),
        "input_ids": torch.tensor([flat_ids], dtype=torch.long),
        "prefix_len": len(prefix_ids),
        "branch_lens": tuple(len(b) for b in branch_ids),
        "option_id_lists": tuple(opt_lists),
        "targets": tuple(multi_targets),
        "weights": tuple(weights),
        "qids": tuple(qids),
        "tiers": tuple(tiers),
        "forms": tuple(forms),
        "soft_targets": tuple(soft_targets),
        "total_tokens": len(flat_ids),
    }


def build_packed_prefix_masks(
    groups: Sequence[tuple[int, Sequence[int]]],
    *,
    sliding_window: int | None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor, tuple[tuple[int, int], ...]]:
    """Construct exact block-diagonal `(position_ids, masks, logits_to_keep, group_spans)` for `G >= 1` packed traces.

    Layout: `[P_0, Q_{0,0}, ..., P_1, Q_{1,0}, ...]`.
    - Each trace `g` occupies `[s0, s1)` with `group_id = g`, ZERO attention across traces!
    - Within trace `g`, prefix token `i` has `pos = i, branch = -1`, query `j` token at offset `o` has
      `pos = prefix_len_g + o, branch = j`, attending its own trace's prefix + itself ONLY.
    - Sliding window enforces `(q_pos - k_pos) < sliding_window` in logical `position_ids` within each trace.
    """
    if not groups:
        raise ValueError("groups must be non-empty")
    total_len = sum(p_len + sum(b_lens) for p_len, b_lens in groups)
    pos = torch.empty(total_len, dtype=torch.int32, device=device)
    group_id = torch.empty(total_len, dtype=torch.int32, device=device)
    branch_id = torch.full((total_len,), -1, dtype=torch.int32, device=device)
    answer_pos: list[int] = []
    spans: list[tuple[int, int]] = []

    offset = 0
    for gi, (prefix_len, branch_lens) in enumerate(groups):
        start = offset
        if prefix_len > 0:
            pos[offset : offset + prefix_len] = torch.arange(prefix_len, dtype=torch.int32, device=device)
        cur = offset + prefix_len
        for bi, blen in enumerate(branch_lens):
            if blen < 1:
                raise ValueError(f"group {gi} branch {bi} is empty")
            pos[cur : cur + blen] = torch.arange(prefix_len, prefix_len + blen, dtype=torch.int32, device=device)
            branch_id[cur : cur + blen] = bi
            answer_pos.append(cur + blen - 1)
            cur += blen
        group_id[start:cur] = gi
        spans.append((start, cur))
        offset = cur

    q_pos = pos[:, None]
    k_pos = pos[None, :]
    q_grp = group_id[:, None]
    k_grp = group_id[None, :]
    q_br = branch_id[:, None]
    k_br = branch_id[None, :]

    same_group = q_grp == k_grp
    same_lineage = (k_br == -1) | (q_br == k_br)
    full_mask = same_group & same_lineage & (k_pos <= q_pos)
    if sliding_window is not None and sliding_window > 0:
        # Compute `(q_pos - sliding_window)` on the O(L) column vector so comparison emits a bool [L, L]
        # directly with zero quadratic int64 temporary (saves ~2 GiB at L=16k, ~4.6 GiB at L=24k!).
        sliding_mask = full_mask & (k_pos > (q_pos - sliding_window))
    else:
        sliding_mask = full_mask

    return (
        pos.to(torch.long).unsqueeze(0),
        {
            "full_attention": full_mask[None, None],
            "sliding_attention": sliding_mask[None, None],
        },
        torch.tensor(answer_pos, dtype=torch.long, device=device),
        tuple(spans),
    )


def build_prefix_masks(
    prefix_len: int,
    branch_lens: Sequence[int],
    *,
    sliding_window: int | None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, dict[str, torch.Tensor], torch.Tensor]:
    """Construct exact `(position_ids, {"full_attention", "sliding_attention"}, answer_indices)` for one trace."""
    pos, masks, keep, _ = build_packed_prefix_masks(
        [(prefix_len, branch_lens)], sliding_window=sliding_window, device=device
    )
    return pos, masks, keep


def pack_items_ffd(items: Sequence[Mapping[str, Any]], max_tokens: int) -> list[list[Mapping[str, Any]]]:
    """First-Fit Decreasing bin-packing of variable-length traces into packed micro-batches `<= max_tokens`.

    When `max_tokens <= 0`, returns one single-item batch per item (preserves exact order).
    Any single item longer than `max_tokens` stays alone in its own batch (never truncated or dropped).
    """
    if max_tokens <= 0 or len(items) <= 1:
        return [[it] for it in items]
    indexed = sorted(items, key=lambda it: -int(it["total_tokens"]))
    bins: list[list[Mapping[str, Any]]] = []
    bin_lens: list[int] = []
    for it in indexed:
        tlen = int(it["total_tokens"])
        placed = False
        for bi, cur_len in enumerate(bin_lens):
            if cur_len + tlen <= max_tokens:
                bins[bi].append(it)
                bin_lens[bi] = cur_len + tlen
                placed = True
                break
        if not placed:
            bins.append([it])
            bin_lens.append(tlen)
    return bins


def tokenize_row_to_prefix(
    row: Mapping[str, Any],
    tokenizer: Any,
    option_token_map: Mapping[str, int],
    *,
    sliding_window: int | None = 512,
    max_prefix_tokens: int = DEFAULT_MAX_PREFIX_TOKENS,
    max_total_tokens: int = DEFAULT_MAX_TOTAL_TOKENS,
    device: torch.device | str = "cpu",
    system_prompt: str = SYSTEM_PROMPT,
) -> SharedPrefixBatch:
    """Convert one `decision_pack.py` JSONL record into a ready-to-run `SharedPrefixBatch`."""
    packed = pack_row_tokens(
        row,
        tokenizer,
        option_token_map,
        max_prefix_tokens=max_prefix_tokens,
        max_total_tokens=max_total_tokens,
        system_prompt=system_prompt,
    )
    input_ids = packed["input_ids"].to(device)
    position_ids, attn_masks, logits_to_keep = build_prefix_masks(
        packed["prefix_len"], packed["branch_lens"], sliding_window=sliding_window, device=device
    )
    return SharedPrefixBatch(
        input_ids=input_ids,
        position_ids=position_ids,
        attention_mask=attn_masks,
        logits_to_keep=logits_to_keep,
        option_id_lists=packed["option_id_lists"],
        targets=packed["targets"],
        weights=packed["weights"],
        qids=packed["qids"],
        tiers=packed["tiers"],
        forms=packed["forms"],
        branch_lens=packed["branch_lens"],
        prefix_tokens=packed["prefix_len"],
        total_tokens=packed["total_tokens"],
    )


def materialize_telemetry_records(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Convert one deferred GPU telemetry payload into standard record dicts in a single D2H transfer."""
    # Single stacked [10, M] float32 transfer instead of separate syncs!
    mat = payload["metrics_gpu"].detach().cpu().tolist()
    opt_ce_list, vocab_ce_list, acc_list, in_opt_list, pred_list, p0_list, spread_list, opt_mean_list = mat[:8]
    ref_p0_list = mat[8] if len(mat) > 8 else None
    ref_kl_list = mat[9] if len(mat) > 9 else None
    qids = payload["qids"]
    tiers = payload["tiers"]
    forms = payload["forms"]
    weights = payload["weights"]
    sources = payload["sources"]
    hooks = payload.get("hooks")
    norm_targets = payload["norm_targets"]
    ks = payload["ks"]
    records: list[dict[str, Any]] = []
    for j in range(len(qids)):
        rec: dict[str, Any] = {
            "qid": qids[j],
            "tier": tiers[j],
            "form": forms[j],
            "option_ce": float(opt_ce_list[j]),
            "vocab_ce": float(vocab_ce_list[j]),
            "acc": float(acc_list[j]),
            "in_opt_prob": float(in_opt_list[j]),
            "target": int(norm_targets[j][0]),
            "pred": int(round(pred_list[j])),
            "weight": float(weights[j]),
            "flat": 1 if float(spread_list[j]) < 0.05 else 0,
            "opt_logit_mean": float(opt_mean_list[j]),
        }
        src_j = sources[j]
        if src_j is not None:
            rec["source"] = src_j
        if hooks is not None and hooks[j] is not None:
            rec["hook"] = hooks[j]
        if forms[j] == "noul" and ks[j] == 2:
            rec["p_pos"] = float(p0_list[j])
            rec["y_pos"] = 1 if 0 in norm_targets[j] else 0
            if ref_p0_list is not None:
                rec["ref_p_pos"] = float(ref_p0_list[j])
        if ref_kl_list is not None:
            rec["ref_kl"] = float(ref_kl_list[j])
        records.append(rec)
    return records


def compute_decision_loss(
    decision_logits: torch.Tensor,  # [M, V]
    option_id_lists: Sequence[Sequence[int]],
    targets: Sequence[int | Sequence[int]],
    weights: Sequence[float],
    tiers: Sequence[str],
    qids: Sequence[str],
    *,
    forms: Sequence[str] | None = None,
    source: str | Sequence[str | None] | None = None,
    hooks: str | Sequence[str | None] | None = None,
    group_sizes: Sequence[int] | None = None,
    priors_delta: Mapping[str, float] | None = None,
    hinge_mass_alpha: float = 0.15,
    hinge_mass_floor: float = 0.01,
    outcome_label_smoothing: float = 0.0,
    soft_targets: Sequence[float | None] | None = None,
    outcome_soft_target_alpha: float = 0.0,
    outcome_soft_target_min_pos: float = 0.65,
    outcome_soft_target_max_neg: float = 0.35,
    outcome_ce_weight: float = 1.0,
    outcome_brier_weight: float = 0.0,
    option_z_loss_weight: float = 0.0,
    outcome_rank_weight: float = 0.0,
    outcome_rank_pooled_weight: float = 0.0,
    outcome_rank_by_hook: bool = False,
    outcome_rank_pooled_stratified: bool = False,
    outcome_rank_max_age_steps: int = 0,
    current_step: int = 0,
    outcome_score_bank: Mapping[str, Sequence[tuple[Any, ...]]] | None = None,
    ref_logits: torch.Tensor | None = None,
    ref_kl_weight: float = 0.0,
    outcome_grpo_weight: float = 0.0,
    outcome_grpo_clip_low: float = 0.20,
    outcome_grpo_clip_high: float = 0.28,
    outcome_grpo_fp_penalty: float = 1.0,
    ref_dpo_weight: float = 0.0,
    ref_dpo_pooled_weight: float = 0.0,
    ref_dpo_beta: float = 0.5,
    ref_dpo_margin: float = 0.25,
    consistency_weight: float = 0.0,
    defer_telemetry: bool = False,
) -> tuple[torch.Tensor, Any]:
    """Vectorized pure typed decision model loss with any-of multi-label NLL, F6 logit adjustment, Q2 hinge mass, and direct Brier.

    When `group_sizes` is provided (packed multi-trace batch of `G` traces with `sum(group_sizes) == M`),
    each trace's question weights are normalized independently (`w_g / sum(w_g)`) and the returned loss is the
    SUM of the `G` per-trace losses (so dividing by `grad_accum` matches `G` separate single-trace passes!).
    When `defer_telemetry=True`, performs ZERO GPU->CPU synchronizations and returns a compact GPU payload
    that `materialize_telemetry_records()` converts at step end.
    """
    m = decision_logits.shape[0]
    if m == 0 or m != len(option_id_lists):
        raise ValueError(f"Expected {len(option_id_lists)} decision logits, got shape {tuple(decision_logits.shape)}")

    device = decision_logits.device
    is_cuda = device.type == "cuda"
    max_k = max(len(opts) for opts in option_id_lists)
    opt_idx_cpu = torch.zeros((m, max_k), dtype=torch.long)
    opt_valid_cpu = torch.zeros((m, max_k), dtype=torch.bool)
    pos_mask_cpu = torch.zeros((m, max_k), dtype=torch.bool)
    delta_cpu = torch.zeros((m, max_k), dtype=torch.float32)

    norm_targets: list[tuple[int, ...]] = []
    forms_resolved: list[str] = []
    ks_resolved: list[int] = []
    has_outcome_cpu = False
    has_outcome_bin_cpu = False
    for j, (opts, raw_t) in enumerate(zip(option_id_lists, targets, strict=True)):
        k = len(opts)
        ks_resolved.append(k)
        opt_idx_cpu[j, :k] = torch.tensor(opts, dtype=torch.long)
        opt_valid_cpu[j, :k] = True
        t_tuple = (int(raw_t),) if isinstance(raw_t, int) else tuple(sorted({int(x) for x in raw_t}))
        if not t_tuple:
            raise ValueError(f"{qids[j]}: empty target list")
        for t in t_tuple:
            if not (0 <= t < k):
                raise ValueError(f"{qids[j]}: target {t} out of bounds for {k} options")
            pos_mask_cpu[j, t] = True
        norm_targets.append(t_tuple)
        form_j = forms[j] if forms is not None else ("noul" if k == 2 else "choice")
        forms_resolved.append(form_j)
        if tiers[j] == "outcome":
            has_outcome_cpu = True
            if k == 2:
                has_outcome_bin_cpu = True
        if priors_delta is not None and form_j == "noul" and k == 2:
            d = priors_delta.get(qids[j], 0.0)
            if d != 0.0:
                delta_cpu[j, 0] = float(d)

    # Compute exact per-trace normalized weights on CPU (ZERO CUDA sync!)
    w_norm_list: list[float] = []
    if group_sizes is not None:
        if sum(group_sizes) != m:
            raise ValueError(f"sum(group_sizes)={sum(group_sizes)} != M={m}")
        off = 0
        for gs in group_sizes:
            g_w = [float(weights[off + k]) for k in range(gs)]
            g_sum = sum(g_w)
            if g_sum <= 0.0:
                raise ValueError("Sum of question weights in packed group must be positive")
            w_norm_list.extend(x / g_sum for x in g_w)
            off += gs
    else:
        w_sum = sum(float(x) for x in weights)
        if w_sum <= 0.0:
            raise ValueError("Sum of question weights must be positive")
        w_norm_list = [float(x) / w_sum for x in weights]

    w_norm_cpu = torch.tensor(w_norm_list, dtype=torch.float32)

    def _to_dev(t: torch.Tensor) -> torch.Tensor:
        if is_cuda:
            return t.pin_memory().to(device, non_blocking=True)
        return t.to(device)

    opt_idx = _to_dev(opt_idx_cpu)
    opt_valid = _to_dev(opt_valid_cpu)
    pos_mask = _to_dev(pos_mask_cpu)
    delta = _to_dev(delta_cpu)
    w_norm = _to_dev(w_norm_cpu)

    logits_f32 = decision_logits.float()  # [M, V]
    raw_opt = torch.gather(logits_f32, 1, opt_idx).masked_fill(~opt_valid, -1e30)  # [M, max_K]
    zo = raw_opt + delta
    lse_zo = torch.logsumexp(zo, dim=-1)
    lse_pos = torch.logsumexp(zo.masked_fill(~pos_mask, -1e30), dim=-1)
    opt_ce_vec = (lse_zo - lse_pos).clamp_min(0.0)  # [M]

    outcome_mask: torch.Tensor | None = None
    if has_outcome_cpu and (
        outcome_label_smoothing > 0.0
        or outcome_soft_target_alpha > 0.0
        or outcome_brier_weight > 0.0
        or outcome_ce_weight != 1.0
        or outcome_grpo_weight > 0.0
    ):
        outcome_mask = _to_dev(torch.tensor([t == "outcome" for t in tiers], dtype=torch.bool))

    # Lever L3: Data-adaptive multi-teacher soft-target distillation on binary `outcome.holds`.
    # Blends ground-truth y_true with continuous multi-teacher ensemble probability while clamping
    # so ground truth NEVER flips sign across 0.5 ([0.65, 0.98] for HOLD, [0.02, 0.35] for FAIL).
    soft_y_eff: torch.Tensor | None = None
    soft_valid: torch.Tensor | None = None
    if (
        outcome_soft_target_alpha > 0.0
        and soft_targets is not None
        and has_outcome_bin_cpu
        and outcome_mask is not None
        and max_k >= 2
    ):
        a = max(0.0, min(1.0, float(outcome_soft_target_alpha)))
        sv_cpu = torch.zeros(m, dtype=torch.bool)
        sy_cpu = torch.zeros(m, dtype=torch.float32)
        min_pos = max(0.50, min(0.99, float(outcome_soft_target_min_pos)))
        max_neg = max(0.01, min(0.50, float(outcome_soft_target_max_neg)))
        for j in range(m):
            st_j = soft_targets[j]
            if tiers[j] == "outcome" and ks_resolved[j] == 2 and st_j is not None:
                y_h = 1.0 if 0 in norm_targets[j] else 0.0
                blended = (1.0 - a) * y_h + a * max(0.0, min(1.0, float(st_j)))
                sy_cpu[j] = max(min_pos, min(0.98, blended)) if y_h > 0.5 else max(0.02, min(max_neg, blended))
                sv_cpu[j] = True
        if bool(sv_cpu.any()):
            soft_valid = _to_dev(sv_cpu)
            soft_y_eff = _to_dev(sy_cpu)
            lp2 = F.log_softmax(zo[:, :2], dim=-1)
            soft_ce = -(soft_y_eff * lp2[:, 0] + (1.0 - soft_y_eff) * lp2[:, 1]).clamp_max(0.0)
            opt_ce_vec = torch.where(soft_valid, soft_ce, opt_ce_vec)

    if outcome_label_smoothing > 0.0 and outcome_mask is not None:
        k_valid = opt_valid.sum(dim=-1).clamp_min(1).float()
        mean_zo = zo.masked_fill(~opt_valid, 0.0).sum(dim=-1) / k_valid
        unif_ce = (lse_zo - mean_zo).clamp_min(0.0)
        # Apply uniform label smoothing ONLY to hard-target outcome rows (never double-smooth soft-target rows!)
        smooth_mask = (outcome_mask & (~soft_valid)) if soft_valid is not None else outcome_mask
        opt_ce_vec = torch.where(
            smooth_mask,
            (1.0 - outcome_label_smoothing) * opt_ce_vec + outcome_label_smoothing * unif_ce,
            opt_ce_vec,
        )

    if outcome_ce_weight != 1.0 and outcome_mask is not None:
        q_loss_vec = torch.where(outcome_mask, outcome_ce_weight * opt_ce_vec, opt_ce_vec)
    else:
        q_loss_vec = opt_ce_vec

    ref_opt: torch.Tensor | None = None
    ref_probs: torch.Tensor | None = None
    ref_log_probs: torch.Tensor | None = None
    if ref_logits is not None and (
        ref_kl_weight > 0.0 or outcome_grpo_weight > 0.0 or ref_dpo_weight > 0.0 or ref_dpo_pooled_weight > 0.0
    ):
        ref_f32 = ref_logits.detach().float()
        ref_opt = torch.gather(ref_f32, 1, opt_idx).masked_fill(~opt_valid, -1e30)
        ref_log_probs = torch.log_softmax(ref_opt, dim=-1)
        ref_probs = torch.softmax(ref_opt, dim=-1).masked_fill(~opt_valid, 0.0)

    if ref_kl_weight > 0.0 and ref_log_probs is not None:
        # Exact zero-variance reverse-KL D_KL(pi_theta || pi_ref) across all decision heads.
        cur_log_probs = torch.log_softmax(raw_opt, dim=-1)
        cur_probs = torch.softmax(raw_opt, dim=-1).masked_fill(~opt_valid, 0.0)
        kl_terms = torch.where(opt_valid, cur_probs * (cur_log_probs - ref_log_probs), torch.zeros_like(cur_probs))
        kl_vec = kl_terms.sum(dim=-1).clamp_min(0.0)
        q_loss_vec = q_loss_vec + ref_kl_weight * kl_vec

    if outcome_grpo_weight > 0.0 and has_outcome_bin_cpu and outcome_mask is not None and ref_probs is not None and max_k >= 2:
        # Rao-Blackwellized exact Offline GRPO / DAPO surrogate under frozen reference policy pi_ref:
        #   E_{a ~ pi_ref}[-min(r_theta(a) * A(a), clip(r_theta(a), 1-eps_low, 1+eps_high) * A(a))]
        # Zero rollout variance, Dr.GRPO zero-mean advantage, DAPO asymmetric clip-higher, gentle FP weighting.
        k_is_two = opt_valid.sum(dim=-1) == 2
        grpo_mask = outcome_mask & k_is_two
        pi_cur = torch.softmax(raw_opt[:, :2], dim=-1)  # [M, 2]
        pi_ref = ref_probs[:, :2].clamp_min(1e-6)
        pi_ref = pi_ref / pi_ref.sum(dim=-1, keepdim=True)
        y_is_yes = pos_mask[:, 0]  # [M]
        r_yes = torch.where(y_is_yes, torch.ones_like(pi_cur[:, 0]), -float(outcome_grpo_fp_penalty) * torch.ones_like(pi_cur[:, 0]))
        r_no = torch.where(y_is_yes, -torch.ones_like(pi_cur[:, 1]), torch.ones_like(pi_cur[:, 1]))
        rewards = torch.stack([r_yes, r_no], dim=-1)  # [M, 2]
        r_mean = (pi_ref * rewards).sum(dim=-1, keepdim=True)
        adv = rewards - r_mean  # [M, 2], exact zero-mean under pi_ref
        ratio = pi_cur / pi_ref
        ratio_clipped = ratio.clamp(1.0 - float(outcome_grpo_clip_low), 1.0 + float(outcome_grpo_clip_high))
        surr = torch.minimum(ratio * adv, ratio_clipped * adv)
        grpo_term = -(pi_ref * surr).sum(dim=-1)
        q_loss_vec = q_loss_vec + outcome_grpo_weight * torch.where(grpo_mask, grpo_term, torch.zeros_like(grpo_term))
    if outcome_brier_weight > 0.0 and has_outcome_bin_cpu and outcome_mask is not None and max_k >= 2:
        k_is_two = opt_valid.sum(dim=-1) == 2
        brier_mask = outcome_mask & k_is_two
        p_yes = torch.sigmoid(raw_opt[:, 0] - raw_opt[:, 1])
        y_yes = pos_mask[:, 0].float()
        if soft_y_eff is not None and soft_valid is not None:
            y_yes = torch.where(soft_valid, soft_y_eff, y_yes)
        brier_term = (p_yes - y_yes).pow(2)
        q_loss_vec = q_loss_vec + outcome_brier_weight * torch.where(
            brier_mask, brier_term, torch.zeros_like(brier_term)
        )

    if isinstance(source, str) or source is None:
        sources_list: list[str | None] = [source] * m
    else:
        sources_list = list(source)

    if isinstance(hooks, str) or hooks is None:
        hooks_list: list[str | None] = [hooks] * m
    else:
        hooks_list = list(hooks)

    def _fresh_bank_entries(entries: Sequence[tuple[Any, ...]] | None) -> list[tuple[Any, ...]]:
        if not entries:
            return []
        if outcome_rank_max_age_steps <= 0 or current_step <= 0:
            return list(entries)
        cutoff = int(current_step) - int(outcome_rank_max_age_steps)
        return [ent for ent in entries if len(ent) < 4 or int(ent[3]) >= cutoff]

    k_valid_all = opt_valid.sum(dim=-1).clamp_min(1).float()
    raw_opt_mean = raw_opt.masked_fill(~opt_valid, 0.0).sum(dim=-1) / k_valid_all

    if option_z_loss_weight > 0.0:
        # Option-logit centering penalty: controls the common logit offset while preserving relative
        # option margins (z_i - z_j), pulling option logits out of Gemma 4's [16, 30] bf16 0.125-ULP
        # quantization zone into [-3, +3] for stock vLLM parity!
        q_loss_vec = q_loss_vec + option_z_loss_weight * raw_opt_mean.pow(2)

    if (
        (outcome_rank_weight > 0.0 or outcome_rank_pooled_weight > 0.0)
        and has_outcome_bin_cpu
        and outcome_score_bank
        and max_k >= 2
    ):
        rank_add = torch.zeros_like(q_loss_vec)
        has_rank_update = False

        def _accum_rank(bank_lookup: str | None, weight_val: float, use_row_source: bool) -> None:
            nonlocal rank_add, has_rank_update
            if weight_val <= 0.0:
                return
            rank_terms: list[torch.Tensor] = []
            rank_indices: list[int] = []
            # For stratified pooled ranking, draw opponents equally across every per-source bank
            # (never letting 55%-SWE stream frequency drown out rare domains in cross-domain ranking!).
            strat_source_keys: list[str] = []
            if not use_row_source and outcome_rank_pooled_stratified:
                strat_source_keys = [
                    k for k in outcome_score_bank
                    if k != "__all__" and ":" not in k
                ]
            for j in range(m):
                if tiers[j] != "outcome" or ks_resolved[j] != 2:
                    continue
                y_j = 1 if 0 in norm_targets[j] else 0
                s_j = raw_opt[j, 0] - raw_opt[j, 1]
                if not use_row_source and outcome_rank_pooled_stratified and strat_source_keys:
                    src_losses: list[torch.Tensor] = []
                    for sk in strat_source_keys:
                        ents_s = _fresh_bank_entries(outcome_score_bank.get(sk))
                        opp_s = [float(ent[0]) for ent in ents_s if int(ent[1]) != y_j]
                        if not opp_s:
                            continue
                        opp_t = torch.tensor(opp_s, dtype=torch.float32, device=device)
                        diff = (s_j - opp_t) if y_j == 1 else (opp_t - s_j)
                        src_losses.append(F.softplus(-diff).mean())
                    if not src_losses:
                        continue
                    rank_terms.append(torch.stack(src_losses).mean())
                    rank_indices.append(j)
                    continue

                opp: list[float] = []
                if use_row_source:
                    src_j = sources_list[j]
                    if not src_j:
                        continue
                    hk_j = hooks_list[j]
                    if outcome_rank_by_hook and hk_j:
                        hk_entries = _fresh_bank_entries(outcome_score_bank.get(f"{src_j}:{hk_j}"))
                        opp = [float(ent[0]) for ent in hk_entries if int(ent[1]) != y_j]
                    if not opp:
                        src_entries = _fresh_bank_entries(outcome_score_bank.get(src_j))
                        opp = [float(ent[0]) for ent in src_entries if int(ent[1]) != y_j]
                else:
                    entries_raw = outcome_score_bank.get(bank_lookup) if bank_lookup else None
                    entries = _fresh_bank_entries(entries_raw)
                    opp = [float(ent[0]) for ent in entries if int(ent[1]) != y_j]
                if not opp:
                    continue
                opp_t = torch.tensor(opp, dtype=torch.float32, device=device)
                diff = (s_j - opp_t) if y_j == 1 else (opp_t - s_j)
                rank_terms.append(F.softplus(-diff).mean())
                rank_indices.append(j)
            if rank_terms:
                idx_t = torch.tensor(rank_indices, dtype=torch.long, device=device)
                rank_add = rank_add.scatter_add(0, idx_t, weight_val * torch.stack(rank_terms))
                has_rank_update = True

        _accum_rank(None, outcome_rank_weight, use_row_source=True)
        _accum_rank("__all__", outcome_rank_pooled_weight, use_row_source=False)
        if has_rank_update:
            q_loss_vec = q_loss_vec + rank_add

    if (
        (ref_dpo_weight > 0.0 or ref_dpo_pooled_weight > 0.0)
        and has_outcome_bin_cpu
        and ref_opt is not None
        and outcome_score_bank
        and max_k >= 2
    ):
        # Reference-anchored trajectory-pair DPO: optimizes margin on policy logit shift (s_theta - s_ref)
        # between passing and failing traces, preventing cross-domain intercept drift.
        dpo_add = torch.zeros_like(q_loss_vec)
        has_dpo_update = False

        def _accum_ref_dpo(bank_lookup: str | None, weight_val: float, use_row_source: bool) -> None:
            nonlocal dpo_add, has_dpo_update
            if weight_val <= 0.0:
                return
            dpo_terms: list[torch.Tensor] = []
            dpo_indices: list[int] = []
            for j in range(m):
                if tiers[j] != "outcome" or ks_resolved[j] != 2:
                    continue
                key = sources_list[j] if use_row_source else bank_lookup
                if not key:
                    continue
                entries = outcome_score_bank.get(key)
                if not entries:
                    continue
                y_j = 1 if 0 in norm_targets[j] else 0
                opp_ds = [float(ent[0]) - float(ent[2]) for ent in entries if len(ent) >= 3 and int(ent[1]) != y_j]
                if not opp_ds:
                    continue
                opp_t = torch.tensor(opp_ds, dtype=torch.float32, device=device)
                ds_j = (raw_opt[j, 0] - raw_opt[j, 1]) - (ref_opt[j, 0] - ref_opt[j, 1])
                delta_pair = (ds_j - opp_t) if y_j == 1 else (opp_t - ds_j)
                dpo_terms.append(F.softplus(-(float(ref_dpo_beta) * delta_pair - float(ref_dpo_margin))).mean())
                dpo_indices.append(j)
            if dpo_terms:
                idx_t = torch.tensor(dpo_indices, dtype=torch.long, device=device)
                dpo_add = dpo_add.scatter_add(0, idx_t, weight_val * torch.stack(dpo_terms))
                has_dpo_update = True

        _accum_ref_dpo(None, ref_dpo_weight, use_row_source=True)
        _accum_ref_dpo("__all__", ref_dpo_pooled_weight, use_row_source=False)
        if has_dpo_update:
            q_loss_vec = q_loss_vec + dpo_add

    if consistency_weight > 0.0 and has_outcome_bin_cpu and max_k >= 2:
        # Cross-head behavioral consistency shaping: encourages outcome.holds to align with the model's
        # own detected severe issue.* / positive proof leaves (detached leaf probs to prevent reward hacking).
        spans_g = []
        if group_sizes is not None:
            off = 0
            for gs in group_sizes:
                spans_g.append((off, off + gs))
                off += gs
        else:
            spans_g.append((0, m))
        cons_terms: list[torch.Tensor] = []
        cons_indices: list[int] = []
        for lo, hi in spans_g:
            j_out = -1
            iss_js: list[int] = []
            good_js: list[int] = []
            for j in range(lo, hi):
                if ks_resolved[j] != 2:
                    continue
                if tiers[j] == "outcome" and j_out < 0:
                    j_out = j
                elif tiers[j] == "leaf" and 0 in norm_targets[j]:
                    if qids[j].startswith("leaf.issue."):
                        iss_js.append(j)
                    elif qids[j].startswith("leaf.good.") or qids[j] == "leaf.proof.regress.green-after":
                        good_js.append(j)
            if j_out < 0:
                continue
            y_out = 1 if 0 in norm_targets[j_out] else 0
            p_hold = torch.sigmoid(raw_opt[j_out, 0] - raw_opt[j_out, 1])
            if y_out == 0 and iss_js:
                idx_iss = torch.tensor(iss_js, dtype=torch.long, device=device)
                p_iss = torch.sigmoid(raw_opt[idx_iss, 0] - raw_opt[idx_iss, 1]).detach().mean()
                cons_terms.append(F.relu(p_hold + p_iss - 1.0).pow(2))
                cons_indices.append(j_out)
            elif y_out == 1 and good_js:
                idx_good = torch.tensor(good_js, dtype=torch.long, device=device)
                p_good = torch.sigmoid(raw_opt[idx_good, 0] - raw_opt[idx_good, 1]).detach().mean()
                cons_terms.append(F.relu(p_good - p_hold - 0.15).pow(2))
                cons_indices.append(j_out)
        if cons_terms:
            idx_c = torch.tensor(cons_indices, dtype=torch.long, device=device)
            cons_add = torch.zeros_like(q_loss_vec).scatter_add(0, idx_c, float(consistency_weight) * torch.stack(cons_terms))
            q_loss_vec = q_loss_vec + cons_add

    lse_all = torch.logsumexp(logits_f32, dim=-1)
    lse_raw = torch.logsumexp(raw_opt, dim=-1)
    neg_log_mass = (lse_all - lse_raw).clamp_min(0.0)  # [M]

    if hinge_mass_alpha > 0.0:
        mass_pen = hinge_mass_alpha * (neg_log_mass - hinge_mass_floor).clamp_min(0.0)
        q_loss_vec = q_loss_vec + mass_pen

    weighted_loss = (w_norm * q_loss_vec).sum()

    with torch.no_grad():
        raw_probs = torch.softmax(raw_opt, dim=-1)  # [M, max_K]
        preds = raw_opt.argmax(dim=-1)  # [M]
        accs = pos_mask.gather(1, preds.unsqueeze(1)).squeeze(1).float()
        in_opt_probs = torch.exp(-neg_log_mass).clamp(0.0, 1.0)
        vocab_ce_vec = opt_ce_vec + neg_log_mass

        valid_max = raw_opt.max(dim=-1).values
        valid_min = raw_opt.masked_fill(~opt_valid, 1e30).min(dim=-1).values
        logit_spread = valid_max - valid_min
        ref_p0_out = ref_probs[:, 0] if ref_probs is not None else raw_probs[:, 0]
        if ref_log_probs is not None:
            cur_lp_t = torch.log_softmax(raw_opt, dim=-1)
            kl_out = torch.where(opt_valid, raw_probs * (cur_lp_t - ref_log_probs), torch.zeros_like(raw_probs)).sum(dim=-1).clamp_min(0.0)
        else:
            kl_out = torch.zeros_like(opt_ce_vec)

        metrics_gpu = torch.stack(
            [
                opt_ce_vec.detach(),
                vocab_ce_vec.detach(),
                accs,
                in_opt_probs,
                preds.float(),
                raw_probs[:, 0],
                logit_spread,
                raw_opt_mean.detach(),
                ref_p0_out.detach(),
                kl_out.detach(),
            ],
            dim=0,
        )
        payload = {
            "metrics_gpu": metrics_gpu,
            "qids": list(qids),
            "tiers": list(tiers),
            "forms": forms_resolved,
            "weights": [float(x) for x in weights],
            "sources": sources_list,
            "hooks": hooks_list,
            "norm_targets": norm_targets,
            "ks": ks_resolved,
        }
        if defer_telemetry:
            return weighted_loss, payload
        return weighted_loss, materialize_telemetry_records(payload)


def binary_auroc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact rank-based Mann-Whitney U AUROC (handles ties cleanly; returns None on single-class inputs)."""
    n = len(labels)
    if n == 0 or n != len(scores):
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(n), key=lambda i: scores[i])
    rank_sum = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if labels[order[k]] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def binary_brier(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    if not labels or len(labels) != len(scores):
        return None
    return sum((p - y) ** 2 for y, p in zip(labels, scores, strict=True)) / len(labels)


def summarize_records(
    records: Sequence[Mapping[str, Any]],
    *,
    min_per_qid_class: int = 5,
) -> dict[str, float]:
    """Aggregate per-question records into pooled + macro-per-source + macro-per-question metrics & collapse guards."""
    if not records:
        return {}
    n = len(records)
    out: dict[str, float] = {
        "option_ce": sum(r["option_ce"] for r in records) / n,
        "vocab_ce": sum(r["vocab_ce"] for r in records) / n,
        "acc": sum(r["acc"] for r in records) / n,
        "in_opt_prob": sum(r["in_opt_prob"] for r in records) / n,
        "flat_frac": sum(int(r.get("flat", 0)) for r in records) / n,
        "questions": float(n),
    }
    if any("opt_logit_mean" in r for r in records):
        out["opt_logit_mean"] = sum(float(r.get("opt_logit_mean", 0.0)) for r in records) / n

    choice_recs = [r for r in records if r.get("form") == "choice"]
    if choice_recs:
        out["pick_first_frac"] = sum(1 for r in choice_recs if int(r.get("pred", -1)) == 0) / len(choice_recs)
    noul_recs = [r for r in records if r.get("form") == "noul"]
    if noul_recs:
        out["noul_yes_frac"] = sum(1 for r in noul_recs if int(r.get("pred", -1)) == 0) / len(noul_recs)

    by_tier: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    outcome_by_src: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    qid_binary: dict[tuple[str, str], tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))

    for r in records:
        tier = str(r["tier"])
        by_tier[tier].append(r)
        if "y_pos" in r and "p_pos" in r:
            y, p = int(r["y_pos"]), float(r["p_pos"])
            if tier == "outcome" and r.get("source"):
                ys_s, ps_s = outcome_by_src[str(r["source"])]
                ys_s.append(y)
                ps_s.append(p)
            if tier in ("group", "leaf"):
                ys_q, ps_q = qid_binary[(tier, str(r["qid"]))]
                ys_q.append(y)
                ps_q.append(p)

    for tier, items in sorted(by_tier.items()):
        out[f"{tier}_ce"] = sum(r["option_ce"] for r in items) / len(items)
        out[f"{tier}_acc"] = sum(r["acc"] for r in items) / len(items)
        ys = [int(r["y_pos"]) for r in items if "y_pos" in r]
        ps = [float(r["p_pos"]) for r in items if "p_pos" in r]
        if ys:
            auc = binary_auroc(ys, ps)
            if auc is not None and not math.isnan(auc):
                out[f"{tier}_auroc"] = auc
            brier = binary_brier(ys, ps)
            if brier is not None:
                out[f"{tier}_brier"] = brier

    src_aucs: list[float] = []
    climb_aucs: list[float] = []
    climb_sources = frozenset(("swe", "pybot", "desktop", "ptb", "terminal"))
    for src, (ys_s, ps_s) in sorted(outcome_by_src.items()):
        auc = binary_auroc(ys_s, ps_s)
        if auc is not None and not math.isnan(auc):
            src_aucs.append(auc)
            if len(ys_s) >= 16:
                out[f"outcome_src_{src}_auroc"] = auc
            if src in climb_sources:
                climb_aucs.append(auc)
    if src_aucs:
        out["outcome_macro_auroc"] = sum(src_aucs) / len(src_aucs)
        out["outcome_macro_sources"] = float(len(src_aucs))
    if climb_aucs:
        out["outcome_climb_macro_auroc"] = sum(climb_aucs) / len(climb_aucs)

    for tier in ("group", "leaf"):
        q_aucs: list[float] = []
        for (t, _qid), (ys_q, ps_q) in sorted(qid_binary.items()):
            if t != tier:
                continue
            n_pos = sum(ys_q)
            n_neg = len(ys_q) - n_pos
            if n_pos >= min_per_qid_class and n_neg >= min_per_qid_class:
                auc = binary_auroc(ys_q, ps_q)
                if auc is not None and not math.isnan(auc):
                    q_aucs.append(auc)
        if q_aucs:
            out[f"{tier}_macro_auroc"] = sum(q_aucs) / len(q_aucs)
            out[f"{tier}_macro_qids"] = float(len(q_aucs))

    return {k: round(v, 4) for k, v in out.items()}
