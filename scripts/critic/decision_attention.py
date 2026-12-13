"""Compiled 2-interval FlexAttention + per-group sliced matmul global attention for Gemma 4 shared-prefix Decision Model batching.

Why this is 3x-5x faster than plain PyTorch SDPA on Gemma 4 (E4B: 35 sliding layers W=512 head_dim=256,
7 global layers head_dim=512, 18 KV-shared layers; 31B: 50 sliding layers W=1024 head_dim=256, 10 global
layers head_dim=512; 26B-A4B: 25 sliding W=1024, 5 global):
  1. Plain `sdpa` with a 4D boolean shared-prefix mask falls back to dense O(L^2) attention on all sliding
     layers AND slow mem-efficient SDPA on head_dim=512 global layers.
  2. In a shared-prefix Decision Model batch `[P, Q_0, ..., Q_{M-1}]` (or multi-trace packed batch `[P_a, Q_a..., P_b, Q_b...]`),
     EVERY query token `q` attends AT MOST TWO contiguous key intervals:
       - Interval 1 (own prefix tail within sliding window W): `[p_lo[q], p_hi[q]]`
       - Interval 2 (own question tokens within sliding window W): `[b_lo[q], b_hi[q]]`
     So a compiled 2-interval FlexAttention `BlockMask` skips >90% of `128x128` tiles on all sliding layers,
     using Halo's SM86-tuned `_COMPACT_SLIDING_KERNEL_OPTIONS` (`99 KiB` shared memory at `head_dim=256`)
     and SM100-tuned `_SM100_SLIDING_KERNEL_OPTIONS` on Blackwell B200.
  3. Global layers (`head_dim=512`) run Halo's `_matmul_global_attention` (`bmm_fp32` 16-bit TensorCore GEMM
     + fp32 softmax) PER DISJOINT TRACE SLICE (`group_spans`) when multi-trace packing is active, reducing
     global attention FLOPs & score VRAM from `O((sum L_g)^2)` to `O(sum L_g^2)` (3x-4x faster & <3.2 GiB!).
  4. On Gemma 4 E4B's final 18 KV-shared layers (`layers 24..41`) where `logits_to_keep = answer_positions`
     slices `q_len` down to `M` (~20 tokens), `q_len <= _TILE` runs `_matmul_global_attention` in <0.05 ms.
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.fp32_matmul import to_autocast_dtype
from halo.models.attention import sdpa_flex_sliding as _sdpa_flex_sliding

_COMPACT_SHARED_MEMORY_BYTES = getattr(_sdpa_flex_sliding, "_COMPACT_SHARED_MEMORY_BYTES", 101376)
_COMPACT_SLIDING_KERNEL_OPTIONS = getattr(
    _sdpa_flex_sliding,
    "_COMPACT_SLIDING_KERNEL_OPTIONS",
    {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2},
)
_SAVED_BYTES_PER_SCORE = getattr(_sdpa_flex_sliding, "_SAVED_BYTES_PER_SCORE", 4)
_SM100_SLIDING_KERNEL_OPTIONS = getattr(_sdpa_flex_sliding, "_SM100_SLIDING_KERNEL_OPTIONS", None)
_TILE = getattr(_sdpa_flex_sliding, "_TILE", 128)
_TUNED_HEAD_DIM = getattr(_sdpa_flex_sliding, "_TUNED_HEAD_DIM", 256)
_matmul_global_attention = _sdpa_flex_sliding._matmul_global_attention

logger = logging.getLogger(__name__)

SDPA_DECISION_PREFIX = "sdpa_decision_prefix"
_PREFIX_BLOCK_MASK_ATTR = "_decision_prefix_block_mask"
_PREFIX_GROUP_SPANS_ATTR = "_decision_prefix_group_spans"
# 8 heads at L=8192 is 3.22 GiB for fp32 logits+weights; fits easily inside 48 GiB A6000.
# On >=120 GiB GPUs (H200 141 GiB / B200 180 GiB), `_global_matmul_budget_bytes` raises this to 16 GiB so
# Gemma 4 31B's 32-head head_dim=512 global layers (12.88 GiB at L=8192) also use fast TensorCore matmul!
DECISION_MATMUL_GLOBAL_BUDGET_BYTES = 4 * 2**30

_compiled_prefix_flex = torch.compile(flex_attention, dynamic=True)
_KERNEL_OPTIONS_CACHE: dict[tuple[int, torch.dtype, int], dict | None] = {}
_GLOBAL_BUDGET_CACHE: dict[int, int] = {}
_ACTIVE_PREFIX_STATE: dict[str, Any] | None = None


@contextlib.contextmanager
def active_prefix_context(
    groups: Sequence[tuple[int, Sequence[int]]],
    *,
    sliding_window: int | None,
    group_spans: Sequence[tuple[int, int]] | None = None,
) -> Iterator[None]:
    """Bind packed prefix topology across all devices during a forward/backward pass (incl. activation checkpointing)."""
    global _ACTIVE_PREFIX_STATE
    prev = _ACTIVE_PREFIX_STATE
    _ACTIVE_PREFIX_STATE = {
        "groups": tuple((int(p), tuple(int(b) for b in bs)) for p, bs in groups),
        "sliding_window": int(sliding_window) if sliding_window is not None else 0,
        "group_spans": tuple(group_spans) if group_spans is not None else None,
        "block_masks": {},
    }
    try:
        yield
    finally:
        _ACTIVE_PREFIX_STATE = prev


def _resolve_active_block_mask(device: torch.device, sliding_window: int | None) -> BlockMask | None:
    state = _ACTIVE_PREFIX_STATE
    if state is None:
        return None
    sw = int(sliding_window or state["sliding_window"] or 0)
    if sw <= 0:
        return None
    cache: dict[tuple[torch.device, int], BlockMask] = state["block_masks"]
    key = (device, sw)
    bm = cache.get(key)
    if bm is None:
        dev_ctx = torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()
        with dev_ctx:
            bm = build_prefix_sliding_block_mask(state["groups"], sliding_window=sw, device=device)
        cache[key] = bm
    return bm


def _pad_to_tile(length: int) -> int:
    return -length % _TILE


def _global_matmul_budget_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return DECISION_MATMUL_GLOBAL_BUDGET_BYTES
    dev_idx = int(device.index or 0)
    cached = _GLOBAL_BUDGET_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    env_gib = os.environ.get("HALO_DECISION_MATMUL_BUDGET_GIB")
    if env_gib:
        budget = int(float(env_gib) * (2**30))
    else:
        total_gib = torch.cuda.get_device_properties(device).total_memory / (2**30)
        if total_gib >= 120.0:
            budget = 16 * 2**30
        elif total_gib >= 75.0:
            budget = 10 * 2**30
        else:
            budget = DECISION_MATMUL_GLOBAL_BUDGET_BYTES
    _GLOBAL_BUDGET_CACHE[dev_idx] = budget
    return budget


def build_two_interval_block_mask(
    p_lo: torch.Tensor,  # [Q] int32
    p_hi: torch.Tensor,  # [Q] int32
    b_lo: torch.Tensor,  # [Q] int32
    b_hi: torch.Tensor,  # [Q] int32
    kv_len: int,
) -> BlockMask:
    """Build a compiled-FlexAttention `BlockMask` for any union of two contiguous key intervals per query."""
    q_len = int(p_lo.shape[0])
    q_pad = q_len + _pad_to_tile(q_len)
    kv_pad = kv_len + _pad_to_tile(kv_len)
    pad_q = q_pad - q_len

    def _pad_bounds(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if pad_q:
            lo = torch.nn.functional.pad(lo, (0, pad_q), value=kv_pad)
            hi = torch.nn.functional.pad(hi, (0, pad_q), value=-1)
        return lo, hi

    p_lo, p_hi = _pad_bounds(p_lo.to(torch.int32), p_hi.to(torch.int32))
    b_lo, b_hi = _pad_bounds(b_lo.to(torch.int32), b_hi.to(torch.int32))

    starts = torch.arange(0, kv_pad, _TILE, device=p_lo.device, dtype=torch.int32)
    ends = starts + (_TILE - 1)

    def _tile_reach(lo: torch.Tensor, hi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_lo = lo.view(-1, _TILE)
        t_hi = hi.view(-1, _TILE)
        full = (t_lo.amax(dim=1)[:, None] <= starts) & (t_hi.amin(dim=1)[:, None] >= ends)
        non_empty = t_lo <= t_hi
        eff_lo = torch.where(non_empty, t_lo, kv_pad)
        eff_hi = torch.where(non_empty, t_hi, -1)
        reached = (eff_lo.amin(dim=1)[:, None] <= ends) & (eff_hi.amax(dim=1)[:, None] >= starts)
        return full, reached

    full1, reach1 = _tile_reach(p_lo, p_hi)
    full2, reach2 = _tile_reach(b_lo, b_hi)
    full = full1 | full2
    reached = reach1 | reach2
    partial = reached & ~full

    def _blocks(selected: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(b, h, q_idx, kv_idx):  # noqa: ARG001
        in1 = (kv_idx >= p_lo[q_idx]) & (kv_idx <= p_hi[q_idx])
        in2 = (kv_idx >= b_lo[q_idx]) & (kv_idx <= b_hi[q_idx])
        return in1 | in2

    return BlockMask.from_kv_blocks(
        *_blocks(partial),
        *_blocks(full),
        BLOCK_SIZE=_TILE,
        mask_mod=mask_mod,
        seq_lengths=(q_pad, kv_pad),
    )


def build_prefix_sliding_block_mask(
    groups: Sequence[tuple[int, Sequence[int]]],
    *,
    sliding_window: int,
    device: torch.device | str,
) -> BlockMask:
    """Build exact 2-interval `BlockMask` for one or more packed shared-prefix groups `(prefix_len, branch_lens)`."""
    total_len = sum(p_len + sum(b_lens) for p_len, b_lens in groups)
    p_lo = torch.full((total_len,), total_len, dtype=torch.int32, device=device)
    p_hi = torch.full((total_len,), -1, dtype=torch.int32, device=device)
    b_lo = torch.full((total_len,), total_len, dtype=torch.int32, device=device)
    b_hi = torch.full((total_len,), -1, dtype=torch.int32, device=device)

    offset = 0
    for prefix_len, branch_lens in groups:
        if prefix_len > 0:
            q_idx = torch.arange(offset, offset + prefix_len, dtype=torch.int32, device=device)
            p_lo[offset : offset + prefix_len] = torch.clamp(q_idx - (sliding_window - 1), min=offset)
            p_hi[offset : offset + prefix_len] = q_idx
        p_end = offset + prefix_len
        cur = p_end
        for blen in branch_lens:
            o = torch.arange(blen, dtype=torch.int32, device=device)
            pref_start = torch.clamp(p_end + o - (sliding_window - 1), min=offset)
            has_pref = (prefix_len > 0) & (pref_start <= (p_end - 1))
            p_lo[cur : cur + blen] = torch.where(has_pref, pref_start, total_len)
            p_hi[cur : cur + blen] = torch.where(has_pref, p_end - 1, -1)
            q_br = cur + o
            b_lo[cur : cur + blen] = torch.clamp(q_br - (sliding_window - 1), min=cur)
            b_hi[cur : cur + blen] = q_br
            cur += blen
        offset = cur

    return build_two_interval_block_mask(p_lo, p_hi, b_lo, b_hi, total_len)


def attach_prefix_block_mask(sliding_mask_tensor: torch.Tensor, block_mask: BlockMask) -> torch.Tensor:
    """Attach a pre-built 2-interval `BlockMask` onto the sliding attention mask tensor for `sdpa_decision_prefix`."""
    setattr(sliding_mask_tensor, _PREFIX_BLOCK_MASK_ATTR, block_mask)
    return sliding_mask_tensor


def attach_prefix_group_spans(
    full_mask_tensor: torch.Tensor,
    group_spans: Sequence[tuple[int, int]],
) -> torch.Tensor:
    """Attach disjoint packed trace spans `[(s0, s1), ...]` onto the full attention mask for O(sum L_g^2) global attn."""
    setattr(full_mask_tensor, _PREFIX_GROUP_SPANS_ATTR, tuple(group_spans))
    return full_mask_tensor


def _resolve_kernel_options(query: torch.Tensor) -> dict | None:
    if (
        query.dtype not in (torch.bfloat16, torch.float16)
        or query.shape[-1] != _TUNED_HEAD_DIM
        or not query.is_cuda
    ):
        return None
    key = (int(query.device.index or 0), query.dtype, int(query.shape[-1]))
    if key in _KERNEL_OPTIONS_CACHE:
        return _KERNEL_OPTIONS_CACHE[key]
    if torch.cuda.get_device_capability(query.device)[0] == 10:
        opts: dict | None = _SM100_SLIDING_KERNEL_OPTIONS
    else:
        shared_memory = torch.cuda.get_device_properties(query.device).shared_memory_per_block_optin
        opts = None if shared_memory > _COMPACT_SHARED_MEMORY_BYTES else _COMPACT_SLIDING_KERNEL_OPTIONS
    _KERNEL_OPTIONS_CACHE[key] = opts
    return opts


def _run_prefix_flex(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: BlockMask,
    scaling: float | None,
) -> torch.Tensor:
    q_len = query.shape[-2]
    kv_len = key.shape[-2]
    q_pad = _pad_to_tile(q_len)
    kv_pad = _pad_to_tile(kv_len)
    query, key, value = to_autocast_dtype(query, key, value)
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value))
    if records_grad:
        query, key, value = (t if t.requires_grad else t.detach().requires_grad_() for t in (query, key, value))
    if q_pad:
        query = torch.nn.functional.pad(query, (0, 0, 0, q_pad))
    if kv_pad:
        key = torch.nn.functional.pad(key, (0, 0, 0, kv_pad))
        value = torch.nn.functional.pad(value, (0, 0, 0, kv_pad))
    kernel_options = _resolve_kernel_options(query)
    dev_ctx = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
    with dev_ctx, torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        out = _compiled_prefix_flex(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            block_mask=block_mask,
            scale=scaling,
            enable_gqa=query.shape[1] != key.shape[1],
            kernel_options=kernel_options,
        )
    return out[:, :, :q_len].transpose(1, 2).contiguous()


_GLOBAL_CAUSAL_TILE = 1024


def _pad8_matmul_global_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """Run `_matmul_global_attention` with `ceil8` Q and KV padding to avoid the 4.8x unaligned bf16 bmm cliff on B200."""
    q_len = int(query.shape[-2])
    kv_len = int(key.shape[-2])
    pad_q = (-q_len) % 8
    pad_kv = (-kv_len) % 8
    if (pad_q == 0 and pad_kv == 0) or attention_mask is None or attention_mask.dtype != torch.bool:
        return _matmul_global_attention(query, key, value, attention_mask, scale, False)
    q_in = F.pad(query, (0, 0, 0, pad_q)) if pad_q else query
    k_in = F.pad(key, (0, 0, 0, pad_kv)) if pad_kv else key
    v_in = F.pad(value, (0, 0, 0, pad_kv)) if pad_kv else value
    # Mask padded KV columns False (real queries ignore them); mark col 0 True for padded Q rows to avoid 0/0 softmax NaN in backward.
    m_in = F.pad(attention_mask, (0, pad_kv, 0, pad_q), value=False)
    if pad_q:
        m_in = m_in.clone()
        m_in[..., q_len:, 0] = True
    out = _matmul_global_attention(q_in, k_in, v_in, m_in, scale, False)
    return out[:, :q_len] if pad_q else out


def _causal_cropped_global_matmul(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    scale: float,
    *,
    tile: int = _GLOBAL_CAUSAL_TILE,
) -> torch.Tensor:
    """Causal K/V-cropped + `ceil8`-aligned global attention for a single decision trace group (`k_idx <= q_idx`).

    Every legal key inside a decision group `[P, Q_0, ..., Q_{M-1}]` precedes or equals its query in physical
    order, so tile `[start, end)` only needs keys/values `[:end]`. Cuts score FLOPs by ~44%, runtime by
    1.6x (aligned) to ~2.0x (unaligned), and peak global VRAM by 3x (`33 -> 11 GiB` on 31B @ 8k).
    """
    length = int(query.shape[-2])
    if length < 2 * tile or length != int(key.shape[-2]) or attention_mask.dtype != torch.bool:
        return _pad8_matmul_global_attention(query, key, value, attention_mask, scale)

    pad_kv_total = (-length) % 8
    k_buf = F.pad(key, (0, 0, 0, pad_kv_total)) if pad_kv_total else key
    v_buf = F.pad(value, (0, 0, 0, pad_kv_total)) if pad_kv_total else value
    m_buf = F.pad(attention_mask, (0, pad_kv_total, 0, 0), value=False) if pad_kv_total else attention_mask
    kv_total = int(k_buf.shape[-2])

    parts: list[torch.Tensor] = []
    for start in range(0, length, tile):
        end = min(start + tile, length)
        end_kv = min(((end + 7) // 8) * 8, kv_total)
        parts.append(
            _pad8_matmul_global_attention(
                query[:, :, start:end],
                k_buf[:, :, :end_kv],
                v_buf[:, :, :end_kv],
                m_buf[:, :, start:end, :end_kv],
                scale,
            )
        )
    return torch.cat(parts, dim=1)


def _run_grouped_global_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor,
    group_spans: Sequence[tuple[int, int]],
    scale: float,
    budget_bytes: int,
    dropout: float,
    scaling: float | None,
    is_causal: bool | None,
    kwargs: dict,
) -> torch.Tensor:
    """Compute global attention per disjoint packed trace slice with causal K/V cropping + ceil8 alignment."""
    parts: list[torch.Tensor] = []
    heads = int(query.shape[1])
    for s0, s1 in group_spans:
        qg = query[:, :, s0:s1]
        kg = key[:, :, s0:s1]
        vg = value[:, :, s0:s1]
        mg = attention_mask[:, :, s0:s1, s0:s1]
        glen = s1 - s0
        est_bytes = int(0.6 * heads * glen * glen * _SAVED_BYTES_PER_SCORE) if glen >= 2 * _GLOBAL_CAUSAL_TILE else (
            heads * glen * glen * _SAVED_BYTES_PER_SCORE
        )
        if est_bytes <= budget_bytes:
            parts.append(_causal_cropped_global_matmul(qg, kg, vg, mg, scale))
        else:
            out_g, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](
                module, qg, kg, vg, mg, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
            )
            parts.append(out_g)
    return torch.cat(parts, dim=1)


def decision_prefix_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    is_causal: bool | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Fast shared-prefix attention for Gemma 4:
    - Sliding layers (`q_len == kv_len > max(W, _TILE)`) with an attached 2-interval `BlockMask` -> compiled FlexAttention.
    - Packed wide-head global layers (`head_dim > 256`, `len(group_spans) > 1`) -> per-group sliced `_matmul_global_attention`
      (O(sum L_g^2) FLOPs & VRAM instead of O((sum L_g)^2)!).
    - Single-group wide-head global layers and sliced KV-shared layers (`q_len <= _TILE`) -> `_matmul_global_attention`.
    - Fallback -> stock `sdpa`.
    """
    boolean_mask = attention_mask is None or attention_mask.dtype == torch.bool
    eligible = (
        query.is_cuda
        and not dropout
        and not kwargs.get("output_attentions", False)
        and boolean_mask
        and query.shape[0] == 1
        and kwargs.get("softcap") is None
        and kwargs.get("s_aux") is None
        and kwargs.get("position_bias") is None
    )
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling

    if eligible and attention_mask is not None:
        if (
            query.shape[-2] == key.shape[-2]
            and query.shape[-2] > max(sliding_window or 0, _TILE)
            and query.shape[-1] <= 256
            and value.shape[-1] <= 256
        ):
            block_mask = getattr(attention_mask, _PREFIX_BLOCK_MASK_ATTR, None)
            bm_dev = getattr(getattr(block_mask, "kv_num_blocks", None), "device", None)
            if block_mask is None or bm_dev != query.device:
                block_mask = _resolve_active_block_mask(query.device, sliding_window)
            if block_mask is not None:
                return _run_prefix_flex(query, key, value, block_mask, scale), None

        budget_bytes = _global_matmul_budget_bytes(query.device)
        if query.shape[-1] == value.shape[-1] and (query.shape[-1] > 256 or query.shape[-2] <= _TILE):
            group_spans = getattr(attention_mask, _PREFIX_GROUP_SPANS_ATTR, None)
            if group_spans is None and _ACTIVE_PREFIX_STATE is not None:
                group_spans = _ACTIVE_PREFIX_STATE.get("group_spans")
            dev_ctx = torch.cuda.device(query.device) if query.is_cuda else contextlib.nullcontext()
            if (
                group_spans is not None
                and len(group_spans) > 1
                and query.shape[-2] == key.shape[-2]
            ):
                with dev_ctx:
                    return (
                        _run_grouped_global_attention(
                            module,
                            query,
                            key,
                            value,
                            attention_mask,
                            group_spans,
                            scale,
                            budget_bytes,
                            dropout,
                            scaling,
                            is_causal,
                            kwargs,
                        ),
                        None,
                    )
            est_single = (
                int(0.6 * query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE)
                if query.shape[-2] == key.shape[-2] and query.shape[-2] >= 2 * _GLOBAL_CAUSAL_TILE
                else query.shape[:-1].numel() * key.shape[-2] * _SAVED_BYTES_PER_SCORE
            )
            if est_single <= budget_bytes:
                with dev_ctx:
                    if query.shape[-2] == key.shape[-2]:
                        return _causal_cropped_global_matmul(query, key, value, attention_mask, scale), None
                    return _pad8_matmul_global_attention(query, key, value, attention_mask, scale), None

    return ALL_ATTENTION_FUNCTIONS["sdpa"](
        module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs
    )


def register_decision_prefix_attention() -> str:
    if SDPA_DECISION_PREFIX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SDPA_DECISION_PREFIX, decision_prefix_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SDPA_DECISION_PREFIX, sdpa_mask)
        logger.info("Registered '%s': 2-interval compiled FlexAttention + per-group matmul global attention.", SDPA_DECISION_PREFIX)
    return SDPA_DECISION_PREFIX
