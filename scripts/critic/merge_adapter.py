#!/usr/bin/env python
"""Merge a PEFT LoRA adapter into its base Gemma 4 / CausalLM model for Stage-2 continuation or vLLM serving.

    python scripts/critic/merge_adapter.py \
      --base google/gemma-4-E4B-it \
      --adapter ./checkpoints/stage1-8k-r15/checkpoint-2414 \
      --out ./models/stage1-8k-r15-merged
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def _adapter_config(adapter_path: str) -> dict[str, Any]:
    cfg_path = Path(adapter_path) / "adapter_config.json"
    if not cfg_path.is_file():
        return {}
    try:
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        return doc if isinstance(doc, dict) else {}
    except Exception:
        return {}


def _adapter_base_model(adapter_path: str) -> str | None:
    base = _adapter_config(adapter_path).get("base_model_name_or_path")
    return str(base) if base else None


def _canonical_model_ref(ref: str) -> str:
    """Normalize HF repo IDs (`google/gemma-4-E4B-it`) and local snapshot folders (`.../google--gemma-4-E4B-it@ee0ef602`)."""
    s = ref.strip().rstrip("/")
    name = Path(s).name
    if "--" in name:
        name = name.split("@", 1)[0].replace("--", "/")
        return name.lower()
    if "/" in s and not s.startswith("/") and not Path(s).exists():
        return s.lower()
    return str(Path(s).resolve())


def _bases_match(base_a: str, base_b: str) -> bool:
    if base_a == base_b:
        return True
    try:
        if Path(base_a).resolve() == Path(base_b).resolve():
            return True
    except Exception:
        pass
    return _canonical_model_ref(base_a) == _canonical_model_ref(base_b)


def _validate_soup_bases(base: str, adapters: list[str], *, chain: bool) -> None:
    """Refuse merging adapters whose `base_model_name_or_path` disagrees with `--base` (single adapter, soup, or chain[0])."""
    if chain:
        first_base = _adapter_base_model(adapters[0]) if adapters else None
        if first_base and not _bases_match(first_base, base):
            raise ValueError(
                f"Refusing chained merge: first adapter base {first_base!r} does not match --base {base!r}"
            )
        return
    bases = {a: _adapter_base_model(a) for a in adapters}
    known = [b for b in bases.values() if b]
    if len(known) > 1 and any(not _bases_match(known[0], b) for b in known[1:]):
        raise ValueError(
            "Refusing model soup across adapters with different base_model_name_or_path "
            f"(use --chain for sequential stages): {bases}"
        )
    for adapter_path, adapter_base in bases.items():
        if adapter_base and not _bases_match(adapter_base, base):
            kind = "model soup" if len(adapters) > 1 else "adapter merge"
            raise ValueError(
                f"Refusing {kind}: adapter {adapter_path!r} base {adapter_base!r} does not match --base {base!r}"
            )


def _load_adapter_weights(adapter_dir: Path) -> dict[str, torch.Tensor]:
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.is_file():
        from safetensors.torch import load_file  # noqa: PLC0415

        return load_file(str(st_path), device="cpu")
    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        return torch.load(str(bin_path), map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin in {adapter_dir}")


def export_combined_adapter(
    adapter1: str,
    adapter2: str,
    out: Path,
    *,
    scale1: float = 1.0,
    scale2: float = 1.0,
    base_model: str | None = None,
    save_dtype_name: str = "bfloat16",
) -> Path:
    """Export an exact rank-(r1+r2) single PEFT LoRA adapter representing `scale1*ΔW1 + scale2*ΔW2` on `base_model`.

    Uses exact block concatenation per module:
        A_comb = [A1; A2]                       shape (r1 + r2, in_features)
        B_comb = [scale1*s1*B1 | scale2*s2*B2]  shape (out_features, r1 + r2)
    with `r = lora_alpha = r1 + r2` (so PEFT scaling = 1.0), yielding `B_comb @ A_comb == scale1*ΔW1 + scale2*ΔW2`
    with zero rank-truncation error so the judged command `eval.py --model <base> --adapter <combined>` reproduces
    Stage-1 + λ·ΔStage-2 exactly!
    """
    if scale1 <= 0.0 or scale2 <= 0.0:
        raise ValueError(f"scale1 and scale2 must be > 0, got scale1={scale1}, scale2={scale2}")
    d1, d2 = Path(adapter1), Path(adapter2)
    cfg1, cfg2 = _adapter_config(adapter1), _adapter_config(adapter2)
    if not cfg1 or not cfg2:
        raise FileNotFoundError(f"Both adapters must contain adapter_config.json ({d1}, {d2})")
    for label, cfg in (("adapter1", cfg1), ("adapter2", cfg2)):
        if cfg.get("peft_type", "LORA") != "LORA":
            raise ValueError(f"{label} must be peft_type='LORA', got {cfg.get('peft_type')!r}")
        if cfg.get("use_dora"):
            raise ValueError(f"{label} uses DoRA, which cannot be block-concatenated into standard LoRA")
        if cfg.get("modules_to_save"):
            raise ValueError(f"{label} has modules_to_save={cfg.get('modules_to_save')!r}; unsupported")
        if cfg.get("bias") not in (None, "none"):
            raise ValueError(f"{label} has bias={cfg.get('bias')!r}; only bias='none' is supported")
        if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
            raise ValueError(f"{label} uses per-module rank_pattern/alpha_pattern; unsupported")

    r1, r2 = int(cfg1["r"]), int(cfg2["r"])
    a1, a2 = float(cfg1["lora_alpha"]), float(cfg2["lora_alpha"])
    s1 = a1 / (math.sqrt(r1) if cfg1.get("use_rslora") else r1)
    s2 = a2 / (math.sqrt(r2) if cfg2.get("use_rslora") else r2)

    w1 = _load_adapter_weights(d1)
    w2 = _load_adapter_weights(d2)
    if set(w1.keys()) != set(w2.keys()):
        only1 = sorted(set(w1) - set(w2))[:3]
        only2 = sorted(set(w2) - set(w1))[:3]
        raise ValueError(f"Adapters target different tensor keys (only1={only1}, only2={only2})")

    save_dtype = getattr(torch, save_dtype_name)
    combined: dict[str, torch.Tensor] = {}
    for key in sorted(w1):
        t1, t2 = w1[key].float(), w2[key].float()
        if ".lora_A." in key:
            combined[key] = torch.cat([t1, t2], dim=0).to(dtype=save_dtype).contiguous()
        elif ".lora_B." in key:
            combined[key] = torch.cat([(scale1 * s1) * t1, (scale2 * s2) * t2], dim=1).to(dtype=save_dtype).contiguous()
        elif ".lora_embedding_A." in key:
            combined[key] = torch.cat([t1, t2], dim=0).to(dtype=save_dtype).contiguous()
        elif ".lora_embedding_B." in key:
            combined[key] = torch.cat([(scale1 * s1) * t1, (scale2 * s2) * t2], dim=1).to(dtype=save_dtype).contiguous()
        else:
            raise ValueError(f"Unsupported non-LoRA tensor key in adapter: {key!r}")

    out.mkdir(parents=True, exist_ok=True)
    from safetensors.torch import save_file  # noqa: PLC0415

    save_file(combined, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    new_cfg = dict(cfg1)
    new_cfg["r"] = r1 + r2
    new_cfg["lora_alpha"] = r1 + r2
    new_cfg["use_rslora"] = False
    new_cfg["inference_mode"] = True
    if base_model:
        new_cfg["base_model_name_or_path"] = base_model
    (out / "adapter_config.json").write_text(json.dumps(new_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def _normalize_weights(n: int, weights: list[float] | None, *, chain: bool = False) -> list[float]:
    if n < 1:
        raise ValueError("at least one --adapter path is required")
    if chain:
        if weights is not None:
            raise ValueError("--chain cannot be combined with --weights")
        return [1.0] * n
    if weights is None:
        return [1.0 / n] * n
    if len(weights) != n:
        raise ValueError(f"got {len(weights)} weights for {n} adapters")
    if any(w <= 0.0 for w in weights):
        raise ValueError(f"all soup weights must be > 0, got {weights}")
    total = sum(weights)
    return [w / total for w in weights]


def _scale_lora_b_(peft_model: PeftModel, factor: float) -> int:
    """Scale every `lora_B` / `lora_embedding_B` tensor in place by `factor` so sequential merge yields
    exact weight-space soup `W_0 + sum_i w_i * (alpha_i/r_i) * (B_i @ A_i)` with zero bilinear cross-terms."""
    scaled = 0
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name or "lora_embedding_B" in name:
                param.mul_(factor)
                scaled += 1
    return scaled


def merge(
    base: str,
    adapters: str | list[str],
    out: Path,
    save_dtype_name: str = "bfloat16",
    merge_dtype_name: str = "float32",
    weights: list[float] | None = None,
    *,
    chain: bool = False,
    scale: float = 1.0,
) -> None:
    """Merge one or more PEFT LoRA adapters (exact float32 weight-space soup when >1, unscaled sequential
    composition with `chain=True`, or scaled `W_0 + scale * ΔW` via `scale`) into `base`."""
    if scale <= 0.0:
        raise ValueError(f"--scale must be > 0, got {scale}")
    adapter_list = [adapters] if isinstance(adapters, str) else list(adapters)
    if chain and len(adapter_list) > 1 and abs(scale - 1.0) > 1e-12:
        raise ValueError(
            "--chain with >1 adapters cannot be combined with --scale != 1.0 (would scale Stage-1 too!); "
            "use `--base <S1-merged> --adapter <S2> --scale λ` or `--export-combined-adapter --scale2 λ`"
        )
    _validate_soup_bases(base, adapter_list, chain=chain)
    norm_w = [w * scale for w in _normalize_weights(len(adapter_list), weights, chain=chain)]
    merge_dtype = getattr(torch, merge_dtype_name)
    save_dtype = getattr(torch, save_dtype_name)
    tok = AutoTokenizer.from_pretrained(base)
    try:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=merge_dtype, device_map="cpu")
    except ValueError:
        from transformers import AutoModelForImageTextToText  # noqa: PLC0415

        model = AutoModelForImageTextToText.from_pretrained(base, dtype=merge_dtype, device_map="cpu")
    merged = model
    for adapter_path, w in zip(adapter_list, norm_w, strict=True):
        peft_model = PeftModel.from_pretrained(merged, adapter_path)
        if abs(w - 1.0) > 1e-12:
            n_scaled = _scale_lora_b_(peft_model, w)
            if n_scaled == 0:
                raise RuntimeError(f"adapter {adapter_path} had no lora_B tensors to scale")
        merged = peft_model.merge_and_unload()
    if save_dtype != merge_dtype:
        merged = merged.to(dtype=save_dtype)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    try:
        from transformers import AutoProcessor  # noqa: PLC0415

        proc = AutoProcessor.from_pretrained(base)
        proc.save_pretrained(out)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", help="Base HuggingFace model ID or local path (required unless --export-combined-adapter)")
    ap.add_argument(
        "--adapter",
        nargs="+",
        required=True,
        help="One or more LoRA adapter checkpoint directories (>1 performs exact float32 weight-space model soup)",
    )
    ap.add_argument("--weights", type=float, nargs="+", help="Optional positive soup weights (normalized to sum=1)")
    ap.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="Optional positive multiplier applied to merged adapter delta (e.g. 0.5 or 0.75 for S1 + λ·ΔS2)",
    )
    ap.add_argument(
        "--chain",
        action="store_true",
        help="Merge adapters sequentially with unscaled weights=1.0 (e.g. Stage-1 then Stage-2) instead of souping",
    )
    ap.add_argument(
        "--export-combined-adapter",
        action="store_true",
        help="Export two LoRA adapters (S1 and S2) as ONE exact rank-(r1+r2) PEFT adapter against --base-model-id",
    )
    ap.add_argument(
        "--scale2",
        type=float,
        default=1.0,
        help="Multiplier λ on the second adapter ΔS2 for --export-combined-adapter (default: 1.0)",
    )
    ap.add_argument(
        "--base-model-id",
        help="Optional `base_model_name_or_path` written into combined adapter_config.json (e.g. google/gemma-4-E4B-it)",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output directory for merged safetensors + tokenizer")
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="Saved output dtype")
    ap.add_argument(
        "--merge-dtype",
        choices=("float32", "bfloat16", "float16"),
        default="float32",
        help="Precision used for merge_and_unload() before casting to --dtype (default: float32)",
    )
    a = ap.parse_args(argv)
    if a.export_combined_adapter:
        if len(a.adapter) != 2:
            raise ValueError(f"--export-combined-adapter requires exactly 2 --adapter paths, got {len(a.adapter)}")
        export_combined_adapter(
            a.adapter[0],
            a.adapter[1],
            a.out,
            scale1=a.scale,
            scale2=a.scale2,
            base_model=a.base_model_id or a.base,
            save_dtype_name=a.dtype,
        )
        print(
            f"Exported exact combined adapter ({a.scale}*S1 + {a.scale2}*S2, dtype={a.dtype}) -> {a.out}"
        )
        return 0
    if not a.base:
        raise ValueError("--base is required unless --export-combined-adapter is set")
    merge(
        a.base,
        a.adapter,
        a.out,
        save_dtype_name=a.dtype,
        merge_dtype_name=a.merge_dtype,
        weights=a.weights,
        chain=a.chain,
        scale=a.scale,
    )
    print(f"Merged {a.adapter} into {a.base} (merge={a.merge_dtype}, save={a.dtype}) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
