#!/usr/bin/env python
"""Exact rank-concatenated PEFT LoRA soup (stays a single vLLM-servable LoRA adapter!).

For checkpoints i = 1..K with LoRA matrices (A_i, B_i), ranks r_i, alphas a_i, and weights w_i:
    sum_i w_i * (a_i / r_i) * (B_i @ A_i)  ==  (a_out / r_out) * (B_out @ A_out)
where:
    r_out = sum_i r_i
    a_out = s_ref * r_out      (s_ref = a_0 / r_0)
    A_out = vstack([A_i])      shape (r_out, in_features)
    B_out = hstack([(w_i * (s_i / s_ref)) * B_i])   shape (out_features, r_out)

Unlike naive elementwise averaging of A and B (which introduces cross-terms B_i @ A_j and breaks across
different seeds), rank concatenation is algebraically exact, keeps the output as a standard PEFT LoRA
adapter (hundreds of MB instead of a 62 GB merged model), and is directly servable by vLLM.

Usage:
    python scripts/critic/soup_lora.py \
        --adapters ckpt-600 ckpt-800 ckpt-1000 \
        --weights 0.25 0.5 0.25 \
        --out checkpoints/soup-exact-lora
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_uri  # noqa: E402


def _load_adapter(adapter_dir: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing {cfg_path}")
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if cfg.get("use_rslora"):
        raise ValueError(f"use_rslora=True is not supported by exact rank-concatenation ({cfg_path})")
    if cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise ValueError(f"Per-module rank_pattern/alpha_pattern is not supported ({cfg_path})")
    tensors = load_file(str(st_path), device="cpu")
    return cfg, tensors


def concat_lora_adapters(
    adapter_dirs: Sequence[Path | str],
    out_dir: Path,
    *,
    weights: Sequence[float] | None = None,
    normalize: bool = True,
    svd_rank: int | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Build an exact rank-concatenated (or QR-SVD rank-compressed) PEFT LoRA soup at `out_dir`."""
    if len(adapter_dirs) < 2:
        raise ValueError("concat_lora_adapters requires at least 2 adapter directories")
    if weights is None:
        w = [1.0 / len(adapter_dirs)] * len(adapter_dirs) if normalize else [1.0] * len(adapter_dirs)
    else:
        if len(weights) != len(adapter_dirs):
            raise ValueError(f"weights length ({len(weights)}) != adapters length ({len(adapter_dirs)})")
        if normalize:
            w_sum = float(sum(weights))
            if w_sum <= 0.0:
                raise ValueError("weights must sum to a positive value")
            w = [float(x) / w_sum for x in weights]
        else:
            w = [float(x) for x in weights]

    resolved_dirs = [Path(hf_uri.resolve_adapter_uri(str(d))) for d in adapter_dirs]
    loaded = [_load_adapter(d) for d in resolved_dirs]
    cfgs = [c for c, _ in loaded]
    state_dicts = [t for _, t in loaded]

    ref_keys = set(state_dicts[0].keys())
    for i, sd in enumerate(state_dicts[1:], 1):
        if set(sd.keys()) != ref_keys:
            raise ValueError(f"Adapter {i} ({adapter_dirs[i]}) key set differs from adapter 0")

    base_model = cfgs[0].get("base_model_name_or_path")
    for i, c in enumerate(cfgs[1:], 1):
        if c.get("base_model_name_or_path") != base_model:
            raise ValueError(
                f"Base model mismatch: {base_model!r} vs {c.get('base_model_name_or_path')!r} at adapter {i}"
            )

    ranks = [int(c["r"]) for c in cfgs]
    alphas = [float(c["lora_alpha"]) for c in cfgs]
    scales = [a / r for a, r in zip(alphas, ranks, strict=True)]
    r_concat = sum(ranks)
    if svd_rank is not None:
        if svd_rank <= 0:
            raise ValueError(f"svd_rank must be positive, got {svd_rank}")
        r_out = min(int(svd_rank), r_concat)
    else:
        r_out = r_concat
    s_ref = scales[0]
    alpha_out_float = s_ref * r_out
    alpha_out: int | float = int(round(alpha_out_float)) if abs(alpha_out_float - round(alpha_out_float)) < 1e-6 else alpha_out_float

    out_tensors: dict[str, torch.Tensor] = {}
    pairs: dict[str, tuple[str, str]] = {}
    for k in sorted(ref_keys):
        if ".lora_A." in k:
            b_key = k.replace(".lora_A.", ".lora_B.")
            if b_key not in ref_keys:
                raise ValueError(f"Missing matching lora_B key for {k}")
            pairs[k] = (k, b_key)
        elif ".lora_B." in k:
            continue
        else:
            # Non-LoRA saved module (if any): weighted average
            ref_dtype = state_dicts[0][k].dtype
            acc = sum(wi * sd[k].float() for wi, sd in zip(w, state_dicts, strict=True))
            out_tensors[k] = acc.to(ref_dtype)

    max_rel_err = 0.0
    checked_layers = 0
    svd_energies: list[float] = []
    for a_key, b_key in pairs.values():
        ref_dtype_a = state_dicts[0][a_key].dtype
        ref_dtype_b = state_dicts[0][b_key].dtype
        a_parts = [sd[a_key].float() for sd in state_dicts]
        b_parts = [(wi * (si / s_ref)) * sd[b_key].float() for wi, si, sd in zip(w, scales, state_dicts, strict=True)]
        a_cat_f32 = torch.cat(a_parts, dim=0)
        b_cat_f32 = torch.cat(b_parts, dim=1)
        if svd_rank is not None and r_out < r_concat:
            # Fast exact QR-SVD on (B_cat @ A_cat) in O((m + n) * R^2) without materializing (m, n):
            #   B_cat = Q_b @ R_b,  A_cat.T = Q_a @ R_a  =>  B_cat @ A_cat = Q_b @ (R_b @ R_a.T) @ Q_a.T
            q_b, r_b = torch.linalg.qr(b_cat_f32, mode="reduced")
            q_a, r_a = torch.linalg.qr(a_cat_f32.T, mode="reduced")
            core = r_b @ r_a.T
            u_core, s_vals, vh_core = torch.linalg.svd(core, full_matrices=False)
            k = min(r_out, int(s_vals.shape[0]))
            total_energy = float((s_vals * s_vals).sum().item())
            kept_energy = float((s_vals[:k] * s_vals[:k]).sum().item())
            svd_energies.append(kept_energy / total_energy if total_energy > 0.0 else 1.0)
            sqrt_s = s_vals[:k].clamp_min(0.0).sqrt()
            b_proj = (q_b @ u_core[:, :k]) * sqrt_s.unsqueeze(0)
            a_proj = sqrt_s.unsqueeze(1) * (vh_core[:k, :] @ q_a.T)
            if k < r_out:
                b_pad = torch.zeros((b_proj.shape[0], r_out), dtype=torch.float32)
                a_pad = torch.zeros((r_out, a_proj.shape[1]), dtype=torch.float32)
                b_pad[:, :k] = b_proj
                a_pad[:k, :] = a_proj
                b_proj, a_proj = b_pad, a_pad
            a_cat = a_proj.to(ref_dtype_a).contiguous()
            b_cat = b_proj.to(ref_dtype_b).contiguous()
        else:
            a_cat = a_cat_f32.to(ref_dtype_a).contiguous()
            b_cat = b_cat_f32.to(ref_dtype_b).contiguous()
        out_tensors[a_key] = a_cat
        out_tensors[b_key] = b_cat

        if verify and checked_layers < 8:
            # Verify ΔW = (alpha_out/r_out) * (B_cat @ A_cat) against sum_i w_i * (alpha_i/r_i) * (B_i @ A_i)
            v = torch.randn(a_cat.shape[1], 4, dtype=torch.float32)
            lhs = (float(alpha_out) / r_out) * (b_cat.float() @ (a_cat.float() @ v))
            rhs = sum(
                (wi * si) * (sd[b_key].float() @ (sd[a_key].float() @ v))
                for wi, si, sd in zip(w, scales, state_dicts, strict=True)
            )
            rel = float((lhs - rhs).norm() / rhs.norm().clamp_min(1e-12))
            max_rel_err = max(max_rel_err, rel)
            checked_layers += 1

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_cfg = dict(cfgs[0])
    out_cfg["r"] = r_out
    out_cfg["lora_alpha"] = alpha_out
    (out_dir / "adapter_config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(out_tensors, str(out_dir / "adapter_model.safetensors"))

    # Copy tokenizer / chat template files from first adapter if present
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json"):
        src_fn = resolved_dirs[0] / fn
        if src_fn.is_file():
            shutil.copy2(src_fn, out_dir / fn)

    meta: dict[str, Any] = {
        "method": "svd_delta_compression" if (svd_rank is not None and r_out < r_concat) else "exact_rank_concatenation",
        "sources": [str(d) for d in adapter_dirs],
        "weights": [round(x, 6) for x in w],
        "source_ranks": ranks,
        "r_concat": r_concat,
        "r_out": r_out,
        "lora_alpha_out": alpha_out,
        "lora_pairs": len(pairs),
        "verify_max_rel_err": round(max_rel_err, 8),
    }
    if svd_energies:
        sorted_e = sorted(svd_energies)
        meta["svd_energy_min"] = round(sorted_e[0], 6)
        meta["svd_energy_median"] = round(sorted_e[len(sorted_e) // 2], 6)
        meta["svd_energy_mean"] = round(sum(sorted_e) / len(sorted_e), 6)
    (out_dir / "soup_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--adapters",
        type=str,
        nargs="+",
        required=True,
        help="Input PEFT LoRA adapter directories or hf://<org>/<repo>[@rev] URIs",
    )
    ap.add_argument("--weights", type=float, nargs="*", default=None, help="Optional weights (normalized to sum=1 unless --no-normalize)")
    ap.add_argument(
        "--no-normalize",
        action="store_true",
        help="Use raw weights without dividing by sum (e.g. --weights 1.0 1.0 for exact additive Stage-1 + Stage-2 stacking)",
    )
    ap.add_argument(
        "--svd-rank",
        type=int,
        default=None,
        help="Optional target rank for exact QR-SVD ΔW compression back to e.g. r=64 (keeps stock vLLM speed)",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output PEFT LoRA adapter directory")
    ap.add_argument("--no-verify", action="store_true", help="Skip algebraic parity check")
    args = ap.parse_args()
    meta = concat_lora_adapters(
        args.adapters,
        args.out,
        weights=args.weights,
        normalize=not args.no_normalize,
        svd_rank=args.svd_rank,
        verify=not args.no_verify,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
