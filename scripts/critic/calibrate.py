#!/usr/bin/env python
"""Fit single-scalar temperature scaling `T > 0` on validation probabilities from `eval.py --out`.

Minimizes binary log-loss (NLL) over `p_cal(T) = sigmoid(logit(p) / T)` using pure numpy + golden-section search
(zero extra dependencies). Applies strictly to validation predictions so held-out test Brier and ECE remain honest.

    python scripts/critic/calibrate.py --val-eval /path/to/val-eval.json --reader ours
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

EPS = 1e-7

_KNOWN_DOMAINS = frozenset({"browser", "desktop", "ptb", "pybot", "safety", "swe", "terminal"})
_DATASET_PREFIX_DOMAIN: tuple[tuple[str, str], ...] = (
    ("swe-", "swe"),
    ("swe_", "swe"),
    ("swegym", "swe"),
    ("open-swe", "swe"),
    ("nebius-", "swe"),
    ("r2egym", "swe"),
    ("coderforge", "swe"),
    ("trajectories", "swe"),
    ("claudecode/", "swe"),
    ("ptb-", "ptb"),
    ("ptb_", "ptb"),
    ("pretrainbench", "ptb"),
    ("posttrainbench", "ptb"),
    ("pybot", "pybot"),
    ("atbench", "safety"),
    ("agentrewardbench", "browser"),
    ("webarena", "browser"),
    ("osworld", "desktop"),
    ("harbor", "terminal"),
    ("terminal", "terminal"),
    ("agenttrove", "terminal"),
    ("apexagents", "terminal"),
    ("cli-failure", "terminal"),
    ("openguardrails", "terminal"),
)


def domain_of(set_name: str | None, split_name: str = "") -> str:
    """Map batch/shard/dataset `set` strings (e.g. `swe:r2egym-verifier`, `swe-s14`,
    `claudecode/qwen38_27b/swe-rebench-v2`, `ptb:ptb-p07`) to one of the 7 canonical domains."""
    raw = str(set_name or "").strip()
    low = raw.lower()
    if ":" in low:
        prefix = low.split(":", 1)[0].strip()
        if prefix in _KNOWN_DOMAINS:
            return prefix
        low = low.split(":", 1)[1].strip()
    if low in _KNOWN_DOMAINS:
        return low
    for prefix, dom in _DATASET_PREFIX_DOMAIN:
        if low.startswith(prefix):
            return dom
    split_low = split_name.lower()
    if "swe" in split_low:
        return "swe"
    return raw or "?"


def logits_from_probs(p: np.ndarray) -> np.ndarray:
    """Recover `l_HOLD - l_FAIL = logit(p)` with safe clipping."""
    clipped = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def apply_temperature(
    p: np.ndarray, temperature: float, bias: float = 0.0, *, z: np.ndarray | None = None
) -> np.ndarray:
    """Map probabilities `p` (or raw float64 logit margins `z`, avoiding 1e-7 clipping saturation) through
    `sigmoid(z / temperature + bias)`."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not math.isfinite(bias):
        raise ValueError(f"bias must be finite, got {bias}")
    logits = np.asarray(z, dtype=np.float64) if z is not None else logits_from_probs(p)
    return _sigmoid(logits / temperature + bias)


def _fit_offset_1d(base_z: np.ndarray, y: np.ndarray, *, lo: float = -4.0, hi: float = 4.0, iters: int = 60) -> float:
    """Find scalar logit offset `b in [lo, hi]` minimizing binary cross-entropy on `sigmoid(base_z + b)`."""
    yy = np.asarray(y, dtype=np.float64)

    def loss_at(b: float) -> float:
        s = base_z + b
        return float(np.mean(np.maximum(s, 0.0) - s * yy + np.log1p(np.exp(-np.abs(s)))))

    grid = np.linspace(lo, hi, 41)
    best_idx = int(np.argmin([loss_at(float(g)) for g in grid]))
    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = loss_at(c), loss_at(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss_at(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss_at(d)
    return 0.5 * (a + b)


def calibrated_domain_logits(
    p: np.ndarray,
    domains: list[str] | np.ndarray,
    temperature: float,
    bias: float = 0.0,
    domain_offsets: dict[str, float] | None = None,
    *,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Compute un-saturated float64 calibrated logits `z / temperature + bias + domain_offsets.get(d, 0.0)`."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    logits = np.asarray(z, dtype=np.float64) if z is not None else logits_from_probs(p)
    zz = logits / temperature + bias
    if domain_offsets:
        offsets = np.array([float(domain_offsets.get(str(d), 0.0)) for d in domains], dtype=np.float64)
        zz = zz + offsets
    return zz


def apply_domain_calibration(
    p: np.ndarray,
    domains: list[str] | np.ndarray,
    temperature: float,
    bias: float = 0.0,
    domain_offsets: dict[str, float] | None = None,
    *,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Apply `sigmoid(z / temperature + bias + domain_offsets.get(d, 0.0))` in float64."""
    return _sigmoid(
        calibrated_domain_logits(p, domains, temperature, bias=bias, domain_offsets=domain_offsets, z=z)
    )


def fit_domain_calibration(
    p: np.ndarray,
    y: np.ndarray,
    domains: list[str] | np.ndarray,
    *,
    min_n_shrink: float = 200.0,
    z: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit global temperature `T` + global bias `b_0` + Empirical-Bayes shrunk per-domain logit offsets `delta_d`.

    Each domain's residual offset `delta_d` is shrunk toward `0` by `n_d / (n_d + min_n_shrink)` so small domains
    stay safely close to global calibration while large domains correct base-rate / slope drift.
    """
    yy = np.asarray(y, dtype=np.float64)
    doms = [str(d) for d in domains]
    if len(doms) != len(yy):
        raise ValueError(f"domains length {len(doms)} != y length {len(yy)}")
    logits = np.asarray(z, dtype=np.float64) if z is not None else logits_from_probs(p)
    base_res = fit_temperature(p, yy, z=logits)
    t = float(base_res["temperature"])
    z_scaled = logits / t
    b0 = _fit_offset_1d(z_scaled, yy)
    z_global = z_scaled + b0

    offsets: dict[str, float] = {}
    domain_counts: dict[str, int] = {}
    for d in sorted(set(doms)):
        idx = np.array([i for i, x in enumerate(doms) if x == d], dtype=np.int64)
        n_d = int(len(idx))
        domain_counts[d] = n_d
        y_d = yy[idx]
        if n_d == 0 or float(y_d.min()) == float(y_d.max()):
            offsets[d] = 0.0
            continue
        raw_delta = _fit_offset_1d(z_global[idx], y_d)
        shrink = n_d / (n_d + max(0.0, float(min_n_shrink)))
        offsets[d] = round(raw_delta * shrink, 6)

    p_global = _sigmoid(z_global)
    p_dom = apply_domain_calibration(p, doms, t, bias=b0, domain_offsets=offsets, z=logits)
    return {
        "temperature": round(t, 6),
        "bias": round(b0, 6),
        "min_n_shrink": float(min_n_shrink),
        "domain_offsets": offsets,
        "domain_counts": domain_counts,
        "nll_before": round(nll(p, yy), 6),
        "nll_global_cal": round(nll(p_global, yy), 6),
        "nll_after": round(nll(p_dom, yy), 6),
        "brier_before": round(brier(p, yy), 6),
        "brier_global_cal": round(brier(p_global, yy), 6),
        "brier_after": round(brier(p_dom, yy), 6),
        "n": int(len(yy)),
    }


def nll(p: np.ndarray, y: np.ndarray) -> float:
    clipped = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
    yy = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yy * np.log(clipped) + (1.0 - yy) * np.log(1.0 - clipped)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2))


def fit_temperature(
    p: np.ndarray,
    y: np.ndarray,
    *,
    lo_log: float = -3.0,
    hi_log: float = 3.0,
    iters: int = 80,
    z: np.ndarray | None = None,
) -> dict[str, float]:
    """Find `T in [exp(lo_log), exp(hi_log)]` minimizing validation binary cross-entropy."""
    logits = np.asarray(z, dtype=np.float64) if z is not None else logits_from_probs(p)
    yy = np.asarray(y, dtype=np.float64)
    if len(yy) == 0 or float(yy.min()) == float(yy.max()):
        raise ValueError("validation labels must contain both HOLD (1) and FAIL (0)")

    def loss_at(log_t: float) -> float:
        t = math.exp(log_t)
        scaled = logits / t
        # Stable BCE from logits: max(s, 0) - s * y + log(1 + exp(-|s|))
        return float(np.mean(np.maximum(scaled, 0.0) - scaled * yy + np.log1p(np.exp(-np.abs(scaled)))))

    # Coarse grid scan first so we bracket the global basin cleanly, then golden-section refine.
    grid = np.linspace(lo_log, hi_log, 61)
    best_idx = int(np.argmin([loss_at(float(g)) for g in grid]))
    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = loss_at(c), loss_at(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss_at(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss_at(d)
    best_t = math.exp(0.5 * (a + b))
    p_cal = apply_temperature(p, best_t, z=logits)
    return {
        "temperature": round(best_t, 6),
        "nll_before": round(nll(p, yy), 6),
        "nll_after": round(nll(p_cal, yy), 6),
        "brier_before": round(brier(p, yy), 6),
        "brier_after": round(brier(p_cal, yy), 6),
        "n": int(len(yy)),
    }


def extract_eval_predictions(
    eval_doc: dict[str, Any], reader: str, items_path: Path | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Read `(p, y)` arrays for `reader` from an `eval.py --out` JSON document.

    Supports both `eval.py`'s canonical `{id: p}` mapping (paired with `eval_doc['y']` or
    `--items` / `eval_doc['items']`) and legacy `[{"p": ..., "y": ...}]` lists.
    """
    p_map = eval_doc.get("p") or {}
    if reader not in p_map:
        raise ValueError(f"reader {reader!r} not found in eval doc (have: {sorted(p_map)})")
    raw = p_map[reader]
    if isinstance(raw, list):
        p = np.array([float(r["p"]) for r in raw], dtype=np.float64)
        y = np.array([float(r["y"]) for r in raw], dtype=np.float64)
        return p, y
    if isinstance(raw, dict):
        y_map: dict[str, int] = {}
        if isinstance(eval_doc.get("y"), dict):
            y_map = {str(k): int(v) for k, v in eval_doc["y"].items()}
        else:
            src = items_path or (Path(eval_doc["items"]) if eval_doc.get("items") else None)
            if src is not None and src.is_file():
                import sys  # noqa: PLC0415

                sys.path.insert(0, str(Path(__file__).resolve().parent))
                import eval as ev  # noqa: PLC0415

                y_map = {x["id"]: int(x["y"]) for x in ev.load(src)}
        missing = [k for k in raw if k not in y_map]
        if missing:
            raise ValueError(
                f"missing ground-truth y for {len(missing)} items (e.g. {missing[0]!r}); pass --items or re-run eval.py"
            )
        keys = list(raw)
        p = np.array([float(raw[k]) for k in keys], dtype=np.float64)
        y = np.array([float(y_map[k]) for k in keys], dtype=np.float64)
        return p, y
    raise ValueError(f"unsupported p[{reader!r}] payload type: {type(raw).__name__}")


def extract_eval_domains(
    eval_doc: dict[str, Any], reader: str, items_path: Path | None = None, *, canonical: bool = True
) -> list[str]:
    """Read domain strings aligned with `extract_eval_predictions(eval_doc, reader, items_path)`."""
    raw = (eval_doc.get("p") or {}).get(reader)
    if isinstance(raw, list):
        doms = [str(r.get("set") or r.get("domain") or "?") for r in raw]
        return [domain_of(d) for d in doms] if canonical else doms
    if isinstance(raw, dict):
        src = items_path or (Path(eval_doc["items"]) if eval_doc.get("items") else None)
        set_map: dict[str, str] = {}
        if src is not None and src.is_file():
            import sys  # noqa: PLC0415

            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import eval as ev  # noqa: PLC0415

            set_map = {x["id"]: str(x.get("set") or "?") for x in ev.load(src)}
        doms = [set_map.get(str(k), "?") for k in raw]
        return [domain_of(d) for d in doms] if canonical else doms
    raise ValueError(f"unsupported p[{reader!r}] payload type: {type(raw).__name__}")


def extract_eval_logits(eval_doc: dict[str, Any], reader: str) -> np.ndarray | None:
    """Read raw float64 `z = l_HOLD - l_FAIL` logits aligned with `extract_eval_predictions`, if present."""
    p_map = eval_doc.get("p") or {}
    if reader not in p_map:
        return None
    raw_p = p_map[reader]
    z_map = eval_doc.get("z")
    if isinstance(z_map, dict) and isinstance(z_map.get(reader), dict) and isinstance(raw_p, dict):
        zr = z_map[reader]
        keys = list(raw_p)
        if all(k in zr for k in keys):
            return np.array([float(zr[k]) for k in keys], dtype=np.float64)
    run_z = ((eval_doc.get("runs") or {}).get(reader) or {}).get("z")
    if isinstance(run_z, list) and len(run_z) == len(raw_p):
        return np.array([float(v) for v in run_z], dtype=np.float64)
    if isinstance(raw_p, list) and raw_p and all(isinstance(r, dict) and "z" in r for r in raw_p):
        return np.array([float(r["z"]) for r in raw_p], dtype=np.float64)
    return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--val-eval", type=Path, required=True, help="eval.py --out JSON from validation split")
    ap.add_argument("--reader", default="ours", help="reader key inside eval JSON (default: ours)")
    ap.add_argument("--items", type=Path, help="optional items JSONL if val-eval lacks top-level 'y' or 'set'")
    ap.add_argument("--by-domain", action="store_true", help="also fit Empirical-Bayes shrunk per-domain logit offsets")
    ap.add_argument("--min-n-shrink", type=float, default=200.0, help="shrinkage denominator for per-domain offsets")
    ap.add_argument("--out", type=Path, help="optional JSON output file")
    a = ap.parse_args(argv)
    doc = json.loads(a.val_eval.read_text(encoding="utf-8"))
    p, y = extract_eval_predictions(doc, a.reader, items_path=a.items)
    z = extract_eval_logits(doc, a.reader)
    if a.by_domain:
        domains = extract_eval_domains(doc, a.reader, items_path=a.items)
        res = fit_domain_calibration(p, y, domains, min_n_shrink=a.min_n_shrink, z=z)
    else:
        res = fit_temperature(p, y, z=z)
    res["reader"] = a.reader
    res["val_eval"] = str(a.val_eval)
    res["used_raw_logits"] = z is not None
    text = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
