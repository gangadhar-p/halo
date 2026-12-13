#!/usr/bin/env python
"""Paired statistical comparison of two OOF prediction dumps (AUROC, macro AUROC, Brier, margin drift).

Solves the ±2pp val512 single-split noise trap: compares model A and model B on the exact same matched
trace IDs using paired stratified bootstrap (default 2,000 replicates) to report delta, 95% CI, and
two-sided p-value, plus trace-level logit/probability parity diagnostics (for trainer vs vLLM checks).

Usage:
    python scripts/critic/compare_oof.py --a oof_base.jsonl --b oof_cand.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _auroc(ys: list[int], ps: list[float]) -> float | None:
    pos = [p for y, p in zip(ys, ps, strict=True) if y == 1]
    neg = [p for y, p in zip(ys, ps, strict=True) if y == 0]
    if not pos or not neg:
        return None
    # O((N_pos + N_neg) log N) rank-based exact Mann-Whitney U
    pairs = sorted(zip(ps, ys, strict=True), key=lambda x: x[0])
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum += pos_in_tie * avg_rank
        i = j
    n_pos = len(pos)
    n_neg = len(neg)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _macro_auroc(rows: list[dict[str, Any]], key: str) -> float:
    by_src: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for r in rows:
        by_src[r["source"]][0].append(r["y"])
        by_src[r["source"]][1].append(r[key])
    vals = [a for ys, ps in by_src.values() if (a := _auroc(ys, ps)) is not None]
    return sum(vals) / max(1, len(vals))


def _pooled_auroc(rows: list[dict[str, Any]], key: str) -> float:
    ys = [r["y"] for r in rows]
    ps = [r[key] for r in rows]
    return _auroc(ys, ps) or 0.0


def _brier(rows: list[dict[str, Any]], key: str) -> float:
    return sum((r[key] - r["y"]) ** 2 for r in rows) / max(1, len(rows))


def _load_oof(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        rid = str(obj["id"])
        p = float(obj["p"] if "p" in obj else obj["p_yes"])
        p_clip = min(max(p, 1e-12), 1.0 - 1e-12)
        margin = float(obj.get("logit", obj.get("margin", math.log(p_clip / (1.0 - p_clip)))))
        out[rid] = {
            "id": rid,
            "source": str(obj.get("source", "unknown")),
            "y": int(obj["y"]),
            "p": p,
            "margin": margin,
        }
    return out


def compare_oof(
    rows_a: dict[str, dict[str, Any]],
    rows_b: dict[str, dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    common_ids = sorted(set(rows_a) & set(rows_b))
    if not common_ids:
        raise ValueError("No overlapping trace IDs between A and B")
    matched: list[dict[str, Any]] = []
    for rid in common_ids:
        a, b = rows_a[rid], rows_b[rid]
        if a["y"] != b["y"]:
            raise ValueError(f"Label mismatch on id={rid}: {a['y']} vs {b['y']}")
        matched.append(
            {
                "id": rid,
                "source": a["source"],
                "y": a["y"],
                "pa": a["p"],
                "pb": b["p"],
                "ma": a["margin"],
                "mb": b["margin"],
            }
        )

    # Group indices by source for stratified bootstrap
    src_indices: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(matched):
        src_indices[r["source"]].append(i)

    obs_macro_a = _macro_auroc(matched, "pa")
    obs_macro_b = _macro_auroc(matched, "pb")
    obs_pool_a = _pooled_auroc(matched, "pa")
    obs_pool_b = _pooled_auroc(matched, "pb")
    obs_brier_a = _brier(matched, "pa")
    obs_brier_b = _brier(matched, "pb")

    rng = random.Random(seed)
    d_macro: list[float] = []
    d_pool: list[float] = []
    d_brier: list[float] = []
    for _ in range(n_boot):
        sample: list[dict[str, Any]] = []
        for idxs in src_indices.values():
            k = len(idxs)
            for _ in range(k):
                sample.append(matched[idxs[rng.randrange(k)]])
        d_macro.append(_macro_auroc(sample, "pb") - _macro_auroc(sample, "pa"))
        d_pool.append(_pooled_auroc(sample, "pb") - _pooled_auroc(sample, "pa"))
        d_brier.append(_brier(sample, "pb") - _brier(sample, "pa"))

    def _ci_stats(obs_a: float, obs_b: float, diffs: list[float]) -> dict[str, float]:
        s = sorted(diffs)
        lo = s[int(0.025 * len(s))]
        hi = s[min(len(s) - 1, int(0.975 * len(s)))]
        neg = sum(1 for x in s if x <= 0.0) / len(s)
        pos = sum(1 for x in s if x >= 0.0) / len(s)
        p_two = min(1.0, 2.0 * min(neg, pos))
        return {
            "a": round(obs_a, 4),
            "b": round(obs_b, 4),
            "delta": round(obs_b - obs_a, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "p_two_sided": round(p_two, 4),
        }

    abs_p_diffs = [abs(r["pb"] - r["pa"]) for r in matched]
    abs_m_diffs = [abs(r["mb"] - r["ma"]) for r in matched]
    per_src: dict[str, dict[str, Any]] = {}
    for src, idxs in sorted(src_indices.items()):
        sub = [matched[i] for i in idxs]
        aa = _auroc([r["y"] for r in sub], [r["pa"] for r in sub])
        ab = _auroc([r["y"] for r in sub], [r["pb"] for r in sub])
        per_src[src] = {
            "n": len(sub),
            "a": None if aa is None else round(aa, 4),
            "b": None if ab is None else round(ab, 4),
            "delta": None if (aa is None or ab is None) else round(ab - aa, 4),
        }

    return {
        "n_matched": len(matched),
        "n_boot": n_boot,
        "macro_auroc": _ci_stats(obs_macro_a, obs_macro_b, d_macro),
        "pooled_auroc": _ci_stats(obs_pool_a, obs_pool_b, d_pool),
        "brier": _ci_stats(obs_brier_a, obs_brier_b, d_brier),
        "parity": {
            "mean_abs_dp": round(sum(abs_p_diffs) / len(abs_p_diffs), 6),
            "max_abs_dp": round(max(abs_p_diffs), 6),
            "mean_abs_dmargin": round(sum(abs_m_diffs) / len(abs_m_diffs), 6),
            "max_abs_dmargin": round(max(abs_m_diffs), 6),
        },
        "per_source": per_src,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True, help="Baseline OOF JSONL")
    ap.add_argument("--b", type=Path, required=True, help="Candidate OOF JSONL")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    res = compare_oof(_load_oof(args.a), _load_oof(args.b), n_boot=args.n_boot, seed=args.seed)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
