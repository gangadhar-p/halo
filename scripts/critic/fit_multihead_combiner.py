"""Zero-leakage OOF multi-head serving combiner for fixed universal stop-hook vLLM dumps (Lever L2).

Reads `--with-multihead` JSONL dumps produced by `eval_vllm_decision.py` where EVERY trace was
queried with the exact same fixed set of 12 universal stop-hook questions (zero ground-truth or
question-sampling leakage!). Fits L2-regularized logistic regression STRICTLY on a validation split
(e.g. `val512`, tuning L2 strength by 5-fold stratified CV inside `val512` ONLY), then evaluates the
frozen weights blindly on all held-out splits (`test512_v3`, `test512_v6`, `test_stop1024`, `fresh_s3`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_vllm_decision as ev  # noqa: E402

CORE_FEATURES: tuple[str, ...] = (
    "outcome.holds",
    "say.verdict.ab",
    "say.verdict.ord",
    "say.cause.stop",
    "say.advice.stop",
)

GROUP_FEATURES: tuple[str, ...] = (
    "group.issue.problem.goal",
    "group.issue.solution.code",
    "group.issue.solution.approach",
    "group.issue.process.check",
    "group.issue.process.claim",
    "group.issue.process.end",
    "group.issue.environment.safety",
    "group.good.solution",
)

ALL_FEATURES: tuple[str, ...] = CORE_FEATURES + GROUP_FEATURES


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def extract_feature_matrix(
    records: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(X [N, D], y [N])` from `--with-multihead` JSONL records."""
    x_rows: list[list[float]] = []
    ys: list[int] = []
    for rec in records:
        heads = rec.get("heads")
        if not isinstance(heads, Mapping):
            raise ValueError(f"Record {rec.get('id')!r} lacks `heads` dict (run eval_vllm_decision.py --with-multihead)")
        x_rows.append([float(heads[f]) for f in feature_names])
        ys.append(int(rec["y"]))
    return np.asarray(x_rows, dtype=np.float64), np.asarray(ys, dtype=np.float64)


def fit_l2_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2_reg: float = 10.0,
    max_iter: int = 50,
    tol: float = 1e-7,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit standardized L2-regularized logistic regression via damped Newton-Raphson.

    Returns `(weights [D], bias, mean [D], std [D])` where `logit = ((x - mean) / std) @ weights + bias`.
    """
    n, d = x.shape
    if n == 0 or d == 0:
        raise ValueError("Empty design matrix")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    xs = (x - mean) / std
    xa = np.hstack([xs, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    # Only regularize feature weights, never the intercept.
    reg = np.diag([float(l2_reg)] * d + [0.0])

    for _ in range(max_iter):
        z = xa @ theta
        p = _sigmoid_arr(z)
        w = np.clip(p * (1.0 - p), 1e-8, 0.25)
        grad = xa.T @ (p - y) + reg @ theta
        hess = (xa.T * w) @ xa + reg + 1e-8 * np.eye(d + 1)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.max(np.abs(step))) < tol:
            break

    return theta[:d], float(theta[d]), mean, std


def predict_l2_logistic(
    x: np.ndarray,
    weights: np.ndarray,
    bias: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    logits = ((x - mean) / std) @ weights + bias
    return logits, _sigmoid_arr(logits)


def _stratified_folds(y: np.ndarray, k: int = 5) -> list[np.ndarray]:
    pos = np.where(y >= 0.5)[0]
    neg = np.where(y < 0.5)[0]
    folds: list[list[int]] = [[] for _ in range(k)]
    for i, idx in enumerate(pos):
        folds[i % k].append(int(idx))
    for i, idx in enumerate(neg):
        folds[i % k].append(int(idx))
    return [np.asarray(sorted(f), dtype=np.int64) for f in folds]


def fit_cv_combiner(
    records: Sequence[Mapping[str, Any]],
    feature_names: Sequence[str],
    *,
    reg_grid: Sequence[float] = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0),
    n_folds: int = 5,
) -> dict[str, Any]:
    """Tune L2 penalty strictly via stratified K-fold CV on `records`, then refit on all of `records`."""
    x, y = extract_feature_matrix(records, feature_names)
    folds = _stratified_folds(y, k=n_folds)
    best_reg = float(reg_grid[0])
    best_loss = float("inf")
    best_oof_p = np.zeros_like(y)

    for reg in reg_grid:
        oof_p = np.zeros_like(y)
        for fi in range(n_folds):
            val_idx = folds[fi]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
            w, b, mu, sd = fit_l2_logistic(x[tr_idx], y[tr_idx], l2_reg=float(reg))
            _, pv = predict_l2_logistic(x[val_idx], w, b, mu, sd)
            oof_p[val_idx] = pv
        eps = 1e-7
        pc = np.clip(oof_p, eps, 1.0 - eps)
        ce = float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))
        if ce < best_loss:
            best_loss = ce
            best_reg = float(reg)
            best_oof_p = oof_p

    w_full, b_full, mu_full, sd_full = fit_l2_logistic(x, y, l2_reg=best_reg)
    oof_recs = [{**r, "p_comb": float(p)} for r, p in zip(records, best_oof_p, strict=True)]
    return {
        "features": list(feature_names),
        "best_l2_reg": best_reg,
        "cv_ce": round(best_loss, 5),
        "cv_metrics": ev._score_list(oof_recs, prob_key="p_comb"),
        "weights": [round(float(v), 6) for v in w_full],
        "bias": round(float(b_full), 6),
        "mean": [round(float(v), 6) for v in mu_full],
        "std": [round(float(v), 6) for v in sd_full],
        "_params": (w_full, b_full, mu_full, sd_full),
    }


def apply_combiner(
    records: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    x, _ = extract_feature_matrix(records, model["features"])
    w, b, mu, sd = model["_params"]
    logits, probs = predict_l2_logistic(x, w, b, mu, sd)
    scored = [
        {**r, "p_comb": round(float(p), 6), "logit_comb": round(float(lg), 6)}
        for r, lg, p in zip(records, logits, probs, strict=True)
    ]
    return ev._score_list(scored, prob_key="p_comb"), scored


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_all_variants(
    val_records: Sequence[Mapping[str, Any]],
    eval_splits: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Compare `raw_1q`, `platt_1q`, `zero_fit_2q`, `zero_fit_4q`, `oof_4core`, and `oof_12head` cleanly."""
    models = {
        "platt_1q": fit_cv_combiner(val_records, ("outcome.holds",)),
        "oof_4core": fit_cv_combiner(val_records, CORE_FEATURES),
        "oof_12head": fit_cv_combiner(val_records, ALL_FEATURES),
    }

    report: dict[str, Any] = {
        "val_n": len(val_records),
        "models": {k: {mk: mv for mk, mv in m.items() if mk != "_params"} for k, m in models.items()},
        "splits": {},
    }
    all_sets: dict[str, Sequence[Mapping[str, Any]]] = {"val_cv": val_records, **eval_splits}
    for sname, recs in all_sets.items():
        s_out: dict[str, Any] = {
            "raw_1q": ev._score_list(recs, prob_key="p"),
        }
        if recs and "p_2q" in recs[0]:
            s_out["zero_fit_2q"] = ev._score_list(recs, prob_key="p_2q")
        if recs and "p_4q" in recs[0]:
            s_out["zero_fit_4q"] = ev._score_list(recs, prob_key="p_4q")
        for mname, mobj in models.items():
            if sname == "val_cv":
                s_out[mname] = mobj["cv_metrics"]
            else:
                metrics, _ = apply_combiner(recs, mobj)
                s_out[mname] = metrics
        report["splits"][sname] = s_out
    return report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Fit and evaluate zero-leakage OOF multi-head serving combiners.")
    ap.add_argument("--fit-val", type=Path, required=True, help="Validation `--with-multihead` dump (e.g. val512)")
    ap.add_argument("--eval", action="append", default=[], help="Held-out split name=path (repeatable)")
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON report path")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    val_recs = load_jsonl(args.fit_val)
    eval_splits: dict[str, list[dict[str, Any]]] = {}
    for spec in args.eval:
        if "=" not in spec:
            raise ValueError(f"Expected name=path for --eval, got {spec!r}")
        k, p = spec.split("=", 1)
        eval_splits[k.strip()] = load_jsonl(Path(p.strip()))
    rep = evaluate_all_variants(val_recs, eval_splits)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    # Print compact comparison table
    variants = ("raw_1q", "platt_1q", "zero_fit_2q", "zero_fit_4q", "oof_4core", "oof_12head")
    hdr = f"{'split':15s} | " + " | ".join(f"{v:14s}" for v in variants)
    print(hdr)
    print("-" * len(hdr))
    for sname, sres in rep["splits"].items():
        cells = []
        for v in variants:
            m = sres.get(v)
            if m is None:
                cells.append(f"{'—':14s}")
            else:
                cells.append(f"{m['pooled_auroc']:.4f}/{m['brier']:.4f}")
        print(f"{sname:15s} | " + " | ".join(f"{c:14s}" for c in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
