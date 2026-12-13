#!/usr/bin/env python
"""End-to-end post-training critic evaluation suite: validation calibration, test & fresh evals,
Best-of-k task selection, 40-item general-capability check, and G1-gate Markdown report.

    python scripts/critic/eval_suite.py \\
      --model google/gemma-4-E4B-it \\
      --adapter /path/to/adapter \\
      --val-items val-eval-stop.jsonl \\
      --fresh-items fresh-s1-header.jsonl \\
      --test-items test-eval-stop.jsonl \\
      --bok-items test-eval-swe-bok.jsonl \\
      --out-dir /path/to/eval-out

Loads the base model ONCE on `--device`, scores `base` across all test splits + general check,
attaches `--adapter` ONCE in place, fits scalar temperature `T` strictly on `--val-items`, scores
`ours` (reporting both raw `T=1.0` and calibrated `T` metrics without re-running the forward pass!),
runs `general_check.py`, checks the G1 gate against `bag of words`, and writes `summary.json` and
`summary.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import calibrate as cal  # noqa: E402
import eval as ev  # noqa: E402
import general_check as gc  # noqa: E402


def _select_indices(items: list[dict[str, Any]], seeds: list[int], take: int | None) -> tuple[dict[int, list[int]], list[int]]:
    seed_indices: dict[int, list[int]] = {}
    for seed in seeds:
        idx = list(range(len(items)))
        if take and take < len(items):
            idx = sorted(idx, key=lambda i: hashlib.sha256(f"{seed}:{items[i]['id']}".encode()).hexdigest())[:take]
        seed_indices[seed] = idx
    used = sorted({i for idx in seed_indices.values() for i in idx})
    return seed_indices, used


def _compute_error_slices(
    items: list[dict[str, Any]],
    probs: np.ndarray,
    *,
    split_name: str = "",
    logits: np.ndarray | None = None,
) -> dict[str, Any]:
    """Slice AUROC, Brier, accuracy@0.5, mean_p, and HOLD base rate by canonical 7-domain, trimmed/not,
    length bucket, and ground-truth class — zero extra forward passes; uses un-saturated float64 `logits` for AUROC."""
    scores = probs if logits is None else np.asarray(logits, dtype=np.float64)

    def _stats(idxs: list[int]) -> dict[str, Any]:
        y = np.array([items[i]["y"] for i in idxs], dtype=np.float64)
        p = probs[idxs]
        s = scores[idxs]
        auc = ev.auroc(s, y)
        return {
            "n": len(idxs),
            "hold_rate": round(float(y.mean()), 4),
            "mean_p": round(float(p.mean()), 4),
            "auroc": None if auc is None else round(float(auc), 4),
            "brier": round(float(np.mean((p - y) ** 2)), 4),
            "acc": round(float(np.mean((p >= 0.5) == (y >= 0.5))), 4),
        }

    def _prompt_text(it: dict[str, Any]) -> str:
        return "\n".join(str(m.get("content") or "") for m in it.get("messages") or [] if m.get("role") == "user")

    def _len_bucket(chars: int) -> str:
        if chars <= 6000:
            return "<=6k_chars"
        if chars <= 12000:
            return "6k-12k_chars"
        if chars <= 18000:
            return "12k-18k_chars"
        return ">18k_chars"

    by_domain: dict[str, list[int]] = {}
    by_trimmed: dict[str, list[int]] = {"trimmed": [], "untrimmed": []}
    by_len: dict[str, list[int]] = {}
    by_truth: dict[str, list[int]] = {"HOLD": [], "FAIL": []}
    for k, it in enumerate(items):
        by_domain.setdefault(cal.domain_of(it.get("set"), split_name=split_name), []).append(k)
        txt = _prompt_text(it)
        trimmed = "middle trace characters trimmed" in txt
        by_trimmed["trimmed" if trimmed else "untrimmed"].append(k)
        by_len.setdefault(_len_bucket(len(txt)), []).append(k)
        by_truth["HOLD" if int(it["y"]) == 1 else "FAIL"].append(k)

    return {
        "by_domain": {k: _stats(v) for k, v in sorted(by_domain.items()) if v},
        "by_trimmed": {k: _stats(v) for k, v in sorted(by_trimmed.items()) if v},
        "by_length": {k: _stats(v) for k, v in sorted(by_len.items()) if v},
        "by_truth": {k: _stats(v) for k, v in sorted(by_truth.items()) if v},
    }


def summarize_split(
    name: str,
    items: list[dict[str, Any]],
    model_probs: dict[str, np.ndarray],
    seed_indices: dict[int, list[int]],
    used: list[int],
    seeds: list[int],
    boot: int,
    target_far: float,
    temperature: float | None = None,
    domain_cal: dict[str, Any] | None = None,
    model_logits: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute multi-seed AUROC/Brier/ECE/alarm/Best-of-k and error slices, using raw float64 logits when present."""
    pos_of = {i: k for k, i in enumerate(used)}
    all_models = dict(model_probs)
    all_logits: dict[str, np.ndarray] = dict(model_logits) if model_logits else {}
    ours_z = all_logits.get("ours")
    if temperature is not None and "ours" in all_models:
        all_models["ours_cal"] = cal.apply_temperature(all_models["ours"], temperature, z=ours_z)
        if ours_z is not None:
            all_logits["ours_cal"] = ours_z / float(temperature)
    domain_coverage: float | None = None
    if domain_cal is not None and "ours" in all_models:
        used_domains = [cal.domain_of(items[i].get("set"), split_name=name) for i in used]
        offsets = domain_cal.get("domain_offsets") or {}
        matched = sum(1 for d in used_domains if d in offsets)
        domain_coverage = round(matched / len(used_domains), 4) if used_domains else 0.0
        if domain_coverage < 0.9:
            print(
                f"WARN: split {name!r} domain_calibration coverage is {domain_coverage:.1%} "
                f"(unmatched: {sorted({d for d in used_domains if d not in offsets})})",
                file=sys.stderr,
            )
        dom_z = cal.calibrated_domain_logits(
            all_models["ours"],
            used_domains,
            float(domain_cal["temperature"]),
            bias=float(domain_cal.get("bias", 0.0)),
            domain_offsets=offsets,
            z=ours_z,
        )
        all_models["ours_domcal"] = cal._sigmoid(dom_z)
        if ours_z is not None:
            all_logits["ours_domcal"] = dom_z
    rows: list[dict[str, Any]] = []
    bow_p_acc: dict[str, list[float]] = {}
    for seed in seeds:
        idx = seed_indices[seed]
        sub = [items[i] for i in idx]
        readers = {rname: np.array([p[pos_of[i]] for i in idx], dtype=np.float64) for rname, p in all_models.items()}
        reader_logits = {
            rname: np.array([z[pos_of[i]] for i in idx], dtype=np.float64) for rname, z in all_logits.items()
        }
        cheap_readers = ev.cheap(sub, None, seed)
        if "bag of words" in cheap_readers:
            for item, prob in zip(sub, cheap_readers["bag of words"], strict=True):
                bow_p_acc.setdefault(str(item["id"]), []).append(float(prob))
        readers.update(cheap_readers)
        for rname, p in readers.items():
            rows += ev.rows_of(rname, p, sub, seed, boot, target_far, logits=reader_logits.get(rname))
    summary = ev.summarize(rows, target_far)
    p_out = {
        rname: dict(zip([items[i]["id"] for i in used], map(float, p), strict=True))
        for rname, p in all_models.items()
    }
    z_out = {
        rname: dict(zip([items[i]["id"] for i in used], map(float, z), strict=True))
        for rname, z in all_logits.items()
    }
    if bow_p_acc:
        p_out["bag of words"] = {k: sum(v) / len(v) for k, v in bow_p_acc.items()}
    used_items = [items[i] for i in used]
    error_slices: dict[str, Any] = {}
    for rname in ("ours", "ours_cal", "ours_domcal", "base"):
        if rname in all_models:
            error_slices[rname] = _compute_error_slices(
                used_items, all_models[rname], split_name=name, logits=all_logits.get(rname)
            )
    return {
        "name": name,
        "n": len(items),
        "scored": len(used),
        "seeds": seeds,
        "temperature": temperature,
        "domain_coverage": domain_coverage,
        "summary": summary,
        "error_slices": error_slices,
        "rows": rows,
        "p": p_out,
        "z": z_out,
        "y": {items[i]["id"]: int(items[i]["y"]) for i in used},
    }


def check_val_test_overlap(
    val_items: list[dict[str, Any]],
    loaded_splits: dict[str, tuple[list[dict[str, Any]], dict[int, list[int]], list[int]]],
) -> list[str]:
    """Return any item-id or repository overlaps between calibration `--val-items` and test splits."""
    val_ids = {str(x["id"]) for x in val_items if x.get("id")}
    val_repos = {str(x["repo"]) for x in val_items if x.get("repo")}
    overlaps: list[str] = []
    for sname, (its, _, used) in loaded_splits.items():
        sub = [its[i] for i in used]
        id_hit = sorted(val_ids & {str(x["id"]) for x in sub if x.get("id")})
        repo_hit = sorted(val_repos & {str(x["repo"]) for x in sub if x.get("repo")})
        if id_hit:
            overlaps.append(f"{sname}: {len(id_hit)} shared item ids (e.g. {id_hit[:3]})")
        if repo_hit:
            overlaps.append(f"{sname}: {len(repo_hit)} shared repos (e.g. {repo_hit[:3]})")
    return overlaps


def paired_auroc_diff_ci(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    boot: int = 1000,
    seed: int = 1,
) -> tuple[float | None, float | None, float | None]:
    """Paired bootstrap 95% CI on `AUROC(p_a, y) - AUROC(p_b, y)`."""
    a0, b0 = ev.auroc(p_a, y), ev.auroc(p_b, y)
    if a0 is None or b0 is None:
        return None, None, None
    diff0 = float(a0 - b0)
    if boot <= 0 or len(y) == 0:
        return diff0, diff0, diff0
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs: list[float] = []
    for _ in range(boot):
        idx = rng.integers(0, n, size=n)
        aa, bb = ev.auroc(p_a[idx], y[idx]), ev.auroc(p_b[idx], y[idx])
        if aa is not None and bb is not None:
            diffs.append(float(aa - bb))
    if not diffs:
        return diff0, None, None
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return diff0, float(lo), float(hi)


def evaluate_g1_gate(
    splits: dict[str, dict[str, Any]],
    *,
    boot: int = 1000,
    general_res: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check whether `ours` beats `bag of words` on pooled (with paired bootstrap 95% CI > 0) and within-set AUROC,
    and optionally check general-capability preservation (`ours_passed >= base_passed - 2`)."""
    checks: dict[str, Any] = {}
    all_pass = True
    for sname, doc in splits.items():
        summ = doc["summary"]
        ours = summ.get("ours")
        bow = summ.get("bag of words")
        if not ours or not bow:
            continue
        p_ok = (ours["pooled_auroc"] or 0.0) > (bow["pooled_auroc"] or 0.0)
        w_ok = (ours["within_auroc"] or 0.0) > (bow["within_auroc"] or 0.0)
        ci_lo: float | None = None
        ci_hi: float | None = None
        p_map = doc.get("p") or {}
        z_map = doc.get("z") or {}
        y_map = doc.get("y") or {}
        ours_scores = z_map["ours"] if "ours" in z_map else p_map.get("ours")
        if ours_scores and "bag of words" in p_map and y_map:
            common = sorted(set(ours_scores) & set(p_map["bag of words"]) & set(y_map))
            if common:
                yv = np.array([y_map[k] for k in common], dtype=np.float64)
                po = np.array([ours_scores[k] for k in common], dtype=np.float64)
                pb = np.array([p_map["bag of words"][k] for k in common], dtype=np.float64)
                _, ci_lo, ci_hi = paired_auroc_diff_ci(yv, po, pb, boot=boot, seed=1)
        ci_ok = True if ci_lo is None else (ci_lo > 0.0)
        entry: dict[str, Any] = {
            "ours_pooled": ours["pooled_auroc"],
            "bow_pooled": bow["pooled_auroc"],
            "pooled_delta": (ours["pooled_auroc"] - bow["pooled_auroc"])
            if ours["pooled_auroc"] is not None and bow["pooled_auroc"] is not None
            else None,
            "pooled_diff_ci_lo": ci_lo,
            "pooled_diff_ci_hi": ci_hi,
            "ours_within": ours["within_auroc"],
            "bow_within": bow["within_auroc"],
            "within_delta": (ours["within_auroc"] - bow["within_auroc"])
            if ours["within_auroc"] is not None and bow["within_auroc"] is not None
            else None,
            "pass": bool(p_ok and w_ok and ci_ok),
        }
        if "best_of_k" in ours and "best_of_k" in bow:
            entry["ours_critic_at_1"] = ours["best_of_k"]["critic_at_1"]
            entry["bow_critic_at_1"] = bow["best_of_k"]["critic_at_1"]
            entry["pass_at_1"] = ours["best_of_k"]["pass_at_1"]
            entry["oracle_at_k"] = ours["best_of_k"]["oracle_at_k"]
        checks[sname] = entry
        if not entry["pass"]:
            all_pass = False
    gen_ok: bool | None = None
    if general_res and "base" in general_res and "ours" in general_res:
        gen_ok = int(general_res["ours"]["passed"]) >= int(general_res["base"]["passed"]) - 2
    return {
        "pass": bool(checks) and all_pass and (gen_ok is not False),
        "general_pass": gen_ok,
        "splits": checks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a SUBMISSION.md-ready Markdown summary of all splits, calibration, Best-of-k, and general check."""
    lines = [
        "# Critic Evaluation Suite Report",
        "",
        f"- **Base model:** `{report['model']}`",
        f"- **Ours model:** `{report.get('ours_model') or report['model']}`",
        f"- **Adapter:** `{report.get('adapter') or 'none'}`",
        f"- **Max tokens:** `{report['max_tokens']}` · **Seeds:** `{','.join(map(str, report['seeds']))}`",
    ]
    cal_res = report.get("calibration")
    if cal_res:
        lines.append(
            f"- **Validation temperature (`calibrate.py`):** `T = {cal_res['temperature']:.4f}` "
            f"(n={cal_res['n']}, NLL `{cal_res['nll_before']:.4f} -> {cal_res['nll_after']:.4f}`, "
            f"Brier `{cal_res['brier_before']:.4f} -> {cal_res['brier_after']:.4f}`)"
        )
    dom_cal = report.get("domain_calibration")
    if dom_cal:
        lines.append(
            f"- **Per-domain shrunk calibration (`ours_domcal`):** `T = {dom_cal['temperature']:.4f}`, "
            f"`bias = {dom_cal['bias']:+.4f}`, `{len(dom_cal.get('domain_offsets') or {})}` domains "
            f"(NLL `{dom_cal['nll_before']:.4f} -> {dom_cal['nll_after']:.4f}`, "
            f"Brier `{dom_cal['brier_before']:.4f} -> {dom_cal['brier_after']:.4f}`)"
        )
    gate = report.get("g1_gate") or {}
    lines.append(f"- **G1 gate (`ours > bag of words` pooled & within-set):** **{'PASS' if gate.get('pass') else 'FAIL'}**")

    for sname, doc in report["splits"].items():
        lines.extend(["", f"## Split: `{sname}` (scored={doc['scored']} / n={doc['n']})", ""])
        lines.append("| reader | pooled AUROC | within-set AUROC | Brier | ECE | catch@10% | FAR |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for rname, d in doc["summary"].items():
            lines.append(
                f"| `{rname}` | {ev.fmt(d['pooled_auroc']).strip()} | {ev.fmt(d['within_auroc']).strip()} | "
                f"{ev.fmt(d['brier']).strip()} | {ev.fmt(d['ece']).strip()} | "
                f"{ev.fmt(d['catch']).strip()} | {ev.fmt(d['far']).strip()} |"
            )
        if any("best_of_k" in d for d in doc["summary"].values()):
            lines.extend(
                [
                    "",
                    "### Best-of-k Task Selection",
                    "",
                    "| reader | tasks | Pass@1 | Critic@1 | Oracle@k | Oracle gap% | mixed pick |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for rname, d in doc["summary"].items():
                b = d.get("best_of_k")
                if not b:
                    continue
                gap_s = "-" if b["oracle_gap_captured"] is None else f"{100 * b['oracle_gap_captured']:.1f}%"
                lines.append(
                    f"| `{rname}` | {b['tasks']:.0f} | {ev.fmt(b['pass_at_1']).strip()} | "
                    f"{ev.fmt(b['critic_at_1']).strip()} | {ev.fmt(b['oracle_at_k']).strip()} | "
                    f"{gap_s} | {ev.fmt(b['mixed_pick_rate']).strip()} |"
                )

    gen = report.get("general_check")
    if gen:
        lines.extend(["", "## General-Capability Preservation Check (40 tasks)", "", "```text", gc.format_report(gen), "```"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True, help="Base model id or local directory")
    ap.add_argument(
        "--ours-model",
        help="Optional distinct model directory for `ours` (e.g. merged Stage-1 or Stage-2 weights); "
        "when set, `--adapter` (if any) attaches to `--ours-model` while `base` still scores `--model`.",
    )
    ap.add_argument("--adapter", help="LoRA adapter directory or Hub id")
    ap.add_argument("--val-items", type=Path, help="Validation stop items JSONL for temperature calibration")
    ap.add_argument("--val-take", type=int, default=2000, help="Max validation items for calibration (default: 2000)")
    ap.add_argument("--fresh-items", type=Path, help="Fresh SWE stop items JSONL")
    ap.add_argument("--test-items", type=Path, help="Held-out multi-domain stop items JSONL")
    ap.add_argument("--test-take", type=int, default=2000, help="Max items per seed on --test-items (default: 2000)")
    ap.add_argument("--bok-items", type=Path, help="Held-out multi-attempt SWE Best-of-k items JSONL")
    ap.add_argument("--seed", default="1,2,3", help="Comma-separated seeds (default: 1,2,3)")
    ap.add_argument("--boot", type=int, default=1000, help="Bootstrap resamples (default: 1000)")
    ap.add_argument("--far", type=float, default=0.10, help="Target false-alarm rate (default: 0.10)")
    ap.add_argument("--max-tokens", type=int, default=8192, help="Prompt token cap (default: 8192)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-general", action="store_true", help="Skip 40-item general-capability check")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSON and Markdown reports")
    a = ap.parse_args(argv)

    seeds = [int(s) for s in a.seed.split(",") if s.strip()]
    split_specs: list[tuple[str, Path, int | None]] = []
    if a.fresh_items:
        split_specs.append(("fresh_swe", a.fresh_items, None))
    if a.test_items:
        split_specs.append(("test_multidomain", a.test_items, a.test_take))
    if a.bok_items:
        split_specs.append(("test_swe_bok", a.bok_items, None))
    if not split_specs:
        raise SystemExit("provide at least one of --fresh-items, --test-items, or --bok-items")

    loaded: dict[str, tuple[list[dict[str, Any]], dict[int, list[int]], list[int]]] = {}
    for sname, path, take in split_specs:
        its = ev.load(path)
        s_idx, used = _select_indices(its, seeds, take)
        loaded[sname] = (its, s_idx, used)

    val_used_items: list[dict[str, Any]] = []
    if a.val_items:
        v_its = ev.load(a.val_items)
        _, v_used = _select_indices(v_its, [seeds[0]], a.val_take)
        val_used_items = [v_its[i] for i in v_used]
        overlaps = check_val_test_overlap(val_used_items, loaded)
        if overlaps:
            raise SystemExit("Calibration leak refused — --val-items overlaps test splits: " + "; ".join(overlaps))

    dev = ev.resolve_device(a.device)
    t_start = time.time()
    tok, model = ev.load_model(a.model, None, dev)
    probs: dict[str, dict[str, np.ndarray]] = {sname: {} for sname in loaded}
    logits_map: dict[str, dict[str, np.ndarray]] = {sname: {} for sname in loaded}
    run_meta: dict[str, Any] = {}
    general_res: dict[str, dict[str, Any]] = {}
    cal_res: dict[str, Any] | None = None
    dom_cal_res: dict[str, Any] | None = None
    gen_tasks = gc.build_tasks()

    try:
        for sname, (its, _, used) in loaded.items():
            p_b, meta_b = ev.score_model(tok, model, [its[i] for i in used], a.max_tokens, label=f"base:{sname}")
            probs[sname]["base"] = p_b
            z_b = meta_b.pop("z", None)
            if z_b is not None:
                logits_map[sname]["base"] = np.array(z_b, dtype=np.float64)
            run_meta[f"base:{sname}"] = meta_b
        if not a.skip_general:
            m_base = model
            general_res["base"] = gc.evaluate_suite(
                gen_tasks, lambda t: gc.generate_one(tok, m_base, t.prompt, t.max_new_tokens)
            )
        if a.ours_model or a.adapter:
            if a.ours_model:
                del model
                if dev.startswith("cuda"):
                    import torch  # noqa: PLC0415

                    torch.cuda.empty_cache()
                tok, model = ev.load_model(a.ours_model, a.adapter, dev)
            elif a.adapter:
                model = ev.attach_adapter(model, a.adapter, dev)
            if val_used_items:
                p_val, meta_v = ev.score_model(tok, model, val_used_items, a.max_tokens, label="ours:val")
                z_v_raw = meta_v.pop("z", None)
                z_val = np.array(z_v_raw, dtype=np.float64) if z_v_raw is not None else None
                run_meta["ours:val"] = meta_v
                y_val = np.array([x["y"] for x in val_used_items], dtype=np.float64)
                cal_res = cal.fit_temperature(p_val, y_val, z=z_val)
                val_domains = [cal.domain_of(x.get("set"), split_name="val") for x in val_used_items]
                dom_cal_res = cal.fit_domain_calibration(p_val, y_val, val_domains, z=z_val)
            for sname, (its, _, used) in loaded.items():
                p_o, meta_o = ev.score_model(tok, model, [its[i] for i in used], a.max_tokens, label=f"ours:{sname}")
                probs[sname]["ours"] = p_o
                z_o = meta_o.pop("z", None)
                if z_o is not None:
                    logits_map[sname]["ours"] = np.array(z_o, dtype=np.float64)
                run_meta[f"ours:{sname}"] = meta_o
            if not a.skip_general:
                m_ours = model
                general_res["ours"] = gc.evaluate_suite(
                    gen_tasks, lambda t: gc.generate_one(tok, m_ours, t.prompt, t.max_new_tokens)
                )
    finally:
        del model
        if dev.startswith("cuda"):
            import torch  # noqa: PLC0415

            torch.cuda.empty_cache()

    temp = cal_res["temperature"] if cal_res else None
    a.out_dir.mkdir(parents=True, exist_ok=True)
    split_docs: dict[str, dict[str, Any]] = {}
    for sname, (its, s_idx, used) in loaded.items():
        doc = summarize_split(
            sname,
            its,
            probs[sname],
            s_idx,
            used,
            seeds,
            a.boot,
            a.far,
            temperature=temp,
            domain_cal=dom_cal_res,
            model_logits=logits_map[sname],
        )
        split_docs[sname] = doc
        (a.out_dir / f"{sname}.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")

    report = {
        "model": a.model,
        "ours_model": a.ours_model,
        "adapter": a.adapter,
        "max_tokens": a.max_tokens,
        "seeds": seeds,
        "target_far": a.far,
        "elapsed_seconds": round(time.time() - t_start, 1),
        "calibration": cal_res,
        "domain_calibration": dom_cal_res,
        "runs": run_meta,
        "g1_gate": evaluate_g1_gate(split_docs, boot=a.boot, general_res=general_res or None),
        "splits": {k: {fk: fv for fk, fv in v.items() if fk not in ("rows", "p", "z", "y")} for k, v in split_docs.items()},
        "general_check": general_res or None,
    }
    md = render_markdown(report)
    (a.out_dir / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    (a.out_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
