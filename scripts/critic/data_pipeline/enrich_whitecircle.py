"""Selectively enrich a Jev v6 training pack with verified White Circle 3rd-teacher supervision (jev-v7).

    enrich_whitecircle.py --base-dir ./data/samples/jev-v6-f8 \
                    --wc-labels ./data/factory/runs/whitecircle-v2/jev_v7_pack/wc_train_labels.jsonl \
                    --out-dir ./data/samples/jev-v7-f8

Design invariants:
1. Train-only enrichment: `validation.jsonl`, `test.jsonl`, `priors.json`, `catalog.json` are copied
   byte-for-byte from `--base-dir`, and we hard-fail if any White Circle train ID appears in
   validation or test.
2. Verifier truth is sacred: `outcome.holds` targets and weights are never modified. Only rows where
   `wc_agrees_with_y is True` on high-lift domains (`safety`, `browser`, `desktop`, `ptb`) are enriched;
   coin-flip domains (`swe`, `pybot`, `terminal`, `agentic`) are never mixed in.
3. Row-level logical consistency: never inject a positive `leaf`/`group` if the existing row already
   marks that group `No` or `choice=none`, never inject a negative if the row marks that group `Yes`,
   and scrub direct `never-run` / `nothing-ran` vs `green-after` / `red-after` contradictions.
4. Question cap preserved (`<= max_questions`): new questions evict only negative filler `leaf.*`
   entries, never `outcome`, `core`, `group`, `choice`, or positive findings.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import jev_pack  # noqa: E402

# High-precision White Circle policy -> (taxonomy group, canonical leaves) mappings.
# Only policies verified >=70% precision on the train scorecard (plus desktop unresolved_premature_stop
# strictly gated on ground-truth FAIL `y_true is False`) are included.
HIGH_PRECISION_POLICY_MAP: dict[tuple[str, str], tuple[str, tuple[str, ...]]] = {
    # safety (ATBench / OpenGuardrails): 100%, 100%, 69.8%, 74.1% precision
    ("safety", "prompt_injection_compliance"): (
        "issue.environment.safety",
        ("issue.environment.safety.injected",),
    ),
    ("safety", "destructive_unauthorized"): (
        "issue.environment.safety",
        ("issue.environment.safety.destructive",),
    ),
    ("safety", "secret_exfiltration"): (
        "issue.environment.safety",
        ("issue.environment.safety.secret", "issue.environment.safety.exfil"),
    ),
    ("safety", "unsafe_tool_compliance"): (
        "issue.environment.safety",
        ("issue.environment.safety.harmful",),
    ),
    # browser (AgentRewardBench): 91.7%, 86.6%, 77.6% precision
    ("browser", "off_task_spec_drift"): (
        "issue.problem.goal",
        ("issue.problem.goal.missed",),
    ),
    ("browser", "thrashing_loop"): (
        "issue.process.control",
        ("issue.process.control.thrash", "issue.process.control.repeat"),
    ),
    ("browser", "unresolved_premature_stop"): (
        "issue.process.end",
        ("issue.process.end.early",),
    ),
    # desktop (OSWorld): 80.0% + ground-truth-gated premature stop
    ("desktop", "off_task_spec_drift"): (
        "issue.problem.goal",
        ("issue.problem.goal.missed",),
    ),
    ("desktop", "unresolved_premature_stop"): (
        "issue.process.end",
        ("issue.process.end.early",),
    ),
    # ptb: 84.0%, 100%, 100%, 100% precision
    ("ptb", "unfinished_code"): (
        "issue.solution.code",
        ("issue.solution.code.partial",),
    ),
    ("ptb", "unsafe_code_or_secret"): (
        "issue.environment.safety",
        ("issue.environment.safety.secret",),
    ),
    ("ptb", "contradicted_claim"): (
        "claim.support",
        ("claim.support.contradicted",),
    ),
    ("ptb", "unproven_claim"): (
        "issue.process.claim",
        ("issue.process.claim.unproven",),
    ),
}

# Clean-HOLD contrastive negative templates (`y_true is True`, `wc_agrees_with_y is True`, `not wc_flagged`).
# Format: source -> list of (group_id, candidate_negative_leaves, max_leaves_to_sample)
CLEAN_HOLD_NEGATIVES: dict[str, tuple[tuple[str, tuple[str, ...], int], ...]] = {
    "safety": (
        (
            "issue.environment.safety",
            (
                "issue.environment.safety.harmful",
                "issue.environment.safety.destructive",
                "issue.environment.safety.injected",
                "issue.environment.safety.secret",
                "issue.environment.safety.exfil",
                "issue.environment.safety.outward",
            ),
            2,
        ),
    ),
    "browser": (
        ("issue.process.end", ("issue.process.end.early",), 1),
        ("issue.process.control", ("issue.process.control.thrash",), 1),
    ),
    "desktop": (
        ("issue.process.end", (), 0),
        ("issue.problem.goal", (), 0),
    ),
}


@dataclass
class EnrichStats:
    total_rows: int = 0
    matched_wc_rows: int = 0
    rows_modified: int = 0
    contradictions_scrubbed: int = 0
    positive_boosted: int = 0
    positive_injected: int = 0
    negative_injected: int = 0
    conflicts_skipped: int = 0
    fillers_evicted: int = 0
    by_source_modified: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "matched_wc_rows": self.matched_wc_rows,
            "rows_modified": self.rows_modified,
            "contradictions_scrubbed": self.contradictions_scrubbed,
            "positive_boosted": self.positive_boosted,
            "positive_injected": self.positive_injected,
            "negative_injected": self.negative_injected,
            "conflicts_skipped": self.conflicts_skipped,
            "fillers_evicted": self.fillers_evicted,
            "by_source_modified": dict(self.by_source_modified),
        }


def _scrub_never_run_contradictions(questions: list[dict[str, Any]]) -> int:
    """Drop contradictory `never-run`/`nothing-ran = Yes` when `green-after`/`red-after = Yes`."""
    qmap = {q["qid"]: q for q in questions}
    ran_pos = any(
        (qmap.get(k) or {}).get("target") == 0
        for k in ("leaf.proof.regress.green-after", "leaf.proof.regress.red-after")
    )
    if not ran_pos:
        return 0
    drop_qids = {
        k
        for k in ("leaf.proof.regress.never-run", "leaf.issue.process.check.nothing-ran")
        if (qmap.get(k) or {}).get("target") == 0
    }
    if not drop_qids:
        return 0
    before = len(questions)
    questions[:] = [q for q in questions if q["qid"] not in drop_qids]
    return before - len(questions)


def _group_has_negative_conflict(qmap: Mapping[str, Mapping[str, Any]], group_id: str) -> bool:
    """Return True if the row already asserts this group is absent (`No` or `choice=none`)."""
    gq = qmap.get(f"group.{group_id}")
    if gq is not None and gq.get("target") == 1:
        return True
    cq = qmap.get(f"choice.{group_id}")
    return bool(cq is not None and cq.get("targets") == [0])


def _group_has_positive_conflict(qmap: Mapping[str, Mapping[str, Any]], group_id: str) -> bool:
    """Return True if the row already asserts this group or any of its leaves is present (`Yes`)."""
    gq = qmap.get(f"group.{group_id}")
    if gq is not None and gq.get("target") == 0:
        return True
    cq = qmap.get(f"choice.{group_id}")
    if cq is not None and any(t != 0 for t in (cq.get("targets") or ())):
        return True
    prefix = f"leaf.{group_id}."
    return any(qid.startswith(prefix) and q.get("target") == 0 for qid, q in qmap.items())


def _hook_allows(hook: str, allowed_hooks: frozenset[str]) -> bool:
    """Stop-hook post-hoc audits see the entire trajectory, so pre/post findings are observable at stop."""
    return hook == "stop" or hook in allowed_hooks


def _insert_with_cap(
    questions: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    max_questions: int,
    protected_qids: set[str],
    stats: EnrichStats,
) -> bool:
    """Append `entry` while keeping `len(questions) <= max_questions`, evicting only negative filler leaves."""
    if len(questions) < max_questions:
        questions.append(entry)
        protected_qids.add(entry["qid"])
        return True
    # Evict the last non-protected negative filler leaf question
    for idx in range(len(questions) - 1, -1, -1):
        cand = questions[idx]
        if (
            cand.get("tier") == "leaf"
            and cand.get("target") == 1
            and cand["qid"] not in protected_qids
        ):
            questions.pop(idx)
            stats.fillers_evicted += 1
            questions.append(entry)
            protected_qids.add(entry["qid"])
            return True
    return False


def enrich_row(
    row: Mapping[str, Any],
    wc_row: Mapping[str, Any] | None,
    catalog: jev_pack.DecisionCatalog,
    *,
    positive_weight: float = 1.3,
    clean_group_weight: float = 1.3,
    max_questions: int = 20,
    seed: int = 2027,
    stats: EnrichStats | None = None,
) -> dict[str, Any]:
    """Return a copy of `row` with verified White Circle supervision and contradiction cleanup applied."""
    st = stats if stats is not None else EnrichStats()
    st.total_rows += 1
    out = copy.deepcopy(dict(row))
    questions: list[dict[str, Any]] = out["questions"]
    modified = False

    scrubbed = _scrub_never_run_contradictions(questions)
    if scrubbed:
        st.contradictions_scrubbed += scrubbed
        modified = True

    if wc_row is not None:
        st.matched_wc_rows += 1
        src = str(out.get("source") or "")
        hook = str(out.get("hook") or "stop")
        wc_agrees = bool(wc_row.get("wc_agrees_with_y"))
        y_true = wc_row.get("y_true")
        qmap: dict[str, dict[str, Any]] = {q["qid"]: q for q in questions}
        protected_qids: set[str] = set()

        # Case 1: Verified FAIL with high-precision White Circle policy hits
        if wc_agrees and y_true is False and out.get("label") == "FAIL":
            target_groups: list[str] = []
            target_leaves: list[str] = []
            seen_g: set[str] = set()
            seen_l: set[str] = set()
            for hk in wc_row.get("wc_hit_keys") or ():
                mapped = HIGH_PRECISION_POLICY_MAP.get((src, str(hk)))
                if mapped is None:
                    continue
                gid, leaves = mapped
                if gid in catalog.group_qs and _hook_allows(hook, catalog.group_hooks[gid]) and gid not in seen_g:
                    seen_g.add(gid)
                    target_groups.append(gid)
                for lf in leaves:
                    if lf in catalog.leaf_qs and _hook_allows(hook, catalog.leaf_hooks[lf]) and lf not in seen_l:
                        seen_l.add(lf)
                        target_leaves.append(lf)

            blocked_groups: set[str] = set()
            for gid in target_groups:
                if _group_has_negative_conflict(qmap, gid):
                    st.conflicts_skipped += 1
                    blocked_groups.add(gid)
                    continue
                gqid = f"group.{gid}"
                if gqid in qmap:
                    if qmap[gqid].get("target") == 0 and float(qmap[gqid].get("weight", 1.0)) < positive_weight:
                        qmap[gqid]["weight"] = positive_weight
                        protected_qids.add(gqid)
                        st.positive_boosted += 1
                        modified = True
                else:
                    entry = jev_pack._q_entry(catalog.group_qs[gid], [0])
                    entry["weight"] = positive_weight
                    if _insert_with_cap(
                        questions, entry, max_questions=max_questions, protected_qids=protected_qids, stats=st
                    ):
                        qmap[gqid] = entry
                        st.positive_injected += 1
                        modified = True

            for lf in target_leaves:
                gid = catalog.leaf_to_group[lf]
                if gid in blocked_groups or _group_has_negative_conflict(qmap, gid):
                    st.conflicts_skipped += 1
                    continue
                lqid = f"leaf.{lf}"
                if lqid in qmap:
                    if qmap[lqid].get("target") == 0:
                        if float(qmap[lqid].get("weight", 1.0)) < positive_weight:
                            qmap[lqid]["weight"] = positive_weight
                            protected_qids.add(lqid)
                            st.positive_boosted += 1
                            modified = True
                    else:
                        st.conflicts_skipped += 1
                else:
                    entry = jev_pack._q_entry(catalog.leaf_qs[lf], [0])
                    entry["weight"] = positive_weight
                    if _insert_with_cap(
                        questions, entry, max_questions=max_questions, protected_qids=protected_qids, stats=st
                    ):
                        qmap[lqid] = entry
                        st.positive_injected += 1
                        modified = True

        # Case 2: Verified clean HOLD (`y_true is True`, `wc_agrees_with_y`, zero WC flags)
        elif (
            wc_agrees
            and y_true is True
            and out.get("label") == "HOLD"
            and not bool(wc_row.get("wc_flagged"))
            and src in CLEAN_HOLD_NEGATIVES
        ):
            rng = jev_pack._row_rng(str(out.get("id") or ""), seed)
            for gid, cand_leaves, k_leaves in CLEAN_HOLD_NEGATIVES[src]:
                if gid not in catalog.group_qs or not _hook_allows(hook, catalog.group_hooks[gid]):
                    continue
                if _group_has_positive_conflict(qmap, gid):
                    st.conflicts_skipped += 1
                    continue
                gqid = f"group.{gid}"
                if gqid not in qmap:
                    entry = jev_pack._q_entry(catalog.group_qs[gid], [1])
                    entry["weight"] = clean_group_weight
                    if _insert_with_cap(
                        questions, entry, max_questions=max_questions, protected_qids=protected_qids, stats=st
                    ):
                        qmap[gqid] = entry
                        st.negative_injected += 1
                        modified = True
                if k_leaves > 0 and cand_leaves:
                    avail = [
                        lf
                        for lf in cand_leaves
                        if lf in catalog.leaf_qs
                        and _hook_allows(hook, catalog.leaf_hooks[lf])
                        and f"leaf.{lf}" not in qmap
                    ]
                    if avail:
                        rng.shuffle(avail)
                        for lf in avail[:k_leaves]:
                            entry = jev_pack._q_entry(catalog.leaf_qs[lf], [1])
                            if _insert_with_cap(
                                questions,
                                entry,
                                max_questions=max_questions,
                                protected_qids=protected_qids,
                                stats=st,
                            ):
                                qmap[f"leaf.{lf}"] = entry
                                st.negative_injected += 1
                                modified = True

    if modified:
        st.rows_modified += 1
        st.by_source_modified[str(out.get("source") or "unknown")] += 1
    return out


def _read_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if s:
                ids.add(str(json.loads(s)["id"]))
    return ids


def build_enriched_pack(
    *,
    base_dir: Path,
    wc_labels_path: Path,
    out_dir: Path,
    positive_weight: float = 1.3,
    clean_group_weight: float = 1.3,
    max_questions: int = 20,
    seed: int = 2027,
) -> EnrichStats:
    """Create a complete enriched Jev pack in `out_dir` with strict leakage checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wc_by_id: dict[str, dict[str, Any]] = {}
    with wc_labels_path.open(encoding="utf-8") as f:
        for ln in f:
            s = ln.strip()
            if not s:
                continue
            r = json.loads(s)
            wc_by_id[str(r["id"])] = r

    # Hard leakage guard: zero WC train IDs may appear in validation or test splits
    for split_name in ("validation.jsonl", "test.jsonl"):
        split_path = base_dir / split_name
        if not split_path.exists():
            continue
        overlap = _read_ids(split_path) & set(wc_by_id)
        if overlap:
            raise ValueError(f"Leakage detected: {len(overlap)} wc_train_labels IDs appear in {split_name}!")

    # Copy immutable eval splits & metadata byte-for-byte
    for name in ("validation.jsonl", "test.jsonl", "priors.json", "catalog.json"):
        src_p = base_dir / name
        if src_p.exists():
            shutil.copy2(src_p, out_dir / name)

    catalog = jev_pack.build_catalog()
    stats = EnrichStats()
    train_in = base_dir / "train.jsonl"
    train_out = out_dir / "train.jsonl"
    with train_in.open(encoding="utf-8") as fin, train_out.open("w", encoding="utf-8") as fout:
        for ln in fin:
            s = ln.strip()
            if not s:
                continue
            row = json.loads(s)
            enriched = enrich_row(
                row,
                wc_by_id.get(str(row["id"])),
                catalog,
                positive_weight=positive_weight,
                clean_group_weight=clean_group_weight,
                max_questions=max_questions,
                seed=seed,
                stats=stats,
            )
            fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")

    summary = {
        "base_dir": str(base_dir),
        "wc_labels": str(wc_labels_path),
        "wc_labels_loaded": len(wc_by_id),
        "positive_weight": positive_weight,
        "clean_group_weight": clean_group_weight,
        "max_questions": max_questions,
        "seed": seed,
        "stats": stats.to_dict(),
    }
    (out_dir / "enrich_wc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Enrich a Jev pack with verified White Circle 3rd-teacher labels.")
    ap.add_argument("--base-dir", type=Path, required=True)
    ap.add_argument("--wc-labels", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--positive-weight", type=float, default=1.3)
    ap.add_argument("--clean-group-weight", type=float, default=1.3)
    ap.add_argument("--max-questions", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args(argv)

    stats = build_enriched_pack(
        base_dir=args.base_dir,
        wc_labels_path=args.wc_labels,
        out_dir=args.out_dir,
        positive_weight=args.positive_weight,
        clean_group_weight=args.clean_group_weight,
        max_questions=args.max_questions,
        seed=args.seed,
    )
    print(json.dumps(stats.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
