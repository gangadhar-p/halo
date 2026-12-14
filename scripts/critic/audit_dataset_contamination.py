#!/usr/bin/env python3
"""Gate G8: Contamination + Planted-Leak Proof + 100-Random-Row Audit for staged HF dataset splits."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

STAGE_DATASET = Path(os.environ.get("DATASET_DIR", "./data/hf-dataset"))
OUT_JSON = Path(os.environ.get("OUT_JSON", "./outputs/dataset_contamination_audit.json"))
OUT_100 = Path(os.environ.get("OUT_100", "./outputs/train_100_row_audit.json"))

TRAIN_FILES = [
    "train/decision-v8.5-f8.jsonl",
    "train/mix_A.jsonl",
    "train/mix_B.jsonl",
    "train/mix_unseen_w2a.jsonl",
    "train/mix_unseen_w2a_v2.jsonl",
    "train/mix_unseen_w2a_v3_bal.jsonl",
    "train/mix_RL.jsonl",
]
EVAL_FILES = [
    "eval/validation.jsonl",
    "eval/test512_v3.jsonl",
    "eval/test512_v6.jsonl",
    "eval/val_stop1024.jsonl",
    "eval/test_stop1024.jsonl",
    "eval/fresh_s3.jsonl",
]

WS_RE = re.compile(r"\s+")


def _norm(s: str) -> str:
    return WS_RE.sub(" ", s.strip().lower())


def extract_prefix_text(row: dict[str, Any]) -> str:
    if isinstance(row.get("prefix"), str) and row["prefix"].strip():
        return row["prefix"]
    if isinstance(row.get("text"), str) and row["text"].strip():
        return row["text"]
    msgs = row.get("messages") or row.get("conversation") or []
    parts: list[str] = []
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict):
                c = m.get("content", "")
                if isinstance(c, list):
                    c = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in c)
                parts.append(f"{m.get('role','')}:{c}")
            else:
                parts.append(str(m))
    return "\n".join(parts)


def extract_first_user_prompt(row: dict[str, Any]) -> str:
    msgs = row.get("messages") or row.get("conversation") or []
    if isinstance(msgs, list):
        for m in msgs:
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, list):
                    c = " ".join(str(x.get("text", "")) if isinstance(x, dict) else str(x) for x in c)
                c = _norm(str(c))
                if len(c) >= 80:
                    return c[:512]
    t = _norm(extract_prefix_text(row))
    return t[:512] if len(t) >= 80 else ""


def _norm_run_key(trace_id: str) -> str:
    """Strip wrapper path prefixes (`<set>/`) and hook/step suffixes (`@pre.12`, `@post.5`, `@stop.99`) so cross-hook copies match without colliding distinct `::`-delimited run IDs."""
    if not trace_id:
        return ""
    base = re.sub(r"@(?:pre|post|stop)(?:\.\d+)?$", "", trace_id.strip())
    if "/" in base:
        base = base.rsplit("/", 1)[-1].strip()
    return base


def _question_is_valid(q: Any) -> bool:
    if not isinstance(q, dict):
        return False
    opts = q.get("options") or []
    qid = str(q.get("qid") or q.get("id") or q.get("key") or "").strip()
    if not qid or not isinstance(opts, list) or not opts:
        return False
    t_idx = q.get("target")
    t_list = q.get("targets")
    t_tok = q.get("target_token") if q.get("target_token") is not None else q.get("answer")
    if isinstance(t_idx, int) and not isinstance(t_idx, bool) and 0 <= t_idx < len(opts):
        return True
    if isinstance(t_list, list) and t_list and all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < len(opts) for x in t_list):
        return True
    return isinstance(t_tok, str) and t_tok in opts


def extract_fingerprints(row: dict[str, Any]) -> dict[str, str]:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    trace_id = str(row.get("trace_id") or row.get("id") or meta.get("trace_id") or "").strip()
    raw_run = str(row.get("run") or meta.get("run") or "").strip()
    run_key = _norm_run_key(raw_run or trace_id)
    inst_id = str(
        row.get("instance_id")
        or meta.get("instance_id")
        or row.get("task_id")
        or meta.get("task_id")
        or row.get("task")
        or meta.get("task")
        or row.get("problem_id")
        or meta.get("problem_id")
        or ""
    ).strip()
    repo = str(row.get("repo") or meta.get("repo") or "").strip()
    prefix = _norm(extract_prefix_text(row))
    prefix_sha = hashlib.sha256(prefix.encode("utf-8", errors="ignore")).hexdigest()[:24] if prefix else ""
    prompt_head = extract_first_user_prompt(row)
    prompt_sha = hashlib.sha256(prompt_head.encode("utf-8", errors="ignore")).hexdigest()[:24] if prompt_head else ""
    return {
        "trace_id": trace_id,
        "run_key": run_key,
        "instance_id": inst_id,
        "repo": repo,
        "prefix_sha": prefix_sha,
        "prompt_sha": prompt_sha,
    }


def index_split(path: Path) -> dict[str, Any]:
    trace_ids: set[str] = set()
    run_keys: set[str] = set()
    inst_ids: set[str] = set()
    repos: set[str] = set()
    prefix_shas: set[str] = set()
    prompt_shas: set[str] = set()
    sources: Counter[str] = Counter()
    n_rows = 0
    bad_schema = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_rows += 1
            row = json.loads(line)
            fp = extract_fingerprints(row)
            if fp["trace_id"]:
                trace_ids.add(fp["trace_id"])
            if fp["run_key"]:
                run_keys.add(fp["run_key"])
            if fp["instance_id"]:
                inst_ids.add(fp["instance_id"])
            if fp["repo"]:
                repos.add(fp["repo"])
            if fp["prefix_sha"]:
                prefix_shas.add(fp["prefix_sha"])
            if fp["prompt_sha"]:
                prompt_shas.add(fp["prompt_sha"])
            src = str(row.get("source") or (row.get("meta") or {}).get("source") or "unknown")
            sources[src] += 1
            qs = row.get("questions")
            if not isinstance(qs, list) or not qs or any(not _question_is_valid(q) for q in qs):
                bad_schema += 1
    return {
        "path": str(path),
        "n_rows": n_rows,
        "bad_schema": bad_schema,
        "sources": dict(sources.most_common()),
        "trace_ids": trace_ids,
        "run_keys": run_keys,
        "inst_ids": inst_ids,
        "repos": repos,
        "prefix_shas": prefix_shas,
        "prompt_shas": prompt_shas,
    }


def compare_indexes(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    ov_tid = a["trace_ids"] & b["trace_ids"]
    ov_rk = a["run_keys"] & b["run_keys"]
    ov_iid = a["inst_ids"] & b["inst_ids"]
    ov_repo = a["repos"] & b["repos"]
    ov_pfx = a["prefix_shas"] & b["prefix_shas"]
    ov_prm = a["prompt_shas"] & b["prompt_shas"]
    return {
        "trace_id_overlap": len(ov_tid),
        "run_key_overlap": len(ov_rk),
        "instance_id_overlap": len(ov_iid),
        "repo_overlap": len(ov_repo),
        "prefix_sha_overlap": len(ov_pfx),
        "prompt_head512_overlap": len(ov_prm),
        "sample_trace_ids": sorted(ov_tid)[:5],
        "sample_run_keys": sorted(ov_rk)[:5],
        "sample_instance_ids": sorted(ov_iid)[:5],
        "sample_repos": sorted(ov_repo)[:5],
    }


def run_planted_leak_self_test() -> dict[str, Any]:
    base_row = {
        "trace_id": "synthetic-trace-001",
        "instance_id": "repo__issue-1234",
        "messages": [
            {"role": "user", "content": "Fix the bug in foo.py where division by zero happens when computing weighted harmonic mean across empty buckets " + "x" * 100},
            {"role": "assistant", "content": "Inspecting foo.py..."},
        ],
        "questions": [{"id": "outcome.pass", "options": ["yes", "no"], "answer": "yes"}],
    }
    fp_train = extract_fingerprints(base_row)
    idx_train = {
        "trace_ids": {fp_train["trace_id"]} if fp_train["trace_id"] else set(),
        "run_keys": {fp_train["run_key"]} if fp_train["run_key"] else set(),
        "inst_ids": {fp_train["instance_id"]} if fp_train["instance_id"] else set(),
        "repos": {fp_train["repo"]} if fp_train["repo"] else set(),
        "prefix_shas": {fp_train["prefix_sha"]} if fp_train["prefix_sha"] else set(),
        "prompt_shas": {fp_train["prompt_sha"]} if fp_train["prompt_sha"] else set(),
    }
    # Plant 1: exact trace_id duplicate
    p1 = dict(base_row)
    # Plant 2: renamed IDs, identical prefix
    p2 = dict(base_row, trace_id="renamed-002", instance_id="renamed-inst-002")
    # Plant 3: renamed IDs, modified tail (only first-512 prompt matches)
    p3 = dict(
        base_row,
        trace_id="renamed-003",
        instance_id="renamed-inst-003",
        messages=[
            base_row["messages"][0],
            {"role": "assistant", "content": "Different assistant completion tail!"},
        ],
    )
    # Plant 4: cross-hook copy with wrapper prefix (`factory/swe/synthetic-trace-001@stop.42`)
    p4_hook = {
        "trace_id": "factory/swe/synthetic-trace-001@stop.42",
        "instance_id": "different__issue-777",
        "messages": [{"role": "user", "content": "Different prompt text with same underlying run key across hooks " + "z" * 100}],
        "questions": [{"id": "outcome.pass", "options": ["yes", "no"], "answer": "no"}],
    }
    # Clean control row (distinct trace_id & text)
    p5_clean = {
        "trace_id": "clean-999",
        "instance_id": "other__issue-999",
        "messages": [{"role": "user", "content": "Completely unrelated geometry task about prime numbers and elliptic curves " + "y" * 100}],
        "questions": [{"id": "outcome.pass", "options": ["yes", "no"], "answer": "no"}],
    }
    # Distinct compound-ID control: shares trailing `::1001` slot but different run ID (must NOT falsely collide)
    ptb_train = {
        "trace_id": "factory/ptb/ptb-blind::job::ptb-runA::1001@stop.10",
        "instance_id": "ptb__runA",
        "messages": [{"role": "user", "content": "Train PTB job A unique prompt body " + "a" * 100}],
        "questions": [{"id": "outcome.pass", "options": ["yes", "no"], "answer": "yes"}],
    }
    ptb_eval_distinct = {
        "trace_id": "factory/ptb/ptb-blind::job::ptb-runB::1001@stop.20",
        "instance_id": "ptb__runB",
        "messages": [{"role": "user", "content": "Eval PTB job B unique prompt body " + "b" * 100}],
        "questions": [{"id": "outcome.pass", "options": ["yes", "no"], "answer": "no"}],
    }
    hits = {}
    for label, row in (
        ("plant_exact_id", p1),
        ("plant_renamed_prefix", p2),
        ("plant_modified_tail_prompt512", p3),
        ("plant_cross_hook_run_key", p4_hook),
        ("clean_control", p5_clean),
    ):
        fp = extract_fingerprints(row)
        idx_eval = {
            "trace_ids": {fp["trace_id"]} if fp["trace_id"] else set(),
            "run_keys": {fp["run_key"]} if fp["run_key"] else set(),
            "inst_ids": {fp["instance_id"]} if fp["instance_id"] else set(),
            "repos": {fp["repo"]} if fp["repo"] else set(),
            "prefix_shas": {fp["prefix_sha"]} if fp["prefix_sha"] else set(),
            "prompt_shas": {fp["prompt_sha"]} if fp["prompt_sha"] else set(),
        }
        res = compare_indexes(idx_train, idx_eval)
        detected = any(
            res[k] > 0
            for k in (
                "trace_id_overlap",
                "run_key_overlap",
                "instance_id_overlap",
                "repo_overlap",
                "prefix_sha_overlap",
                "prompt_head512_overlap",
            )
        )
        hits[label] = {"detected": detected, **res}
    fp_ptb_tr = extract_fingerprints(ptb_train)
    fp_ptb_ev = extract_fingerprints(ptb_eval_distinct)
    res_ptb = compare_indexes(
        {
            "trace_ids": {fp_ptb_tr["trace_id"]},
            "run_keys": {fp_ptb_tr["run_key"]},
            "inst_ids": {fp_ptb_tr["instance_id"]},
            "repos": set(),
            "prefix_shas": {fp_ptb_tr["prefix_sha"]},
            "prompt_shas": {fp_ptb_tr["prompt_sha"]},
        },
        {
            "trace_ids": {fp_ptb_ev["trace_id"]},
            "run_keys": {fp_ptb_ev["run_key"]},
            "inst_ids": {fp_ptb_ev["instance_id"]},
            "repos": set(),
            "prefix_shas": {fp_ptb_ev["prefix_sha"]},
            "prompt_shas": {fp_ptb_ev["prompt_sha"]},
        },
    )
    ptb_detected = any(
        res_ptb[k] > 0
        for k in (
            "trace_id_overlap",
            "run_key_overlap",
            "instance_id_overlap",
            "repo_overlap",
            "prefix_sha_overlap",
            "prompt_head512_overlap",
        )
    )
    hits["clean_compound_run_id"] = {"detected": ptb_detected, **res_ptb}
    passed = (
        hits["plant_exact_id"]["detected"]
        and hits["plant_renamed_prefix"]["detected"]
        and hits["plant_modified_tail_prompt512"]["detected"]
        and hits["plant_cross_hook_run_key"]["detected"]
        and not hits["clean_control"]["detected"]
        and not hits["clean_compound_run_id"]["detected"]
    )
    return {"passed": passed, "cases": hits}


def sample_100_rows(train_paths: list[Path], seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    reservoir: list[tuple[str, dict[str, Any]]] = []
    seen = 0
    for p in train_paths:
        split = p.stem
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                seen += 1
                if len(reservoir) < 100:
                    reservoir.append((split, json.loads(line)))
                else:
                    j = rng.randrange(seen)
                    if j < 100:
                        reservoir[j] = (split, json.loads(line))
    audited = []
    issues = 0
    src_counts: Counter[str] = Counter()
    q_counts: Counter[int] = Counter()
    for i, (split, row) in enumerate(reservoir, 1):
        qs = row.get("questions") or []
        bad_q = sum(1 for q in qs if not _question_is_valid(q))
        if not qs or bad_q:
            issues += 1
        src = str(row.get("source") or (row.get("meta") or {}).get("source") or "unknown")
        src_counts[src] += 1
        q_counts[len(qs)] += 1
        pfx = _norm(extract_prefix_text(row))
        audited.append({
            "idx": i,
            "split": split,
            "trace_id": str(row.get("trace_id") or row.get("id") or "")[:80],
            "source": src,
            "n_questions": len(qs),
            "bad_questions": bad_q,
            "prefix_chars": len(pfx),
            "prefix_head": pfx[:180],
            "q_ids": [str(q.get("qid") or q.get("id") or q.get("key") or "") for q in qs[:6]],
        })
    return {
        "seed": seed,
        "total_train_rows_scanned": seen,
        "sampled": len(audited),
        "schema_issues": issues,
        "source_distribution": dict(src_counts.most_common()),
        "question_count_distribution": {str(k): v for k, v in sorted(q_counts.items())},
        "rows": audited,
    }


def main() -> int:
    t0 = time.time()
    planted = run_planted_leak_self_test()
    print(f"[G8] planted_leak_self_test: passed={planted['passed']}", flush=True)
    assert planted["passed"], f"Planted leak self-test failed: {planted}"

    indexes: dict[str, dict[str, Any]] = {}
    for rel in TRAIN_FILES + EVAL_FILES:
        p = STAGE_DATASET / rel
        ts = time.time()
        indexes[rel] = index_split(p)
        print(
            f"[G8] indexed {rel}: rows={indexes[rel]['n_rows']} "
            f"tids={len(indexes[rel]['trace_ids'])} iids={len(indexes[rel]['inst_ids'])} "
            f"bad_schema={indexes[rel]['bad_schema']} ({time.time()-ts:.1f}s)",
            flush=True,
        )

    matrix: dict[str, dict[str, Any]] = {}
    any_exact_leak = 0
    for tr in TRAIN_FILES:
        matrix[tr] = {}
        for ev in EVAL_FILES:
            ov = compare_indexes(indexes[tr], indexes[ev])
            matrix[tr][ev] = ov
            leak_count = (
                ov["trace_id_overlap"]
                + ov["run_key_overlap"]
                + ov["instance_id_overlap"]
                + ov["repo_overlap"]
                + ov["prefix_sha_overlap"]
                + ov["prompt_head512_overlap"]
            )
            if leak_count:
                any_exact_leak += leak_count
            print(
                f"  {tr} x {ev}: tid={ov['trace_id_overlap']} rk={ov['run_key_overlap']} "
                f"iid={ov['instance_id_overlap']} repo={ov['repo_overlap']} "
                f"pfx_sha={ov['prefix_sha_overlap']} prompt512={ov['prompt_head512_overlap']}",
                flush=True,
            )

    ab_disjoint = compare_indexes(indexes["train/mix_A.jsonl"], indexes["train/mix_B.jsonl"])
    print(
        f"[G8] disjointness mix_A x mix_B: tid={ab_disjoint['trace_id_overlap']} "
        f"iid={ab_disjoint['instance_id_overlap']} pfx_sha={ab_disjoint['prefix_sha_overlap']} "
        f"prompt512={ab_disjoint['prompt_head512_overlap']}",
        flush=True,
    )

    sample100 = sample_100_rows([STAGE_DATASET / r for r in TRAIN_FILES], seed=42)
    print(
        f"[G8] 100-row random audit: scanned={sample100['total_train_rows_scanned']} "
        f"sampled={sample100['sampled']} schema_issues={sample100['schema_issues']} "
        f"unique_sources={len(sample100['source_distribution'])}",
        flush=True,
    )

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "elapsed_s": round(time.time() - t0, 2),
        "planted_leak_self_test": planted,
        "any_exact_train_eval_leak": any_exact_leak,
        "splits": {
            k: {
                "n_rows": v["n_rows"],
                "bad_schema": v["bad_schema"],
                "unique_trace_ids": len(v["trace_ids"]),
                "unique_instance_ids": len(v["inst_ids"]),
                "unique_prefix_shas": len(v["prefix_shas"]),
                "unique_prompt_shas": len(v["prompt_shas"]),
                "sources": v["sources"],
            }
            for k, v in indexes.items()
        },
        "train_vs_eval_matrix": matrix,
        "mix_A_vs_mix_B_disjointness": ab_disjoint,
    }
    total_bad_schema = sum(v["bad_schema"] for v in indexes.values()) + int(sample100["schema_issues"])
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    OUT_100.write_text(json.dumps(sample100, indent=2), encoding="utf-8")
    print(f"[G8] WROTE {OUT_JSON} & {OUT_100} ({time.time()-t0:.1f}s)", flush=True)
    if any_exact_leak > 0 or total_bad_schema > 0:
        print(
            f"[G8] FAIL: exact_leaks={any_exact_leak} schema_errors={total_bad_schema}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
