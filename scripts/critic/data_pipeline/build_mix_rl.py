#!/usr/bin/env python3
"""Build leak-verified 7-domain mix_RL.jsonl locally.

Balanced 7-domain RL/GRPO mix with unseen-first prioritization:
  - `mix_RL.jsonl` only had 3,100 rows (~1.1 epochs by step 100, memorized by w2a_svd_679: train out_auc 0.89-0.97).
  - `mix_unseen_w2a` had ZERO `ptb` rows (dropping ptb -1.2pp in 100 steps).
  - `mix_RL_v2.jsonl` builds 16,000 deduplicated outcome-bearing rows across ALL 7 domains (including 2,000 `ptb`!),
    drawn strictly from the already full-public staged `mix_A.jsonl` + `mix_B.jsonl` + `mix_RL.jsonl`, prioritizing
    rows UNSEEN by `w2a_svd_679` (not in `decision-v8.5-f8/train.jsonl`) first, stratified across outcome Yes/No,
    and explicitly verified against ALL 6 eval splits (`trace_id`, `prefix_sha256`, `prompt_head512` == 0).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

STAGE = Path(os.environ.get("DATASET_DIR", "./data/hf-dataset"))
V85_TRAIN = Path(os.environ.get("V85_TRAIN", "./data/hf-dataset/train/decision-v8.5-f8.jsonl"))
OUT_DIR = Path(os.environ.get("OUT_DIR", "./data/v12-26b-rlv2"))
OUT_JSONL = OUT_DIR / "mix_RL_v2.jsonl"
OUT_TGZ = OUT_DIR / "mix_RL_v2.tar.gz"
OUT_CARD = OUT_DIR / "mix_RL_v2_card.json"

TARGETS = {
    "swe": 4500,
    "pybot": 3000,
    "desktop": 2500,
    "terminal": 2500,
    "ptb": 2000,
    "safety": 786,
    "browser": 714,
}  # Total = 16,000 rows (~430 packed steps = 1 epoch -> 180 steps = 0.42 epochs!)

EVAL_FILES = [
    "eval/validation.jsonl",
    "eval/test512_v3.jsonl",
    "eval/test512_v6.jsonl",
    "eval/val_stop1024.jsonl",
    "eval/test_stop1024.jsonl",
    "eval/fresh_s3.jsonl",
]

WS_RE = re.compile(r"\s+")


def norm(s: str) -> str:
    return WS_RE.sub(" ", s.strip().lower())


def row_fp(row: dict) -> tuple[str, str, str]:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    tid = str(row.get("trace_id") or row.get("id") or meta.get("trace_id") or "").strip()
    pfx = str(row.get("prefix") or row.get("text") or "")
    npfx = norm(pfx)
    sha = hashlib.sha256(npfx.encode("utf-8", errors="ignore")).hexdigest() if npfx else ""
    p512 = npfx[:512] if len(npfx) >= 80 else ""
    return tid, sha, p512


def row_outcome(row: dict) -> tuple[bool, int]:
    for q in row.get("questions") or ():
        if q.get("qid") == "outcome.holds":
            tok = str(q.get("target_token") or q.get("answer") or "").strip().lower()
            if tok in ("yes", "1", "true"):
                return True, 1
            if tok in ("no", "0", "false"):
                return True, 0
            t = q.get("target")
            if t in (0, 1):
                return True, (1 if t == 0 else 0)
            targets = q.get("targets")
            if isinstance(targets, list) and targets:
                return True, (1 if 0 in targets else 0)
            # Check soft target if present
            st = q.get("soft_target")
            if isinstance(st, dict) and "Yes" in st:
                return True, (1 if float(st["Yes"]) >= 0.5 else 0)
            return True, 0
    return False, 0


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__ or "Build experimental 16,000-row mix_RL_v2.jsonl (use env STAGE_DIR, V85_TRAIN, V12_SRC, OUT_DIR).")
        return 0
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load w2a (decision-v8.5-f8/train.jsonl) trace_ids if present locally so we prioritize UNSEEN rows first!
    w2a_tids: set[str] = set()
    for p in (
        V85_TRAIN,
        Path(os.environ.get("V85_TRAIN", "./data/hf-dataset/train/decision-v8.5-f8.jsonl")),
        Path(os.environ.get("V3_TRAIN", "./data/jev-v3-agree-f8/train.jsonl")),
    ):
        if p.is_file():
            with p.open("r", encoding="utf-8") as f:
                for ln in f:
                    if not ln.strip():
                        continue
                    r = json.loads(ln)
                    tid = str(r.get("trace_id") or r.get("id") or (r.get("meta") or {}).get("trace_id") or "").strip()
                    if tid:
                        w2a_tids.add(tid)
            print(f"[mix_RL_v2] loaded {len(w2a_tids)} seen trace_ids from {p}", flush=True)
            break

    # 2. Index ALL 6 eval splits for strict 3-way zero-overlap guard (tid, prefix_sha, prompt512)
    eval_tids: set[str] = set()
    eval_shas: set[str] = set()
    eval_p512: set[str] = set()
    for ef in EVAL_FILES:
        p = STAGE / ef
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                tid, sha, p512 = row_fp(json.loads(ln))
                if tid:
                    eval_tids.add(tid)
                if sha:
                    eval_shas.add(sha)
                if p512:
                    eval_p512.add(p512)
    print(f"[mix_RL_v2] indexed 6 eval splits: tids={len(eval_tids)} shas={len(eval_shas)} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Scan staged train/mix_A, train/mix_B, train/mix_RL — deduplicate by tid & sha, split into unseen vs seen per domain
    seen_keys: set[str] = set()
    # bucket[(domain, is_unseen, y)] -> list[raw_line]
    buckets: dict[tuple[str, bool, int], list[str]] = defaultdict(list)
    skipped_eval = 0
    for tf in ("train/mix_A.jsonl", "train/mix_B.jsonl", "train/mix_RL.jsonl"):
        p = STAGE / tf
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                dom = str(r.get("source") or (r.get("meta") or {}).get("source") or "").strip()
                if dom not in TARGETS:
                    continue
                has_out, y = row_outcome(r)
                if not has_out:
                    continue
                tid, sha, p512 = row_fp(r)
                if (tid and tid in eval_tids) or (sha and sha in eval_shas) or (p512 and p512 in eval_p512):
                    skipped_eval += 1
                    continue
                key = tid or sha
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                is_unseen = (tid not in w2a_tids) if (w2a_tids and tid) else True
                buckets[(dom, is_unseen, y)].append(ln if ln.endswith("\n") else ln + "\n")

    print(f"[mix_RL_v2] scanned train pools: unique={len(seen_keys)} skipped_eval={skipped_eval} ({time.time()-t0:.1f}s)", flush=True)

    # 4. Sample target per domain: prioritize UNSEEN rows first (stratified ~50/50 Yes/No as available), top up from seen if needed
    rng = random.Random(20261212)
    chosen: list[str] = []
    stats: dict[str, dict] = {}
    for dom, target in TARGETS.items():
        u1 = buckets[(dom, True, 1)]
        u0 = buckets[(dom, True, 0)]
        s1 = buckets[(dom, False, 1)]
        s0 = buckets[(dom, False, 0)]
        for lst in (u1, u0, s1, s0):
            rng.shuffle(lst)

        picked: list[str] = []
        # Take balanced unseen first
        half = target // 2
        p_u1 = u1[:half]
        p_u0 = u0[: target - len(p_u1)]
        picked.extend(p_u1)
        picked.extend(p_u0)
        # If one side of unseen was short, take extra from the other unseen side
        if len(picked) < target:
            rem_u = u1[len(p_u1) :] + u0[len(p_u0) :]
            rng.shuffle(rem_u)
            take = rem_u[: target - len(picked)]
            picked.extend(take)
        n_unseen = len(picked)
        # If unseen total < target (e.g. ptb, safety, browser), fill balanced from seen train
        if len(picked) < target:
            need = target - len(picked)
            p_s1 = s1[: need // 2]
            p_s0 = s0[: need - len(p_s1)]
            picked.extend(p_s1)
            picked.extend(p_s0)
            if len(picked) < target:
                rem_s = s1[len(p_s1) :] + s0[len(p_s0) :]
                rng.shuffle(rem_s)
                picked.extend(rem_s[: target - len(picked)])

        # Compute exact pos_rate on picked
        pos = sum(row_outcome(json.loads(x))[1] for x in picked)
        stats[dom] = {
            "target": target,
            "picked": len(picked),
            "unseen": n_unseen,
            "seen_replay": len(picked) - n_unseen,
            "pos_rate": round(pos / max(1, len(picked)), 4),
            "avail_unseen": len(u1) + len(u0),
            "avail_seen": len(s1) + len(s0),
        }
        chosen.extend(picked)

    rng.shuffle(chosen)
    with OUT_JSONL.open("w", encoding="utf-8") as out:
        out.writelines(chosen)

    # 5. Final hard post-write leak verification across ALL 6 eval splits
    leaks = Counter()
    for ln in chosen:
        tid, sha, p512 = row_fp(json.loads(ln))
        if tid and tid in eval_tids:
            leaks["tid"] += 1
        if sha and sha in eval_shas:
            leaks["sha"] += 1
        if p512 and p512 in eval_p512:
            leaks["p512"] += 1
    assert sum(leaks.values()) == 0, f"LEAK DETECTED: {leaks}"

    with tarfile.open(OUT_TGZ, "w:gz") as tf:
        tf.add(OUT_JSONL, arcname="mix_RL_v2.jsonl")

    card = {
        "rows": len(chosen),
        "bytes_jsonl": OUT_JSONL.stat().st_size,
        "bytes_tgz": OUT_TGZ.stat().st_size,
        "eval_leaks": dict(leaks),
        "per_domain": stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_CARD.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print("[mix_RL_v2] BUILT & VERIFIED ZERO-LEAK:\n" + json.dumps(card, indent=2), flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
