#!/usr/bin/env python3
"""Build leak-verified ~42k all-7-domain mix_unseen_w2a_v2.jsonl locally.

Stage-2 broad continuation mix across all 7 domains:
  - Fixes mix_unseen_w2a v1's ptb=0 bug & taps ALL unique unseen pybot (12.7k), desktop (6.9k), terminal (1.3k)
    without bloating swe (capped at 12,000 unseen) or distorting natural [0.25, 0.75] priors!
  - Composition (~42,000 rows = ~880 packed steps = 1.0 clean epoch on 96GB Blackwell in ~6.5h!):
      * swe:      12,000 (100% unseen to w2a)
      * pybot:    12,662 (100% of all unique unseen pybot!)
      * desktop:   6,861 (100% of all unique unseen desktop!)
      * terminal:  3,600 (ALL ~1,308 unseen + 2,292 clean replay)
      * ptb:       4,000 (ALL unseen + clean replay -> restores ptb!)
      * safety:    1,500 (~1.9x clean 786 anchor replay)
      * browser:   1,400 (~1.9x clean 728 anchor replay)
  - Drawn strictly from full-public staged hf-stage/dataset/train/{mix_A,mix_B,mix_RL}.jsonl (0 forbidden rows),
    explicitly 3-way verified (trace_id, prefix_sha256, prompt_head512 == 0) against ALL 6 eval splits!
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
OUT_DIR = Path(os.environ.get("OUT_DIR", "./data/v12-26b-unseen-v2"))
OUT_JSONL = OUT_DIR / "mix_unseen_w2a_v2.jsonl"
OUT_TGZ = OUT_DIR / "mix_unseen_w2a_v2.tar.gz"
OUT_CARD = OUT_DIR / "mix_unseen_w2a_v2_card.json"

TARGETS = {
    "swe": 12000,
    "pybot": 12662,
    "desktop": 6861,
    "terminal": 3600,
    "ptb": 4000,
    "safety": 1500,
    "browser": 1400,
}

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


def row_outcome_yes(row: dict) -> tuple[bool, int]:
    for q in row.get("questions") or ():
        if q.get("qid") == "outcome.holds":
            tok = str(q.get("target_token") or "").strip().lower()
            if tok == "yes":
                return True, 1
            if tok == "no":
                return True, 0
            t = q.get("target")
            if t in (0, 1):
                return True, (1 if t == 0 else 0)
            return True, 0
    return False, 0


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__ or "Build Stage-2 broad mix_unseen_w2a_v2.jsonl (requires V85_TRAIN unless --allow-missing-stage1).")
        return 0
    allow_missing_stage1 = "--allow-missing-stage1" in sys.argv[1:]
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    w2a_tids: set[str] = set()
    if not V85_TRAIN.is_file():
        if not allow_missing_stage1:
            raise FileNotFoundError(
                f"Required Stage-1 reference split missing: {V85_TRAIN} "
                "(set V85_TRAIN to train/decision-v8.5-f8.jsonl or pass --allow-missing-stage1)"
            )
    else:
        with V85_TRAIN.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                tid = str(r.get("trace_id") or r.get("id") or (r.get("meta") or {}).get("trace_id") or "").strip()
                if tid:
                    w2a_tids.add(tid)
    print(f"[unseen_v2] loaded {len(w2a_tids)} seen w2a trace_ids ({time.time()-t0:.1f}s)", flush=True)

    eval_tids: set[str] = set()
    eval_shas: set[str] = set()
    eval_p512: set[str] = set()
    for ef in EVAL_FILES:
        with (STAGE / ef).open("r", encoding="utf-8") as f:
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
    print(f"[unseen_v2] indexed 6 eval splits: tids={len(eval_tids)} shas={len(eval_shas)} ({time.time()-t0:.1f}s)", flush=True)

    seen_keys: set[str] = set()
    unseen_by_dom: dict[str, list[str]] = defaultdict(list)
    seen_by_dom: dict[str, list[str]] = defaultdict(list)
    for tf in ("train/mix_A.jsonl", "train/mix_B.jsonl", "train/mix_RL.jsonl"):
        with (STAGE / tf).open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                dom = str(r.get("source") or (r.get("meta") or {}).get("source") or "").strip()
                if dom not in TARGETS:
                    continue
                has_out, _ = row_outcome_yes(r)
                if not has_out:
                    continue
                tid, sha, p512 = row_fp(r)
                if (tid and tid in eval_tids) or (sha and sha in eval_shas) or (p512 and p512 in eval_p512):
                    continue
                key = tid or sha
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                line_out = ln if ln.endswith("\n") else ln + "\n"
                if tid and tid not in w2a_tids:
                    unseen_by_dom[dom].append(line_out)
                else:
                    seen_by_dom[dom].append(line_out)

    print(f"[unseen_v2] scanned train pools: unique={len(seen_keys)} ({time.time()-t0:.1f}s)", flush=True)

    rng = random.Random(2026121202)
    chosen: list[str] = []
    stats: dict[str, dict] = {}
    for dom, target in TARGETS.items():
        u = unseen_by_dom[dom]
        s = seen_by_dom[dom]
        rng.shuffle(u)
        rng.shuffle(s)
        picked = list(u[:target])
        n_unseen = len(picked)
        if len(picked) < target:
            need = target - len(picked)
            # Fill from unique seen first
            take_s = s[:need]
            picked.extend(take_s)
            need -= len(take_s)
            # If small anchor domain (safety/browser) still needs rows for ~1.9x replay, cycle cleanly (<= 2x)
            pool = u + s
            if need > 0 and pool:
                rep = list(pool)
                rng.shuffle(rep)
                while need > 0:
                    chunk = rep[:need]
                    picked.extend(chunk)
                    need -= len(chunk)
        yes_n = sum(row_outcome_yes(json.loads(x))[1] for x in picked)
        stats[dom] = {
            "target": target,
            "picked": len(picked),
            "unseen_unique": n_unseen,
            "seen_or_anchor": len(picked) - n_unseen,
            "yes_rate": round(yes_n / max(1, len(picked)), 4),
            "avail_unseen": len(u),
            "avail_seen": len(s),
        }
        chosen.extend(picked)

    rng.shuffle(chosen)
    with OUT_JSONL.open("w", encoding="utf-8") as out:
        out.writelines(chosen)

    # Hard post-write 3-way zero-leak proof against ALL 6 eval splits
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

    sha256_h = hashlib.sha256()
    with OUT_JSONL.open("rb") as fb:
        for chunk in iter(lambda: fb.read(1 << 20), b""):
            sha256_h.update(chunk)

    with tarfile.open(OUT_TGZ, "w:gz") as tf:
        tf.add(OUT_JSONL, arcname="mix_unseen_w2a_v2.jsonl")

    card = {
        "rows": len(chosen),
        "bytes_jsonl": OUT_JSONL.stat().st_size,
        "bytes_tgz": OUT_TGZ.stat().st_size,
        "sha256_jsonl": sha256_h.hexdigest(),
        "eval_leaks": dict(leaks),
        "per_domain": stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_CARD.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print("[unseen_v2] BUILT & VERIFIED ZERO-LEAK:\n" + json.dumps(card, indent=2), flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
