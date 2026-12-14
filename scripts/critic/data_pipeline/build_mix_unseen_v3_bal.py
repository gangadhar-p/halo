#!/usr/bin/env python3
"""Build leak-verified ~32k balanced all-7-domain mix_unseen_w2a_v3_bal.jsonl locally.

Balanced Stage-3 continuation mix over mix_unseen_w2a_v2.jsonl:
  - Caps noisy pybot at 5,000 (~17% instead of 30.1%) so swe/terminal/ptb aren't starved.
  - Calibrates desktop yes_rate -> ~0.38 (fixes v2's 0.598 yes_rate & +0.0249 desktop Brier spike!).
  - Prioritizes ALL available ptb stop-hook rows first (fixes unseen_soup's -0.289pp ptb stop bleed!).
  - Keeps swe=12,000, terminal=3,600, ptb=4,000, safety=1,500, browser=1,400 (~30,500 rows total).
  - Strictly drawn from full-public hf-stage/dataset/train/{mix_A,mix_B,mix_RL}.jsonl with 3-way
    zero-leak verification (trace_id, prefix_sha256, prompt_head512 == 0) against ALL 6 eval splits.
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
OUT_DIR = Path(os.environ.get("OUT_DIR", "./data/v12-26b-unseen-v3-bal"))
OUT_JSONL = OUT_DIR / "mix_unseen_w2a_v3_bal.jsonl"
OUT_TGZ = OUT_DIR / "mix_unseen_w2a_v3_bal.tar.gz"
OUT_CARD = OUT_DIR / "mix_unseen_w2a_v3_bal_card.json"

TARGETS = {
    "swe": 12000,
    "pybot": 5000,
    "desktop": 4500,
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


def row_hook(row: dict) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return str(row.get("hook") or meta.get("hook") or "stop").strip().lower()


def main() -> int:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__ or "Build Stage-3 balanced mix_unseen_w2a_v3_bal.jsonl (requires V85_TRAIN unless --allow-missing-stage1).")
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
    print(f"[v3_bal] loaded {len(w2a_tids)} seen w2a trace_ids ({time.time()-t0:.1f}s)", flush=True)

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
    print(f"[v3_bal] indexed 6 eval splits: tids={len(eval_tids)} shas={len(eval_shas)} ({time.time()-t0:.1f}s)", flush=True)

    seen_keys: set[str] = set()
    # Store tuples: (line_out, is_unseen, y, hook)
    by_dom: dict[str, list[tuple[str, bool, int, str]]] = defaultdict(list)
    for tf in ("train/mix_A.jsonl", "train/mix_B.jsonl", "train/mix_RL.jsonl"):
        with (STAGE / tf).open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                dom = str(r.get("source") or (r.get("meta") or {}).get("source") or "").strip()
                if dom not in TARGETS:
                    continue
                has_out, y = row_outcome_yes(r)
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
                is_unseen = bool(tid and tid not in w2a_tids)
                by_dom[dom].append((line_out, is_unseen, y, row_hook(r)))

    print(f"[v3_bal] scanned unique clean train rows={len(seen_keys)} ({time.time()-t0:.1f}s)", flush=True)

    rng = random.Random(2026121203)
    chosen: list[str] = []
    stats: dict[str, dict] = {}
    for dom, target in TARGETS.items():
        items = by_dom[dom]
        unseen = [x for x in items if x[1]]
        seen = [x for x in items if not x[1]]
        rng.shuffle(unseen)
        rng.shuffle(seen)

        picked_tuples: list[tuple[str, bool, int, str]] = []
        if dom == "desktop":
            # Calibrate desktop yes_rate -> ~0.38 by taking ALL unique no rows first (unseen then seen),
            # then adding yes rows (unseen then seen) up to target_yes = round(n_no * 0.38 / 0.62).
            u_no = [x for x in unseen if x[2] == 0]
            s_no = [x for x in seen if x[2] == 0]
            u_yes = [x for x in unseen if x[2] == 1]
            s_yes = [x for x in seen if x[2] == 1]
            no_pool = u_no + s_no
            yes_pool = u_yes + s_yes
            n_no = min(len(no_pool), int(round(target * 0.62)))
            n_yes = min(len(yes_pool), int(round(n_no * 0.38 / 0.62)))
            picked_tuples = no_pool[:n_no] + yes_pool[:n_yes]
        elif dom == "ptb":
            # Prioritize ALL ptb stop-hook rows first (unseen then seen) to cure stop-hook under-calibration!
            u_stop = [x for x in unseen if x[3] == "stop"]
            s_stop = [x for x in seen if x[3] == "stop"]
            u_other = [x for x in unseen if x[3] != "stop"]
            s_other = [x for x in seen if x[3] != "stop"]
            ordered = u_stop + s_stop + u_other + s_other
            picked_tuples = ordered[:target]
        else:
            picked_tuples = list(unseen[:target])
            if len(picked_tuples) < target:
                need = target - len(picked_tuples)
                take_s = seen[:need]
                picked_tuples.extend(take_s)
                need -= len(take_s)
                pool = unseen + seen
                if need > 0 and pool:
                    rep = list(pool)
                    rng.shuffle(rep)
                    while need > 0:
                        chunk = rep[:need]
                        picked_tuples.extend(chunk)
                        need -= len(chunk)

        n_unseen = sum(1 for x in picked_tuples if x[1])
        yes_n = sum(x[2] for x in picked_tuples)
        stop_n = sum(1 for x in picked_tuples if x[3] == "stop")
        stats[dom] = {
            "target": target,
            "picked": len(picked_tuples),
            "unseen_unique": n_unseen,
            "seen_or_anchor": len(picked_tuples) - n_unseen,
            "yes_rate": round(yes_n / max(1, len(picked_tuples)), 4),
            "stop_frac": round(stop_n / max(1, len(picked_tuples)), 4),
            "avail_unseen": len(unseen),
            "avail_seen": len(seen),
        }
        chosen.extend(x[0] for x in picked_tuples)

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
        tf.add(OUT_JSONL, arcname="mix_unseen_w2a_v3_bal.jsonl")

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
    print("[v3_bal] BUILT & VERIFIED ZERO-LEAK:\n" + json.dumps(card, indent=2), flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
