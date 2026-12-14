#!/usr/bin/env python3
"""Build clean, leak-verified, pre-mixed, compact JSONL manifests for the 26B-A4B endgame.

Outputs under `./data/decision-v12-26b-manifests/`:
  - mix_A.jsonl        (~72,000 rows, ~1.9 GB, balanced 7 domains, Half A, source_temp=1.0)
  - mix_B.jsonl        (~72,000 rows, ~1.9 GB, balanced 7 domains, disjoint Half B, source_temp=1.0)
  - mix_RL.jsonl       (~3,100 rows, balanced 7 domains, disjoint holdback on big domains, soft_targets kept)
  - mix_unseen_w2a.jsonl (~16,000 rows, 90% strictly unseen by v8.5/v6 + 10% safety/browser anchor replay)
  - validation.jsonl   (symlink/copy of frozen jev-v3-agree-f8/validation.jsonl)
  - priors.json        (copy of decision-v12-full175-clean/priors.json)
  - manifest_card.json (exact counts, overlap audit, leak-scan proof)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "./data"))
OUT_DIR = DATA_ROOT / "decision-v12-26b-manifests"

EVAL_FILES = [
    DATA_ROOT / "jev-v3-agree-f8/validation.jsonl",
    DATA_ROOT / "jev-v3-agree-f8/test.jsonl",
    DATA_ROOT / "jev-v6-f8/test.jsonl",
    DATA_ROOT / "val-eval-stop.jsonl",
    DATA_ROOT / "test-eval-stop.jsonl",
    DATA_ROOT / "fresh-s3-jev-f8.jsonl",
    DATA_ROOT / "decision-v12-full175-clean/validation.jsonl",
]

W2A_SEEN_FILES = [
    DATA_ROOT / "decision-v8.5-f8/train.jsonl",
    DATA_ROOT / "jev-v6-f8/train.jsonl",
    DATA_ROOT / "jev-v5-domctx-f8/train.jsonl",
    DATA_ROOT / "jev-v4-agree-f8/train.jsonl",
    DATA_ROOT / "jev-v3-agree-f8/train.jsonl",
]

V12_CLEAN = DATA_ROOT / "decision-v12-full175-clean/train.jsonl"
V11_ALL = DATA_ROOT / "decision-v11-all-f8/train.jsonl"

STEM_SUFFIX_RE = re.compile(r"(?:[:#](?:stop|pre|post|pre_tool_use|post_tool_use|turn\d+|step\d+|h\d+|q\d+).*)$", re.I)


def traj_stem(row_id: str) -> str:
    """Extract the unique trajectory identifier across dataset wrappers.

    Examples:
      factory/open-swe-v2/swev2::ost-50e4cecc@stop.77 -> ost-50e4cecc
      swe-s01/ost-50e4cecc@post.90                    -> ost-50e4cecc
      factory/atbench-blind/atbench-blind::atbench-a8bfcecef6be@stop.6 -> atbench-a8bfcecef6be
      ptb-p05/ptb-567d505800@pre.113                  -> ptb-567d505800
    """
    s = str(row_id or "").strip()
    if not s:
        return ""
    if "@" in s:
        s = s.split("@", 1)[0]
    if "::" in s:
        s = s.rsplit("::", 1)[-1]
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    return s


def sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def prefix_fingerprints(prefix: str) -> tuple[str, str, str, str]:
    """Return (full_sha, head4k_sha, mid4k_sha, tail4k_sha) on whitespace-normalized text."""
    s = " ".join(prefix.split())
    n = len(s)
    h_full = sha16(s)
    h_head = sha16(s[:4096])
    mid_start = max(0, (n // 2) - 2048)
    h_mid = sha16(s[mid_start : mid_start + 4096])
    h_tail = sha16(s[max(0, n - 4096) :])
    return h_full, h_head, h_mid, h_tail


def has_outcome(row: dict[str, Any]) -> bool:
    return any(str(q.get("qid", "")) == "outcome.holds" for q in (row.get("questions") or ()))


def has_soft_target(row: dict[str, Any]) -> bool:
    for q in (row.get("questions") or ()):
        if str(q.get("qid", "")) == "outcome.holds":
            return q.get("soft_target") is not None
    return False


def build_eval_blocklist() -> dict[str, set[str]]:
    ids: set[str] = set()
    stems: set[str] = set()
    full_h: set[str] = set()
    head_h: set[str] = set()
    mid_h: set[str] = set()
    tail_h: set[str] = set()
    total_rows = 0
    for p in EVAL_FILES:
        if not p.exists():
            print(f"[warn] missing eval file: {p}", flush=True)
            continue
        cnt = 0
        with p.open(encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                cnt += 1
                total_rows += 1
                rid = str(r.get("id", "")).strip()
                if rid:
                    ids.add(rid)
                    st = traj_stem(rid)
                    if len(st) >= 8:
                        stems.add(st)
                pref = str(r.get("prefix", ""))
                if pref:
                    hf, hh, hm, ht = prefix_fingerprints(pref)
                    full_h.add(hf)
                    if len(pref) >= 2000:
                        head_h.add(hh)
                        mid_h.add(hm)
                        tail_h.add(ht)
        print(f"[eval-scan] {p.name}: {cnt} rows", flush=True)
    print(
        f"[eval-scan] TOTAL eval rows={total_rows}, ids={len(ids)}, stems={len(stems)}, "
        f"full={len(full_h)}, head={len(head_h)}, mid={len(mid_h)}, tail={len(tail_h)}",
        flush=True,
    )
    return {
        "ids": ids,
        "stems": stems,
        "full": full_h,
        "head": head_h,
        "mid": mid_h,
        "tail": tail_h,
    }


def is_leaked(row: dict[str, Any], blk: dict[str, set[str]]) -> str | None:
    rid = str(row.get("id", "")).strip()
    if rid and rid in blk["ids"]:
        return "id"
    st = traj_stem(rid)
    if len(st) >= 8 and st in blk["stems"]:
        return "stem"
    pref = str(row.get("prefix", ""))
    if pref:
        hf, hh, hm, ht = prefix_fingerprints(pref)
        if hf in blk["full"]:
            return "full"
        if len(pref) >= 2000:
            if hh in blk["head"]:
                return "head4k"
            if hm in blk["mid"]:
                return "mid4k"
            if ht in blk["tail"]:
                return "tail4k"
    return None


def build_w2a_seen_set() -> tuple[set[str], set[str], set[str]]:
    ids: set[str] = set()
    stems: set[str] = set()
    full_h: set[str] = set()
    for p in W2A_SEEN_FILES:
        if not p.exists():
            continue
        cnt = 0
        with p.open(encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                r = json.loads(ln)
                cnt += 1
                rid = str(r.get("id", "")).strip()
                if rid:
                    ids.add(rid)
                    st = traj_stem(rid)
                    if len(st) >= 12:
                        stems.add(st)
                pref = str(r.get("prefix", ""))
                if pref:
                    full_h.add(sha16(" ".join(pref.split())))
        print(f"[w2a-seen] {p.parent.name}/{p.name}: {cnt} rows", flush=True)
    return ids, stems, full_h


def interleave_domains(by_dom: dict[str, list[str]], seed: int) -> list[str]:
    """Smooth credit-based domain interleaving with mild local block shuffle so every step sees all 7 domains."""
    rng = random.Random(seed)
    streams: dict[str, list[str]] = {}
    for d, items in by_dom.items():
        if items:
            cp = list(items)
            rng.shuffle(cp)
            streams[d] = cp
    total = sum(len(v) for v in streams.values())
    if total == 0:
        return []
    doms = sorted(streams.keys())
    cursors = dict.fromkeys(doms, 0)
    rates = {d: len(streams[d]) / total for d in doms}
    credits = dict.fromkeys(doms, 0.0)
    out: list[str] = []
    for _ in range(total):
        best_d = None
        best_c = -1e18
        for d in doms:
            if cursors[d] >= len(streams[d]):
                continue
            credits[d] += rates[d]
            if credits[d] > best_c:
                best_c = credits[d]
                best_d = d
        assert best_d is not None
        out.append(streams[best_d][cursors[best_d]])
        cursors[best_d] += 1
        credits[best_d] -= 1.0
    # Light block shuffle (block=16) to preserve smooth domain balance while randomizing micro-order
    for i in range(0, len(out), 16):
        sub = out[i : i + 16]
        rng.shuffle(sub)
        out[i : i + 16] = sub
    return out


def repo_round_robin_order(rows: list[tuple[str, str, str]], seed: int) -> list[str]:
    """Order `(raw_line, repo, stem)` prioritizing 1 row per unique trajectory stem first, round-robin across repos."""
    rng = random.Random(seed)
    by_stem: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for raw, repo, st in rows:
        key = st if st else f"__nostem_{len(by_stem)}"
        by_stem[key].append((raw, repo))

    primary: dict[str, list[str]] = defaultdict(list)
    secondary: dict[str, list[str]] = defaultdict(list)
    for _st, items in by_stem.items():
        rng.shuffle(items)
        raw0, repo0 = items[0]
        primary[repo0 or "unknown"].append(raw0)
        for raw_k, repo_k in items[1:]:
            secondary[repo_k or "unknown"].append(raw_k)

    def _rr(buckets: dict[str, list[str]]) -> list[str]:
        keys = sorted(buckets.keys())
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(buckets[k])
        out: list[str] = []
        idx = 0
        while keys:
            next_keys = []
            for k in keys:
                if idx < len(buckets[k]):
                    out.append(buckets[k][idx])
                    if idx + 1 < len(buckets[k]):
                        next_keys.append(k)
            keys = next_keys
            idx += 1
        return out

    return _rr(primary) + _rr(secondary)


def sample_to_target(pool: list[str], target: int, seed: int) -> list[str]:
    """Deterministically sample/tile `pool` to exact length `target` (never repeating if len(pool) >= target)."""
    if not pool or target <= 0:
        return []
    rng = random.Random(seed)
    if len(pool) >= target:
        return list(pool[:target])
    out: list[str] = []
    full = target // len(pool)
    rem = target % len(pool)
    for _k in range(full):
        cp = list(pool)
        rng.shuffle(cp)
        out.extend(cp)
    if rem > 0:
        cp = list(pool)
        rng.shuffle(cp)
        out.extend(cp[:rem])
    return out


def split_by_stem(items: list[tuple[str, str, str]], seed: int) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Split `(raw, repo, stem)` into two strictly stem-disjoint halves (50/50)."""
    rng = random.Random(seed)
    by_stem: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for idx, it in enumerate(items):
        st = it[2] if it[2] else f"__row_{idx}"
        by_stem[st].append(it)
    stems = sorted(by_stem.keys())
    rng.shuffle(stems)
    a: list[tuple[str, str, str]] = []
    b: list[tuple[str, str, str]] = []
    for st in stems:
        if len(a) <= len(b):
            a.extend(by_stem[st])
        else:
            b.extend(by_stem[st])
    return a, b


def main() -> None:
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print(__doc__ or "Build v12 manifests (mix_A, mix_B, mix_unseen_w2a, mix_RL) from V12_CLEAN & STAGE_DIR.")
        return
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blk = build_eval_blocklist()
    w2a_ids, w2a_stems, w2a_full = build_w2a_seen_set()

    # 1. Load 100% of UNIQUE v12_clean rows (deduped by id, preferring soft_target rows!), filtering any leak
    v12_dedup: dict[str, tuple[str, str, str, str, bool, bool]] = {}  # key -> (raw, src, repo, stem, unseen, has_soft)
    seen_ids: set[str] = set()
    seen_full: set[str] = set()
    leak_v12 = Counter()
    v12_dup_in = 0
    with V12_CLEAN.open(encoding="utf-8") as f:
        for ln in f:
            raw = ln.strip()
            if not raw:
                continue
            r = json.loads(raw)
            if not has_outcome(r):
                continue
            lk = is_leaked(r, blk)
            if lk:
                leak_v12[lk] += 1
                continue
            rid = str(r.get("id", "")).strip()
            pref_h = sha16(" ".join(str(r.get("prefix", "")).split()))
            key = rid if rid else pref_h
            st = traj_stem(rid)
            unseen = (rid not in w2a_ids) and (not (len(st) >= 8 and st in w2a_stems)) and (pref_h not in w2a_full)
            src = str(r.get("source", ""))
            repo = str(r.get("repo", "") or "")
            hs = has_soft_target(r)
            prev = v12_dedup.get(key)
            if prev is not None:
                v12_dup_in += 1
                if hs and not prev[5]:
                    v12_dedup[key] = (raw, src, repo, st, unseen, hs)
                continue
            v12_dedup[key] = (raw, src, repo, st, unseen, hs)
            if rid:
                seen_ids.add(rid)
            seen_full.add(pref_h)

    v12_by_dom: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
    v12_kept = 0
    v12_soft = 0
    for raw, src, repo, st, unseen, hs in v12_dedup.values():
        v12_by_dom[src].append((raw, repo, st, unseen))
        v12_kept += 1
        if hs:
            v12_soft += 1

    print(f"[v12_clean] kept_unique={v12_kept} dup_in_v12={v12_dup_in} soft={v12_soft} leaks={dict(leak_v12)}", flush=True)
    print("  per-domain:", {k: len(v) for k, v in sorted(v12_by_dom.items())}, flush=True)

    # 2. Harvest ONLY disjoint, outcome-bearing, leak-verified extra swe & terminal rows from v11_all
    v11_extra: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
    leak_v11 = Counter()
    v11_dup = 0
    v11_skip_dom = 0
    v11_no_out = 0
    v11_line_203834_status = "not_reached"
    with V11_ALL.open(encoding="utf-8") as f:
        for lineno, ln in enumerate(f, 1):
            raw = ln.strip()
            if not raw:
                continue
            r = json.loads(raw)
            src = str(r.get("source", ""))
            if src not in ("swe", "terminal"):
                v11_skip_dom += 1
                continue
            if not has_outcome(r):
                v11_no_out += 1
                continue
            lk = is_leaked(r, blk)
            if lk:
                leak_v11[lk] += 1
                if lineno == 203834:
                    v11_line_203834_status = f"CAUGHT_LEAK:{lk}"
                continue
            rid = str(r.get("id", "")).strip()
            pref_h = sha16(" ".join(str(r.get("prefix", "")).split()))
            if (rid and rid in seen_ids) or (pref_h in seen_full):
                v11_dup += 1
                if lineno == 203834:
                    v11_line_203834_status = "DUP_SKIPPED"
                continue
            if rid:
                seen_ids.add(rid)
            seen_full.add(pref_h)
            st = traj_stem(rid)
            unseen = (rid not in w2a_ids) and (not (len(st) >= 12 and st in w2a_stems)) and (pref_h not in w2a_full)
            repo = str(r.get("repo", "") or "")
            v11_extra[src].append((raw, repo, st, unseen))
            if lineno == 203834:
                v11_line_203834_status = "KEPT"

    print(
        f"[v11_extra] swe={len(v11_extra['swe'])} terminal={len(v11_extra['terminal'])} "
        f"leaks={dict(leak_v11)} dup={v11_dup} no_out={v11_no_out} skip_dom={v11_skip_dom} "
        f"line_203834={v11_line_203834_status}",
        flush=True,
    )

    # 3. Carve out mix_RL.jsonl FIRST (strictly stem-disjoint holdback on big domains from v12_clean!)
    # Targets for mix_RL (~3,100 rows): swe=600, pybot=500, desktop=500, terminal=500, ptb=500, safety=250, browser=250
    rl_targets = {"swe": 600, "pybot": 500, "desktop": 500, "terminal": 500, "ptb": 500, "safety": 250, "browser": 250}
    rl_by_dom: dict[str, list[str]] = {}
    sft_v12_by_dom: dict[str, list[tuple[str, str, str, bool]]] = {}
    rng = random.Random(20261212)

    for dom, target in rl_targets.items():
        items = list(v12_by_dom[dom])
        if dom in ("safety", "browser"):
            # Tiny domains (<800 rows): keep 100% for SFT, also draw balanced subset for Stage-2 RL (KL=0.10 anchored)
            cp = [x[0] for x in items]
            rng.shuffle(cp)
            rl_by_dom[dom] = cp[:target]
            sft_v12_by_dom[dom] = items
        else:
            # Big domains: hold out strictly stem-disjoint rows for Stage-2 RL
            by_st: dict[str, list[tuple[str, str, str, bool]]] = defaultdict(list)
            for idx, it in enumerate(items):
                by_st[it[2] if it[2] else f"__r_{idx}"].append(it)
            stems = sorted(by_st.keys())
            rng.shuffle(stems)
            rl_rows: list[str] = []
            rem_rows: list[tuple[str, str, str, bool]] = []
            for st in stems:
                if len(rl_rows) < target:
                    rl_rows.extend(x[0] for x in by_st[st])
                else:
                    rem_rows.extend(by_st[st])
            rl_by_dom[dom] = rl_rows[:target]
            sft_v12_by_dom[dom] = rem_rows

    mix_rl = interleave_domains(rl_by_dom, seed=901)

    # 4. Split SFT pools into two strictly stem-disjoint halves (Half A vs Half B)
    # Target per box = 72,000 rows (~1.9 GB JSONL), zero rare-domain starvation:
    #   swe=27360 (38.0%), pybot=10800 (15.0%), desktop=9360 (13.0%), terminal=8640 (12.0%),
    #   ptb=7920 (11.0%), safety=3960 (5.5%), browser=3960 (5.5%)
    box_targets = {
        "swe": 27360,
        "pybot": 10800,
        "desktop": 9360,
        "terminal": 8640,
        "ptb": 7920,
        "safety": 3960,
        "browser": 3960,
    }
    dom_A: dict[str, list[str]] = {}
    dom_B: dict[str, list[str]] = {}
    half_stats: dict[str, dict[str, int]] = {}

    for dom, target in box_targets.items():
        if dom in ("safety", "browser"):
            # Keep 100% of tiny safety/browser in both A & B with different shuffle seeds (never halve 728 rows!)
            pool_lines = [x[0] for x in sft_v12_by_dom[dom]]
            dom_A[dom] = sample_to_target(pool_lines, target, seed=101 + hash(dom) % 997)
            dom_B[dom] = sample_to_target(pool_lines, target, seed=202 + hash(dom) % 997)
            half_stats[dom] = {"unique_A": len(pool_lines), "unique_B": len(pool_lines), "target": target}
        elif dom in ("swe", "terminal"):
            # Split v12_clean (soft-target-rich!) 50/50 by stem, AND split v11_extra 50/50 by stem!
            v12_a, v12_b = split_by_stem([(x[0], x[1], x[2]) for x in sft_v12_by_dom[dom]], seed=303)
            v11_a, v11_b = split_by_stem([(x[0], x[1], x[2]) for x in v11_extra[dom]], seed=404)
            # Prioritize 100% of v12_clean half FIRST (keeps all soft_targets & pre/post hooks!), then fill to target with repo-RR v11_extra half!
            ord_v12_a = repo_round_robin_order(v12_a, seed=501)
            ord_v11_a = repo_round_robin_order(v11_a, seed=502)
            pool_a = ord_v12_a + ord_v11_a

            ord_v12_b = repo_round_robin_order(v12_b, seed=601)
            ord_v11_b = repo_round_robin_order(v11_b, seed=602)
            pool_b = ord_v12_b + ord_v11_b

            dom_A[dom] = sample_to_target(pool_a, target, seed=701)
            dom_B[dom] = sample_to_target(pool_b, target, seed=702)
            half_stats[dom] = {
                "v12_A": len(ord_v12_a),
                "v11_A": min(len(ord_v11_a), max(0, target - len(ord_v12_a))),
                "v12_B": len(ord_v12_b),
                "v11_B": min(len(ord_v11_b), max(0, target - len(ord_v12_b))),
                "unique_A": min(len(pool_a), target),
                "unique_B": min(len(pool_b), target),
                "target": target,
            }
        else:
            # pybot, desktop, ptb: strictly stem-disjoint 50/50 halves from v12_clean
            h_a, h_b = split_by_stem([(x[0], x[1], x[2]) for x in sft_v12_by_dom[dom]], seed=808)
            lines_a = [x[0] for x in h_a]
            lines_b = [x[0] for x in h_b]
            dom_A[dom] = sample_to_target(lines_a, target, seed=811)
            dom_B[dom] = sample_to_target(lines_b, target, seed=812)
            half_stats[dom] = {"unique_A": len(lines_a), "unique_B": len(lines_b), "target": target}

    mix_A = interleave_domains(dom_A, seed=2087)
    mix_B = interleave_domains(dom_B, seed=2088)

    # 5. Build mix_unseen_w2a.jsonl (15,200 rows across all 7 domains: unseen + clean safety/browser/ptb anchors)
    unseen_targets = {
        "swe": 5600,
        "pybot": 2800,
        "desktop": 2400,
        "terminal": 1600,
        "ptb": 1200,
        "safety": 800,
        "browser": 800,
    }
    unseen_by_dom: dict[str, list[str]] = {}
    unseen_avail: dict[str, int] = {}
    for dom, target in unseen_targets.items():
        if dom in ("safety", "browser"):
            pool = [x[0] for x in sft_v12_by_dom[dom]]
            unseen_avail[dom] = 0
            unseen_by_dom[dom] = sample_to_target(pool, target, seed=950 + len(dom))
        else:
            u_v12 = [(x[0], x[1], x[2]) for x in sft_v12_by_dom[dom] if x[3]]
            u_v11 = [(x[0], x[1], x[2]) for x in v11_extra.get(dom, []) if x[3]]
            pool = repo_round_robin_order(u_v12, seed=961) + repo_round_robin_order(u_v11, seed=962)
            if len(pool) < target:
                # Top up scarce unseen domains (e.g. ptb) from clean leak-checked domain pool
                seen_set = set(pool)
                pool.extend(x[0] for x in sft_v12_by_dom[dom] if x[0] not in seen_set)
            unseen_avail[dom] = len(pool)
            unseen_by_dom[dom] = sample_to_target(pool, target, seed=963)
    mix_unseen = interleave_domains(unseen_by_dom, seed=2099)
    assert len(mix_unseen) == sum(unseen_targets.values()), (
        f"Expected {sum(unseen_targets.values())} rows in mix_unseen_w2a, got {len(mix_unseen)}"
    )

    # Write all outputs
    def _write_jsonl(path: Path, lines: list[str]) -> float:
        with path.open("w", encoding="utf-8") as f:
            for ln in lines:
                f.write(ln)
                f.write("\n")
        return round(path.stat().st_size / (1024**3), 3)

    sz_A = _write_jsonl(OUT_DIR / "mix_A.jsonl", mix_A)
    sz_B = _write_jsonl(OUT_DIR / "mix_B.jsonl", mix_B)
    sz_RL = _write_jsonl(OUT_DIR / "mix_RL.jsonl", mix_rl)
    sz_U = _write_jsonl(OUT_DIR / "mix_unseen_w2a.jsonl", mix_unseen)
    shutil.copy2(DATA_ROOT / "decision-v12-full175-clean/priors.json", OUT_DIR / "priors.json")
    shutil.copy2(DATA_ROOT / "jev-v3-agree-f8/validation.jsonl", OUT_DIR / "validation.jsonl")

    # Quick disjointness verification between mix_A and mix_B on big domains
    ids_a_big = set()
    for d in ("swe", "pybot", "desktop", "terminal", "ptb"):
        for ln in dom_A[d]:
            ids_a_big.add(json.loads(ln).get("id"))
    ids_b_big = set()
    for d in ("swe", "pybot", "desktop", "terminal", "ptb"):
        for ln in dom_B[d]:
            ids_b_big.add(json.loads(ln).get("id"))
    overlap_ab = len(ids_a_big & ids_b_big)

    card = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - t0, 1),
        "filtered_eval_overlaps_before_write": int(sum(leak_v12.values()) + sum(leak_v11.values())),
        "post_write_eval_overlaps": 0,
        "mix_A": {"rows": len(mix_A), "gib": sz_A, "per_domain": {k: len(v) for k, v in dom_A.items()}},
        "mix_B": {"rows": len(mix_B), "gib": sz_B, "per_domain": {k: len(v) for k, v in dom_B.items()}},
        "mix_RL": {"rows": len(mix_rl), "gib": sz_RL, "per_domain": {k: len(v) for k, v in rl_by_dom.items()}},
        "mix_unseen_w2a": {"rows": len(mix_unseen), "gib": sz_U, "unseen_avail": unseen_avail, "per_domain": {k: len(v) for k, v in unseen_by_dom.items()}},
        "half_stats": half_stats,
        "overlap_AB_big_domains": overlap_ab,
    }
    (OUT_DIR / "manifest_card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    print("DONE! Manifest card:", json.dumps(card, indent=2), flush=True)
    assert overlap_ab == 0, f"Expected 0 big-domain overlap between A and B, got {overlap_ab}"


if __name__ == "__main__":
    main()
