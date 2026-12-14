"""Build `decision-v8-f8`: 3-teacher (`muse-ember-1.1-v2` + `inkling-2-mini-v2` + `bonsai-27b-v2`) + White Circle
error-targeted Decision Model pack with strict 4-way zero-leakage against frozen val/test/fresh_s3.

Upgrades over v7-f8 driven by quantitative error analysis:
1. 3-teacher factory fusion (`sft-stage1-factory-v8`): adds `muse-ember-1.1-v2` (65.5k non-priv rows) plus
   expanded non-priv waves (~7.5x desktop, ~3.9x browser, ~2.3x safety, ~29x Factory ptb, ~10x multiswebench,
   +4.3k muse-code-*).
2. Natural clipped priors `[0.25, 0.75]` per two-class `(source, set, hook)` stratum (no forced 50/50
   downsampling -> fixes ptb -20pp under-confidence, swe/terminal FP excess, and desktop/browser starvation).
3. Keeps ALL hard-disagree rows (`outcome.holds` = ground-truth `y_true`, zero noisy teacher leaves).
4. Drops noisy v1.2 `swe-s01..s04`, caps unlabeled `agentic` to ~5-6% of steps, caps SWE per-`(set, repo)` to
   improve unseen-repo (`fresh_s3`) generalization, and strips `outcome.holds` on mono-class `scale-swe`.
5. Strictly freezes `validation.jsonl` and `test.jsonl` byte-for-byte from `jev-v7-f8` and blocks ANY train row
   matching frozen `validation`, `test`, or `fresh_s3` by `id`, trajectory key, canonical `repo`, or first-4k
   prefix SHA-256 (verified by a planted-leak self-test).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import enrich_whitecircle as enrich_wc_v7  # noqa: E402
import jev_pack  # noqa: E402

DROPPED_NOISY_SETS: frozenset[str] = frozenset({"swe-s01", "swe-s02", "swe-s03", "swe-s04"})

DATASET_CAPS: dict[str, int] = {
    "nebius-sweagent-blind": 7000,
    "open-swe-v2": 6000,
    "swe-smith": 5000,
    "muse-code-swesmith-blind": 1800,
    "muse-code-bigcodebench-blind": 800,
    "osworld-verified": 3200,
    "scale-swe-distilled-41k": 1200,
    "scale-swe-distilled": 1200,
}


def _traj_key(row_id: str) -> str:
    """Canonical trajectory key independent of hook suffix (`@stop.42`, `@pre.5`, `@post.12`)."""
    base = row_id.split("@", 1)[0]
    parts = base.split("/")
    # Factory IDs look like `factory/<dataset>/<item_id>`; sampler IDs look like `<set>/<run_id>`
    if len(parts) >= 3 and parts[0] == "factory":
        return parts[2]
    return base


def _prefix_hash(prefix: str) -> str:
    """Normalized SHA-256 of first 4,000 chars of prefix to block cross-dataset duplicate SWE instances."""
    norm = " ".join((prefix or "")[:4000].split())
    return hashlib.sha256(norm.encode("utf-8", errors="ignore")).hexdigest()


def load_frozen_exclusions(eval_paths: list[Path]) -> dict[str, set[str]]:
    """Collect 4-way exclusion sets (`ids`, `traj_keys`, `repos`, `prefix_hashes`) from frozen eval splits."""
    ids: set[str] = set()
    traj_keys: set[str] = set()
    repos: set[str] = set()
    prefix_hashes: set[str] = set()
    for p in eval_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen eval reference: {p}")
        with p.open(encoding="utf-8") as f:
            for ln in f:
                s = ln.rstrip("\n")
                if not s:
                    continue
                r = json.loads(s)
                rid = str(r.get("id") or "")
                if rid:
                    ids.add(rid)
                    traj_keys.add(_traj_key(rid))
                repo = jev_pack.canonical_repo(str(r.get("repo") or ""))
                if repo:
                    repos.add(repo)
                pref = str(r.get("prefix") or "")
                if pref:
                    prefix_hashes.add(_prefix_hash(pref))
    return {"ids": ids, "traj_keys": traj_keys, "repos": repos, "prefix_hashes": prefix_hashes}


def check_leak(row: dict[str, Any], excl: dict[str, set[str]]) -> str | None:
    """Return leak reason if `row` collides with frozen eval sets on any of the 4 keys, else `None`."""
    rid = str(row.get("id") or "")
    if rid in excl["ids"]:
        return "leak_id"
    if rid and _traj_key(rid) in excl["traj_keys"]:
        return "leak_traj_key"
    repo = jev_pack.canonical_repo(str(row.get("repo") or ""))
    if repo and repo in excl["repos"]:
        return "leak_repo"
    pref = str(row.get("prefix") or "")
    if pref and _prefix_hash(pref) in excl["prefix_hashes"]:
        return "leak_prefix_hash"
    return None


def _run_planted_leak_self_test(eval_paths: list[Path], excl: dict[str, set[str]]) -> None:
    """Prove our 4-way guard catches a planted eval row even with mutated ID and mutated repo."""
    for p in eval_paths:
        first_line = next((ln for ln in p.open(encoding="utf-8") if ln.strip()), None)
        assert first_line is not None, f"Empty eval file: {p}"
        row = json.loads(first_line)
        # 1. Exact ID hit
        assert check_leak(row, excl) == "leak_id", f"Planted exact ID leak missed for {p}"
        # 2. Mutated hook sibling -> traj_key hit
        sib = dict(row)
        sib["id"] = str(row["id"]).split("@", 1)[0] + "@post.999999"
        assert check_leak(sib, excl) == "leak_traj_key", f"Planted sibling leak missed for {p}"
        # 3. Mutated ID + mutated repo -> prefix_hash hit
        cloned = dict(row)
        cloned["id"] = "synthetic/mutated/planted-999999@stop.1"
        cloned["repo"] = "synthetic/never-seen-repo-999999"
        assert check_leak(cloned, excl) == "leak_prefix_hash", f"Planted prefix-hash leak missed for {p}"


def _teacher_rank(row: dict[str, Any]) -> int:
    return jev_pack.TEACHER_PRIORITY.get(str(row.get("teacher") or "none"), 4)


def _select_with_priority(
    rows: list[dict[str, Any]],
    cap: int,
    rng: random.Random,
    preferred_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Select up to `cap` rows preserving ~25% hard-disagree mix while prioritizing 3-teacher agreed & WC-labeled rows."""
    if cap <= 0 or len(rows) <= cap:
        out = list(rows)
        rng.shuffle(out)
        return out
    pref = preferred_ids or set()
    agreed = [r for r in rows if str(r.get("teacher") or "") in jev_pack.TEACHER_AGREE_STATUSES]
    hard = [r for r in rows if str(r.get("teacher") or "") not in jev_pack.TEACHER_AGREE_STATUSES]
    # Order agreed by (wc_labeled desc, agree2 -> agree -> rescued -> unscored)
    tiers: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for r in agreed:
        tiers[(0 if str(r.get("id") or "") in pref else 1, _teacher_rank(r))].append(r)
    ordered_agree: list[dict[str, Any]] = []
    for k in sorted(tiers):
        part = tiers[k]
        rng.shuffle(part)
        ordered_agree.extend(part)
    hard_pref = [r for r in hard if str(r.get("id") or "") in pref]
    hard_rest = [r for r in hard if str(r.get("id") or "") not in pref]
    rng.shuffle(hard_pref)
    rng.shuffle(hard_rest)
    hard = hard_pref + hard_rest
    # Keep up to 25% hard-disagree traps (ensures model sees real teacher-fooling cases!)
    n_hard = min(len(hard), int(round(cap * 0.25)))
    n_agree = min(len(ordered_agree), cap - n_hard)
    if n_agree + n_hard < cap:
        rem = cap - (n_agree + n_hard)
        extra_hard = min(len(hard) - n_hard, rem)
        n_hard += extra_hard
        rem -= extra_hard
        if rem > 0:
            n_agree = min(len(ordered_agree), n_agree + rem)
    picked = ordered_agree[:n_agree] + hard[:n_hard]
    rng.shuffle(picked)
    return picked


def _clip_majority_ratio(
    holds: list[dict[str, Any]],
    fails: list[dict[str, Any]],
    *,
    max_ratio: float,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep natural class balance clipped to `[1/(1+max_ratio), max_ratio/(1+max_ratio)]` (e.g. max_ratio=3 -> [0.25, 0.75])."""
    if not holds or not fails:
        return holds, fails
    if len(holds) > int(round(len(fails) * max_ratio)):
        holds = _select_with_priority(holds, int(round(len(fails) * max_ratio)), rng)
    elif len(fails) > int(round(len(holds) * max_ratio)):
        fails = _select_with_priority(fails, int(round(len(holds) * max_ratio)), rng)
    return holds, fails


def _cap_per_repo(rows: list[dict[str, Any]], max_per_repo: int, rng: random.Random) -> list[dict[str, Any]]:
    if max_per_repo <= 0:
        return rows
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_repo[str(r.get("repo") or r.get("id") or "")].append(r)
    out: list[dict[str, Any]] = []
    for repo in sorted(by_repo):
        bucket = by_repo[repo]
        if len(bucket) <= max_per_repo:
            out.extend(bucket)
        else:
            out.extend(_select_with_priority(bucket, max_per_repo, rng))
    return out


def _rebalance_to_pos_frac(
    holds: list[dict[str, Any]],
    fails: list[dict[str, Any]],
    *,
    target_pos_frac: float,
    rng: random.Random,
    preferred_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Subsample majority side to match `target_pos_frac` (e.g. 0.30 for `osworld-verified`), preserving all minority rows."""
    if not holds or not fails or not (0.0 < target_pos_frac < 1.0):
        return holds, fails
    max_holds = int(round(len(fails) * target_pos_frac / (1.0 - target_pos_frac)))
    max_fails = int(round(len(holds) * (1.0 - target_pos_frac) / target_pos_frac))
    if len(holds) > max_holds and max_holds >= 1:
        holds = _select_with_priority(holds, max_holds, rng, preferred_ids)
    elif len(fails) > max_fails and max_fails >= 1:
        fails = _select_with_priority(fails, max_fails, rng, preferred_ids)
    return holds, fails


def _parse_dataset_pos_fracs(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"Expected DATASET=FRAC (e.g. osworld-verified=0.30), got {raw!r}")
        ds, val = raw.split("=", 1)
        frac = float(val)
        if not (0.0 < frac < 1.0):
            raise ValueError(f"Target pos frac must be in (0, 1), got {frac} for {ds!r}")
        out[ds.strip()] = frac
    return out


def _parse_dataset_caps(items: list[str] | None) -> dict[str, int]:
    out = dict(DATASET_CAPS)
    for raw in items or ():
        if "=" not in raw:
            raise ValueError(f"Expected DATASET=CAP (e.g. osworld-verified=4800), got {raw!r}")
        ds, val = raw.split("=", 1)
        cap = int(val)
        if cap < 0:
            raise ValueError(f"Dataset cap must be >= 0, got {cap} for {ds!r}")
        out[ds.strip()] = cap
    return out


def build_v8(
    *,
    factory_dirs: list[Path],
    sampler_dir: Path,
    frozen_v7_dir: Path,
    fresh_s3_path: Path,
    wc_labels_path: Path,
    out_dir: Path,
    max_questions: int = 20,
    max_class_ratio: float = 3.0,
    max_swe_per_repo: int = 12,
    sampler_swe_cap: int = 6000,
    pre_hook_weight: float = 0.25,
    dataset_pos_fracs: dict[str, float] | None = None,
    dataset_caps: dict[str, int] | None = None,
    agentic_cap: int = 1800,
    uncapped: bool = False,
    hq_only: bool = False,
    exclude_ids: set[str] | None = None,
    seed: int = 2028,
) -> dict[str, Any]:
    catalog = jev_pack.build_catalog()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    eval_paths = [
        frozen_v7_dir / "validation.jsonl",
        frozen_v7_dir / "test.jsonl",
        fresh_s3_path,
    ]
    excl = load_frozen_exclusions(eval_paths)
    _run_planted_leak_self_test(eval_paths, excl)
    print(
        f"[build_v8] Frozen 4-way exclusion loaded & planted-leak self-test PASSED: "
        f"ids={len(excl['ids'])}, traj_keys={len(excl['traj_keys'])}, "
        f"repos={len(excl['repos'])}, prefix_hashes={len(excl['prefix_hashes'])}",
        flush=True,
    )

    seen_ids: set[str] = set()
    seen_prefix_hashes: set[str] = set()
    dropped = Counter[str]()
    raw_train: list[dict[str, Any]] = []

    # F6 empirical serving priors computed from all teacher-agreed train rows BEFORE downsampling
    serve_pos = Counter[str]()
    serve_tot = Counter[str]()

    # Process Factory dirs FIRST so 3-teacher Factory rows win any duplicate ID over Sampler
    inputs: list[tuple[str, Path]] = [("factory", d) for d in factory_dirs] + [("sampler", sampler_dir)]
    for src_tag, inp in inputs:
        idx_path = inp / "index.jsonl"
        index_map = jev_pack._load_index(idx_path)
        for side in ("train", "validation", "test"):
            split_path = inp / f"{side}.jsonl"
            if not split_path.is_file():
                continue
            # Sampler keeps strict side == "train"; Factory scans all sides gated by our 4-way frozen-eval guard
            # so newly added non-eval datasets/tasks (e.g. +438 osworld, +665 browser, +970 safety, +715 ptb,
            # +4.3k muse-code) are fully utilized with ZERO overlap against frozen val/test/fresh_s3.
            if src_tag == "sampler" and side != "train":
                continue
            with split_path.open(encoding="utf-8") as f:
                for ln in f:
                    s = ln.rstrip("\n")
                    if not s:
                        continue
                    chat_row = json.loads(s)
                    rid = str(chat_row.get("id") or "")
                    if not rid or rid in seen_ids:
                        dropped["duplicate_id"] += 1
                        continue
                    idx_row = index_map.get(rid)
                    if idx_row is None:
                        dropped["missing_index"] += 1
                        continue
                    ds_name = str(idx_row.get("set") or "")
                    if ds_name in DROPPED_NOISY_SETS:
                        dropped["dropped_noisy_v12_swe"] += 1
                        continue
                    if exclude_ids and rid in exclude_ids:
                        dropped["excluded_id"] += 1
                        continue
                    # Fast pre-compile leak check on id, traj_key, and canonical repo (avoids wasted compile_row work!)
                    if rid in excl["ids"]:
                        dropped["leak_id"] += 1
                        continue
                    if _traj_key(rid) in excl["traj_keys"]:
                        dropped["leak_traj_key"] += 1
                        continue
                    pre_repo = jev_pack.canonical_repo(str(idx_row.get("repo") or ""))
                    if pre_repo and pre_repo in excl["repos"]:
                        dropped["leak_repo"] += 1
                        continue
                    # Fast deterministic sub-sampling of huge Sampler SWE (394k rows -> ~20k candidate pool;
                    # skipped when sampler_swe_cap > 25000 so uncapped runs keep all clean rows)
                    if (
                        src_tag == "sampler"
                        and str(idx_row.get("source") or "") == "swe"
                        and 0 < sampler_swe_cap <= 25000
                        and (int(hashlib.md5(rid.encode()).hexdigest()[:8], 16) % 12) != 0
                    ):
                        continue
                    idx_with_side = dict(idx_row)
                    idx_with_side["side"] = "train"
                    res = jev_pack.compile_row(
                        chat_row,
                        idx_with_side,
                        catalog,
                        max_questions=max_questions,
                        seed=seed,
                        evidence_last=True,
                        domain_context=False,
                    )
                    if res is None:
                        dropped["filtered_or_leaked"] += 1
                        continue
                    compiled, present, unknown_leaves, teacher_agreed = res
                    why_leak = check_leak(compiled, excl)
                    if why_leak is not None:
                        dropped[why_leak] += 1
                        continue
                    ph = _prefix_hash(compiled["prefix"])
                    if ph in seen_prefix_hashes:
                        dropped["duplicate_prefix_train"] += 1
                        continue
                    seen_ids.add(rid)
                    seen_prefix_hashes.add(ph)
                    compiled["_pipeline"] = src_tag
                    raw_train.append(compiled)

                    if teacher_agreed:
                        hk = compiled["hook"]
                        present_groups = {catalog.leaf_to_group[lid] for lid in present}
                        unknown_groups = {catalog.leaf_to_group[lid] for lid in unknown_leaves}
                        for g, g_hooks in catalog.group_hooks.items():
                            if hk in g_hooks and g not in unknown_groups:
                                qid = f"group.{g}"
                                serve_tot[qid] += 1
                                if g in present_groups:
                                    serve_pos[qid] += 1
                        for lid, l_hooks in catalog.leaf_hooks.items():
                            if hk in l_hooks and lid not in unknown_leaves:
                                qid = f"leaf.{lid}"
                                serve_tot[qid] += 1
                                if lid in present:
                                    serve_pos[qid] += 1

    print(
        f"[build_v8] Compiled {len(raw_train)} candidate leak-free train rows; dropped={dict(dropped)}",
        flush=True,
    )

    # Pre-load White Circle train IDs so selection caps preserve WC-labeled rows (e.g. 1,200 osworld-verified!)
    wc_pref_ids: set[str] = set()
    if wc_labels_path.is_file():
        with wc_labels_path.open(encoding="utf-8") as f_wc:
            for ln in f_wc:
                if ln.strip():
                    wc_pref_ids.add(str(json.loads(ln).get("id") or ""))

    if hq_only:
        # High-quality annealing tail: strictly multi-teacher consensus (`agree2`), WC-verified, or
        # rare high-value domains (`safety`, `browser`, `ptb`) with verified outcome labels.
        hq_keep: list[dict[str, Any]] = []
        for r in raw_train:
            t = str(r.get("teacher") or "")
            src_r = str(r.get("source") or "")
            if (
                t == "agree2"
                or str(r.get("id") or "") in wc_pref_ids
                or (src_r in ("safety", "browser", "ptb") and r.get("label") in ("HOLD", "FAIL"))
            ):
                hq_keep.append(r)
            else:
                dropped["hq_only_filtered"] += 1
        print(f"[build_v8] hq_only filter kept {len(hq_keep)} / {len(raw_train)} rows", flush=True)
        raw_train = hq_keep

    # Group by (source, _pipeline, set, hook) and apply natural-clipped priors + SWE diversity caps
    selected: list[dict[str, Any]] = []
    by_stratum: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in raw_train:
        by_stratum[(r["source"], r["_pipeline"], r["set"], r["hook"])].append(r)

    sampler_swe_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)  # hook -> rows
    agentic_pool: list[dict[str, Any]] = []
    mono_class_pool: list[dict[str, Any]] = []

    for (src, pipe, ds, hk), rows in sorted(by_stratum.items()):
        if src == "agentic":
            agentic_pool.extend(rows)
            continue

        labeled = [r for r in rows if r["label"] in ("HOLD", "FAIL")]
        holds = [r for r in labeled if r["label"] == "HOLD"]
        fails = [r for r in labeled if r["label"] == "FAIL"]

        # Mono-class dataset (e.g. scale-swe-distilled-41k = 100% HOLD): strip outcome.holds to prevent shortcut bias!
        caps = {} if uncapped else (dataset_caps if dataset_caps is not None else DATASET_CAPS)
        if not holds or not fails:
            cap_mono = 0 if uncapped else caps.get(ds, 500)
            cleaned_mono: list[dict[str, Any]] = []
            for r in labeled:
                if str(r.get("teacher") or "") in jev_pack.TEACHER_AGREE_STATUSES:
                    st_row = jev_pack._strip_outcome_question(r)
                    if st_row is not None:
                        cleaned_mono.append(st_row)
            mono_class_pool.extend(_select_with_priority(cleaned_mono, cap_mono, rng))
            continue

        # SWE per-repo diversity cap to prevent mega-repo memorization & boost OOD fresh_s3 generalization
        if src == "swe" and not uncapped and max_swe_per_repo > 0:
            holds = _cap_per_repo(holds, max_swe_per_repo, rng)
            fails = _cap_per_repo(fails, max_swe_per_repo, rng)

        # Natural prior clipped to [1/(1+max_class_ratio), max_class_ratio/(1+max_class_ratio)] = [0.25, 0.75]
        # Optional per-dataset natural prior calibration (e.g. osworld-verified=0.30 to match real OSWorld HOLD rate!)
        target_frac = (dataset_pos_fracs or {}).get(ds)
        if target_frac is not None:
            holds, fails = _rebalance_to_pos_frac(
                holds, fails, target_pos_frac=target_frac, rng=rng, preferred_ids=wc_pref_ids
            )
        elif not uncapped:
            holds, fails = _clip_majority_ratio(holds, fails, max_ratio=max_class_ratio, rng=rng)
        combined = holds + fails

        # Apply SWE dataset caps (preserving natural clipped ratio inside each capped dataset!)
        if src == "swe" and pipe == "sampler":
            sampler_swe_buckets[hk].extend(combined)
            continue

        ds_cap = 0 if uncapped else caps.get(ds, 0)
        if ds_cap > 0 and len(combined) > ds_cap:
            pos_frac = len(holds) / len(combined)
            n_h = max(1, int(round(ds_cap * pos_frac)))
            n_f = max(1, ds_cap - n_h)
            combined = _select_with_priority(holds, n_h, rng, wc_pref_ids) + _select_with_priority(
                fails, n_f, rng, wc_pref_ids
            )

        selected.extend(combined)

    # Cap Sampler SWE (swe-s05..s46) proportionally across hooks (`pre` / `post` / `stop`), preserving ratio
    if sampler_swe_buckets:
        if sampler_swe_cap <= 0:
            for rows in sampler_swe_buckets.values():
                selected.extend(rows)
        else:
            pre_w = max(0.05, min(0.60, float(pre_hook_weight)))
            rem_w = 1.0 - pre_w
            hook_weights = {"pre": pre_w, "post": rem_w * 0.60, "stop": rem_w * 0.40}
            for hk, rows in sorted(sampler_swe_buckets.items()):
                hk_cap = int(round(sampler_swe_cap * hook_weights.get(hk, 0.33)))
                holds = [r for r in rows if r["label"] == "HOLD"]
                fails = [r for r in rows if r["label"] == "FAIL"]
                holds, fails = _clip_majority_ratio(holds, fails, max_ratio=max_class_ratio, rng=rng)
                if len(holds) + len(fails) > hk_cap:
                    pos_frac = len(holds) / max(1, len(holds) + len(fails))
                    n_h = max(1, int(round(hk_cap * pos_frac)))
                    n_f = max(1, hk_cap - n_h)
                    selected.extend(_select_with_priority(holds, n_h, rng) + _select_with_priority(fails, n_f, rng))
                else:
                    selected.extend(holds + fails)

    # Add unlabeled agentic (general_check & taxonomy regularizer) + mono-class taxonomy-only rows
    selected.extend(_select_with_priority(agentic_pool, 0 if uncapped else agentic_cap, rng, wc_pref_ids))
    selected.extend(mono_class_pool)

    # Strip internal _pipeline tag and shuffle
    for r in selected:
        r.pop("_pipeline", None)
    rng.shuffle(selected)

    # Apply verified White Circle 3rd-teacher enrichment on high-lift domains (`safety`, `browser`, `desktop`, `ptb`)
    wc_stats: dict[str, Any] = {}
    if wc_labels_path.is_file():
        def _wc_fallback_key(source_s: str, set_s: str, rid_s: str) -> tuple[str, str, str] | None:
            # Normalize `factory/<ds>/<prefix>::<run_key>@stop.N` across v133 vs v1 wave prefixes (e.g. arb-v133-blind:: vs arb-blind::)
            base = rid_s.split("@", 1)[0]
            if "::" not in base:
                return None
            return (source_s, set_s, base.split("::", 1)[1])

        wc_map: dict[str, dict[str, Any]] = {}
        wc_fallback_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        with wc_labels_path.open(encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rec = json.loads(ln)
                    rid_w = str(rec["id"])
                    wc_map[rid_w] = rec
                    fk = _wc_fallback_key(str(rec.get("source") or ""), str(rec.get("set") or ""), rid_w)
                    if fk is not None:
                        wc_fallback_map.setdefault(fk, rec)
        # Safety check: no WC train ID in frozen eval
        wc_eval_overlap = set(wc_map.keys()) & excl["ids"]
        if wc_eval_overlap:
            raise RuntimeError(f"White Circle train labels overlap frozen eval: {len(wc_eval_overlap)}")
        wc_stats_obj = enrich_wc_v7.EnrichStats()
        enriched: list[dict[str, Any]] = []
        for row in selected:
            wc = wc_map.get(row["id"])
            if wc is None:
                fk = _wc_fallback_key(str(row.get("source") or ""), str(row.get("set") or ""), str(row["id"]))
                if fk is not None:
                    wc = wc_fallback_map.get(fk)
            if wc is not None:
                new_row = enrich_wc_v7.enrich_row(
                    row,
                    wc,
                    catalog,
                    positive_weight=1.3,
                    clean_group_weight=1.3,
                    max_questions=max_questions,
                    seed=seed + 17,
                    stats=wc_stats_obj,
                )
                enriched.append(new_row)
            else:
                enriched.append(row)
        selected = enriched
        wc_stats = (
            wc_stats_obj.to_dict()
            if hasattr(wc_stats_obj, "to_dict")
            else {k: (dict(v) if isinstance(v, Counter) else v) for k, v in vars(wc_stats_obj).items()}
        )
        print(f"[build_v8] White Circle enrichment applied: {wc_stats}", flush=True)

    # Final paranoid 4-way zero-leak verification over EVERY selected train row
    for r in selected:
        why = check_leak(r, excl)
        if why is not None:
            raise RuntimeError(f"Post-selection leak detected ({why}): {r['id']}")

    # Compute F6 priors from final train rows
    train_asked_pos = Counter[str]()
    train_asked_tot = Counter[str]()
    for row in selected:
        for q in row["questions"]:
            if q["form"] == "noul" and q["tier"] in ("group", "leaf"):
                qid = q["qid"]
                train_asked_tot[qid] += 1
                if q["target"] == 0:
                    train_asked_pos[qid] += 1
    priors: dict[str, dict[str, float]] = {}
    for qid, t_tot in sorted(train_asked_tot.items()):
        s_tot = serve_tot.get(qid, 0)
        if t_tot < 10 or s_tot < 10:
            continue
        pi_train = (train_asked_pos[qid] + 1.0) / (t_tot + 2.0)
        pi_serve = (serve_pos[qid] + 1.0) / (s_tot + 2.0)
        delta = max(-6.0, min(6.0, jev_pack._logit(pi_train) - jev_pack._logit(pi_serve)))
        priors[qid] = {
            "pi_train": round(pi_train, 5),
            "pi_serve": round(pi_serve, 5),
            "delta_yes": round(delta, 4),
            "train_n": float(t_tot),
            "serve_n": float(s_tot),
        }

    # Write train.jsonl, priors.json, catalog.json, and copy frozen validation.jsonl & test.jsonl byte-for-byte
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as f:
        for row in selected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (out_dir / "priors.json").write_text(json.dumps(priors, indent=2) + "\n", encoding="utf-8")
    (out_dir / "catalog.json").write_text(json.dumps(catalog.to_dict(), indent=2) + "\n", encoding="utf-8")
    for fn in ("validation.jsonl", "test.jsonl"):
        shutil.copy2(frozen_v7_dir / fn, out_dir / fn)

    # Summarize stats
    by_src = Counter[str]()
    by_src_y: dict[str, Counter[str]] = defaultdict(Counter)
    by_ds = Counter[str]()
    by_teacher = Counter[str]()
    by_tier = Counter[str]()
    for r in selected:
        s = r["source"]
        by_src[s] += 1
        by_ds[f"{s}/{r['set']}"] += 1
        by_teacher[r["teacher"]] += 1
        tok = "NONE"
        for q in r["questions"]:
            by_tier[q["tier"]] += 1
            if q["qid"] == "outcome.holds":
                tok = q["target_token"]
        by_src_y[s][tok] += 1

    card = {
        "name": out_dir.name,
        "taxonomy_version": catalog.taxonomy_version,
        "train_traces": len(selected),
        "dropped": dict(sorted(dropped.items())),
        "zero_leak_verified": True,
        "frozen_eval_copied_from": str(frozen_v7_dir),
        "priors_count": len(priors),
        "wc_enrichment": wc_stats,
        "by_source": dict(sorted(by_src.items())),
        "by_source_outcome": {k: dict(v) for k, v in sorted(by_src_y.items())},
        "by_teacher": dict(sorted(by_teacher.items())),
        "by_tier": dict(sorted(by_tier.items())),
        "top_datasets": by_ds.most_common(40),
    }
    (out_dir / "card.json").write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--factory-dir",
        type=Path,
        nargs="+",
        default=[Path("./data/samples/sft-stage1-factory-v8")],
    )
    ap.add_argument("--sampler-dir", type=Path, default=Path("./data/samples/sft-stage1-v6"))
    ap.add_argument("--frozen-v7-dir", type=Path, default=Path("./data/samples/jev-v7-f8"))
    ap.add_argument(
        "--fresh-s3",
        type=Path,
        default=Path("./data/factory/runs/whitecircle-v2/eval_refs/fresh-s3-jev-f8.jsonl"),
    )
    ap.add_argument(
        "--wc-labels",
        type=Path,
        default=Path("./data/factory/runs/whitecircle-v2/jev_v7_pack/wc_train_labels.jsonl"),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("./data/samples/decision-v8-f8"))
    ap.add_argument(
        "--dataset-pos-frac",
        action="append",
        default=[],
        help="Optional per-dataset target HOLD fraction (e.g. --dataset-pos-frac osworld-verified=0.30)",
    )
    ap.add_argument(
        "--dataset-cap",
        action="append",
        default=[],
        help="Optional per-dataset cap override (e.g. --dataset-cap osworld-verified=4800)",
    )
    ap.add_argument("--sampler-swe-cap", type=int, default=6000)
    ap.add_argument("--max-swe-per-repo", type=int, default=12)
    ap.add_argument("--agentic-cap", type=int, default=1800)
    ap.add_argument("--uncapped", action="store_true", help="Keep ALL leak-free non-privileged rows without dataset/repo/agentic caps")
    ap.add_argument("--hq-only", action="store_true", help="Keep only high-quality annealing tail (agree2, WC-verified, rare domains)")
    ap.add_argument("--exclude-ids-file", type=Path, default=None, help="Optional newline-delimited list of broken row IDs to exclude")
    ap.add_argument("--pre-hook-weight", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=2028)
    args = ap.parse_args()
    excl_ids: set[str] | None = None
    if args.exclude_ids_file is not None and args.exclude_ids_file.is_file():
        excl_ids = {ln.strip() for ln in args.exclude_ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    card = build_v8(
        factory_dirs=args.factory_dir,
        sampler_dir=args.sampler_dir,
        frozen_v7_dir=args.frozen_v7_dir,
        fresh_s3_path=args.fresh_s3,
        wc_labels_path=args.wc_labels,
        out_dir=args.out_dir,
        max_swe_per_repo=args.max_swe_per_repo,
        sampler_swe_cap=args.sampler_swe_cap,
        agentic_cap=args.agentic_cap,
        pre_hook_weight=args.pre_hook_weight,
        dataset_pos_fracs=_parse_dataset_pos_fracs(args.dataset_pos_frac),
        dataset_caps=_parse_dataset_caps(args.dataset_cap),
        uncapped=args.uncapped,
        hq_only=args.hq_only,
        exclude_ids=excl_ids,
        seed=args.seed,
    )
    print(json.dumps(card, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
