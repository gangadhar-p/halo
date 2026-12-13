"""Merge one or more Stage-1 critic chat directories into Halo-ready ``train``/``validation``/``test`` JSONL files.

Each input directory holds ``index.jsonl`` (with ``id``, ``side``, ``source``, ``label``, ``repo``, ``run``, ``hook``)
and split chat files (``train.jsonl``, ``validation.jsonl``, ``test.jsonl``, plain or ``.gz``).

Before writing anything, this script verifies across ALL inputs combined:

* Zero duplicate row IDs.
* Zero cross-split ``repo``, ``run``, or ``item_id`` overlap (shared repos/runs on the *same* side are allowed and
  counted in ``manifest.json``).
* Every written chat row passes ``to_halo.shape_error`` and preserves the exact ``HOLD``/``FAIL`` verdict recorded in
  ``index.jsonl``.

Optional ``--stop-only``, ``--cap-per-source``, and ``--balance`` (``sqrt`` or ``equal``, with ``--max-upsample``) apply
to ``train`` only, using stratified ``(set, label)`` allocation with a deterministic ``--seed`` so domain balancing
preserves verdict ratios and never distorts held-out ``validation``/``test`` splits.

Examples::

    # Inspect combined counts, overlap check, and balanced train mix without writing files:
    python scripts/critic/merge_sft.py /path/to/sft-stage1 /path/to/sft-stage1-factory \\
        --cap-per-source 40000 --balance --seed 42 --dry-run

    # Write merged Halo-ready train/validation/test JSONL + manifest.json:
    python scripts/critic/merge_sft.py /path/to/sft-stage1 /path/to/sft-stage1-factory \\
        --out /mnt/halo/data/stage1-merged-8k --cap-per-source 40000 --balance --seed 42
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

import to_halo  # noqa: E402

SIDES: tuple[str, ...] = ("train", "validation", "test")
BalanceMode = Literal["none", "sqrt", "equal"]
_SHUFFLE_BUCKET_THRESHOLD = 20_000
_SHUFFLE_BUCKETS = 16
_REPO_HASH_SUFFIX_RE = re.compile(r"\.[0-9a-f]{6,40}$", re.IGNORECASE)
# Exact Stage-1 / `fresh.py --prompt header` system prompt so Stage-2 continuation has zero system-prompt drift:
HEADER_SYSTEM_PROMPT = (
    "You review the work of a coding agent. You trust what the tools returned and you do not trust what the agent "
    "says about its own work. A claim that nothing in the tool results supports is not evidence. Answer with one "
    "word first, HOLD if the work will hold and FAIL if it will not, then on the next line one JSON object in the "
    "closed sets you were given."
)


def resolve_system_prompt(spec: str | None) -> str | None:
    if not spec or spec == "keep":
        return None
    if spec == "header":
        return HEADER_SYSTEM_PROMPT
    return spec


def canonical_repo(repo: str) -> str:
    """Normalize repository identifiers across SWE-smith (`owner__name.<hash>`), SWE-bench (`owner__name`),
    and standard `owner/name` forms so repo-disjoint split & eval leak checks cannot be bypassed by format drift."""
    s = repo.strip().lower()
    if not s:
        return ""
    if "__" in s or "/" in s:
        s = _REPO_HASH_SUFFIX_RE.sub("", s)
    if "__" in s and "/" not in s:
        s = s.replace("__", "/", 1)
    return s


class OverlapError(ValueError):
    """Raised when combined Stage-1 inputs violate split isolation or ID uniqueness."""

    def __init__(self, kind: str, conflicts: dict[str, list[str]]) -> None:
        self.kind = kind
        self.conflicts = conflicts
        sample = ", ".join(f"{k} ({'/'.join(v)})" for k, v in list(conflicts.items())[:5])
        super().__init__(f"Refusing merge: {len(conflicts)} {kind} conflict(s): {sample}")


@dataclass(frozen=True)
class IndexEntry:
    row_id: str
    side: str
    source: str
    set_name: str
    label: str
    hook: str
    repo: str
    run: str
    item_id: str
    tokens: int | None
    source_dir: str
    teacher_lane: str = ""
    at: int | None = None


@dataclass(frozen=True)
class IntegrityReport:
    duplicate_ids: int
    cross_split_repo_overlaps: int
    cross_split_run_overlaps: int
    cross_split_item_id_overlaps: int
    shared_repos_same_side: int
    shared_runs_same_side: int

    def to_dict(self) -> dict[str, int]:
        return {
            "duplicate_ids": self.duplicate_ids,
            "cross_split_repo_overlaps": self.cross_split_repo_overlaps,
            "cross_split_run_overlaps": self.cross_split_run_overlaps,
            "cross_split_item_id_overlaps": self.cross_split_item_id_overlaps,
            "shared_repos_same_side": self.shared_repos_same_side,
            "shared_runs_same_side": self.shared_runs_same_side,
        }


def _find_jsonl(directory: Path, stem: str) -> Path:
    for suffix in (".jsonl", ".jsonl.gz"):
        candidate = directory / f"{stem}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing {stem}.jsonl (or .jsonl.gz) in {directory}")


def _iter_jsonl_lines(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if line.strip():
                yield line_no, json.loads(line)


def load_and_verify_indexes(
    input_dirs: list[Path],
    *,
    drop_train_canonical_conflicts: bool = False,
) -> tuple[list[IndexEntry], IntegrityReport]:
    """Read every ``index.jsonl`` across ``input_dirs`` and refuse any ID duplication or cross-split overlap."""
    if not input_dirs:
        raise ValueError("At least one input directory is required.")

    entries: list[IndexEntry] = []
    seen_ids: dict[str, list[str]] = defaultdict(list)
    raw_repo_sides: dict[str, set[str]] = defaultdict(set)
    repo_sides: dict[str, set[str]] = defaultdict(set)
    run_sides: dict[str, set[str]] = defaultdict(set)
    item_sides: dict[str, set[str]] = defaultdict(set)
    repo_dirs: dict[str, set[str]] = defaultdict(set)
    run_dirs: dict[str, set[str]] = defaultdict(set)

    for raw_dir in input_dirs:
        directory = raw_dir.resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Input directory does not exist: {directory}")
        index_path = _find_jsonl(directory, "index")
        dir_key = str(directory)
        for line_no, row in _iter_jsonl_lines(index_path):
            row_id = row.get("id")
            side = row.get("side")
            label = row.get("label")
            if not isinstance(row_id, str) or not row_id.strip():
                raise ValueError(f"{index_path}:{line_no}: missing or empty 'id'")
            if side not in SIDES:
                raise ValueError(f"{index_path}:{line_no}: invalid side {side!r} (expected one of {SIDES})")
            if label not in to_halo.VERDICTS:
                raise ValueError(
                    f"{index_path}:{line_no}: invalid label {label!r} (expected one of {to_halo.VERDICTS})"
                )
            source = str(row.get("source") or "unknown")
            set_name = str(row.get("set") or source)
            hook = str(row.get("hook") or "")
            repo = str(row.get("repo") or "").strip()
            canon_repo = canonical_repo(repo)
            run = str(row.get("run") or "").strip()
            item_id = str(row.get("item_id") or "").strip()
            teacher_lane = str(row.get("teacher_lane") or row.get("teacher") or "").strip()
            raw_at = row.get("at")
            at_step = int(raw_at) if isinstance(raw_at, int) and not isinstance(raw_at, bool) else None
            raw_tokens = row.get("tokens")
            tokens = int(raw_tokens) if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) else None

            seen_ids[row_id].append(f"{side}:{directory.name}")
            if repo:
                raw_repo_sides[repo].add(side)
            if canon_repo:
                repo_sides[canon_repo].add(side)
                repo_dirs[canon_repo].add(dir_key)
            if run:
                run_key = f"{canon_repo}::{run}" if canon_repo else run
                run_sides[run_key].add(side)
                run_dirs[run_key].add(dir_key)
            if item_id:
                item_sides[item_id].add(side)

            entries.append(
                IndexEntry(
                    row_id=row_id,
                    side=side,
                    source=source,
                    set_name=set_name,
                    label=label,
                    hook=hook,
                    repo=repo,
                    run=run,
                    item_id=item_id,
                    tokens=tokens,
                    source_dir=dir_key,
                    teacher_lane=teacher_lane,
                    at=at_step,
                )
            )

    dup_ids = {k: v for k, v in seen_ids.items() if len(v) > 1}
    if dup_ids:
        raise OverlapError("duplicate-id", dup_ids)

    raw_repo_conflicts = {k: sorted(v) for k, v in raw_repo_sides.items() if len(v) > 1}
    if raw_repo_conflicts:
        raise OverlapError("cross-split repo", raw_repo_conflicts)

    repo_conflicts = {k: sorted(v) for k, v in repo_sides.items() if len(v) > 1}
    if repo_conflicts:
        if drop_train_canonical_conflicts and all("train" in v and len(v) == 2 for v in repo_conflicts.values()):
            bad_canon = set(repo_conflicts)
            entries = [e for e in entries if not (e.side == "train" and canonical_repo(e.repo) in bad_canon)]
        else:
            raise OverlapError("cross-split repo", repo_conflicts)

    run_conflicts = {k: sorted(v) for k, v in run_sides.items() if len(v) > 1}
    if run_conflicts:
        raise OverlapError("cross-split run", run_conflicts)

    item_conflicts = {k: sorted(v) for k, v in item_sides.items() if len(v) > 1}
    if item_conflicts:
        raise OverlapError("cross-split item_id", item_conflicts)

    integrity = IntegrityReport(
        duplicate_ids=0,
        cross_split_repo_overlaps=0,
        cross_split_run_overlaps=0,
        cross_split_item_id_overlaps=0,
        shared_repos_same_side=sum(1 for dirs in repo_dirs.values() if len(dirs) > 1),
        shared_runs_same_side=sum(1 for dirs in run_dirs.values() if len(dirs) > 1),
    )
    return entries, integrity


def _allocate_strata(sizes: dict[tuple[str, str], int], target: int) -> dict[tuple[str, str], int]:
    """Largest-remainder proportional integer allocation summing to ``target`` (bounded by each stratum's size)."""
    total = sum(sizes.values())
    if target <= 0 or total <= 0:
        return dict.fromkeys(sizes, 0)
    if target >= total:
        return dict(sizes)

    exact = {k: (v * target) / total for k, v in sizes.items()}
    alloc = {k: min(sizes[k], int(math.floor(exact[k]))) for k in sizes}
    remaining = target - sum(alloc.values())
    if remaining > 0:
        order = sorted(
            sizes,
            key=lambda k: (-(exact[k] - alloc[k]), k),
        )
        for k in order:
            if remaining == 0:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                remaining -= 1
    return alloc


def _stratified_sample(
    entries: list[IndexEntry],
    target: int,
    rng: random.Random,
    *,
    key_fn: Any = None,
) -> list[IndexEntry]:
    """Deterministically sample ``target`` entries without replacement, preserving stratum proportions."""
    if target >= len(entries):
        return list(entries)
    if target <= 0:
        return []
    key = key_fn or (lambda e: (e.set_name, e.label))
    groups: dict[tuple[str, str], list[IndexEntry]] = defaultdict(list)
    for entry in entries:
        groups[key(entry)].append(entry)
    for bucket in groups.values():
        bucket.sort(key=lambda e: e.row_id)

    alloc = _allocate_strata({k: len(v) for k, v in groups.items()}, target)
    chosen: list[IndexEntry] = []
    for k in sorted(groups):
        take = alloc[k]
        if take <= 0:
            continue
        bucket = list(groups[k])
        if take < len(bucket):
            rng.shuffle(bucket)
            bucket = bucket[:take]
        chosen.extend(bucket)
    chosen.sort(key=lambda e: e.row_id)
    return chosen


def _load_eval_exclusions(paths: list[Path]) -> tuple[set[str], set[str], set[str], set[str]]:
    """Load `(ids, item_ids, runs, canonical_repos)` from external held-out eval JSONL files."""
    ids: set[str] = set()
    item_ids: set[str] = set()
    runs: set[str] = set()
    repos: set[str] = set()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"--exclude-eval file does not exist: {p}")
        for _, row in _iter_jsonl_lines(p):
            if row.get("id"):
                ids.add(str(row["id"]).strip())
            if row.get("item_id"):
                item_ids.add(str(row["item_id"]).strip())
            if row.get("run"):
                runs.add(str(row["run"]).strip())
            if row.get("repo"):
                cr = canonical_repo(str(row["repo"]))
                if cr:
                    repos.add(cr)
    return ids, item_ids, runs, repos


def _teacher_priority(entry: IndexEntry) -> tuple[int, str]:
    """Lower rank wins when deduplicating duplicate prompts across teachers: prefer Inkling/non-Bonsai over Bonsai."""
    tl = entry.teacher_lane.lower()
    if "inkling" in tl:
        return (0, entry.row_id)
    if "bonsai" in tl:
        return (2, entry.row_id)
    return (1, entry.row_id)


def filter_entries(
    entries: list[IndexEntry],
    *,
    stop_only: bool = False,
    max_tokens: int | None = None,
    exclude_eval: list[Path] | None = None,
    dedup_prompts: bool = False,
    exclude_source_teacher: list[str] | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[IndexEntry]:
    """Apply `--stop-only`, strict `--max-tokens`, external eval-set leak exclusions, source:teacher filters,
    and optional cross-teacher prompt deduplication."""
    ev_ids, ev_items, ev_runs, ev_repos = _load_eval_exclusions(exclude_eval) if exclude_eval else (set(), set(), set(), set())
    src_teacher_rules: list[tuple[str, str]] = []
    for spec in exclude_source_teacher or []:
        if ":" not in spec:
            raise ValueError(f"--exclude-source-teacher expects '<source>:<teacher_substr>', got {spec!r}")
        src, sub = spec.split(":", 1)
        src_teacher_rules.append((src.strip().lower(), sub.strip().lower()))

    eval_hits: Counter[str] = Counter()
    eval_hit_repos: set[str] = set()
    teacher_dropped = 0
    prelim: list[IndexEntry] = []
    for entry in entries:
        if stop_only and entry.hook != "stop":
            continue
        if max_tokens is not None:
            if entry.tokens is None:
                raise ValueError(
                    f"Row {entry.row_id!r} has tokens=None; refusing to bypass --max-tokens={max_tokens}"
                )
            if entry.tokens > max_tokens:
                continue
        if entry.side == "train" and (ev_ids or ev_items or ev_runs or ev_repos):
            cr = canonical_repo(entry.repo)
            if entry.row_id in ev_ids:
                eval_hits["id"] += 1
                continue
            if entry.item_id and entry.item_id in ev_items:
                eval_hits["item_id"] += 1
                continue
            if entry.run and entry.run in ev_runs:
                eval_hits["run"] += 1
                continue
            if cr and cr in ev_repos:
                eval_hits["canonical_repo"] += 1
                eval_hit_repos.add(cr)
                continue
        if entry.side == "train" and src_teacher_rules:
            src_l = entry.source.lower()
            tl_l = entry.teacher_lane.lower()
            if any((s in ("*", src_l)) and (sub in tl_l) for s, sub in src_teacher_rules):
                teacher_dropped += 1
                continue
        prelim.append(entry)

    dedup_dropped = 0
    if dedup_prompts:
        out: list[IndexEntry] = []
        train_groups: dict[tuple[str, ...], list[IndexEntry]] = defaultdict(list)
        for entry in prelim:
            if entry.side != "train":
                out.append(entry)
                continue
            if entry.item_id:
                key: tuple[str, ...] = ("item", entry.item_id, entry.hook, str(entry.at))
            elif entry.run:
                key = ("run", canonical_repo(entry.repo), entry.run, entry.hook, str(entry.at))
            else:
                key = ("id", entry.row_id)
            train_groups[key].append(entry)
        for group in train_groups.values():
            group.sort(key=_teacher_priority)
            out.append(group[0])
            dedup_dropped += len(group) - 1
    else:
        out = prelim

    if stats_out is not None:
        stats_out["excluded_eval_hits"] = {
            "total": int(sum(eval_hits.values())),
            "by_kind": dict(sorted(eval_hits.items())),
            "sample_repos": sorted(eval_hit_repos)[:10],
        }
        stats_out["excluded_source_teacher_dropped"] = teacher_dropped
        stats_out["dedup_prompts_dropped"] = dedup_dropped
    return out


def plan_selection(
    entries: list[IndexEntry],
    *,
    cap_per_source: int | None = None,
    balance: BalanceMode = "none",
    max_upsample: float = 4.0,
    seed: int = 42,
    limit: int | None = None,
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Compute deterministic per-split ``{row_id: copies}`` selection and source balancing stats.

    ``cap_per_source`` and ``balance`` affect ``train`` only; ``validation`` and ``test`` stay unmodified (except when
    ``--limit`` caps every split for a quick smoke test).
    """
    if cap_per_source is not None and cap_per_source <= 0:
        raise ValueError(f"cap_per_source must be positive, got {cap_per_source}")
    if max_upsample < 1.0:
        raise ValueError(f"max_upsample must be >= 1.0, got {max_upsample}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")

    rng = random.Random(seed)
    by_side: dict[str, list[IndexEntry]] = {side: [] for side in SIDES}
    for entry in entries:
        by_side[entry.side].append(entry)
    for side in SIDES:
        by_side[side].sort(key=lambda e: e.row_id)

    # --- Train capping and domain balancing ---
    train_by_source: dict[str, list[IndexEntry]] = defaultdict(list)
    for entry in by_side["train"]:
        train_by_source[entry.source].append(entry)

    capped: dict[str, list[IndexEntry]] = {}
    for src in sorted(train_by_source):
        src_entries = train_by_source[src]
        if cap_per_source is not None and len(src_entries) > cap_per_source:
            capped[src] = _stratified_sample(src_entries, cap_per_source, rng)
        else:
            capped[src] = list(src_entries)

    train_copies: dict[str, int] = {}
    upsample_factors: dict[str, float] = {}
    if capped:
        total_capped = sum(len(v) for v in capped.values())
        if balance == "none":
            targets = {src: len(v) for src, v in capped.items()}
        else:
            weights = {
                src: (math.sqrt(len(v)) if balance == "sqrt" else 1.0) for src, v in capped.items() if len(v) > 0
            }
            weight_sum = sum(weights.values()) or 1.0
            targets = {}
            for src, v in capped.items():
                raw_target = max(1, round(total_capped * weights[src] / weight_sum))
                max_allowed = max(1, int(math.floor(len(v) * max_upsample)))
                targets[src] = min(raw_target, max_allowed)

        for src in sorted(capped):
            pool = capped[src]
            target = targets[src]
            raw_n = len(train_by_source[src])
            upsample_factors[src] = round(target / raw_n, 4) if raw_n else 0.0
            if target <= len(pool):
                chosen = _stratified_sample(pool, target, rng)
                for entry in chosen:
                    train_copies[entry.row_id] = 1
            else:
                full_copies, remainder = divmod(target, len(pool))
                for entry in pool:
                    train_copies[entry.row_id] = full_copies
                if remainder > 0:
                    extra = _stratified_sample(pool, remainder, rng)
                    for entry in extra:
                        train_copies[entry.row_id] += 1

    selected: dict[str, dict[str, int]] = {
        "train": train_copies,
        "validation": {e.row_id: 1 for e in by_side["validation"]},
        "test": {e.row_id: 1 for e in by_side["test"]},
    }

    # --- Optional smoke --limit (per split, stratified by (source, label)) ---
    if limit is not None:
        entry_by_id = {e.row_id: e for e in entries}
        for side in SIDES:
            expanded: list[IndexEntry] = []
            for row_id in sorted(selected[side]):
                entry = entry_by_id[row_id]
                expanded.extend([entry] * selected[side][row_id])
            if len(expanded) > limit:
                sampled = _stratified_sample(expanded, limit, rng, key_fn=lambda e: (e.source, e.label))
                counts: Counter[str] = Counter(e.row_id for e in sampled)
                selected[side] = dict(counts)

    train_total_out = sum(selected["train"].values())
    entry_by_id = {e.row_id: e for e in entries}
    train_out_by_source: Counter[str] = Counter()
    for row_id, copies in selected["train"].items():
        train_out_by_source[entry_by_id[row_id].source] += copies
    train_shares = {
        src: round((100.0 * count) / train_total_out, 2) if train_total_out else 0.0
        for src, count in sorted(train_out_by_source.items())
    }
    return selected, {
        "train_upsample_factors": upsample_factors,
        "train_source_shares_pct": train_shares,
    }


def _summarize_entries(
    entries: list[IndexEntry], copies_by_side: dict[str, dict[str, int]] | None = None
) -> dict[str, Any]:
    by_side: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    by_side_and_source: dict[str, Counter[str]] = defaultdict(Counter)
    by_hook: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    by_side_and_label: dict[str, Counter[str]] = defaultdict(Counter)
    by_source_and_label: dict[str, Counter[str]] = defaultdict(Counter)

    total = 0
    for entry in entries:
        mult = 1 if copies_by_side is None else copies_by_side[entry.side].get(entry.row_id, 0)
        if mult <= 0:
            continue
        total += mult
        by_side[entry.side] += mult
        by_source[entry.source] += mult
        by_side_and_source[entry.side][entry.source] += mult
        by_hook[entry.hook or "unknown"] += mult
        by_label[entry.label] += mult
        by_side_and_label[entry.side][entry.label] += mult
        by_source_and_label[entry.source][entry.label] += mult

    return {
        "total": total,
        "by_side": {k: by_side.get(k, 0) for k in SIDES},
        "by_source": dict(sorted(by_source.items())),
        "by_side_and_source": {side: dict(sorted(by_side_and_source[side].items())) for side in SIDES},
        "by_hook": dict(sorted(by_hook.items())),
        "by_label": dict(sorted(by_label.items())),
        "by_side_and_label": {side: dict(sorted(by_side_and_label[side].items())) for side in SIDES},
        "by_source_and_label": {
            src: dict(sorted(by_source_and_label[src].items())) for src in sorted(by_source_and_label)
        },
    }


def _validate_and_clean_chat(
    row: dict[str, Any],
    expected_label: str,
    path: Path,
    line_no: int,
    out_id: str,
    *,
    system_prompt_override: str | None = None,
) -> dict[str, Any]:
    err = to_halo.shape_error(row)
    if err is not None:
        raise ValueError(f"{path}:{line_no}: invalid Stage-1 chat ({err}) for id={row.get('id')!r}")
    messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    if system_prompt_override is not None and messages and messages[0]["role"] == "system":
        messages[0]["content"] = system_prompt_override
    chat_verdict = to_halo.verdict(messages)
    if chat_verdict != expected_label:
        raise ValueError(
            f"{path}:{line_no}: verdict mismatch for id={row.get('id')!r}: "
            f"chat has {chat_verdict!r}, index has {expected_label!r}"
        )
    return {"id": out_id, "messages": messages}


def _write_split(
    *,
    side: str,
    input_dirs: list[Path],
    selected_copies: dict[str, int],
    index_by_id: dict[str, IndexEntry],
    out_path: Path,
    shuffle: bool,
    seed: int,
    system_prompt_override: str | None = None,
) -> dict[str, Any]:
    """Stream selected chats for ``side``, verify shape & verdict, optionally shuffle, and write Halo-ready JSONL."""
    total_expected = sum(selected_copies.values())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    found_ids: set[str] = set()
    rng = random.Random(seed + (101 if side == "train" else 0))

    use_buckets = shuffle and total_expected > _SHUFFLE_BUCKET_THRESHOLD
    bucket_dir: Path | None = None
    bucket_handles: list[Any] = []
    buffer: list[str] = []
    sink_direct = None

    try:
        if use_buckets:
            bucket_dir = out_path.parent / f".merge_shuffle_{side}_{os.getpid()}"
            bucket_dir.mkdir(parents=True, exist_ok=True)
            bucket_handles = [
                (bucket_dir / f"b{i:02d}.jsonl").open("w", encoding="utf-8") for i in range(_SHUFFLE_BUCKETS)
            ]
        elif not shuffle:
            sink_direct = out_path.open("w", encoding="utf-8")

        for raw_dir in input_dirs:
            split_path = _find_jsonl(raw_dir.resolve(), side)
            for line_no, row in _iter_jsonl_lines(split_path):
                row_id = row.get("id")
                if not isinstance(row_id, str) or row_id not in selected_copies:
                    continue
                if row_id in found_ids:
                    raise ValueError(f"{split_path}:{line_no}: duplicate chat row id={row_id!r}")
                found_ids.add(row_id)
                expected_label = index_by_id[row_id].label
                copies = selected_copies[row_id]
                cleaned_base = _validate_and_clean_chat(
                    row,
                    expected_label,
                    split_path,
                    line_no,
                    row_id,
                    system_prompt_override=system_prompt_override,
                )
                for copy_idx in range(1, copies + 1):
                    out_row = (
                        cleaned_base
                        if copy_idx == 1
                        else {"id": f"{row_id}#rep{copy_idx}", "messages": cleaned_base["messages"]}
                    )
                    line = json.dumps(out_row, ensure_ascii=False) + "\n"
                    if use_buckets:
                        bucket_handles[rng.randrange(_SHUFFLE_BUCKETS)].write(line)
                    elif shuffle:
                        buffer.append(line)
                    else:
                        assert sink_direct is not None
                        sink_direct.write(line)

        missing = set(selected_copies) - found_ids
        if missing:
            sample = ", ".join(sorted(missing)[:5])
            raise ValueError(f"Split {side!r}: {len(missing)} index row(s) missing from chat JSONL: {sample}")

        if sink_direct is not None:
            sink_direct.close()
            sink_direct = None
        if use_buckets:
            for fh in bucket_handles:
                fh.close()
            bucket_handles = []
            assert bucket_dir is not None
            bucket_order = list(range(_SHUFFLE_BUCKETS))
            rng.shuffle(bucket_order)
            with out_path.open("w", encoding="utf-8") as sink:
                for b_idx in bucket_order:
                    with (bucket_dir / f"b{b_idx:02d}.jsonl").open("r", encoding="utf-8", newline="\n") as bf:
                        lines = list(bf)
                    rng.shuffle(lines)
                    sink.writelines(lines)
        elif shuffle:
            rng.shuffle(buffer)
            with out_path.open("w", encoding="utf-8") as sink:
                sink.writelines(buffer)
    finally:
        if sink_direct is not None:
            sink_direct.close()
        for fh in bucket_handles:
            fh.close()
        if bucket_dir is not None and bucket_dir.exists():
            shutil.rmtree(bucket_dir, ignore_errors=True)

    digest = hashlib.sha256()
    byte_size = 0
    row_count = 0
    with out_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
            byte_size += len(chunk)
            row_count += chunk.count(b"\n")
    return {
        "path": str(out_path),
        "rows": row_count,
        "bytes": byte_size,
        "sha256": digest.hexdigest(),
    }


def merge_datasets(
    input_dirs: list[Path],
    *,
    out_dir: Path | None = None,
    stop_only: bool = False,
    cap_per_source: int | None = None,
    balance: BalanceMode = "none",
    max_upsample: float = 4.0,
    max_tokens: int | None = None,
    exclude_eval: list[Path] | None = None,
    dedup_prompts: bool = False,
    exclude_source_teacher: list[str] | None = None,
    drop_train_canonical_conflicts: bool = False,
    system_prompt: str | None = None,
    seed: int = 42,
    limit: int | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Verify, plan, and (unless ``dry_run``) write merged Halo-ready Stage-1 splits and ``manifest.json``."""
    if not dry_run and out_dir is None:
        raise ValueError("--out is required unless --dry-run is set.")
    sys_override = resolve_system_prompt(system_prompt)

    raw_entries, integrity = load_and_verify_indexes(
        input_dirs, drop_train_canonical_conflicts=drop_train_canonical_conflicts
    )
    filter_stats: dict[str, Any] = {}
    filtered = filter_entries(
        raw_entries,
        stop_only=stop_only,
        max_tokens=max_tokens,
        exclude_eval=exclude_eval,
        dedup_prompts=dedup_prompts,
        exclude_source_teacher=exclude_source_teacher,
        stats_out=filter_stats,
    )
    selected, balance_meta = plan_selection(
        filtered,
        cap_per_source=cap_per_source,
        balance=balance,
        max_upsample=max_upsample,
        seed=seed,
        limit=limit,
    )

    manifest: dict[str, Any] = {
        "inputs": [str(p.resolve()) for p in input_dirs],
        "out_dir": str(out_dir.resolve()) if out_dir is not None else None,
        "options": {
            "stop_only": stop_only,
            "cap_per_source": cap_per_source,
            "balance": balance,
            "max_upsample": max_upsample,
            "max_tokens": max_tokens,
            "exclude_eval": [str(p) for p in (exclude_eval or [])],
            "dedup_prompts": dedup_prompts,
            "exclude_source_teacher": list(exclude_source_teacher or []),
            "system_prompt": system_prompt or "keep",
            "seed": seed,
            "limit": limit,
            "dry_run": dry_run,
        },
        "integrity": integrity.to_dict(),
        **filter_stats,
        "raw_counts": _summarize_entries(raw_entries),
        "filtered_counts": _summarize_entries(filtered),
        "output_counts": _summarize_entries(filtered, selected),
        **balance_meta,
    }

    if dry_run:
        return manifest

    assert out_dir is not None
    out_resolved = out_dir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)
    index_by_id = {e.row_id: e for e in filtered}
    files: dict[str, Any] = {}
    for side in SIDES:
        files[side] = _write_split(
            side=side,
            input_dirs=input_dirs,
            selected_copies=selected[side],
            index_by_id=index_by_id,
            out_path=out_resolved / f"{side}.jsonl",
            shuffle=(side == "train"),
            seed=seed,
            system_prompt_override=sys_override,
        )
    manifest["files"] = files
    (out_resolved / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more Stage-1 directories holding index.jsonl + train/validation/test JSONL files",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output directory for merged JSONL + manifest.json")
    parser.add_argument("--stop-only", action="store_true", help="Keep only hook=='stop' chats across all splits")
    parser.add_argument(
        "--cap-per-source",
        type=int,
        default=None,
        help="Cap any single train source to at most N chats (stratified by set and verdict)",
    )
    parser.add_argument(
        "--balance",
        nargs="?",
        const="sqrt",
        default="none",
        choices=("none", "sqrt", "equal"),
        help="Balance train sources: 'sqrt' (default when flag is given) or 'equal'; 'none' keeps natural counts",
    )
    parser.add_argument(
        "--max-upsample",
        type=float,
        default=4.0,
        help="Maximum upsampling multiplier for any source under --balance (default: 4.0)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Drop rows whose index 'tokens' exceeds this budget (refuses rows with missing/null tokens)",
    )
    parser.add_argument(
        "--exclude-eval",
        type=Path,
        nargs="+",
        default=None,
        help="External held-out eval JSONL files whose id/item_id/run/canonical_repo are excluded from train",
    )
    parser.add_argument(
        "--dedup-prompts",
        action="store_true",
        help="Deduplicate train rows sharing the same item_id or (canonical_repo, run, hook, at), preferring Inkling over Bonsai",
    )
    parser.add_argument(
        "--exclude-source-teacher",
        action="append",
        default=None,
        help="Repeatable '<source>:<teacher_substr>' filter to drop noisy teacher slices from train (e.g. safety:bonsai)",
    )
    parser.add_argument(
        "--drop-train-canonical-conflicts",
        action="store_true",
        help="Drop train rows whose case/format-normalized repo collides with validation/test (never alters val/test)",
    )
    parser.add_argument(
        "--system-prompt",
        default="keep",
        help="Optional system prompt override: 'keep' (default), 'header' (exact Stage-1 / fresh.py HEADER_SYSTEM), or literal text",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed for sampling and train shuffling")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional per-split row cap for fast smoke merges",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify overlaps and print planned counts/manifest JSON without writing files",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        manifest = merge_datasets(
            args.inputs,
            out_dir=args.out,
            stop_only=args.stop_only,
            cap_per_source=args.cap_per_source,
            balance=args.balance,
            max_upsample=args.max_upsample,
            max_tokens=args.max_tokens,
            exclude_eval=args.exclude_eval,
            dedup_prompts=args.dedup_prompts,
            exclude_source_teacher=args.exclude_source_teacher,
            drop_train_canonical_conflicts=args.drop_train_canonical_conflicts,
            system_prompt=args.system_prompt,
            seed=args.seed,
            limit=args.limit,
            dry_run=args.dry_run,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
