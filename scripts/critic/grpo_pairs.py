#!/usr/bin/env python
"""Build contrastive Stage-2 Offline GRPO verdict pairs for `scripts/training/grpo/offline.py`.

Each train-side stop row becomes:
    {
      "id": ...,
      "prompt": [system_msg, user_msg],
      "completions": [
        [{"role": "assistant", "content": gold_completion}],
        [{"role": "assistant", "content": opposite_verdict_completion}],
      ],
      "rewards": [1.0, 0.0],
    }

Strictly enforces train-only rows (refusing any `validation`/`test` rows or repo overlap with `--forbid-repos-from`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="\n") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def flip_verdict(assistant_text: str) -> tuple[str, str]:
    """Return `(gold_word, flipped_completion)` swapping `HOLD` <-> `FAIL` and keeping minimal JSON on the counterfactual."""
    first, _, _rest = assistant_text.partition("\n")
    word = first.strip()
    if word not in ("HOLD", "FAIL"):
        raise ValueError(f"assistant text must start with HOLD or FAIL, got {word!r}")
    if word == "HOLD":
        return "HOLD", 'FAIL\n{"forecast":"likely-fail","verdict":"reject"}'
    return "FAIL", 'HOLD\n{"forecast":"likely-hold","verdict":"accept"}'


def make_pair_row(chat_row: dict[str, Any]) -> dict[str, Any]:
    msgs = chat_row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3 or msgs[-1].get("role") != "assistant":
        raise ValueError(f"row {chat_row.get('id')} lacks [system?, user, assistant] messages")
    prompt = list(msgs[:-1])
    gold = str(msgs[-1]["content"])
    gold_word, flipped = flip_verdict(gold)
    # Deterministic per-id ordering so position 0 is not always the winner.
    flip_order = (int(hashlib.sha256(str(chat_row["id"]).encode()).hexdigest()[:8], 16) & 1) == 1
    if flip_order:
        completions = [[{"role": "assistant", "content": flipped}], [{"role": "assistant", "content": gold}]]
        rewards = [0.0, 1.0]
    else:
        completions = [[{"role": "assistant", "content": gold}], [{"role": "assistant", "content": flipped}]]
        rewards = [1.0, 0.0]
    return {
        "id": chat_row["id"],
        "label": gold_word,
        "prompt": prompt,
        "completions": completions,
        "rewards": rewards,
    }


def build_pairs(
    stage1_dir: Path,
    out_dir: Path,
    *,
    stop_only: bool = True,
    max_rows: int | None = None,
    seed: int = 42,
    prefer_hard: bool = True,
    forbid_repos: set[str] | None = None,
) -> dict[str, Any]:
    """Read `train.jsonl` + `index.jsonl` from `stage1_dir` and write Offline GRPO train/eval JSONL files."""
    index_rows = read_jsonl(stage1_dir / "index.jsonl")
    meta_by_id = {str(r["id"]): r for r in index_rows}
    forbidden = set(forbid_repos or ())
    # Automatically forbid any repo appearing in validation or test of stage1_dir.
    for r in index_rows:
        if r.get("side") in ("validation", "test") and r.get("repo"):
            forbidden.add(str(r["repo"]))

    train_chats = read_jsonl(stage1_dir / "train.jsonl")
    candidates: list[tuple[int, str, dict[str, Any], dict[str, Any]]] = []
    skipped: Counter[str] = Counter()
    for chat in train_chats:
        cid = str(chat["id"])
        meta = meta_by_id.get(cid)
        if meta is None:
            skipped["missing_index"] += 1
            continue
        if meta.get("side") != "train":
            raise ValueError(f"non-train row {cid} (side={meta.get('side')}) found inside train.jsonl")
        if stop_only and meta.get("hook") != "stop":
            skipped["non_stop"] += 1
            continue
        repo = str(meta.get("repo") or "")
        if repo and repo in forbidden:
            skipped["forbidden_repo"] += 1
            continue
        # Priority bucket: 0 = teacher disagreed/rescued (hardest contrastive examples), 1 = agree/other.
        teacher = str(meta.get("teacher") or "")
        hard_bucket = 0 if (prefer_hard and teacher in ("disagree", "rescued")) else 1
        key = hashlib.sha256(f"{seed}:{cid}".encode()).hexdigest()
        candidates.append((hard_bucket, key, chat, meta))

    candidates.sort(key=lambda item: (item[0], item[1]))
    if max_rows is not None and len(candidates) > max_rows:
        # Keep 50/50 HOLD/FAIL balance up to max_rows.
        half = max_rows // 2
        holds = [c for c in candidates if c[3].get("label") == "HOLD"][:half]
        fails = [c for c in candidates if c[3].get("label") == "FAIL"][: max_rows - len(holds)]
        selected = holds + fails
        selected.sort(key=lambda item: item[1])
    else:
        selected = candidates

    # Hold out 2% of train repos for in-run GRPO monitoring (never touching validation/test!).
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out: list[dict[str, Any]] = []
    eval_out: list[dict[str, Any]] = []
    by_label: Counter[str] = Counter()
    by_teacher: Counter[str] = Counter()
    for _, _, chat, meta in selected:
        pair = make_pair_row(chat)
        by_label[pair["label"]] += 1
        by_teacher[str(meta.get("teacher") or "none")] += 1
        repo_key = str(meta.get("repo") or meta.get("run") or chat["id"])
        bucket = int(hashlib.sha256(f"grpo-eval:{repo_key}".encode()).hexdigest()[:8], 16) % 50
        if bucket == 0:
            eval_out.append(pair)
        else:
            train_out.append(pair)

    for name, rows in (("train.jsonl", train_out), ("eval.jsonl", eval_out)):
        with (out_dir / name).open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    card = {
        "source_dir": str(stage1_dir),
        "stop_only": stop_only,
        "prefer_hard": prefer_hard,
        "seed": seed,
        "train_rows": len(train_out),
        "eval_rows": len(eval_out),
        "by_label": dict(sorted(by_label.items())),
        "by_teacher": dict(sorted(by_teacher.items())),
        "skipped": dict(sorted(skipped.items())),
    }
    (out_dir / "card.json").write_text(json.dumps(card, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return card


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage1_dir", type=Path, help="Stage-1 dataset directory containing train.jsonl and index.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for Offline GRPO train.jsonl/eval.jsonl")
    ap.add_argument("--all-hooks", action="store_true", help="Include pre/post rows as well as stop rows")
    ap.add_argument("--max-rows", type=int, default=12000, help="Cap total balanced pairs (default: 12000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-prefer-hard", action="store_true", help="Uniform shuffle instead of prioritizing disagree/rescued")
    a = ap.parse_args(argv)
    card = build_pairs(
        a.stage1_dir,
        a.out,
        stop_only=not a.all_hooks,
        max_rows=a.max_rows if a.max_rows > 0 else None,
        seed=a.seed,
        prefer_hard=not a.no_prefer_hard,
    )
    print(json.dumps(card, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
