"""Turn the critic's stage-one chats into rows Halo's SFT reads, each one cut to fit a token budget.

A stage-one chat is ``{"id", "messages": [system, user, assistant], ...}`` whose answer starts with the verdict
``HOLD`` or ``FAIL``. Halo drops a row longer than ``max_length`` instead of cutting it, and nearly every question is
longer than 8,000 tokens, so this script cuts the middle of the user turn (the run's steps): it keeps the first
``head_share`` of the budget (the task and the question) and the rest from the end (the last steps, the change and the
question again), with a marker where the cut is. The system turn and the answer are never cut. Every row written is
measured again through the chat template and fits.

    python scripts/critic/to_halo.py IN.jsonl[.gz] OUT.jsonl --max-length 8000 [--limit 200]

Writes ``{"id", "messages"}`` lines, which Halo reads with ``conversation_field: messages``, and prints a summary as
JSON. The tokenizer is the model's own (``--model``), read from the local HuggingFace cache when it is there.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol

VERDICTS = ("HOLD", "FAIL")
ROLES = ("system", "user", "assistant")
MARKER = "\n\n[... {n} characters of the run cut here to fit ...]\n\n"


class Tokenizer(Protocol):
    def __call__(self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool) -> Any: ...


def verdict(messages: list[dict[str, str]]) -> str | None:
    """The answer's first word when it is a verdict, else None."""
    words = messages[-1]["content"].lstrip().split(None, 1)
    return words[0] if words and words[0] in VERDICTS else None


def shape_error(row: dict[str, Any]) -> str | None:
    """Why a row is not a stage-one chat, or None when it is one."""
    if not isinstance(row, dict):
        return "roles"
    messages = row.get("messages")
    if (
        not isinstance(messages, list)
        or not all(isinstance(m, dict) for m in messages)
        or tuple(m.get("role") for m in messages) != ROLES
    ):
        return "roles"
    if not all(isinstance(m.get("content"), str) and m["content"].strip() for m in messages):
        return "empty"
    if verdict(messages) is None:
        return "no-verdict"
    return None


def cut_middle(text: str, offsets: list[tuple[int, int]], keep: int, head_share: float) -> str:
    """``text`` with its middle tokens removed so that ``keep`` of them stay: the first ``head_share`` and the rest
    from the end. ``offsets`` are the tokens' character spans in ``text``."""
    if keep >= len(offsets):
        return text
    if keep <= 0:
        return MARKER.format(n=len(text))
    head = int(keep * head_share)
    tail = keep - head
    head_end = offsets[head - 1][1] if head > 0 else 0
    tail_start = offsets[len(offsets) - tail][0] if tail > 0 else len(text)
    if tail_start <= head_end:
        return text
    return text[:head_end] + MARKER.format(n=tail_start - head_end) + text[tail_start:]


def fit(
    row: dict[str, Any],
    count: Callable[[list[dict[str, str]]], int],
    tokenizer: Tokenizer,
    max_length: int,
    head_share: float,
) -> tuple[dict[str, Any] | None, str]:
    """The row cut to ``max_length`` tokens as the chat template renders it, and what was done: ``kept``, ``cut``,
    or why it was dropped."""
    messages = [{"role": m["role"], "content": m["content"]} for m in row["messages"]]
    total = count(messages)
    if total <= max_length:
        return {"id": row.get("id"), "messages": messages}, "kept"
    user = messages[1]["content"]
    offsets = [
        tuple(o) for o in tokenizer(user, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    ]
    rest = total - len(offsets)
    marker_tokens = len(
        tokenizer(MARKER.format(n=len(user)), add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    )
    # Retokenizing across the cut and the marker moves the count a little: shrink until the rendered row fits.
    keep = min(len(offsets) - 1, max_length - rest - marker_tokens)
    while keep > 0:
        messages[1]["content"] = cut_middle(user, offsets, keep, head_share)
        actual = count(messages)
        if actual <= max_length:
            return {"id": row.get("id"), "messages": messages}, "cut"
        keep -= actual - max_length
    return None, "too-long-without-the-run"


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def convert(
    rows: Iterable[dict[str, Any]],
    tokenizer: Any,
    max_length: int,
    head_share: float = 0.25,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The rows Halo reads, and a summary: counts by what was done, by verdict, and the tokens written."""
    if max_length <= 0:
        raise ValueError(f"max_length must be positive, got {max_length}")
    if not 0.0 <= head_share <= 1.0:
        raise ValueError(f"head_share must be in [0, 1], got {head_share}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be positive when set, got {limit}")

    last_key: tuple[str, str, str] | None = None
    last_count = 0

    def count(messages: list[dict[str, str]]) -> int:
        nonlocal last_key, last_count
        key = (messages[0]["content"], messages[1]["content"], messages[2]["content"])
        if key == last_key:
            return last_count
        last_count = len(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)["input_ids"])
        last_key = key
        return last_count

    out: list[dict[str, Any]] = []
    done: Counter[str] = Counter()
    verdicts: Counter[str] = Counter()
    tokens: list[int] = []
    for row in rows:
        if limit is not None and len(out) >= limit:
            break
        error = shape_error(row)
        if error is not None:
            done[error] += 1
            continue
        fitted, what = fit(row, count, tokenizer, max_length, head_share)
        done[what] += 1
        if fitted is None:
            continue
        out.append(fitted)
        verdicts[verdict(fitted["messages"]) or ""] += 1
        tokens.append(count(fitted["messages"]))
    summary = {
        "written": len(out),
        "done": dict(done),
        "verdicts": dict(verdicts),
        "max_length": max_length,
        "tokens_p50": int(statistics.median(tokens)) if tokens else 0,
        "tokens_max": max(tokens, default=0),
    }
    return out, summary


def load_tokenizer(model: str) -> Any:
    """Load ``model``'s tokenizer, preferring the local HuggingFace cache when present."""
    from transformers import AutoTokenizer  # noqa: PLC0415 — keep unit-test imports fast and torch-free

    try:
        return AutoTokenizer.from_pretrained(model, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(model)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("source", type=Path, help="stage-one chats, .jsonl or .jsonl.gz")
    parser.add_argument("out", type=Path, help="the .jsonl Halo reads")
    parser.add_argument("--model", default="google/gemma-4-E4B-it", help="the tokenizer and chat template")
    parser.add_argument("--max-length", type=int, required=True, help="the run's max_length, in tokens")
    parser.add_argument("--head-share", type=float, default=0.25, help="share of the user budget kept from the start")
    parser.add_argument("--limit", type=int, default=None, help="stop after this many rows written")
    args = parser.parse_args(argv)
    if args.max_length <= 0:
        parser.error("--max-length must be positive")
    if not 0.0 <= args.head_share <= 1.0:
        parser.error("--head-share is a fraction in [0, 1]")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    tokenizer = load_tokenizer(args.model)
    out, summary = convert(read_rows(args.source), tokenizer, args.max_length, args.head_share, args.limit)
    if not out:
        print(json.dumps(summary), file=sys.stderr)
        raise SystemExit(f"no row of {args.source} is a stage-one chat that fits {args.max_length} tokens")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as sink:
        for row in out:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
