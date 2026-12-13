"""CPU tests for `scripts/critic/grpo_pairs.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo_pairs as gp  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_build_pairs_stop_only_and_forbids_val_test_repos(tmp_path: Path) -> None:
    src = tmp_path / "stage1"
    src.mkdir()
    index = [
        {"id": "t1", "side": "train", "hook": "stop", "repo": "org/train-a", "label": "HOLD", "teacher": "disagree"},
        {"id": "t2", "side": "train", "hook": "stop", "repo": "org/train-b", "label": "FAIL", "teacher": "agree"},
        {"id": "t3", "side": "train", "hook": "pre", "repo": "org/train-a", "label": "HOLD", "teacher": "agree"},
        {"id": "t4", "side": "train", "hook": "stop", "repo": "org/leaked-repo", "label": "HOLD", "teacher": "agree"},
        {"id": "v1", "side": "validation", "hook": "stop", "repo": "org/leaked-repo", "label": "FAIL", "teacher": "agree"},
    ]
    chats = [
        {
            "id": "t1",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": 'HOLD\n{"forecast":"likely-hold","verdict":"accept"}'},
            ],
        },
        {
            "id": "t2",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": 'FAIL\n{"forecast":"likely-fail","verdict":"reject"}'},
            ],
        },
        {
            "id": "t3",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u3"},
                {"role": "assistant", "content": 'HOLD\n{"forecast":"likely-hold"}'},
            ],
        },
        {
            "id": "t4",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "u4"},
                {"role": "assistant", "content": 'HOLD\n{"forecast":"likely-hold","verdict":"accept"}'},
            ],
        },
    ]
    _write_jsonl(src / "index.jsonl", index)
    _write_jsonl(src / "train.jsonl", chats)

    out = tmp_path / "grpo"
    card = gp.build_pairs(src, out, stop_only=True, max_rows=10, seed=1)
    assert card["train_rows"] + card["eval_rows"] == 2
    assert card["skipped"]["non_stop"] == 1
    assert card["skipped"]["forbidden_repo"] == 1
    rows = gp.read_jsonl(out / "train.jsonl") + gp.read_jsonl(out / "eval.jsonl")
    assert {r["id"] for r in rows} == {"t1", "t2"}
    for r in rows:
        assert len(r["completions"]) == 2
        assert sorted(r["rewards"]) == [0.0, 1.0]
        words = {c[0]["content"].splitlines()[0] for c in r["completions"]}
        assert words == {"HOLD", "FAIL"}
        # Winning completion matches row label
        win_idx = r["rewards"].index(1.0)
        assert r["completions"][win_idx][0]["content"].startswith(r["label"] + "\n")


def test_refuses_non_train_row_inside_train_jsonl(tmp_path: Path) -> None:
    src = tmp_path / "bad"
    src.mkdir()
    _write_jsonl(src / "index.jsonl", [{"id": "x1", "side": "test", "hook": "stop", "repo": "r", "label": "HOLD"}])
    _write_jsonl(
        src / "train.jsonl",
        [
            {
                "id": "x1",
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": 'HOLD\n{"forecast":"likely-hold","verdict":"accept"}'},
                ],
            }
        ],
    )
    with pytest.raises(ValueError, match="non-train row"):
        gp.build_pairs(src, tmp_path / "out")
