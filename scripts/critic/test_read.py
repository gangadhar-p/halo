"""The text an agent reader is handed (read.py): it holds what the veiled page shows a person, and nothing a
blind reader must not have. The second is held by building the same runs twice, once as they are and once with
every outcome turned over and every reference fix replaced: the veiled text must not move."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build  # noqa: E402
import fixtures  # noqa: E402
import read  # noqa: E402
import store  # noqa: E402
import taxonomy  # noqa: E402

TAX = taxonomy.load()


def built(tmp: Path, rows: list[tuple[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    build.build_rows(rows, tmp)
    ids = [json.loads(line)["id"] for line in (tmp / "runs.jsonl").read_text().splitlines()]
    return {i: store.run_file(i, tmp) for i in ids}


def test_a_reader_is_given_the_code_of_an_edit_and_the_change_the_run_left(tmp_path: Path) -> None:
    runs = built(tmp_path, fixtures.rows())
    seen_an_edit = False
    for t in runs.values():
        text = read.render(t, TAX)
        for s in t["steps"]:
            added = [line for line in (s.get("new") or "").splitlines() if line.strip()]
            if s["kind"] == "call" and added:
                seen_an_edit = True
                assert f"   + {added[0]}" in text, (t["id"], s["i"])
            for line in (s.get("old") or "").splitlines()[:1]:
                assert f"   - {line}" in text, (t["id"], s["i"])
        assert "THE FINAL CHANGE" in text
        change = [line for line in t["patch"].splitlines() if line.startswith("+") and not line.startswith("+++")]
        if change:
            assert change[0] in text.split("THE FINAL CHANGE", 1)[1], t["id"]
        else:
            assert "The run ended with no change to the repository." in text
    assert seen_an_edit


def test_a_blind_reader_is_given_nothing_of_how_the_run_ended(tmp_path: Path) -> None:
    rows = fixtures.rows()
    turned = copy.deepcopy(rows)
    for _, row in turned:
        row["resolved"] = 1 - row["resolved"]
        row["metadata"]["reference_patch"]["patch"] = fixtures.diff(
            "src/other.py", "a = 1", "a = 2  # MARK-OF-THE-FIX"
        )
    as_is, over = built(tmp_path / "a", rows), built(tmp_path / "b", turned)
    assert list(as_is) == list(over)
    for ident, t in as_is.items():
        veiled = read.render(t, TAX)
        assert veiled == read.render(over[ident], TAX), ident
        assert "THE OUTCOME" not in veiled and "MARK-OF-THE-FIX" not in read.render(over[ident], TAX)
        hind = {x["key"] for x in store.fold(t["labels"], [], [])["labels"] if x.get("hindsight")}
        assert hind and not [k for k in hind if f"⟦{k}⟧" in veiled]
        # with everything in sight the outcome is said, and the two builds differ
        seen = read.render(t, TAX, seen=True)
        assert "THE OUTCOME (hindsight)" in seen and seen != read.render(over[ident], TAX, seen=True)
        assert [k for k in hind if f"⟦{k}⟧" in seen]


def test_a_long_step_is_cut_to_its_room_and_says_what_it_left_out() -> None:
    assert read.cut("abc", 10) == "abc"
    long = "x" * 100 + "y" * 100
    got = read.cut(long, 30)
    assert got.startswith("x" * 20) and got.endswith("y" * 10) and "[170 characters left out]" in got
    edit = {"kind": "call", "old": "a = 1\nb = 2", "new": "a = 3"}
    assert read.change_of(edit, 1000) == "   - a = 1\n   - b = 2\n   + a = 3"
    assert read.change_of({"kind": "call"}, 1000) == ""


def test_the_leaves_a_blind_reader_can_give_hold_none_of_hindsights() -> None:
    blind, seen = read.leaves(TAX), read.leaves(TAX, seen=True)
    given = {line.split(" | ")[0] for line in blind.splitlines() if " | " in line}
    hindsight = {n["id"] for n in TAX["nodes"] if n["leaf"] and n.get("by") == "hindsight"}
    assert hindsight and not (given & hindsight)
    assert hindsight <= {line.split(" | ")[0] for line in seen.splitlines() if " | " in line}
