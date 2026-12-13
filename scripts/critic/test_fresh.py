"""fresh.py on runs written by hand: the items it writes, their outcome, zero outcome leakage, and the same bytes for
the same seed.

    uv run --with pyarrow --with pyyaml --with pytest python -I -m pytest -q scripts/critic/test_fresh.py
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import convert  # noqa: E402
import fixtures  # noqa: E402
import fresh  # noqa: E402
import taxonomy  # noqa: E402


@pytest.fixture(scope="module")
def shard(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("shard") / "train-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist([row for _, row in fixtures.rows()]), path)
    return path


def run(shard: Path, out: Path, *more: str) -> list[dict]:
    assert fresh.main(["--out", str(out), "--shard", str(shard), "--sides", "train,validation,test", *more]) == 0
    return [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]


def test_every_run_with_a_verdict_is_one_stop_item_with_its_outcome(shard: Path, tmp_path: Path) -> None:
    rows = {convert.convert(r, part=p, full=True)["id"]: r for p, r in fixtures.rows()}
    hindsight = {n["id"] for n in taxonomy.load()["nodes"] if n["leaf"] and n.get("by") == "hindsight"}
    items = run(shard, tmp_path / "a.jsonl", "--take", "50")
    assert len(items) == len(rows)
    for x in items:
        assert x["hook"] == "stop"
        assert "task" in x and isinstance(x["task"], str)
        assert x["outcome"] == ("HOLD" if rows[x["run"]]["resolved"] else "FAIL")
        assert isinstance(x["rules"], list) and x["rules"]
        assert not (set(x["rules"]) & hindsight)
        assert [m["role"] for m in x["messages"]] == ["system", "user"]
        user = x["messages"][1]["content"]
        assert "THE QUESTION AGAIN" in user
        assert "THE LEAVES (id" not in user  # --prompt short, as sft.py --prompt short
        assert not fresh.LEAKS.search(x["messages"][0]["content"] + "\n" + user), x["id"]
    card = json.loads((tmp_path / "a.jsonl.card.json").read_text(encoding="utf-8"))
    assert (
        card["items"] == len(items) and card["shards"][0]["sha256"] == hashlib.sha256(shard.read_bytes()).hexdigest()
    )

    for form in ("decision", "decision-f8"):
        decision_items = run(shard, tmp_path / f"{form}.jsonl", "--take", "50", "--prompt", form)
        assert len(decision_items) == len(fixtures.rows())
        for x in decision_items:
            assert x["source"] == "swe" and x["hook"] == "stop"
            assert x["prefix"].startswith("CONTEXT: swe run at stop hook.\n\n")
            assert "⟦" not in x["prefix"] and "⟧" not in x["prefix"]
            assert "LABELS ON THE WHOLE RUN" not in x["prefix"]
            assert "ANSWER\n" not in x["prefix"]
            assert not fresh.LEAKS.search(x["messages"][0]["content"] + "\n" + x["prefix"]), x["id"]
            qs = {q["qid"]: q for q in x["questions"]}
            assert "outcome.holds" in qs
            assert qs["outcome.holds"]["target_token"] == ("Yes" if x["held"] else "No")
            assert any(q["tier"] == "leaf" for q in x["questions"])
            if form == "decision-f8" and "THE LAST CHECK RESULTS\n" in x["prefix"] and "THE AGENT'S FINAL MESSAGE" in x["prefix"]:
                assert x["prefix"].index("THE AGENT'S FINAL MESSAGE") < x["prefix"].index("THE LAST CHECK RESULTS\n")


def test_the_same_seed_gives_the_same_bytes_and_take_cuts_the_draw(shard: Path, tmp_path: Path) -> None:
    run(shard, tmp_path / "a.jsonl", "--seed", "7", "--take", "3")
    run(shard, tmp_path / "b.jsonl", "--seed", "7", "--take", "3")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()
    assert len((tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_full_and_header_prompts_match_their_contracts(shard: Path, tmp_path: Path) -> None:
    full_items = run(shard, tmp_path / "f.jsonl", "--take", "2", "--prompt", "full")
    assert "THE LEAVES (id | name | meaning)" in full_items[0]["messages"][1]["content"]

    header_items = run(shard, tmp_path / "h.jsonl", "--take", "50", "--prompt", "header")
    assert len(header_items) == len(fixtures.rows())
    for x in header_items:
        assert "HOLD" in x["messages"][0]["content"] and "FAIL" in x["messages"][0]["content"]
        assert "WHAT THE TOOL RESULTS SHOW" in x["messages"][1]["content"]
        assert "THE CALLS SO FAR" in x["messages"][1]["content"]
        assert isinstance(x["rules"], list) and x["rules"]

    for form in ("decision", "decision-f8"):
        decision_items = run(shard, tmp_path / f"{form}.jsonl", "--take", "50", "--prompt", form)
        assert len(decision_items) == len(fixtures.rows())
        for x in decision_items:
            assert x["source"] == "swe" and x["hook"] == "stop"
            assert x["prefix"].startswith("CONTEXT: swe run at stop hook.\n\n")
            assert "⟦" not in x["prefix"] and "⟧" not in x["prefix"]
            assert "LABELS ON THE WHOLE RUN" not in x["prefix"]
            assert "ANSWER\n" not in x["prefix"]
            qs = {q["qid"]: q for q in x["questions"]}
            assert "outcome.holds" in qs
            assert qs["outcome.holds"]["target_token"] == ("Yes" if x["held"] else "No")
            assert any(q["tier"] == "leaf" for q in x["questions"])
            if form == "decision-f8" and "THE LAST CHECK RESULTS\n" in x["prefix"] and "THE AGENT'S FINAL MESSAGE" in x["prefix"]:
                assert x["prefix"].index("THE AGENT'S FINAL MESSAGE") < x["prefix"].index("THE LAST CHECK RESULTS\n")


@pytest.mark.parametrize("form", ("short", "full", "header", "decision", "decision-f8"))
def test_flipped_outcome_and_reference_patch_do_not_change_any_prompt(shard: Path, tmp_path: Path, form: str) -> None:
    flipped_rows = copy.deepcopy([row for _, row in fixtures.rows()])
    for row in flipped_rows:
        row["resolved"] = 1 - int(row["resolved"])
        row["metadata"]["reference_patch"]["patch"] = fixtures.diff(
            "src/canary.py", "old = 1", "old = 2  # CANARY-REFERENCE-FIX"
        )
    flipped_shard = tmp_path / f"flipped-{form}.parquet"
    pq.write_table(pa.Table.from_pylist(flipped_rows), flipped_shard)

    a = run(shard, tmp_path / f"orig-{form}.jsonl", "--take", "50", "--prompt", form)
    b = run(flipped_shard, tmp_path / f"flip-{form}.jsonl", "--take", "50", "--prompt", form)
    assert len(a) == len(b) == len(fixtures.rows())
    for x, y in zip(a, b, strict=True):
        assert x["id"] == y["id"]
        assert x["messages"] == y["messages"]
        assert x["rules"] == y["rules"]
        assert x["outcome"] != y["outcome"] and x["held"] != y["held"]
        assert "CANARY-REFERENCE-FIX" not in y["messages"][1]["content"]


def test_only_test_side_repos_are_drawn_by_default(tmp_path: Path) -> None:
    test_repo = next(
        f"example/test-repo-{i}" for i in range(500) if fresh.repo_side(f"example/test-repo-{i}") == "test"
    )
    train_repo = next(
        f"example/train-repo-{i}" for i in range(500) if fresh.repo_side(f"example/train-repo-{i}") == "train"
    )
    val_repo = next(
        f"example/val-repo-{i}" for i in range(500) if fresh.repo_side(f"example/val-repo-{i}") == "validation"
    )

    rows = copy.deepcopy([row for _, row in fixtures.rows()])
    rows[0]["repo"] = test_repo
    rows[1]["repo"] = test_repo
    rows[2]["repo"] = train_repo
    rows[3]["repo"] = val_repo
    mixed = tmp_path / "mixed.parquet"
    pq.write_table(pa.Table.from_pylist(rows), mixed)

    for form in ("short", "header"):
        out = tmp_path / f"t-{form}.jsonl"
        assert fresh.main(["--out", str(out), "--shard", str(mixed), "--take", "50", "--prompt", form]) == 0
        got = [json.loads(y) for y in out.read_text(encoding="utf-8").splitlines()]
        assert len(got) == 2
        assert all(fresh.repo_side(x["repo"]) == "test" and x["repo"] == test_repo for x in got)


def test_leak_guard_drops_prompt_with_outcome_literal_and_dedups_across_shards(shard: Path, tmp_path: Path) -> None:
    leaked_rows = copy.deepcopy([row for _, row in fixtures.rows()])
    # Inject a literal `"resolved": true` into the first run's user task so the leak guard must drop it
    leaked_rows[0]["messages"][1]["content"] += '\n{"resolved": true}\n'
    leaked = tmp_path / "leaked.parquet"
    pq.write_table(pa.Table.from_pylist(leaked_rows), leaked)
    out = tmp_path / "filtered.jsonl"
    got = run(leaked, out, "--take", "50")
    assert len(got) == len(leaked_rows) - 1
    card = json.loads((tmp_path / "filtered.jsonl.card.json").read_text(encoding="utf-8"))
    assert card["dropped_leak"] == 1

    # Passing the same shard twice never emits duplicate item ids
    dedup_out = tmp_path / "dedup.jsonl"
    assert (
        fresh.main(
            [
                "--out",
                str(dedup_out),
                "--shard",
                str(shard),
                "--shard",
                str(shard),
                "--sides",
                "train,validation,test",
                "--take",
                "50",
            ]
        )
        == 0
    )
    dedup = [json.loads(y) for y in dedup_out.read_text(encoding="utf-8").splitlines()]
    assert len(dedup) == len(fixtures.rows()) == len({x["id"] for x in dedup})


def test_the_pool_holds_no_shard_a_training_row_came_from() -> None:
    assert not {e["rel"] for e in fresh.POOL} & set(fresh.USED)
    assert all(re.fullmatch(r"[0-9a-f]{64}", e["sha256"]) and e["size"] > 0 for e in fresh.POOL)


def test_a_download_that_is_not_the_pinned_file_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = b"not the shard"
    entry = {"rel": "claudecode/m/t/train-00000-of-00001.parquet", "size": len(body), "sha256": "0" * 64}

    class Answer(io.BytesIO):
        def __enter__(self) -> Answer:
            return self

        def __exit__(self, *_: object) -> None:
            self.close()

    monkeypatch.setattr(fresh.urllib.request, "urlopen", lambda *a, **k: Answer(body))
    with pytest.raises(SystemExit, match="SHA-256"):
        fresh.fetch(entry, tmp_path, None)
    assert not list(tmp_path.rglob("*.parquet*"))  # nothing that is not the file stays
    good = {**entry, "sha256": hashlib.sha256(body).hexdigest()}
    assert fresh.fetch(good, tmp_path, None).read_bytes() == body
