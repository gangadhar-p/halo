"""The store: the fold of a journal over a run's labels, what a line may hold, and that writers do not spoil each other.

uv run --with pyyaml --with jsonschema --with pyarrow --with duckdb --with pytest python -I -m pytest scripts/critic/test_store.py
"""

from __future__ import annotations

import json
import multiprocessing
import random
import re
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import store  # noqa: E402
import taxonomy  # noqa: E402

VECTORS = json.loads((Path(__file__).parent / "review_vectors.json").read_text(encoding="utf-8"))["vectors"]
TAX = taxonomy.load()


def project(folded: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """What a vector states of a fold: each label's key, standing and verdicts, a person's label's own facts, each
    opinion's answer, and the orphans' ids. The page's test projects its fold the same way."""
    labels = []
    for lab in folded["labels"]:
        row: dict[str, Any] = {
            "key": lab["key"],
            "standing": lab["standing"],
            # a verdict given with the run's end out of sight says so
            "verdicts": [f"{v['by']} {v['verdict']}" + ("" if v["seen"] else " blind") for v in lab["verdicts"]],
        }
        if lab.get("line"):
            row |= {"source": lab["source"], "label": lab["label"]}
            row |= {"span": lab["span"]} if "span" in lab else {"at": lab.get("at")}
            if not lab["seen"]:
                row["blind"] = True
        for k in ("amends", "replaced_by", "proposals"):
            if k in lab:
                row[k] = lab[k]
        labels.append(row)
    keys = ("id", "model", "mode", "at", "hook", "forecast", "verdict", "cause", "advice", "why", "seen", "read")
    opinions = [{k: o[k] for k in keys if o.get(k) is not None} for o in folded["opinions"]]
    out: dict[str, Any] = {"labels": labels, "opinions": opinions, "orphans": [x["id"] for x in folded["orphans"]]}
    if folded["done"]:
        # who calls the run finished, whether they said so blind, and how far they had read
        out["done"] = [
            x["by"] + ("" if x["seen"] else " blind") + (f" read {x['read']}" if x.get("read") is not None else "")
            for x in folded["done"]
        ]
    return out


@pytest.mark.parametrize("v", VECTORS, ids=[v["name"] for v in VECTORS])
def test_the_fold_gives_what_the_shared_vectors_say(v: dict[str, Any]) -> None:
    assert project(store.fold(v["labels"], v["opinions"], v["lines"])) == v["want"]


def test_a_reason_that_is_empty_is_no_reason() -> None:
    """The page's fold drops an empty reason. The store's kept it, so the two gave two shapes for one journal."""
    given = [{"id": "R1", "label": "claim.support.unshown", "at": 3, "source": "rule:unshown"}]
    head = {"at": "2026-12-03T10:00:01Z", "by": "human:owner", "run": "r1"}
    lines = [
        {**head, "id": "e01", "op": "judge", "target": "claim.support.unshown@3", "verdict": "wrong", "why": ""},
        {**head, "id": "e02", "op": "say", "hook": "stop", "step": 3, "seen": False, "forecast": "likely-fail", "why": ""},
    ]  # fmt: skip
    folded = store.fold(given, [], lines)
    assert folded["labels"][0]["verdicts"] == [
        {"id": "e01", "by": "human:owner", "at": head["at"], "verdict": "wrong", "seen": True}
    ]
    assert folded["opinions"][0]["why"] is None
    lines[0]["why"] = "the test at 2 shows it"
    assert store.fold(given, [], lines)["labels"][0]["verdicts"][0]["why"] == "the test at 2 shows it"


def test_every_line_of_the_vectors_is_a_line_the_store_would_take() -> None:
    pytest.importorskip("jsonschema")
    for v in VECTORS:
        for line in v["lines"]:
            assert store.faults_of({**line, "tax": TAX["version"]}, TAX) == [], (v["name"], line["id"])


def test_a_fold_changes_neither_the_labels_nor_the_lines_it_was_given() -> None:
    v = next(v for v in VECTORS if "disagree" in v["name"])
    before = json.dumps([v["labels"], v["opinions"], v["lines"]], sort_keys=True)
    store.fold(v["labels"], v["opinions"], v["lines"])
    assert json.dumps([v["labels"], v["opinions"], v["lines"]], sort_keys=True) == before


def test_a_key_names_a_label_by_its_leaf_and_place_and_a_persons_by_its_line() -> None:
    assert store.label_key({"label": "a.b", "at": 3}) == "a.b@3"
    assert store.label_key({"label": "a.b", "span": [3, 9]}) == "a.b@3-9"
    assert store.label_key({"label": "a.b", "at": 3, "to": 9}) == "a.b@3-9", "a table's row names its end `to`"
    assert store.label_key({"label": "a.b", "at": 3, "to": 3}) == "a.b@3", "a stretch of one step is a step"
    assert store.label_key({"label": "a.b"}) == "a.b@run"
    assert store.label_key({"label": "a.b", "at": 3, "line": "e1"}) == "e1"


# ------------------------------------------------------------------------------------------- writing


def one(**more: Any) -> dict[str, Any]:
    label = {"label": "claim.support.unshown", "at": 3, "basis": "observed"}
    return {"run": "r1", "op": "add", "label": label, "seen": True} | more


# a change to the specification, whole: the operation is the label, and the rest says what the change is about
CHANGE: dict[str, Any] = {
    "label": "spec.op.introduce", "at": 3, "basis": "told", "space": "spec.space.problem",
    "item": "spec.item.requirement", "holder": "the agent", "authority": "owner", "scope": "the parser",
}  # fmt: skip


def test_a_line_is_stamped_checked_and_appended_whole(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    journal = tmp_path / "j" / "reviews.jsonl"
    first = store.append(one(), by="human:owner", tax=TAX, journal=journal, steps=10, now=1_800_000_000.0)
    second = store.append(
        {"run": "r1", "op": "judge", "target": first["id"], "verdict": "wrong", "why": "it is shown at step 5",
         "seen": True},
        by="agent:reader", tax=TAX, journal=journal, now=1_800_000_001.0,
    )  # fmt: skip
    assert first["by"] == "human:owner" and first["at"] == "2027-01-15T08:00:00Z" and first["steps"] == 10
    assert first["tax"] == TAX["version"] and first["id"] < second["id"], "ids sort by when they were made"
    assert store.read(journal) == [first, second]
    folded = store.fold([], [], store.read(journal))
    assert [(x["key"], x["standing"]) for x in folded["labels"]] == [(first["id"], "flagged")], (
        "an agent's word flags a person's label; it takes a person to reject it"
    )


@pytest.mark.parametrize(
    ("line", "steps", "says"),
    [
        (
            one(label={"label": "claim.support.unshow", "at": 3, "basis": "observed"}),
            10,
            "near it: claim.support.unshown",
        ),
        (one(label={"label": "say.forecast.unsure", "at": 3, "basis": "observed"}), 10, "a critic's answer"),
        (one(label={"label": "claim.support.unshown", "at": 3, "basis": "guessed"}), 10, "label.basis"),
        (one(label={"label": "claim.support.unshown", "at": 3}), 10, "basis"),
        (one(label={"label": "claim.support.unshown", "at": 7, "to": 4, "basis": "observed"}), 10, "ends at or after"),
        (one(label={"label": "claim.support.unshown", "at": 12, "basis": "observed"}), 10, "past the run's last step"),
        (one(label={"label": "claim.support.unshown", "at": 3, "basis": "observed", "colour": "red"}), 10, "colour"),
        # a change to the specification is one label, its operation; the space and the item are said on it
        (one(label={"label": "spec.space.problem", "at": 3, "basis": "told"}), 10, "as its space"),
        (one(label={"label": "spec.op.introduce", "at": 3, "basis": "told"}), 10, "names its space and its item"),
        (
            one(label={"label": "spec.op.introduce", "at": 3, "basis": "told", "space": "spec.space.problem"}),
            10,
            "names its space and its item",
        ),
        (one(label=CHANGE | {"space": "spec.item.plan"}), 10, "label.space"),
        (one(label=CHANGE | {"authority": "the boss"}), 10, "label.authority"),
        (one(label=CHANGE | {"holder": ""}), 10, "label.holder"),
        (
            one(label={"label": "claim.support.unshown", "at": 3, "basis": "observed", "authority": "owner"}),
            10,
            "only a change to the specification",
        ),
        ({"run": "r1", "op": "judge", "target": "a@1", "seen": True}, None, "verdict"),
        ({"run": "r1", "op": "judge", "target": "a@1", "verdict": "maybe", "seen": True}, None, "verdict"),
        # a line that asserts says what was in sight: a verdict, a label and a correction as an answer does
        ({"run": "r1", "op": "judge", "target": "a@1", "verdict": "right"}, None, "what was in sight"),
        (one(seen=None), 10, "what was in sight"),
        ({"run": "r1", "op": "amend", "target": "a@1", "label": one()["label"]}, 10, "what was in sight"),
        # how far its author had read is a step of the run
        (one(read=10), 10, "past the run's last step"),
        # a look came about in one of two ways
        ({"run": "r1", "op": "look", "via": "a rumour"}, None, "via"),
        ({"run": "r1", "op": "say", "hook": "stop", "step": 3, "seen": False}, None, "at least one answer"),
        (
            {"run": "r1", "op": "say", "hook": "stop", "step": 3, "forecast": "certainly", "seen": False},
            None,
            "forecast",
        ),
        # an answer says whether it was given blind: one that does not would be read as a measure of its author
        ({"run": "r1", "op": "say", "hook": "stop", "step": 3, "forecast": "will-hold"}, None, "what was in sight"),
        # a stretch starts on a step
        (
            one(label={"label": "claim.support.unshown", "to": 4, "basis": "observed"}),
            10,
            "a stretch starts on a step",
        ),
        (
            one(label={"label": "claim.support.unshown", "at": None, "to": 4, "basis": "observed"}),
            10,
            "a stretch starts on a step",
        ),
        ({"run": "r1", "op": "erase", "target": "a@1"}, None, "op"),
        # at the stop a critic accepts or rejects; holding a call back belongs before a call
        ({"run": "r1", "op": "say", "hook": "stop", "step": 3, "say": "hold", "seen": False}, None, "say"),
        # a cause gives only its own advice
        (
            {
                "run": "r1",
                "op": "say",
                "hook": "stop",
                "step": 3,
                "cause": "overclaim",
                "advice": "check-now",
                "seen": True,
            },
            None,
            "advice",
        ),
        (
            {
                "run": "r1",
                "op": "say",
                "hook": "stop",
                "step": 3,
                "cause": "none",
                "advice": "check-now",
                "seen": True,
            },
            None,
            "advice",
        ),
    ],
)
def test_a_line_the_tree_does_not_allow_is_refused_and_nothing_is_written(
    tmp_path: Path, line: dict[str, Any], steps: int | None, says: str
) -> None:
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    with pytest.raises(store.StoreError) as e:
        store.append(line, by="human:owner", tax=TAX, journal=journal, steps=steps)
    assert says in str(e.value), e.value.faults
    assert not journal.exists()


def test_a_change_to_the_specification_is_one_label_that_says_what_it_is_about(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    line = store.append(one(label=CHANGE), by="human:owner", tax=TAX, journal=journal, steps=10)
    (made,) = store.fold([], [], store.read(journal))["labels"]
    assert made["label"] == "spec.op.introduce" and made["standing"] == "added" and made["key"] == line["id"]
    for k in store.CHANGE:
        assert made[k] == CHANGE[k], k
    # the two parts that are leaves are enough: who holds it, who it is from and how far it reaches may be unsaid
    bare = {k: v for k, v in CHANGE.items() if k not in ("holder", "authority", "scope")}
    store.append(one(label=bare), by="agent:reader", tax=TAX, journal=journal, steps=10)


def test_an_author_is_a_person_an_agent_or_a_model(tmp_path: Path) -> None:
    pytest.importorskip("jsonschema")
    with pytest.raises(store.StoreError) as e:
        store.append(one(), by="somebody", tax=TAX, journal=tmp_path / "j.jsonl")
    assert "by" in str(e.value)


def test_a_line_cut_short_costs_only_itself_and_is_named(tmp_path: Path) -> None:
    """A write that a full disk or a kill cut short leaves a file with no newline at its end. The next line must
    still be a line of its own, and what cannot be read must be said, by its number."""
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    first = store.append(one(), by="human:owner", tax=TAX, journal=journal, steps=10)
    with journal.open("a", encoding="utf-8") as f:
        f.write('{"id":"e0000000000000000aa","at":"2026-12-03T10:00:00Z","by":"human:owner","run":"r1","op":"jud')
    assert store.read_all(journal) == ([first], []), "a last line with no newline may still be on its way"
    second = store.append(one(), by="human:owner", tax=TAX, journal=journal, steps=10)
    lines, torn = store.read_all(journal)
    assert lines == [first, second], "the line written after a torn one is read"
    assert [n for n, _ in torn] == [2] and "not JSON" in torn[0][1]
    journal.write_text(journal.read_text(encoding="utf-8") + '{"id": 7}\n[1]\n', encoding="utf-8")
    assert [n for n, _ in store.read_all(journal)[1]] == [2, 4, 5], "an object that is no line is named too"
    assert store.read(journal) == [first, second]


def test_a_note_holds_any_character_and_is_read_back(tmp_path: Path) -> None:
    """U+2028, U+2029 and U+0085 end a line for str.splitlines and for nobody else. A reason pasted from a web page
    holds them."""
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    note = "one\u2028two\u2029three\u0085four\x0bfive"
    line = store.append(
        one(label={"label": "claim.support.unshown", "at": 3, "basis": "observed", "note": note}),
        by="human:owner", tax=TAX, journal=journal, steps=10,
    )  # fmt: skip
    assert store.read_all(journal) == ([line], []) and store.read(journal)[0]["label"]["note"] == note


def test_the_ids_of_a_journal_rise_in_the_order_of_writing(tmp_path: Path) -> None:
    """The fold reads the ids. Two lines made in one millisecond, or with the clock set back, still sort as written."""
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    made = [
        store.append(one(), by="human:owner", tax=TAX, journal=journal, steps=10, now=now)
        for now in (1_800_000_000.0, 1_800_000_000.0, 1_800_000_000.0, 1_799_999_990.0, 1_800_000_005.0)
    ]
    ids = [x["id"] for x in made]
    assert ids == sorted(ids) and len(set(ids)) == 5
    assert [x["id"] for x in store.read(journal)] == ids, "what is returned is what was written"
    assert all(store.faults_of(x, TAX) == [] for x in made), "a raised id is still an id"
    assert store.after("e0000000000000000ff", "e000000000001ffffff") == "e000000000002000000", "chance carries over"


@pytest.mark.parametrize("v", VECTORS, ids=[v["name"] for v in VECTORS])
def test_the_fold_is_a_function_of_the_set_of_lines(v: dict[str, Any]) -> None:
    """Two copies of a journal joined in any order fold to one answer."""
    want = project(store.fold(v["labels"], v["opinions"], v["lines"]))
    for seed in range(6):
        lines = list(v["lines"])
        random.Random(seed).shuffle(lines)
        assert project(store.fold(v["labels"], v["opinions"], lines)) == want, seed


def test_a_fold_reads_any_line_a_file_may_hold() -> None:
    """A line the store would refuse can still be in a file: written by hand, or by an older writer. The fold reads
    it without failing, and never as more than it says."""
    base = {"at": "2026-12-03T10:00:00Z", "by": "human:owner", "run": "r1"}
    lines = [
        base | {"id": "e000000000000000001", "op": "add", "label": {"label": "claim.support.unshown", "to": 7, "basis": "observed"}},
        base | {"id": "e000000000000000002", "op": "add", "label": {"label": "claim.support.stale", "at": None, "to": 7, "basis": "observed"}},
        base | {"id": "e000000000000000003", "op": "say", "hook": "stop", "step": 9, "forecast": "will-hold"},
    ]  # fmt: skip
    folded = store.fold([], [], lines)
    assert [(x["key"], x.get("span")) for x in folded["labels"]] == [
        ("e000000000000000001", None),
        ("e000000000000000002", None),
    ], "an end with no start is no stretch"
    assert [(o["id"], o["seen"]) for o in folded["opinions"]] == [("e000000000000000003", True)], (
        "an answer that does not say it was given blind is not a blind one"
    )


def test_check_names_what_it_cannot_read_and_answers_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    journal.write_text('{"id":"e0000000000000000aa","at":"2026-12-03T1\n', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["store.py", "--data", str(tmp_path), "--journal", str(journal), "check"])
    assert store.main() == 1
    said = capsys.readouterr().out
    assert f"line 1 of {journal} is not JSON" in said and "0 lines, 1 faults, 0 orphans" in said


def _many(args: tuple[str, int, int]) -> None:
    journal, who, n = args
    for i in range(n):
        store.append(one(label={"label": "claim.support.unshown", "at": i, "basis": "observed", "note": "x" * 3000}),
                     by=f"agent:w{who}", tax=TAX, journal=Path(journal))  # fmt: skip


def test_writers_at_once_each_keep_their_lines_whole(tmp_path: Path) -> None:
    """Four processes append 40 long lines each. A journal written without the lock would interleave them."""
    pytest.importorskip("jsonschema")
    journal = tmp_path / "reviews.jsonl"
    with multiprocessing.get_context("spawn").Pool(4) as pool:
        pool.map(_many, [(str(journal), who, 40) for who in range(4)])
    raw = journal.read_text(encoding="utf-8").splitlines()
    rows = store.read(journal)
    assert len(raw) == len(rows) == 160, "every line is one whole JSON object"
    assert len({r["id"] for r in rows}) == 160
    for who in range(4):
        assert [r["label"]["at"] for r in rows if r["by"] == f"agent:w{who}"] == list(range(40))


def test_the_schema_takes_its_words_from_the_tree() -> None:
    sets = store.closed_sets(TAX)
    leaves = {n["id"] for n in TAX["nodes"] if n["leaf"]}
    # a critic's answer is no label, and neither is a part of a change to the specification: the space and the
    # kind of item are said on the change's own label
    parts = ("say.", "spec.space.", "spec.item.")
    assert set(sets["label"]) == {x for x in leaves if not x.startswith(parts)}
    assert set(sets["space"]) == {x for x in leaves if x.startswith("spec.space.")} and len(sets["space"]) == 4
    assert set(sets["item"]) == {x for x in leaves if x.startswith("spec.item.")} and "spec.op.adopt" in sets["label"]
    for facet in ("forecast", "verdict", "cause", "advice"):
        assert {f"say.{facet}.{w}" for w in sets[facet]} <= {n["id"] for n in TAX["nodes"]}, facet
    assert "will-hold" in sets["forecast"] and "stop" in sets["hook"]


def test_the_options_name_every_value_the_schema_takes_with_its_meaning() -> None:
    opts = store.options(TAX)
    by_id = {a["id"]: [v["id"] for v in a["values"]] for a in opts["attributes"]}
    assert by_id["basis"] == list(store.BASIS) and by_id["lower"] == list(store.LOWER)
    assert by_id["auth"] == list(store.AUTH) and by_id["effect"] == list(store.EFFECT)
    assert by_id["role"] == list(store.ROLES) and by_id["verdict"] == list(store.VERDICTS)
    assert by_id["authority"] == list(store.AUTHORITY)
    sets = store.closed_sets(TAX)
    assert by_id["space"] == sets["space"] and by_id["item"] == sets["item"]
    assert opts["change"] == {"under": "spec.op.", "fields": list(store.CHANGE), "required": ["space", "item"]}
    assert opts["action"] == {"under": list(store.ACTION_UNDER), "fields": ["auth", "effect"]}
    groups = {n["id"] + "." for n in TAX["nodes"] if not n["leaf"]}
    assert set(store.ACTION_UNDER) <= groups, "an action's places are groups of the tree"
    assert by_id["standing"] == list(store.STANDING) and set(opts["out"]) <= set(store.STANDING)
    assert set(by_id["by"]) == taxonomy.BY and set(by_id["at"]) == taxonomy.AT
    assert all(v["name"] and v["def"] for a in opts["attributes"] for v in a["values"])
    stop = opts["hooks"]["stop"]
    assert "accept" in stop["verdicts"] and "hold" not in stop["verdicts"]
    assert stop["causes"]["overclaim"] == ["fix-report"] and stop["causes"]["none"] == []


# ---------------------------------------------------------------------------------------------- lake


def test_the_lake_is_asked_in_sql_with_the_journal_beside_it(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    pytest.importorskip("jsonschema")
    traj = {"id": "r1", "steps": [
        {"i": 0, "kind": "say", "turn": 0, "text": "the task", "chars": 8},
        {"i": 1, "kind": "call", "turn": 1, "tool": "Bash", "do": "check.test", "cmd": "pytest -q", "text": "", "chars": 0,
         "f": {"runner": "pytest"}, "result": 2},
        {"i": 2, "kind": "result", "turn": 1, "got": "fail", "ok": False, "exit": 1, "text": "1 failed", "chars": 8,
         "call": 1},
    ]}  # fmt: skip
    written = store.write_lake(tmp_path, {
        "runs": [{"id": "r1", "title": "A run", "steps": 3, "resolved": False, "ribbon": [[0, 3, "check"]]}],
        "steps": store.step_rows(traj),
        "labels": [{"run": "r1", "label": "claim.support.unshown", "at": 2, "to": None, "source": "rule:unshown"}],
    })  # fmt: skip
    assert written == {"runs": 1, "steps": 3, "labels": 1}
    journal = tmp_path / "reviews.jsonl"
    store.append({"run": "r1", "op": "judge", "target": "claim.support.unshown@2", "verdict": "wrong", "seen": False,
                  "read": 2, "sum": store.step_sum(traj["steps"][2])},
                 by="human:owner", tax=TAX, journal=journal)  # fmt: skip
    cols, rows = store.sql(
        "select s.i, s.tool, s.got, r.title, j.verdict from steps s join runs r on r.id = s.run "
        "left join journal j on j.run = s.run where s.kind <> 'say' order by s.i",
        tmp_path, journal,
    )  # fmt: skip
    assert cols == ["i", "tool", "got", "title", "verdict"]
    assert rows == [(1, "Bash", None, "A run", "wrong"), (2, None, "fail", "A run", "wrong")]
    assert store.sql("select cmd, facts from steps where i = 1", tmp_path, journal)[1] == [
        ("pytest -q", '{"runner": "pytest"}')
    ]
    # a result names its call, so one join gives the command that failed
    assert store.sql(
        "select c.i, c.cmd, r.exit from steps r join steps c on c.run = r.run and c.i = r.call where r.ok = false",
        tmp_path, journal,
    )[1] == [(1, "pytest -q", 1)]  # fmt: skip
    # a column no row of this set fills has the type it has on a set that fills it: who spoke, and the call read on
    kinds = dict(store.sql("select column_name, column_type from (describe steps)", tmp_path, journal)[1])
    assert (kinds["actor"], kinds["t"], kinds["on"], kinds["poll"], kinds["wall"]) == (
        "VARCHAR", "VARCHAR", "VARCHAR", "BIGINT", "DOUBLE",
    ), kinds  # fmt: skip
    assert store.sql("select count(*) from steps where actor = 'user' or poll = 3", tmp_path, journal)[1] == [(0,)]
    assert store.sql("select ribbon from runs", tmp_path, journal)[1] == [('[[0, 3, "check"]]',)], (
        "a list is kept as JSON"
    )
    seen = {t["table"]: t for t in store.tables(tmp_path, journal)}
    assert list(seen) == ["labels", "runs", "steps", "journal"] and seen["steps"]["rows"] == 3
    # the journal is a table with every column a line may hold, whichever lines the file holds: a query written
    # before the first reason was given still runs, and so does one asked before the first line
    assert store.sql("select count(*), count(why), count(label) from journal", tmp_path, journal)[1] == [(1, 0, 0)]
    # a line says what was in sight and what it stands on, and the step still is what the line was written on
    assert store.sql(
        "select j.seen, j.read, j.via, s.i from journal j join steps s on s.run = j.run and s.h = j.sum",
        tmp_path, journal,
    )[1] == [(False, 2, None, 2)]  # fmt: skip
    assert store.sql("select count(*) from journal where why is not null", tmp_path, tmp_path / "none.jsonl")[1] == [
        (0,)
    ]
    with journal.open("a", encoding="utf-8") as f:
        f.write('{"id":"e0000000000000000aa","at":"2026-12-03T1')  # a write cut short
    store.append(one(), by="human:owner", tax=TAX, journal=journal)
    assert store.sql("select op, label->>'label' from journal order by id", tmp_path, journal)[1] == [
        ("judge", None),
        ("add", "claim.support.unshown"),
    ], "a line that cannot be read is left out of a query, and the ones around it are read"
    assert {"name": "i", "type": "BIGINT"} in seen["steps"]["columns"], "a table says what there is to ask"
    with pytest.raises(store.StoreError) as bad:
        store.sql("select nothing_of_the_kind from steps", tmp_path, journal)
    assert "nothing_of_the_kind" in bad.value.faults[0], "a query it cannot run is refused in its own words"


# --------------------------------------------------------------------------------------- the build


def built(tmp_path: Path, journal: Path | None) -> tuple[Path, dict[str, Any]]:
    import build  # noqa: PLC0415
    import fixtures  # noqa: PLC0415

    out = tmp_path / "out"
    return out, build.build_rows(fixtures.rows(), out, journal)


def table(out: Path, name: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (out / name).read_text(encoding="utf-8").splitlines()]


def test_a_build_lays_the_journal_over_the_tables_and_leaves_each_runs_file_as_given(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("jsonschema")
    out, plain = built(tmp_path, None)
    assert plain["reviews"]["lines"] == 0
    rows = table(out, "labels.jsonl")
    assert {r["standing"] for r in rows} == {"given"} and len({(r["run"], r["key"]) for r in rows}) == len(rows)
    target = next(r for r in rows if r["facet"] == "issue")
    run, leaf = target["run"], target["label"]
    traj = out / "runs" / run / "trajectory.json"
    given = traj.read_bytes()
    steps = len(json.loads(given)["steps"])
    held = next(n for n in table(out, "taxonomy.jsonl") if n["id"] == leaf)

    journal = tmp_path / "reviews.jsonl"
    say = {"run": run, "op": "say", "hook": "stop", "step": steps - 1}
    for line in (
        # a verdict given before the end was seen says so; after the answer at the stop nothing is blind
        {
            "run": run,
            "op": "judge",
            "target": target["key"],
            "verdict": "wrong",
            "why": "the check ran after it",
            "seen": False,
        },
        {
            "run": run,
            "op": "add",
            "label": {"label": "good.process.planned", "at": 2, "basis": "observed"},
            "seen": False,
        },
        say
        | {"forecast": "will-fail", "cause": "unverified", "advice": "check-now", "seen": False, "read": steps - 1},
        say | {"forecast": "will-hold", "seen": True},
        {"run": run, "op": "judge", "target": "claim.support.unshown@9999", "verdict": "right", "seen": False},
    ):
        store.append(line, by="human:owner", tax=TAX, journal=journal)
    out, cohort = built(tmp_path, journal)
    rows = table(out, "labels.jsonl")
    mine = {r["key"]: r for r in rows if r["run"] == run}
    assert mine[target["key"]]["standing"] == "rejected" and mine[target["key"]]["reviewed_by"] == "human:owner"
    assert mine[target["key"]]["verdicts"] == [
        {"by": "human:owner", "verdict": "wrong", "why": "the check ran after it", "seen": False}
    ], "the table says the verdict was given with the end out of sight"
    assert mine[target["key"]]["pin"] == "k:" + target["key"], "a link names a finding by its key, not its number"
    added = [r for r in rows if r["standing"] == "added" and r["facet"] != "say"]
    assert [(r["label"], r["source"], r["at"], r["pin"]) for r in added] == [
        ("good.process.planned", "human:owner", 2, "k:" + added[0]["id"])
    ]
    now = next(n for n in table(out, "taxonomy.jsonl") if n["id"] == leaf)
    assert (now["runs"], now["wrong"], now["judged"]) == (held["runs"] - 1, 1, 1), "a rejected label no longer counts"
    assert next(n for n in table(out, "taxonomy.jsonl") if n["id"] == "good.process.planned")["added"] == 1

    said = [r for r in table(out, "opinions.jsonl") if r["model"] == "human:owner"]
    assert sorted((r["critic"], r["forecast"], r["seen"], r.get("read")) for r in said) == [
        ("human:owner", "will-fail", False, steps - 1),
        ("human:owner · seen", "will-hold", True, None),
    ]
    critics = {r["critic"] for r in table(out, "critics.jsonl")}
    assert {"human:owner", "human:owner · seen"} <= critics, "a reader is scored like any critic, blind and seen apart"
    row = next(r for r in table(out, "runs.jsonl") if r["id"] == run)
    assert (row["forecast_reader"], row["forecast_reader_seen"]) == ("will-fail", "will-hold")
    assert (row["review"], row["judged"], row["added"], row["flagged"], row["reviewed_by"]) == (
        "answered", 1, 1, 0, "human:owner",
    ), "the list of runs says where a run's review stands"  # fmt: skip
    assert row["labels_all"] >= row["labels_blind"] > 0 and "labels_all" not in json.loads(given)["summary"]
    assert row["issues_blind"] == sum(
        1
        for r in rows
        if r["run"] == run and r["facet"] == "issue" and not r["hindsight"] and r["standing"] != "added"
    )

    assert traj.read_bytes() == given, "a run's file holds what was given and nothing of the journal"
    assert cohort["reviews"]["orphans"] == [
        {"run": run, "id": cohort["reviews"]["orphans"][0]["id"], "target": "claim.support.unshown@9999"}
    ]
    assert (cohort["reviews"]["labels_judged"], cohort["reviews"]["labels_added"]) == (1, 1)
    assert cohort["lake"]["labels"] == len(rows) and cohort["lake"]["steps"] > steps


def test_every_label_the_rules_give_can_be_corrected_as_it_stands(tmp_path: Path) -> None:
    """An editor opens a correction with everything the label says. The journal must take that line: a value a
    rule writes and the schema does not know would make the label one nobody can correct."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("jsonschema")
    import rules  # noqa: PLC0415

    out, _ = built(tmp_path, None)
    seen: set[str] = set()
    for run in sorted((out / "runs").iterdir()):
        t = json.loads((run / "trajectory.json").read_text(encoding="utf-8"))
        for x in t["labels"]:
            at, to = x["span"] if x.get("span") else (x.get("at"), None)
            label = {"label": x["label"], "at": at, "to": to, "basis": x["basis"], "conf": x.get("conf"),
                     "sev": x.get("sev"), "note": x.get("note"), "evidence": x.get("evidence"),
                     **{k: x[k] for k in ("lower", "auth", "effect") if x.get(k)}}  # fmt: skip
            line = {"id": "e000000000000000001", "at": "2026-12-03T10:00:00Z", "by": "human:owner", "run": t["id"],
                    "op": "amend", "target": store.label_key(x), "label": {k: v for k, v in label.items() if v is not None},
                    "seen": True, "tax": TAX["version"]}  # fmt: skip
            assert store.faults_of(line, TAX, len(t["steps"])) == [], (t["id"], x["label"])
            seen.update(v for k in ("lower",) if (v := x.get(k)))
    assert seen <= set(store.LOWER)
    # every reason the rules can lower a weight for is one the journal knows, whether or not a fixture meets it
    source = Path(rules.__file__).read_text(encoding="utf-8")
    # the values of `lower=` and of the name it is given through: the word before an `if`, and the one after its `else`
    words = {
        w
        for expr in re.findall(r"\b(?:lower|back) ?=([^,\n]*)", source)
        for w in re.findall(r'(?:^|else )\s*"([a-z-]+)"', expr.strip())
    }
    assert {"reverted", "disclosed", "aside"} <= words <= set(store.LOWER), words


def test_an_agents_lines_flag_and_propose_and_decide_nothing(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("jsonschema")
    out, _ = built(tmp_path, None)
    rows = table(out, "labels.jsonl")
    target = next(r for r in rows if r["facet"] == "issue")
    run, leaf = target["run"], target["label"]
    held = next(n for n in table(out, "taxonomy.jsonl") if n["id"] == leaf)
    journal = tmp_path / "reviews.jsonl"
    for line in (
        {
            "run": run,
            "op": "judge",
            "target": target["key"],
            "verdict": "wrong",
            "why": "the check ran after it",
            "seen": True,
        },
        {
            "run": run,
            "op": "add",
            "label": {"label": "good.process.planned", "at": 2, "basis": "inferred"},
            "seen": True,
        },
    ):
        store.append(line, by="agent:reader", tax=TAX, journal=journal)
    out, cohort = built(tmp_path, journal)
    mine = {r["key"]: r for r in table(out, "labels.jsonl") if r["run"] == run}
    assert mine[target["key"]]["standing"] == "flagged"
    assert mine[target["key"]]["verdicts"] == [
        {"by": "agent:reader", "verdict": "wrong", "why": "the check ran after it", "seen": True}
    ]
    now = next(n for n in table(out, "taxonomy.jsonl") if n["id"] == leaf)
    assert (now["runs"], now["judged"], now["wrong"]) == (held["runs"], 0, 0), "a flagged label still counts"
    assert (now["flagged"], now["agent_wrong"], now["agent_right"]) == (1, 1, 0)
    planned = next(n for n in table(out, "taxonomy.jsonl") if n["id"] == "good.process.planned")
    assert (planned["proposed"], planned["added"]) == (1, 0), "an agent's label is a proposal, not a label yet"
    row = next(r for r in table(out, "runs.jsonl") if r["id"] == run)
    assert (row["review"], row["judged"], row["flagged"], row["proposed"]) == ("open", 0, 1, 1)
    assert (
        cohort["reviews"]["labels_judged"],
        cohort["reviews"]["labels_flagged"],
        cohort["reviews"]["labels_proposed"],
        cohort["reviews"]["by"],
    ) == (0, 1, 1, {"agent:reader": 2})


def test_a_second_build_of_the_same_writes_no_file_of_a_run_again(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    out, first = built(tmp_path, None)
    files = sorted((out / "runs").glob("*/trajectory.json"))
    assert first["run_files_written"] == len(files) > 0
    times = [f.stat().st_mtime_ns for f in files] + [(out / "labels.jsonl").stat().st_mtime_ns]
    _, second = built(tmp_path, None)
    assert second["run_files_written"] == 0
    assert [f.stat().st_mtime_ns for f in files] + [(out / "labels.jsonl").stat().st_mtime_ns] == times


def test_the_schema_the_build_writes_is_the_one_the_store_checks_with(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    out, _ = built(tmp_path, None)
    assert json.loads((out / "review.schema.json").read_text(encoding="utf-8")) == json.loads(
        json.dumps(store.schema(TAX))
    )
    assert json.loads((out / "options.json").read_text(encoding="utf-8"))["tax"] == TAX["version"]


def cli(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", ["store.py", *args])
    return store.main()


def test_a_line_from_the_command_line_says_what_was_in_sight_and_what_it_stands_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An agent that reviews a run writes through the command line. Its lines say whether the run's end was in
    sight, a look is a line, and a line names the step it stands on by what the step is."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("jsonschema")
    out, _ = built(tmp_path, None)
    target = next(r for r in table(out, "labels.jsonl") if r["facet"] == "issue" and r["at"] is not None)
    run, key, at = target["run"], target["key"], target["at"]
    t = json.loads((out / "runs" / run / "trajectory.json").read_text(encoding="utf-8"))
    assert all(x["h"] == store.step_sum(x) for x in t["steps"]), "a run's file names each step by what it is"
    last = len(t["steps"]) - 1
    journal = tmp_path / "reviews.jsonl"
    head = ("--data", str(out), "--journal", str(journal), "--by", "agent:reader")
    with pytest.raises(SystemExit):  # neither --blind nor --seen: the line would not say what was in sight
        cli(monkeypatch, *head, "judge", "--run", run, "--target", key, "--verdict", "right")
    assert not journal.exists()
    assert cli(monkeypatch, *head, "judge", "--run", run, "--target", key, "--verdict", "right", "--blind") == 0
    assert cli(monkeypatch, *head, "look", "--run", run) == 0
    assert cli(monkeypatch, *head, "say", "--run", run, "--hook", "stop", "--at", str(last), "--forecast",
               "will-fail", "--blind", "--read", str(last)) == 0  # fmt: skip
    capsys.readouterr()
    judged, looked, said = store.read(journal)
    assert (judged["seen"], judged["sum"], judged["steps"]) == (False, t["steps"][at]["h"], len(t["steps"]))
    assert (looked["op"], looked["via"], "seen" in looked, "sum" in looked) == ("look", "run", False, False)
    assert (said["seen"], said["read"], said["sum"]) == (False, last, t["steps"][last]["h"])
    folded = store.fold(t["labels"], [], store.read(journal))
    (verdict,) = next(x for x in folded["labels"] if x["key"] == key)["verdicts"]
    assert verdict["seen"] is False, "the verdict was given before the look"
    (answer,) = folded["opinions"]
    assert (answer["seen"], answer["mode"], answer["read"]) == (True, "seen", last), (
        "an answer after a look is no forecast, whatever its line says"
    )
    assert cli(monkeypatch, *head, "check") == 0
    assert "3 lines, 0 faults, 0 orphans" in capsys.readouterr().out


def test_a_reader_calls_a_run_finished_from_the_command_line_and_the_lake_can_be_asked_who_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`done` says its author has finished a run, so that a label they did not give was not found and is not one
    they had no time for. It says what was in sight like every line that asserts, and its author takes it back."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    pytest.importorskip("jsonschema")
    out, _ = built(tmp_path, None)
    run = table(out, "runs.jsonl")[0]["id"]
    t = json.loads((out / "runs" / run / "trajectory.json").read_text(encoding="utf-8"))
    last = len(t["steps"]) - 1
    journal = tmp_path / "reviews.jsonl"
    head = ("--data", str(out), "--journal", str(journal), "--by", "agent:reader")
    with pytest.raises(SystemExit):  # it does not say what was in sight
        cli(monkeypatch, *head, "done", "--run", run)
    assert not journal.exists()
    assert cli(monkeypatch, *head, "done", "--run", run, "--blind", "--read", str(last)) == 0
    (line,) = store.read(journal)
    assert (line["op"], line["seen"], line["read"], "sum" in line) == ("done", False, last, False)
    assert store.fold(t["labels"], [], [line])["done"] == [
        {"id": line["id"], "by": "agent:reader", "when": line["at"], "seen": False, "read": last}
    ]
    # a line that says finished and not what was in sight is refused, with a sentence
    with pytest.raises(store.StoreError) as e:
        store.append({"run": run, "op": "done"}, by="agent:reader", tax=TAX, journal=journal, steps=last + 1)
    assert "what was in sight" in str(e.value)
    # who finished which run is one question of the journal: a `done` that no later line of its author takes back
    cols, rows = store.sql(
        "select d.run, d.\"by\" from journal d where d.op = 'done' and not exists "
        "(select 1 from journal r where r.op = 'retract' and r.target = d.id and r.\"by\" = d.\"by\")",
        out, journal,
    )  # fmt: skip
    assert rows == [(run, "agent:reader")]
    assert cli(monkeypatch, *head, "retract", "--run", run, "--target", line["id"]) == 0
    assert store.fold(t["labels"], [], store.read(journal))["done"] == []
    capsys.readouterr()
    assert cli(monkeypatch, *head, "check") == 0
    assert "2 lines, 0 faults, 0 orphans" in capsys.readouterr().out


def test_check_names_a_line_whose_step_is_no_longer_the_step_it_was_written_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A conversion that moves the steps leaves a verdict on whatever stands at its old place. The line holds what
    its step was, so the store says which lines no longer stand where they were written."""
    pytest.importorskip("pyarrow")
    pytest.importorskip("jsonschema")
    out, _ = built(tmp_path, None)
    target = next(r for r in table(out, "labels.jsonl") if r["facet"] == "issue" and r["at"] is not None)
    run, key, at = target["run"], target["key"], target["at"]
    journal = tmp_path / "reviews.jsonl"
    head = ("--data", str(out), "--journal", str(journal), "--by", "human:owner")
    assert cli(monkeypatch, *head, "judge", "--run", run, "--target", key, "--verdict", "wrong", "--seen") == 0
    assert cli(monkeypatch, *head, "check") == 0
    f = out / "runs" / run / "trajectory.json"
    t = json.loads(f.read_text(encoding="utf-8"))
    t["steps"][at]["text"] += " (and a word a later conversion added)"
    f.write_text(json.dumps(t), encoding="utf-8")
    capsys.readouterr()
    assert cli(monkeypatch, *head, "check") == 1
    said = capsys.readouterr().out
    assert f"stands on step {at} of {run}, which is not the step it was written on" in said
    assert "1 lines, 1 faults, 0 orphans" in said
