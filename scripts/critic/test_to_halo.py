"""Unit tests for ``scripts/critic/to_halo.py``: verdicts, shape checks, middle-cutting, determinism, and I/O."""

from __future__ import annotations

import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import to_halo  # noqa: E402

_WORD_RE = re.compile(r"\S+")


class FakeTokenizer:
    """Whitespace word tokenizer with exact character offsets and deterministic chat-template overhead.

    ``cut_overhead`` injects extra tokens whenever the cut marker appears, exercising ``fit``'s retry shrink loop.
    """

    def __init__(self, *, turn_overhead: int = 2, cut_overhead: int = 0) -> None:
        self.turn_overhead = turn_overhead
        self.cut_overhead = cut_overhead
        self.template_calls = 0

    def __call__(
        self, text: str, *, add_special_tokens: bool, return_offsets_mapping: bool
    ) -> dict[str, list[tuple[int, int]]]:
        assert not add_special_tokens
        assert return_offsets_mapping
        return {"offset_mapping": [(m.start(), m.end()) for m in _WORD_RE.finditer(text)]}

    def apply_chat_template(
        self, messages: list[dict[str, str]], *, tokenize: bool, return_dict: bool
    ) -> dict[str, list[int]]:
        assert tokenize and return_dict
        self.template_calls += 1
        total = 1  # BOS
        for msg in messages:
            words = _WORD_RE.findall(msg["content"])
            total += self.turn_overhead + len(words)
            if "characters of the run cut here to fit" in msg["content"]:
                total += self.cut_overhead
        return {"input_ids": list(range(total))}


def make_row(
    row_id: str = "r1",
    *,
    system: str = "sys prompt",
    user: str = "head words middle words tail words",
    assistant: str = 'HOLD\n{"verdict":"quiet"}',
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": row_id,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
    }
    if extra:
        row.update(extra)
    return row


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("HOLD", "HOLD"),
        ("FAIL", "FAIL"),
        ('HOLD\n{"why": "ok"}', "HOLD"),
        ('FAIL {"cause": "bad"}', "FAIL"),
        ("  \n\tHOLD\n{}", "HOLD"),
        ("\tFAIL\trest", "FAIL"),
        ("hold\n{}", None),
        ("fail\n{}", None),
        ("HOLD:\n{}", None),
        ("PASS\n{}", None),
        ('{"advice":"none","forecast":"likely-hold"}', None),
        ("", None),
        ("   \n\t ", None),
    ],
)
def test_verdict_extracts_exact_hold_or_fail_prefix(content: str, expected: str | None) -> None:
    msgs = make_row(assistant=content)["messages"]
    assert to_halo.verdict(msgs) == expected


@pytest.mark.parametrize(
    ("bad_row", "expected_error"),
    [
        ("not-a-dict", "roles"),
        ({}, "roles"),
        ({"messages": "not-a-list"}, "roles"),
        ({"messages": [None, None, None]}, "roles"),
        (
            {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "HOLD"}]},
            "roles",
        ),
        (
            {
                "messages": [
                    {"role": "user", "content": "u"},
                    {"role": "system", "content": "s"},
                    {"role": "assistant", "content": "HOLD"},
                ]
            },
            "roles",
        ),
        (
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": "u"},
                    {"role": "assistant", "content": "HOLD"},
                    {"role": "user", "content": "extra"},
                ]
            },
            "roles",
        ),
        (make_row(system=""), "empty"),
        (make_row(system="   \n"), "empty"),
        (make_row(user=""), "empty"),
        (make_row(user="\t "), "empty"),
        (make_row(assistant=""), "empty"),
        (
            {
                "messages": [
                    {"role": "system", "content": "s"},
                    {"role": "user", "content": [{"type": "text", "text": "u"}]},
                    {"role": "assistant", "content": "HOLD"},
                ]
            },
            "empty",
        ),
        (make_row(assistant='{"advice":"none"}'), "no-verdict"),
        (make_row(assistant="MAYBE\n{}"), "no-verdict"),
    ],
)
def test_shape_error_rejects_invalid_rows(bad_row: Any, expected_error: str) -> None:
    assert to_halo.shape_error(bad_row) == expected_error


def test_cut_middle_preserves_head_tail_and_reports_cut_chars() -> None:
    words = [f"w{i:03d}" for i in range(40)]
    text = " ".join(words)
    tok = FakeTokenizer()
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    cut = to_halo.cut_middle(text, offsets, keep=12, head_share=0.25)
    # 12 * 0.25 = 3 head tokens, 9 tail tokens
    head_expected = " ".join(words[:3])
    tail_expected = " ".join(words[-9:])
    assert cut.startswith(head_expected)
    assert cut.endswith(tail_expected)
    assert "w015" not in cut
    removed_chars = len(text) - len(head_expected) - len(tail_expected)
    assert f"[... {removed_chars} characters of the run cut here to fit ...]" in cut

    # Boundary head_share values
    tail_only = to_halo.cut_middle(text, offsets, keep=5, head_share=0.0)
    assert tail_only.endswith(" ".join(words[-5:]))
    assert "w000" not in tail_only

    head_only = to_halo.cut_middle(text, offsets, keep=5, head_share=1.0)
    assert head_only.startswith(" ".join(words[:5]))
    assert "w039" not in head_only

    # Unchanged when keep >= len(offsets)
    assert to_halo.cut_middle(text, offsets, keep=len(offsets), head_share=0.25) == text
    assert to_halo.cut_middle(text, offsets, keep=len(offsets) + 10, head_share=0.25) == text

    # Non-positive keep or overlapping offsets never emit negative character counts
    assert to_halo.cut_middle(text, offsets, keep=0, head_share=0.25) == to_halo.MARKER.format(n=len(text))
    overlapping = [(0, 6), (2, 8), (4, 10)]
    assert to_halo.cut_middle("abcdefghij", overlapping, keep=2, head_share=0.5) == "abcdefghij"


def test_fit_keeps_within_budget_and_cuts_middle_to_exact_max_length() -> None:
    tok = FakeTokenizer(turn_overhead=2, cut_overhead=0)
    long_user = " ".join(f"tok{i:03d}" for i in range(120))
    row = make_row(
        row_id="long-1",
        system="system rules stay whole",
        user=long_user,
        assistant='FAIL\n{"why":"last test failed"}',
        extra={"weight": 0.75, "meta": "ignored"},
    )
    original_user = row["messages"][1]["content"]

    def count(msgs: list[dict[str, str]]) -> int:
        return len(tok.apply_chat_template(msgs, tokenize=True, return_dict=True)["input_ids"])

    # Exact fit -> kept verbatim, no extra keys carried
    exact_len = count(row["messages"])
    kept, status = to_halo.fit(row, count, tok, max_length=exact_len, head_share=0.25)
    assert status == "kept"
    assert kept is not None
    assert set(kept.keys()) == {"id", "messages"}
    assert kept["messages"][1]["content"] == original_user

    # Over by 1 token -> must cut and fit <= max_length
    budget = exact_len - 1
    fitted, status = to_halo.fit(row, count, tok, max_length=budget, head_share=0.25)
    assert status == "cut"
    assert fitted is not None
    assert count(fitted["messages"]) <= budget
    # System and assistant turns are never touched; original row is not mutated
    assert fitted["messages"][0]["content"] == row["messages"][0]["content"]
    assert fitted["messages"][2]["content"] == row["messages"][2]["content"]
    assert row["messages"][1]["content"] == original_user
    # Head and tail of user prompt survived
    assert fitted["messages"][1]["content"].startswith("tok000 tok001")
    assert fitted["messages"][1]["content"].endswith("tok118 tok119")
    assert "characters of the run cut here to fit" in fitted["messages"][1]["content"]


def test_fit_handles_tight_budget_and_retokenization_expansion() -> None:
    # cut_overhead=5 forces the shrink loop to iterate after the first cut exceeds max_length
    tok = FakeTokenizer(turn_overhead=2, cut_overhead=5)
    user = " ".join(f"u{i}" for i in range(80))
    row = make_row(system="sys", user=user, assistant="HOLD\nok")

    def count(msgs: list[dict[str, str]]) -> int:
        return len(tok.apply_chat_template(msgs, tokenize=True, return_dict=True)["input_ids"])

    # Rest is 1 (BOS) + (2+1) + 2 + (2+2) = 10; marker is 10 words + 5 overhead = 15.
    # Tight budget 35 leaves < 32 tokens after rest (old hardcoded -32 dropped this!).
    fitted, status = to_halo.fit(row, count, tok, max_length=35, head_share=0.25)
    assert status == "cut"
    assert fitted is not None
    assert count(fitted["messages"]) <= 35
    assert fitted["messages"][1]["content"].startswith("u0")
    assert fitted["messages"][1]["content"].endswith("u79")

    # Budget too small for system + assistant + marker -> dropped cleanly
    dropped, status = to_halo.fit(row, count, tok, max_length=15, head_share=0.25)
    assert dropped is None
    assert status == "too-long-without-the-run"


def test_convert_drops_invalid_respects_limit_and_avoids_double_tokenizing() -> None:
    tok = FakeTokenizer(turn_overhead=2, cut_overhead=2)
    rows = [
        make_row("bad-verdict", assistant='{"advice":"none"}'),
        {"id": "bad-roles", "messages": [{"role": "user", "content": "hi"}]},
        make_row("bad-empty", user="   "),
        make_row("too-long-sys", system=" ".join(f"s{i}" for i in range(50)), user="a b c", assistant="HOLD"),
        make_row("ok-kept", user="short run", assistant="HOLD\nok"),
        make_row("ok-cut", user=" ".join(f"w{i}" for i in range(60)), assistant="FAIL\nbad"),
        make_row("after-limit", user="short run 2", assistant="HOLD"),
    ]

    out, summary = to_halo.convert(rows, tok, max_length=40, head_share=0.25, limit=2)
    assert [r["id"] for r in out] == ["ok-kept", "ok-cut"]
    assert summary["written"] == 2
    assert summary["done"] == {
        "no-verdict": 1,
        "roles": 1,
        "empty": 1,
        "too-long-without-the-run": 1,
        "kept": 1,
        "cut": 1,
    }
    assert summary["verdicts"] == {"HOLD": 1, "FAIL": 1}
    assert summary["max_length"] == 40
    assert 0 < summary["tokens_p50"] <= summary["tokens_max"] <= 40

    # Verify memoization: ok-kept called apply_chat_template only once (not twice)
    tok_single = FakeTokenizer()
    to_halo.convert([make_row("one", user="short", assistant="HOLD")], tok_single, max_length=50)
    assert tok_single.template_calls == 1


def test_convert_is_deterministic_and_validates_arguments() -> None:
    rows = [
        make_row("a", user=" ".join(f"a{i}" for i in range(70)), assistant="HOLD\n1"),
        make_row("b", user="short", assistant="FAIL\n2"),
    ]
    out1, sum1 = to_halo.convert(rows, FakeTokenizer(), max_length=45, head_share=0.3)
    out2, sum2 = to_halo.convert(rows, FakeTokenizer(), max_length=45, head_share=0.3)
    assert out1 == out2
    assert sum1 == sum2

    with pytest.raises(ValueError, match="max_length"):
        to_halo.convert(rows, FakeTokenizer(), max_length=0)
    with pytest.raises(ValueError, match="head_share"):
        to_halo.convert(rows, FakeTokenizer(), max_length=45, head_share=1.5)
    with pytest.raises(ValueError, match="limit"):
        to_halo.convert(rows, FakeTokenizer(), max_length=45, limit=0)


def test_plain_and_gzip_io_and_cli_round_trip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        make_row("plain-1", user="café naïve " + " ".join(f"x{i}" for i in range(50)), assistant="HOLD\n✓"),
        make_row("bad-1", assistant='{"json": true}'),
        make_row("plain-2", user="short task", assistant="FAIL\nreason"),
    ]
    plain_in = tmp_path / "in.jsonl"
    gz_in = tmp_path / "in.jsonl.gz"
    lines = "\n\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n\n"
    plain_in.write_text(lines, encoding="utf-8")
    with gzip.open(gz_in, "wt", encoding="utf-8") as fh:
        fh.write(lines)

    assert list(to_halo.read_rows(plain_in)) == rows
    assert list(to_halo.read_rows(gz_in)) == rows

    monkeypatch.setattr(to_halo, "load_tokenizer", lambda _model: FakeTokenizer())
    out_plain = tmp_path / "sub" / "out_plain.jsonl"
    out_gz = tmp_path / "sub" / "out_gz.jsonl"

    assert to_halo.main([str(plain_in), str(out_plain), "--max-length", "40"]) == 0
    summary_plain = json.loads(capsys.readouterr().out)
    assert to_halo.main([str(gz_in), str(out_gz), "--max-length", "40"]) == 0
    summary_gz = json.loads(capsys.readouterr().out)

    assert summary_plain == summary_gz
    assert out_plain.read_text(encoding="utf-8") == out_gz.read_text(encoding="utf-8")
    written = list(to_halo.read_rows(out_plain))
    assert [r["id"] for r in written] == ["plain-1", "plain-2"]
    # UTF-8 preserved verbatim (ensure_ascii=False)
    assert "café" in out_plain.read_text(encoding="utf-8")
    assert "✓" in out_plain.read_text(encoding="utf-8")


def test_cli_fails_when_no_row_fits_or_args_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_in = tmp_path / "bad.jsonl"
    bad_in.write_text(json.dumps(make_row("old", assistant='{"advice":"none"}')) + "\n", encoding="utf-8")
    out_path = tmp_path / "should_not_exist.jsonl"
    monkeypatch.setattr(to_halo, "load_tokenizer", lambda _model: FakeTokenizer())

    with pytest.raises(SystemExit, match="no row of"):
        to_halo.main([str(bad_in), str(out_path), "--max-length", "40"])
    assert not out_path.exists()
    err_summary = json.loads(capsys.readouterr().err)
    assert err_summary["written"] == 0
    assert err_summary["done"] == {"no-verdict": 1}

    for bad_flags in (
        ["--max-length", "0"],
        ["--max-length", "40", "--head-share", "1.1"],
        ["--max-length", "40", "--limit", "0"],
    ):
        with pytest.raises(SystemExit) as exc:
            to_halo.main([str(bad_in), str(out_path), *bad_flags])
        assert exc.value.code == 2
