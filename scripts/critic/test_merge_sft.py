"""Unit tests for ``scripts/critic/merge_sft.py``: overlap refusal, determinism, capping/balancing, and verdict checks."""

from __future__ import annotations

import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import merge_sft  # noqa: E402
import to_halo  # noqa: E402


def _write_stage1_dir(
    root: Path,
    rows: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    gzip_chats: bool = False,
) -> Path:
    """Create a synthetic Stage-1 directory from ``(index_row, chat_row)`` pairs."""
    root.mkdir(parents=True, exist_ok=True)
    by_side: dict[str, list[dict[str, Any]]] = {s: [] for s in merge_sft.SIDES}
    with (root / "index.jsonl").open("w", encoding="utf-8") as idx_fh:
        for idx_row, chat_row in rows:
            idx_fh.write(json.dumps(idx_row) + "\n")
            by_side[idx_row["side"]].append(chat_row)
    for side in merge_sft.SIDES:
        out_file = root / (f"{side}.jsonl.gz" if gzip_chats else f"{side}.jsonl")
        opener = gzip.open if gzip_chats else open
        with opener(out_file, "wt", encoding="utf-8") as fh:
            for chat in by_side[side]:
                fh.write(json.dumps(chat) + "\n")
    return root


def _make_pair(
    row_id: str,
    *,
    side: str = "train",
    source: str = "swe",
    set_name: str = "swe-s01",
    label: str = "HOLD",
    hook: str = "stop",
    repo: str = "org/repo-a",
    run: str = "run-1",
    item_id: str = "",
    tokens: int = 1200,
    chat_label: str | None = None,
    extra_chat: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    idx_row: dict[str, Any] = {
        "id": row_id,
        "side": side,
        "source": source,
        "set": set_name,
        "label": label,
        "hook": hook,
        "repo": repo,
        "run": run,
        "tokens": tokens,
    }
    if item_id:
        idx_row["item_id"] = item_id
    verdict_word = label if chat_label is None else chat_label
    chat_row: dict[str, Any] = {
        "id": row_id,
        "messages": [
            {"role": "system", "content": "Judge HOLD or FAIL."},
            {"role": "user", "content": f"Trajectory for {row_id} in {repo}."},
            {"role": "assistant", "content": f'{verdict_word}\n{{"verdict":"quiet"}}'},
        ],
    }
    if extra_chat:
        chat_row.update(extra_chat)
    return idx_row, chat_row


def _build_two_domain_fixture(tmp_path: Path) -> tuple[Path, Path]:
    dir_a_rows = []
    # 40 SWE train rows across 2 sets, 50/50 HOLD/FAIL + 20 pre/post rows
    for i in range(40):
        label = "HOLD" if i % 2 == 0 else "FAIL"
        hook = "stop" if i < 20 else ("post" if i < 30 else "pre")
        set_name = "swe-s01" if i % 2 == 0 else "swe-s02"
        dir_a_rows.append(
            _make_pair(
                f"a/swe/{i}",
                side="train",
                source="swe",
                set_name=set_name,
                label=label,
                hook=hook,
                repo=f"swe/train-{i % 5}",
                run=f"run-a-train-{i}",
                tokens=2000 + i * 10,
                extra_chat={"should_be_stripped": True},
            )
        )
    # 4 PTB train rows
    for i in range(4):
        dir_a_rows.append(
            _make_pair(
                f"a/ptb/{i}",
                side="train",
                source="ptb",
                set_name="ptb-p01",
                label="HOLD" if i < 2 else "FAIL",
                hook="stop",
                repo=f"ptb/train-{i}",
                run=f"run-ptb-{i}",
                tokens=1500,
            )
        )
    # Validation & test in dir A
    for i in range(6):
        dir_a_rows.append(
            _make_pair(
                f"a/val/{i}",
                side="validation",
                source="swe",
                set_name="swe-s01",
                label="HOLD" if i % 2 == 0 else "FAIL",
                hook="stop" if i < 4 else "post",
                repo=f"swe/val-{i}",
                run=f"run-a-val-{i}",
            )
        )
    for i in range(6):
        dir_a_rows.append(
            _make_pair(
                f"a/test/{i}",
                side="test",
                source="swe",
                set_name="swe-s01",
                label="HOLD" if i % 2 == 0 else "FAIL",
                hook="stop",
                repo=f"swe/test-{i}",
                run=f"run-a-test-{i}",
            )
        )

    dir_b_rows = []
    # Shares repo swe/train-0 and run-a-train-0 on the SAME side (train) — allowed!
    for i in range(4):
        dir_b_rows.append(
            _make_pair(
                f"b/swe/{i}",
                side="train",
                source="swe",
                set_name="open-swe-v2",
                label="HOLD" if i % 2 == 0 else "FAIL",
                hook="stop",
                repo="swe/train-0",
                run="run-a-train-0" if i == 0 else f"run-b-swe-{i}",
                tokens=5000,
            )
        )
    # 8 terminal train rows + 2 browser train rows
    for i in range(8):
        dir_b_rows.append(
            _make_pair(
                f"b/term/{i}",
                side="train",
                source="terminal",
                set_name="harbor-tb2",
                label="HOLD" if i % 2 == 0 else "FAIL",
                hook="stop",
                repo=f"term/train-{i}",
                run=f"run-b-term-{i}",
                tokens=4200,
            )
        )
    for i in range(2):
        dir_b_rows.append(
            _make_pair(
                f"b/browser/{i}",
                side="train",
                source="browser",
                set_name="agentrewardbench-blind",
                label="HOLD" if i == 0 else "FAIL",
                hook="stop",
                repo=f"browser/train-{i}",
                run=f"run-b-browser-{i}",
                tokens=3500,
            )
        )
    for i in range(2):
        dir_b_rows.append(
            _make_pair(
                f"b/val/{i}",
                side="validation",
                source="terminal",
                set_name="harbor-tb2",
                label="HOLD" if i == 0 else "FAIL",
                hook="stop",
                repo=f"term/val-{i}",
                run=f"run-b-val-{i}",
            )
        )
    for i in range(2):
        dir_b_rows.append(
            _make_pair(
                f"b/test/{i}",
                side="test",
                source="browser",
                set_name="agentrewardbench-blind",
                label="HOLD" if i == 0 else "FAIL",
                hook="stop",
                repo=f"browser/test-{i}",
                run=f"run-b-test-{i}",
            )
        )

    dir_a = _write_stage1_dir(tmp_path / "dir_a", dir_a_rows)
    dir_b = _write_stage1_dir(tmp_path / "dir_b", dir_b_rows, gzip_chats=True)
    return dir_a, dir_b


def test_clean_merge_outputs_halo_schema_and_tracks_same_side_shares(tmp_path: Path) -> None:
    dir_a, dir_b = _build_two_domain_fixture(tmp_path)
    out = tmp_path / "merged"

    manifest = merge_sft.merge_datasets([dir_a, dir_b], out_dir=out, seed=7)
    assert manifest["integrity"] == {
        "duplicate_ids": 0,
        "cross_split_repo_overlaps": 0,
        "cross_split_run_overlaps": 0,
        "cross_split_item_id_overlaps": 0,
        "shared_repos_same_side": 1,
        "shared_runs_same_side": 1,
    }
    assert manifest["output_counts"]["by_side"] == {"train": 58, "validation": 8, "test": 8}
    assert (out / "manifest.json").is_file()

    for side, expected_n in (("train", 58), ("validation", 8), ("test", 8)):
        rows = list(to_halo.read_rows(out / f"{side}.jsonl"))
        assert len(rows) == expected_n
        assert manifest["files"][side]["rows"] == expected_n
        for row in rows:
            assert set(row.keys()) == {"id", "messages"}
            assert to_halo.shape_error(row) is None
            assert to_halo.verdict(row["messages"]) in ("HOLD", "FAIL")


@pytest.mark.parametrize(
    ("conflict_kind", "pair_a", "pair_b"),
    [
        (
            "cross-split repo",
            _make_pair("r1", side="train", repo="shared/repo", run="run-1"),
            _make_pair("r2", side="test", repo="shared/repo", run="run-2"),
        ),
        (
            "cross-split run",
            _make_pair("r1", side="train", repo="", run="same-run"),
            _make_pair("r2", side="validation", repo="", run="same-run"),
        ),
        (
            "cross-split item_id",
            _make_pair("r1", side="validation", repo="org/a", run="run-1", item_id="item-99"),
            _make_pair("r2", side="test", repo="org/b", run="run-2", item_id="item-99"),
        ),
        (
            "duplicate-id",
            _make_pair("dup-id", side="train", repo="org/a", run="run-1"),
            _make_pair("dup-id", side="train", repo="org/b", run="run-2"),
        ),
    ],
)
def test_refuses_cross_split_overlaps_and_duplicate_ids(
    tmp_path: Path,
    conflict_kind: str,
    pair_a: tuple[dict[str, Any], dict[str, Any]],
    pair_b: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    dir_a = _write_stage1_dir(tmp_path / "a", [pair_a])
    dir_b = _write_stage1_dir(tmp_path / "b", [pair_b])
    out = tmp_path / "should_not_exist"

    with pytest.raises(merge_sft.OverlapError) as exc:
        merge_sft.merge_datasets([dir_a, dir_b], out_dir=out)
    assert exc.value.kind == conflict_kind
    assert not out.exists()


def test_capping_and_balancing_preserve_verdicts_and_leave_eval_splits_untouched(tmp_path: Path) -> None:
    dir_a, dir_b = _build_two_domain_fixture(tmp_path)
    out = tmp_path / "balanced"

    manifest = merge_sft.merge_datasets(
        [dir_a, dir_b],
        out_dir=out,
        cap_per_source=12,
        balance="sqrt",
        max_upsample=3.0,
        seed=42,
    )
    train_by_src = manifest["output_counts"]["by_side_and_source"]["train"]
    # SWE was 44 in train, capped to 12, then sqrt-balanced <= 12
    assert train_by_src["swe"] <= 12
    # Smaller domains (browser=2, ptb=4) are upsampled up to max_upsample=3.0x
    assert 2 <= train_by_src["browser"] <= 6
    assert 4 <= train_by_src["ptb"] <= 12
    # Eval splits stay 100% unmodified
    assert manifest["output_counts"]["by_side"]["validation"] == 8
    assert manifest["output_counts"]["by_side"]["test"] == 8
    # Verdict balance preserved on train (fixture is 50/50 HOLD/FAIL in every source)
    train_labels = manifest["output_counts"]["by_side_and_label"]["train"]
    assert abs(train_labels["HOLD"] - train_labels["FAIL"]) <= 2

    train_rows = list(to_halo.read_rows(out / "train.jsonl"))
    # All emitted IDs are unique (upsampled copies get #rep2, #rep3)
    ids = [r["id"] for r in train_rows]
    assert len(ids) == len(set(ids))
    assert any("#rep2" in row_id for row_id in ids)
    # Actual verdicts in written JSONL match manifest counts exactly
    written_verdicts = Counter(to_halo.verdict(r["messages"]) for r in train_rows)
    assert dict(written_verdicts) == train_labels


def test_determinism_and_bucket_shuffle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dir_a, dir_b = _build_two_domain_fixture(tmp_path)
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    out3 = tmp_path / "run3_diff_seed"

    merge_sft.merge_datasets([dir_a, dir_b], out_dir=out1, cap_per_source=20, balance="equal", seed=123)
    merge_sft.merge_datasets([dir_a, dir_b], out_dir=out2, cap_per_source=20, balance="equal", seed=123)
    merge_sft.merge_datasets([dir_a, dir_b], out_dir=out3, cap_per_source=20, balance="equal", seed=999)

    for side in merge_sft.SIDES:
        assert (out1 / f"{side}.jsonl").read_bytes() == (out2 / f"{side}.jsonl").read_bytes()
    assert (out1 / "train.jsonl").read_bytes() != (out3 / "train.jsonl").read_bytes()

    # Exercise bucket-shuffle path deterministically and ensure temp dir is cleaned up
    monkeypatch.setattr(merge_sft, "_SHUFFLE_BUCKET_THRESHOLD", 5)
    out_b1 = tmp_path / "bucket1"
    out_b2 = tmp_path / "bucket2"
    merge_sft.merge_datasets([dir_a, dir_b], out_dir=out_b1, cap_per_source=20, seed=123)
    merge_sft.merge_datasets([dir_a, dir_b], out_dir=out_b2, cap_per_source=20, seed=123)
    assert (out_b1 / "train.jsonl").read_bytes() == (out_b2 / "train.jsonl").read_bytes()
    assert not list(out_b1.glob(".merge_shuffle_*"))


def test_stop_only_max_tokens_dry_run_and_limit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dir_a, dir_b = _build_two_domain_fixture(tmp_path)
    dry_out = tmp_path / "dry_never_created"

    rc = merge_sft.main(
        [str(dir_a), str(dir_b), "--out", str(dry_out), "--stop-only", "--max-tokens", "4500", "--dry-run"]
    )
    assert rc == 0
    assert not dry_out.exists()
    doc = json.loads(capsys.readouterr().out)
    assert doc["filtered_counts"]["by_hook"] == {"stop": doc["filtered_counts"]["total"]}
    # b/swe/* had tokens=5000, so dropped by --max-tokens 4500
    assert doc["filtered_counts"]["by_side_and_source"]["train"]["swe"] == 20

    lim_out = tmp_path / "limited"
    rc = merge_sft.main([str(dir_a), str(dir_b), "--out", str(lim_out), "--limit", "5", "--seed", "7"])
    assert rc == 0
    lim_doc = json.loads(capsys.readouterr().out)
    assert lim_doc["files"]["train"]["rows"] == 5
    assert lim_doc["files"]["validation"]["rows"] == 5
    assert lim_doc["files"]["test"]["rows"] == 5


def test_refuses_verdict_mismatch_or_missing_chat_row(tmp_path: Path) -> None:
    bad_verdict_dir = _write_stage1_dir(
        tmp_path / "bad_verdict",
        [_make_pair("v1", side="train", label="HOLD", chat_label="FAIL")],
    )
    with pytest.raises(ValueError, match="verdict mismatch"):
        merge_sft.merge_datasets([bad_verdict_dir], out_dir=tmp_path / "out_v")

    missing_dir = _write_stage1_dir(tmp_path / "missing_chat", [_make_pair("m1", side="train")])
    (missing_dir / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="missing from chat JSONL"):
        merge_sft.merge_datasets([missing_dir], out_dir=tmp_path / "out_m")


def test_preserves_unicode_line_separators_in_shuffled_train_jsonl(tmp_path: Path) -> None:
    """Raw UTF-8 NEL (\\x85), LS (\\u2028), and PS (\\u2029) inside prompts must never split a JSONL line."""
    idx_rows, chat_rows = [], []
    for i in range(4):
        idx_r, chat_r = _make_pair(f"u{i}", side="train", repo=f"org/u{i}", run=f"ru{i}")
        chat_r["messages"][1]["content"] = f"regex test \x85 line \u2028 para \u2029 end {i}"
        idx_rows.append(idx_r)
        chat_rows.append(chat_r)
    src = _write_stage1_dir(tmp_path / "unicode_src", list(zip(idx_rows, chat_rows, strict=True)))
    out = tmp_path / "unicode_out"
    merge_sft.merge_datasets([src], out_dir=out, seed=3)
    with (out / "train.jsonl").open("r", encoding="utf-8", newline="\n") as fh:
        parsed = [json.loads(line) for line in fh]
    assert len(parsed) == 4
    assert all("\x85" in r["messages"][1]["content"] and "\u2028" in r["messages"][1]["content"] for r in parsed)


def test_canonical_repo_overlap_exclude_eval_dedup_teacher_filter_and_null_tokens(tmp_path: Path) -> None:
    # 1. Canonical repo catches SWE-smith `owner__name.<hash>` vs `owner/name` across splits;
    #    --drop-train-canonical-conflicts drops train side while leaving test untouched!
    assert merge_sft.canonical_repo("Django__Django.1a2b3c4d") == "django/django"
    d_a = _write_stage1_dir(tmp_path / "canon_a", [_make_pair("ca1", side="train", repo="Django__Django.1a2b3c4d", run="r1")])
    d_b = _write_stage1_dir(tmp_path / "canon_b", [_make_pair("cb1", side="test", repo="django/django", run="r2")])
    with pytest.raises(merge_sft.OverlapError) as exc:
        merge_sft.merge_datasets([d_a, d_b], dry_run=True)
    assert exc.value.kind == "cross-split repo"
    m_drop = merge_sft.merge_datasets([d_a, d_b], dry_run=True, drop_train_canonical_conflicts=True)
    assert m_drop["output_counts"]["by_side"] == {"train": 0, "validation": 0, "test": 1}

    # 2. --exclude-eval drops external eval canonical repos, --dedup-prompts prefers Inkling over Bonsai,
    #    and --exclude-source-teacher drops noisy teacher slice cleanly!
    p_eval_hit = _make_pair("t-ev", side="train", source="swe", repo="Pytest-dev__Pytest.abcdef12", run="r-ev")
    p_ink = _make_pair("t-ink", side="train", source="safety", repo="org/safe-1", run="r-s1", item_id="item-dup")
    p_ink[0]["teacher_lane"] = "inkling-2-mini-v2"
    p_bon_dup = _make_pair("t-bon-dup", side="train", source="safety", repo="org/safe-1", run="r-s1", item_id="item-dup")
    p_bon_dup[0]["teacher_lane"] = "bonsai-27b-v2"
    p_bon_only = _make_pair("t-bon-only", side="train", source="safety", repo="org/safe-2", run="r-s2", item_id="item-only")
    p_bon_only[0]["teacher_lane"] = "bonsai-27b-v2"
    p_keep = _make_pair("t-keep", side="train", source="swe", repo="org/clean-repo", run="r-clean")
    src_dir = _write_stage1_dir(tmp_path / "filter_src", [p_eval_hit, p_ink, p_bon_dup, p_bon_only, p_keep])

    eval_file = tmp_path / "external_eval.jsonl"
    eval_file.write_text(json.dumps({"id": "ev-1", "repo": "pytest-dev/pytest", "run": "other"}) + "\n", encoding="utf-8")

    out_dir = tmp_path / "filtered_out"
    manifest = merge_sft.merge_datasets(
        [src_dir],
        out_dir=out_dir,
        max_tokens=8192,
        exclude_eval=[eval_file],
        dedup_prompts=True,
        exclude_source_teacher=["safety:bonsai"],
        system_prompt="header",
        seed=1,
    )
    assert manifest["excluded_eval_hits"]["total"] == 1
    assert manifest["excluded_eval_hits"]["by_kind"] == {"canonical_repo": 1}
    assert manifest["excluded_source_teacher_dropped"] == 2
    kept_rows = list(to_halo.read_rows(out_dir / "train.jsonl"))
    kept_ids = [r["id"] for r in kept_rows]
    assert sorted(kept_ids) == ["t-ink", "t-keep"]
    assert all(r["messages"][0]["content"] == merge_sft.HEADER_SYSTEM_PROMPT for r in kept_rows)

    # Also test dedup_prompts alone (without teacher filter): Inkling beats Bonsai on item-dup!
    manifest_dedup = merge_sft.merge_datasets([src_dir], dry_run=True, dedup_prompts=True)
    assert manifest_dedup["dedup_prompts_dropped"] == 1
    assert manifest_dedup["output_counts"]["by_side"]["train"] == 4

    # 3. Missing tokens=None refuses --max-tokens instead of silently bypassing!
    p_null = _make_pair("t-null", side="train", repo="org/null", run="r-null")
    p_null[0]["tokens"] = None
    null_dir = _write_stage1_dir(tmp_path / "null_tok", [p_null])
    with pytest.raises(ValueError, match="tokens=None"):
        merge_sft.merge_datasets([null_dir], dry_run=True, max_tokens=8192)

