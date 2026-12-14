"""Unit tests for `scripts/critic/prepare_hf_release.py`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_hf_release as phr  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_license_and_forbidden_filtering_permissive_only(tmp_path: Path) -> None:
    ds_dir = tmp_path / "decision-v8.5-f8"
    ds_dir.mkdir()
    _write_jsonl(
        ds_dir / "train.jsonl",
        [
            {"id": "factory/osworld-verified/osw-1@stop.1", "source": "desktop", "set": "osworld-verified", "prefix": "Clean desktop run"},
            {"id": "factory/apexagents-tb21-blind/apx-1@stop.2", "source": "terminal", "set": "apexagents-tb21-blind", "prefix": "Clean apex run"},
            {"id": "factory/agentrewardbench-blind/arb-1@stop.3", "source": "browser", "set": "agentrewardbench-blind", "prefix": "Unspecified license"},
            {"id": "factory/swegym-oh-blind/sg-1@stop.4", "source": "swe", "set": "swegym-oh-blind", "prefix": "Unspecified swegym"},
            {"id": "factory/foo-priv/bar@stop.5", "source": "swe", "set": "foo-priv", "prefix": "Oracle priv run"},
            {"id": "swe/deep-swe-bench/ok@stop.6", "source": "swe", "set": "deep-swe-bench", "prefix": "Non-public archive"},
        ],
    )
    out_dir = tmp_path / "out"
    stats = phr.stage_dataset(
        ds_dir,
        out_dir,
        dataset_repo="owner/halo-decision-trajectories-v85",
        license_policy="permissive-only",
        dry_run=False,
        splits=("train",),
    )
    tr = stats["train"]
    assert tr["kept_rows"] == 2
    assert tr["dropped_unspecified_license"] == 2
    assert tr["dropped_forbidden"] == 2
    assert tr["by_source"] == {"desktop": 1, "terminal": 1}

    written = [json.loads(ln) for ln in (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["set"] for r in written] == ["osworld-verified", "apexagents-tb21-blind"]

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "xlangai/ubuntu_osworld_verified_trajs" in readme
    assert "mercor/ApexAgentsRecipe-TBench2_1-EvalTraces" in readme
    assert "Muse-Ember-1.1" in readme


def test_annotation_only_strips_unspecified_prefix(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    _write_jsonl(
        ds_dir / "validation.jsonl",
        [
            {"id": "factory/pretrainbench-job-blind/ptb-1@stop.1", "source": "ptb", "set": "pretrainbench-job-blind", "prefix": "Raw upstream text", "questions": []},
            {"id": "swe/open-swe-v2/ok@stop.2", "source": "swe", "set": "open-swe-v2", "prefix": "Permissive text", "questions": []},
        ],
    )
    out_dir = tmp_path / "out"
    stats = phr.stage_dataset(
        ds_dir,
        out_dir,
        dataset_repo="owner/ds",
        license_policy="annotation-only",
        dry_run=False,
        splits=("validation",),
    )
    assert stats["validation"]["kept_rows"] == 2
    assert stats["validation"]["annotation_only_unspecified"] == 1
    written = [json.loads(ln) for ln in (out_dir / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "prefix" not in written[0]
    assert written[0]["prefix_omitted_reason"] == "upstream_license_unspecified"
    assert written[1]["prefix"] == "Permissive text"


def test_stage_model_skips_optimizer_state_and_writes_vllm_lora_card(tmp_path: Path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 64}', encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    (adapter / "optimizer.pt").write_bytes(b"should-not-copy")

    (adapter / "soup_meta.json").write_text(
        json.dumps({"inputs": ["/mnt/halo/ckpts/w2a/checkpoint-600", "/home/dev/work/ckpts/checkpoint-900"]}),
        encoding="utf-8",
    )
    (adapter / "extra_debug.log").write_text("should-not-copy", encoding="utf-8")

    out_dir = tmp_path / "staged-model"
    res = phr.stage_model(
        adapter,
        out_dir,
        model_repo="gangadhar-payyavula/trace-critic-26b",
        base_model="google/gemma-4-26B-A4B-it",
        dataset_repo="gangadhar-payyavula/trace-critic-data",
        metrics={"test512_v3": 0.8620},
        dry_run=False,
        writeup_url="https://example.lovable.app/",
    )
    copied_names = [f["name"] for f in res["files"]]
    assert copied_names == ["adapter_config.json", "adapter_model.safetensors", "soup_meta.json"]
    assert not (out_dir / "optimizer.pt").exists()
    assert not (out_dir / "extra_debug.log").exists()
    meta_txt = (out_dir / "soup_meta.json").read_text(encoding="utf-8")
    assert "/mnt/halo" not in meta_txt and "/home/dev" not in meta_txt
    card = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "license: apache-2.0" in card
    assert "https://github.com/whitecircle/halo" in card
    assert "https://example.lovable.app/" in card
    assert "--enable-lora" in card
    assert "0.862" in card


def test_full_public_keeps_all_public_and_fails_on_nested_forbidden(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir()
    _write_jsonl(
        ds_dir / "train.jsonl",
        [
            {"id": "factory/agentrewardbench-blind/arb-1@stop.1", "source": "browser", "set": "agentrewardbench-blind", "prefix": "Clean public browser run"},
            {"id": "factory/r2egym-verifier/r2e-1@stop.2", "source": "swe", "set": "r2egym-verifier", "prefix": "Clean R2E-Gym run"},
        ],
    )
    out_dir = tmp_path / "out-ok"
    stats = phr.stage_dataset(
        ds_dir,
        out_dir,
        dataset_repo="gangadhar-payyavula/trace-critic-data",
        license_policy="full-public",
        dry_run=False,
        splits=("train",),
        fail_on_forbidden=True,
    )
    assert stats["train"]["kept_rows"] == 2
    assert stats["train"]["dropped_unspecified_license"] == 0
    assert stats["train"]["annotation_only_unspecified"] == 0
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "license: other" in readme
    assert "https://github.com/whitecircle/halo" in readme
    assert "https://github.com/R2E-Gym/R2E-Gym" in readme

    # Nested forbidden string inside questions[] must be caught and abort under fail_on_forbidden=True
    ds_bad = tmp_path / "ds-bad"
    ds_bad.mkdir()
    _write_jsonl(
        ds_bad / "train.jsonl",
        [
            {
                "id": "swe/ok/1@stop.1",
                "source": "swe",
                "prefix": "innocent prefix",
                "questions": [{"prompt": "nested " + "data" + "/sessions/secret leak"}],
            }
        ],
    )
    try:
        phr.stage_dataset(
            ds_bad,
            tmp_path / "out-bad",
            dataset_repo="gangadhar-payyavula/trace-critic-data",
            license_policy="full-public",
            dry_run=False,
            splits=("train",),
            fail_on_forbidden=True,
        )
    except RuntimeError as exc:
        assert "Forbidden/private rows detected" in str(exc)
    else:
        raise AssertionError("Expected RuntimeError on nested forbidden string")


def test_stage_dataset_rejects_missing_requested_split(tmp_path: Path) -> None:
    ds_dir = tmp_path / "ds-partial"
    ds_dir.mkdir()
    _write_jsonl(ds_dir / "train.jsonl", [{"id": "swe/open-swe-v2/ok@stop.1", "source": "swe", "prefix": "ok"}])
    try:
        phr.stage_dataset(
            ds_dir,
            tmp_path / "out-partial",
            dataset_repo="gangadhar-payyavula/trace-critic-data",
            license_policy="full-public",
            dry_run=True,
            splits=("train", "eval/missing_split"),
        )
    except FileNotFoundError as exc:
        assert "missing_split" in str(exc)
    else:
        raise AssertionError("Expected FileNotFoundError when a requested split is missing")
