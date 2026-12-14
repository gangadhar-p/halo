"""Unit tests for `scripts/critic/rehydrate_unspecified.py` and annotation-only round-trip restoration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_hf_release as phr  # noqa: E402
import rehydrate_unspecified as rehyd  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def test_annotation_only_to_rehydration_exact_sha256_roundtrip(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    orig_rows = [
        {
            "id": "swe/open-swe-v2/osw-1@stop.5",
            "source": "swe",
            "set": "open-swe-v2",
            "hook": "stop",
            "prefix": "CONTEXT: swe run at stop hook.\n\nPermissive Open-SWE prefix.",
            "questions": [{"qid": "outcome.holds", "target": 0}],
        },
        {
            "id": "factory/agentrewardbench-blind/arb-1@stop.12",
            "source": "browser",
            "set": "agentrewardbench-blind",
            "hook": "stop",
            "prefix": "CONTEXT: browser run at stop hook.\n\nAgentRewardBench WebArena prefix.",
            "questions": [{"qid": "outcome.holds", "target": 1}],
        },
        {
            "id": "factory/r2egym-verifier/r2ev::r2ev-0001@stop.20",
            "source": "swe",
            "set": "r2egym-verifier",
            "hook": "stop",
            "prefix": "CONTEXT: swe run at stop hook.\n\nR2E-Gym pandas trajectory.",
            "questions": [{"qid": "outcome.holds", "target": 0}],
        },
        {
            "id": "factory/swegym-oh-blind/swegym-blind::sg-001@stop.15",
            "source": "swe",
            "set": "swegym-oh-blind",
            "hook": "stop",
            "prefix": "CONTEXT: swe run at stop hook.\n\nSWE-Gym OpenHands trajectory.",
            "questions": [{"qid": "outcome.holds", "target": 1}],
        },
        {
            "id": "factory/coderforge-swe-blind/cf-blind::cf-001@stop.33",
            "source": "swe",
            "set": "coderforge-swe-blind",
            "hook": "stop",
            "prefix": "CONTEXT: swe run at stop hook.\n\nCoderForge trajectory.",
            "questions": [{"qid": "outcome.holds", "target": 0}],
        },
        {
            "id": "factory/pretrainbench-job-blind/ptb-blind::ptb-001@stop.44",
            "source": "ptb",
            "set": "pretrainbench-job-blind",
            "hook": "stop",
            "prefix": "CONTEXT: ptb run at stop hook.\n\nPreTrainBench trajectory.",
            "questions": [{"qid": "outcome.holds", "target": 1}],
        },
    ]
    _write_jsonl(raw_dir / "train.jsonl", orig_rows)

    staged_dir = tmp_path / "staged"
    stats = phr.stage_dataset(
        raw_dir,
        staged_dir,
        dataset_repo="gangadhar-payyavula/halo-decision-trajectories-v8.5",
        license_policy="annotation-only",
        dry_run=False,
        splits=("train",),
    )
    assert stats["train"]["kept_rows"] == 6
    assert stats["train"]["dropped_forbidden"] == 0
    assert stats["train"]["dropped_unspecified_license"] == 0
    assert stats["train"]["annotation_only_unspecified"] == 5
    assert len(stats["train"]["by_unspecified_repo"]) == 5

    # Audit staged dir: zero leaked prefixes on the 5 unspecified sources
    audit = rehyd.audit_staged_dir(staged_dir)
    assert audit["total_rows"] == 6
    assert audit["permissive_full_text_rows"] == 1
    assert audit["annotation_only_rows"] == 5
    assert audit["leaked_unspecified_prefixes"] == 0
    assert len(audit["upstream_repos_needed"]) == 5

    # Re-hydrate back to byte-identical rows using SHA-256 verification
    hydrated_dir = tmp_path / "hydrated"
    manifest = rehyd.rehydrate_dataset(
        staged_dir,
        hydrated_dir,
        source_jsonls=[raw_dir / "train.jsonl"],
        verify_sha256=True,
        dry_run=False,
    )
    assert manifest["totals"] == {
        "passthrough_permissive": 1,
        "rehydrated_exact_sha256": 5,
        "rehydrated_unverified": 0,
        "missing_upstream": 0,
        "sha256_mismatch": 0,
    }
    restored_rows = _read_jsonl(hydrated_dir / "train.jsonl")
    assert restored_rows == orig_rows


def test_rehydrate_detects_sha256_mismatch_and_missing(tmp_path: Path) -> None:
    staged_dir = tmp_path / "staged"
    staged_dir.mkdir()
    _write_jsonl(
        staged_dir / "test.jsonl",
        [
            {
                "id": "factory/r2egym-verifier/r2ev::r2ev-bad@stop.5",
                "source": "swe",
                "set": "r2egym-verifier",
                "hook": "stop",
                "prefix_omitted_reason": "upstream_license_unspecified",
                "prefix_sha256": rehyd.sha256_text("original exact prefix"),
                "upstream_repo": "R2E-Gym/R2EGym-Verifier-Trajectories",
            },
            {
                "id": "factory/swegym-oh-blind/swegym-blind::sg-missing@stop.9",
                "source": "swe",
                "set": "swegym-oh-blind",
                "hook": "stop",
                "prefix_omitted_reason": "upstream_license_unspecified",
                "prefix_sha256": rehyd.sha256_text("missing prefix"),
                "upstream_repo": "SWE-Gym/OpenHands-Sampled-Trajectories",
            },
        ],
    )
    tampered_src = tmp_path / "tampered.jsonl"
    _write_jsonl(
        tampered_src,
        [
            {
                "id": "factory/r2egym-verifier/r2ev::r2ev-bad@stop.5",
                "source": "swe",
                "set": "r2egym-verifier",
                "hook": "stop",
                "prefix": "MODIFIED prefix that must fail sha256",
            }
        ],
    )
    manifest = rehyd.rehydrate_dataset(
        staged_dir,
        tmp_path / "out",
        source_jsonls=[tampered_src],
        verify_sha256=True,
        dry_run=False,
    )
    assert manifest["totals"]["sha256_mismatch"] == 1
    assert manifest["totals"]["missing_upstream"] == 1
    assert manifest["totals"]["rehydrated_exact_sha256"] == 0
