"""CPU unit tests for scripts/critic/run_modal_vllm_eval.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_modal_vllm_eval as rmv  # noqa: E402


def test_build_plan_multi_split_and_verdict() -> None:
    plan = rmv.build_plan(
        adapters=["base", "soup=/mnt/halo/adapters/m2-m3-r128"],
        splits=["val512=/mnt/halo/data/val.jsonl:512", "stop=/mnt/halo/data/test.jsonl:1024:stop"],
        out_dir="/mnt/halo/evals/endgame",
        with_verdict=True,
        verdict_alpha=0.25,
        max_lora_rank=256,
    )
    assert plan.image == "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
    assert plan.builder_version == "2025.06"
    assert plan.gpu == "B200"
    assert "sessions.py" in rmv.SCRIPT_IGNORE
    cmd = list(plan.command)
    assert "--with-verdict" in cmd
    assert "--verdict-alpha" in cmd
    assert "--max-lora-rank" in cmd
    assert cmd[cmd.index("--max-lora-rank") + 1] == "256"
    assert cmd.count("--split") == 2
    assert cmd.count("--adapter") == 2


def test_build_plan_requires_split_or_dataset() -> None:
    with pytest.raises(ValueError, match="split"):
        rmv.build_plan(out_dir="/mnt/halo/evals/empty")


def test_resolve_hf_cache_env_reuses_alt_cache(tmp_path: Path) -> None:
    alt = tmp_path / "hf_cache" / "hub" / "models--google--gemma-4-31B-it"
    alt.mkdir(parents=True)
    base_env = {
        "HF_HOME": str(tmp_path / "cache" / "hf"),
        "HUGGINGFACE_HUB_CACHE": str(tmp_path / "cache" / "hf" / "hub"),
    }
    env = rmv._resolve_hf_cache_env(["--model", "google/gemma-4-31B-it"], str(tmp_path), base_env)
    assert env["HF_HOME"] == str(tmp_path / "hf_cache")
    assert env["HUGGINGFACE_HUB_CACHE"] == str(tmp_path / "hf_cache" / "hub")
    env_other = rmv._resolve_hf_cache_env(["--model", "google/gemma-4-26B-A4B-it"], str(tmp_path), base_env)
    assert env_other["HF_HOME"] == base_env["HF_HOME"]
