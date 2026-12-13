"""CPU unit tests for scripts/critic/run_hf_decision.py."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import run_hf_decision as rhd  # noqa: E402


def test_build_plan_h200_and_rtx_pro_6000() -> None:
    repo = rhd.default_repo_root()
    cfg = repo / "configs" / "critic" / "gemma4-26b-a4b-decision-v8-w1-warm.yaml"
    plan = rhd.build_plan(config_path=cfg, bucket="demo/halo-runs", flavor="h200", timeout="2h")
    assert plan.arch == "hopper"
    assert plan.image == "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    assert plan.estimated_hourly_usd == 5.0
    assert plan.env["HF_HOME"] == "/tmp/hf_cache"
    assert "sft_decision.py" in plan.command[-1]

    plan_bw = rhd.build_plan(config_path=cfg, bucket="demo/halo-runs", flavor="rtx-pro-6000")
    assert plan_bw.arch == "blackwell"
    assert plan_bw.image == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert "python3 /workspace/scripts/critic/sft_decision.py" in plan_bw.command[-1]

    plan_ddp = rhd.build_plan(config_path=cfg, bucket="demo/halo-runs", flavor="h200x4", timeout="4h")
    assert plan_ddp.arch == "hopper"
    assert plan_ddp.estimated_hourly_usd == 20.0
    assert "torchrun --standalone --nproc_per_node=4" in plan_ddp.command[-1]


def test_collect_clean_overlay_excludes_private_and_tests() -> None:
    pairs = rhd.collect_clean_overlay_files(rhd.default_repo_root())
    dests = {dst for _, dst in pairs}
    assert "code/scripts/critic/sft_decision.py" in dests
    assert "code/scripts/critic/decision_prefix.py" in dests
    assert not any(d.endswith("sessions.py") for d in dests)
    assert not any(d.startswith("code/scripts/critic/test_") for d in dests)
    assert not any(d.startswith("code/scripts/critic/prepare_") for d in dests)


def test_build_plan_validation() -> None:
    repo = rhd.default_repo_root()
    cfg = repo / "configs" / "critic" / "gemma4-26b-a4b-decision-v8-w1-warm.yaml"
    with pytest.raises(ValueError, match="Unsupported HF Jobs flavor"):
        rhd.build_plan(config_path=cfg, bucket="demo/halo-runs", flavor="b200")
    with pytest.raises(ValueError, match="namespace"):
        rhd.build_plan(config_path=cfg, bucket="no-namespace", flavor="h200")
