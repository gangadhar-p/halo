"""Unit tests for ``scripts/critic/run_modal_decision.py``: dry-run plans, private-file exclusion, caching, GPU/arch guards, and YAML rendering."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from ruamel.yaml import YAML

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_modal_decision  # noqa: E402


def test_smoke_b200_dry_run_excludes_private_files_and_skips_modal_import(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def _forbid(_plan: run_modal_decision.ModalDecisionPlan) -> int:
        raise AssertionError("run_on_modal must not run during --dry-run")

    monkeypatch.setattr(run_modal_decision, "run_on_modal", _forbid)
    monkeypatch.delitem(sys.modules, "modal", raising=False)

    rc = run_modal_decision.main(["--mode", "smoke", "--arch", "blackwell", "--gpu", "B200", "--dry-run"])
    assert rc == 0
    assert "modal" not in sys.modules

    spec = json.loads(capsys.readouterr().out)
    assert spec["mode"] == "smoke"
    assert spec["gpu"] == "B200"
    assert spec["max_retries"] == 0
    assert spec["image"]["registry_tag"] == "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
    assert spec["yaml_overrides"]["max_steps"] == 10
    assert spec["yaml_overrides"]["max_eval_rows"] == 64
    assert spec["yaml_overrides"]["resume"] is False
    assert spec["commands"] == [["python3", "-u", "scripts/critic/sft_decision.py", "--config", "/tmp/decision-smoke-resolved.yaml"]]

    env = spec["image"]["env"]
    assert env["TRITON_CACHE_DIR"] == "/mnt/halo/cache/triton"
    assert env["TORCHINDUCTOR_CACHE_DIR"] == "/mnt/halo/cache/inductor"
    assert env["HF_XET_HIGH_PERFORMANCE"] == "1"
    assert env["TMPDIR"] == "/tmp"
    assert "CUDA_DEVICE_MAX_CONNECTIONS" not in env  # omitted on 1-GPU jobs for max concurrency

    overlays = {ov["remote_path"]: ov for ov in spec["image"]["overlays"]}
    assert set(overlays) == {"/workspace/halo", "/workspace/configs/critic", "/workspace/scripts/critic"}
    assert all(ov["copy"] is False for ov in overlays.values())
    critic_ignore = set(overlays["/workspace/scripts/critic"]["ignore"])
    assert "sessions.py" in critic_ignore
    assert "test_*.py" in critic_ignore


def test_train_and_eval_plans_and_yaml_render(capsys: pytest.CaptureFixture[str]) -> None:
    plan = run_modal_decision.build_plan(mode="train", arch="blackwell", gpu="B200", detach=True, timeout_seconds=28800)
    assert plan.detach is True
    assert plan.max_retries == 2
    assert plan.max_cost_usd_est == 50.0
    assert plan.commands == (
        ("python3", "-u", "scripts/critic/sft_decision.py", "--config", "/tmp/decision-train-resolved.yaml", "--resume"),
    )
    rendered = run_modal_decision.render_runtime_yaml(
        run_modal_decision.default_repo_root() / plan.base_config_rel, plan.yaml_overrides
    )
    loaded = YAML(typ="safe").load(rendered)
    assert loaded["model_name_or_path"] == "google/gemma-4-31B-it"
    assert loaded["attn_implementation"] == "sdpa_decision_prefix"
    assert loaded["use_fused_gemma4"] is True
    assert loaded["pack_max_tokens"] == 10240
    assert loaded["dynamic_ckpt_k"] is True
    assert loaded["ckpt_budget_gib"] == 135.0
    assert loaded["outcome_brier_weight"] == 0.3
    assert loaded["tensor_kv_shared_slice"] is False

    # 26B-A4B config resolves its own output_dir automatically
    plan_moe = run_modal_decision.build_plan(
        mode="train",
        arch="blackwell",
        gpu="B200",
        config_rel="configs/critic/gemma4-26b-a4b-decision-v6-brier.yaml",
    )
    assert plan_moe.output_dir == "/mnt/halo/checkpoints/gemma4-26b-a4b-decision-v6-brier"

    # Multi-GPU keeps CUDA_DEVICE_MAX_CONNECTIONS=1 and torchrun
    plan_2gpu = run_modal_decision.build_plan(mode="train", arch="blackwell", gpu="B200:2")
    assert plan_2gpu.image.env["CUDA_DEVICE_MAX_CONNECTIONS"] == "1"
    assert plan_2gpu.commands[0][0] == "torchrun"

    rc = run_modal_decision.main(
        [
            "--mode",
            "eval",
            "--arch",
            "hopper",
            "--gpu",
            "H200",
            "--adapter",
            "/mnt/halo/checkpoints/gemma4-31b-decision-v6-brier/checkpoint-800",
            "--eval-tag",
            "m1-800",
            "--dry-run",
        ]
    )
    assert rc == 0
    espec = json.loads(capsys.readouterr().out)
    assert len(espec["commands"]) == 4
    assert espec["commands"][0][2] == "scripts/critic/eval_decision.py"
    assert espec["commands"][3][2] == "scripts/critic/general_check.py"


@pytest.mark.parametrize(
    ("bad_argv", "err"),
    [
        (["--arch", "hopper", "--gpu", "B200", "--dry-run"], "requires --arch blackwell"),
        (["--arch", "blackwell", "--gpu", "H200", "--dry-run"], "requires --arch hopper"),
        (["--mode", "eval", "--dry-run"], "--adapter is required"),
        (["--timeout", "0", "--dry-run"], "--timeout"),
    ],
)
def test_invalid_modal_decision_args(bad_argv: list[str], err: str, capsys: pytest.CaptureFixture[str]) -> None:
    rc = run_modal_decision.main(bad_argv)
    assert rc == 2
    assert err in capsys.readouterr().err
