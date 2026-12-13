"""Turnkey Modal launcher for stock vLLM 0.32.0 evaluation of Gemma 4 Decision Model LoRA adapters.

Runs ``scripts/critic/eval_vllm_decision.py`` directly inside Halo's official serving image
(``public.ecr.aws/whitecircle/halo:vllm-0.32.0``) on a Modal GPU with ``copy=False`` local overlays
(0s rebuilds, excluding private session files) and Modal Volume v2 ``halo-runs`` mounted at ``/mnt/halo``.

Examples::

    # Dry-run plan check (no Modal API call):
    python scripts/critic/run_modal_vllm_eval.py \
      --adapter base --adapter champ=/mnt/halo/adapters/m2-m3-cross-r128 \
      --split val512=/mnt/halo/data/decision-v6-f8/validation.jsonl:512 \
      --out-dir /mnt/halo/evals/val512-screen --with-verdict --dry-run

    # Live stock vLLM 0.32.0 multi-split benchmark on 1x B200:
    python scripts/critic/run_modal_vllm_eval.py \
      --adapter base --adapter champ=/mnt/halo/adapters/m2-m3-cross-r128 \
      --split val512=/mnt/halo/data/decision-v6-f8/validation.jsonl:512 \
      --split test512_v3=/mnt/halo/data/decision-v3-agree-f8/test.jsonl:512 \
      --split test512_v6=/mnt/halo/data/decision-v6-f8/test.jsonl:512 \
      --split test_stop1024=/mnt/halo/data/decision-v3-agree-f8/test.jsonl:1024:stop \
      --split fresh_s3=/mnt/halo/data/fresh-s3-decision-f8.jsonl:0 \
      --out-dir /mnt/halo/evals/champion-vllm --with-verdict --verdict-alpha 0.25
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODAL_IMAGE_BUILDER_VERSION = "2025.06"
DEFAULT_VOLUME_NAME = "halo-runs"
DEFAULT_MOUNT_PATH = "/mnt/halo"
DEFAULT_APP_NAME = "halo-decision-vllm-eval"
DEFAULT_HF_SECRET = "huggingface-secret"

SCRIPT_IGNORE: tuple[str, ...] = (
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    "sessions.py",
    "test_*.py",
    "prepare_*",
)


@dataclass(frozen=True)
class ModalVllmEvalPlan:
    app_name: str
    image: str
    builder_version: str
    gpu: str
    timeout_seconds: int
    volume_name: str
    mount_path: str
    hf_secret: str
    local_scripts_dir: str
    command: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def build_plan(
    *,
    model: str = "google/gemma-4-26B-A4B-it",
    adapters: Sequence[str] = (),
    splits: Sequence[str] = (),
    dataset: str | None = None,
    out_dir: str,
    catalog: str | None = None,
    with_verdict: bool = False,
    with_multihead: bool = False,
    verdict_alpha: float = 0.25,
    max_traces: int = 0,
    hook: str = "",
    seed: int = 42,
    max_prefix_tokens: int = 6144,
    max_model_len: int = 8192,
    sliding_window: int = 1024,
    max_lora_rank: int = 0,
    gpu_memory_utilization: float = 0.85,
    enforce_eager: bool = False,
    gpu: str = "B200",
    timeout_seconds: int = 1800,
    volume_name: str = DEFAULT_VOLUME_NAME,
    mount_path: str = DEFAULT_MOUNT_PATH,
    app_name: str = DEFAULT_APP_NAME,
    hf_secret: str = DEFAULT_HF_SECRET,
    repo_root: Path | None = None,
) -> ModalVllmEvalPlan:
    if not splits and not dataset:
        raise ValueError("Provide at least one --split name=path[:max_traces[:hook]] or --dataset.")
    if timeout_seconds <= 0:
        raise ValueError(f"--timeout must be positive, got {timeout_seconds}")
    root = (repo_root or default_repo_root()).resolve()
    scripts_dir = (root / "scripts" / "critic").resolve()
    if not scripts_dir.is_dir():
        raise FileNotFoundError(f"Required scripts/critic directory not found: {scripts_dir}")

    cmd: list[str] = [
        "python3",
        "/workspace/scripts/critic/eval_vllm_decision.py",
        "--model",
        model,
        "--out-dir",
        out_dir,
        "--seed",
        str(seed),
        "--max-prefix-tokens",
        str(max_prefix_tokens),
        "--max-model-len",
        str(max_model_len),
        "--sliding-window",
        str(sliding_window),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
    ]
    if dataset:
        cmd.extend(["--dataset", dataset])
        if max_traces > 0:
            cmd.extend(["--max-traces", str(max_traces)])
        if hook:
            cmd.extend(["--hook", hook])
    for s in splits:
        cmd.extend(["--split", s])
    for a in adapters or ("base",):
        cmd.extend(["--adapter", a])
    if catalog:
        cmd.extend(["--catalog", catalog])
    if with_multihead:
        cmd.extend(["--with-multihead", "--verdict-alpha", str(verdict_alpha)])
    elif with_verdict:
        cmd.extend(["--with-verdict", "--verdict-alpha", str(verdict_alpha)])
    if max_lora_rank > 0:
        cmd.extend(["--max-lora-rank", str(max_lora_rank)])
    if enforce_eager:
        cmd.append("--enforce-eager")

    return ModalVllmEvalPlan(
        app_name=app_name,
        image=VLLM_IMAGE,
        builder_version=MODAL_IMAGE_BUILDER_VERSION,
        gpu=gpu,
        timeout_seconds=timeout_seconds,
        volume_name=volume_name,
        mount_path=mount_path.rstrip("/"),
        hf_secret=hf_secret,
        local_scripts_dir=str(scripts_dir),
        command=tuple(cmd),
    )


def _resolve_hf_cache_env(cmd: Sequence[str], mount: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Reuse an already-populated `{mount}/hf_cache` when the model is cached there."""
    env = dict(os.environ if base_env is None else base_env)
    model_id = ""
    if "--model" in cmd:
        idx = cmd.index("--model")
        if idx + 1 < len(cmd):
            model_id = str(cmd[idx + 1])
    if "/" not in model_id:
        return env
    repo_dir = f"models--{model_id.replace('/', '--')}"
    primary_hub = Path(env.get("HUGGINGFACE_HUB_CACHE") or f"{mount}/cache/hf/hub")
    alt_home = Path(mount) / "hf_cache"
    alt_hub = alt_home / "hub"
    if not (primary_hub / repo_dir).is_dir() and (alt_hub / repo_dir).is_dir():
        env["HF_HOME"] = str(alt_home)
        env["HUGGINGFACE_HUB_CACHE"] = str(alt_hub)
    return env


def _remote_run_eval(cmd: list[str], out_dir: str, volume_name: str, mount_path: str = DEFAULT_MOUNT_PATH) -> dict[str, Any]:
    import modal  # noqa: PLC0415

    vol = modal.Volume.from_name(volume_name, version=2)
    vol.reload()
    run_env = _resolve_hf_cache_env(cmd, mount_path)
    print("EXEC:", " ".join(cmd), "HF_HOME=", run_env.get("HF_HOME"), flush=True)
    subprocess.run(cmd, check=True, env=run_env)
    vol.commit()
    summary_p = Path(out_dir) / "summary.json"
    if summary_p.exists():
        return json.loads(summary_p.read_text(encoding="utf-8"))
    return {"ok": True}


def run_on_modal(plan: ModalVllmEvalPlan) -> dict[str, Any]:
    os.environ["MODAL_IMAGE_BUILDER_VERSION"] = plan.builder_version
    import modal  # noqa: PLC0415

    mount = plan.mount_path
    env = {
        "HF_HOME": f"{mount}/cache/hf",
        "HUGGINGFACE_HUB_CACHE": f"{mount}/cache/hf/hub",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_CACHE_ROOT": f"{mount}/cache/vllm",
        "VLLM_SERVER_DEV_MODE": "0",
        "PYTHONUNBUFFERED": "1",
    }
    image = (
        modal.Image.from_registry(plan.image)
        .entrypoint([])
        .run_commands(
            f"ln -sf \"$(command -v python3)\" /usr/local/bin/python && python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'"
        )
        .env(env)
        .add_local_dir(
            plan.local_scripts_dir,
            remote_path="/workspace/scripts/critic",
            copy=False,
            ignore=list(SCRIPT_IGNORE),
        )
    )
    vol = modal.Volume.from_name(plan.volume_name, version=2, create_if_missing=True)
    app = modal.App(plan.app_name)
    secrets = [modal.Secret.from_name(plan.hf_secret)] if plan.hf_secret else []

    remote_fn = app.function(
        image=image,
        gpu=plan.gpu,
        timeout=plan.timeout_seconds,
        volumes={mount: vol},
        secrets=secrets,
    )(_remote_run_eval)

    out_dir_val = plan.command[plan.command.index("--out-dir") + 1]
    with modal.enable_output(), app.run():
        return remote_fn.remote(list(plan.command), out_dir_val, plan.volume_name, plan.mount_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run eval_vllm_decision.py inside stock Halo vLLM 0.32.0 on Modal.")
    ap.add_argument("--model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument("--adapter", action="append", default=[], help="[name=]path or 'base' (repeatable)")
    ap.add_argument("--split", action="append", default=[], help="name=path[:max_traces[:hook]] (repeatable)")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--with-verdict", action="store_true")
    ap.add_argument("--with-multihead", action="store_true")
    ap.add_argument("--verdict-alpha", type=float, default=0.25)
    ap.add_argument("--max-traces", type=int, default=0)
    ap.add_argument("--hook", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-prefix-tokens", type=int, default=6144)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--sliding-window", type=int, default=1024)
    ap.add_argument("--max-lora-rank", type=int, default=0)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--gpu", default="B200")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--volume", default=DEFAULT_VOLUME_NAME)
    ap.add_argument("--mount-path", default=DEFAULT_MOUNT_PATH)
    ap.add_argument("--app-name", default=DEFAULT_APP_NAME)
    ap.add_argument("--hf-secret", default=DEFAULT_HF_SECRET)
    ap.add_argument("--save-local-summary", type=Path, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_plan(
        model=args.model,
        adapters=args.adapter,
        splits=args.split,
        dataset=args.dataset,
        out_dir=args.out_dir,
        catalog=args.catalog,
        with_verdict=args.with_verdict,
        with_multihead=args.with_multihead,
        verdict_alpha=args.verdict_alpha,
        max_traces=args.max_traces,
        hook=args.hook,
        seed=args.seed,
        max_prefix_tokens=args.max_prefix_tokens,
        max_model_len=args.max_model_len,
        sliding_window=args.sliding_window,
        max_lora_rank=args.max_lora_rank,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        gpu=args.gpu,
        timeout_seconds=args.timeout,
        volume_name=args.volume,
        mount_path=args.mount_path,
        app_name=args.app_name,
        hf_secret=args.hf_secret,
    )
    if args.dry_run:
        print(json.dumps(plan.to_dict(), indent=2))
        return 0
    res = run_on_modal(plan)
    if args.save_local_summary is not None:
        args.save_local_summary.parent.mkdir(parents=True, exist_ok=True)
        args.save_local_summary.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
