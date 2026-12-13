"""Turnkey Modal launcher for shared-prefix Gemma 4 (E4B / 26B-A4B / 31B) decision model training & eval.

Builds on ``public.ecr.aws/whitecircle/halo:blackwell-1.3.0`` (B200/B300) or ``:hopper-1.3.0`` (H100/H200),
mounts local ``halo/``, ``configs/critic/``, and ``scripts/critic/`` at container startup (``copy=False`` = 0s
rebuilds, explicitly excluding private session tools & tests), mounts Modal Volume v2 ``halo-runs`` at
``/mnt/halo`` (persistent HF cache + Triton/Inductor kernel caches + datasets + checkpoints), uses container
local NVMe ``/tmp`` for scratch, and commits Volume writes right after atomic checkpoints (``.commit_ready``).

Examples::

    # Dry-run plan check (no Modal API call):
    python scripts/critic/run_modal_decision.py --mode smoke --arch blackwell --gpu B200 --dry-run

    # 10-step ~$1 smoke test on 1x B200 to verify s/step, peak VRAM, and projected 800-step cost:
    python scripts/critic/run_modal_decision.py --mode smoke --arch blackwell --gpu B200

    # Full 800-step Gemma 4 31B run detached on 1x B200 with auto-resume & hard timeout cap:
    python scripts/critic/run_modal_decision.py --mode train --arch blackwell --gpu B200 --detach

    # Full multi-split eval (test512 + test-stop1024 + fresh256 + general_check) on a saved checkpoint:
    python scripts/critic/run_modal_decision.py --mode eval --arch blackwell --gpu B200 \
        --adapter /mnt/halo/checkpoints/gemma4-31b-decision-v6-brier/checkpoint-800
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ruamel.yaml import YAML

Arch = Literal["hopper", "blackwell"]
Mode = Literal["smoke", "train", "eval"]

HALO_IMAGE_VERSION = "1.3.0"
MODAL_IMAGE_BUILDER_VERSION = "2025.06"
DEFAULT_VOLUME_NAME = "halo-runs"
DEFAULT_MOUNT_PATH = "/mnt/halo"
DEFAULT_APP_NAME = "halo-decision-critic"
DEFAULT_HF_SECRET = "huggingface-secret"

ARCH_IMAGES: dict[Arch, str] = {
    "hopper": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_IMAGE_VERSION}",
    "blackwell": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_IMAGE_VERSION}",
}

GPU_EXPECTED_ARCH: dict[str, Arch] = {
    "H100": "hopper",
    "H200": "hopper",
    "B200": "blackwell",
    "B300": "blackwell",
}

GPU_HOURLY_USD: dict[str, float] = {
    "H100": 3.95,
    "H200": 4.54,
    "B200": 6.25,
    "B300": 8.00,
}

OVERLAY_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("halo", "/workspace/halo", ("__pycache__", "*.pyc", ".pytest_cache")),
    ("configs/critic", "/workspace/configs/critic", ("__pycache__", "*.pyc")),
    (
        "scripts/critic",
        "/workspace/scripts/critic",
        (
            "__pycache__",
            "*.pyc",
            ".pytest_cache",
            "sessions.py",
            "test_*.py",
            "prepare_*",
        ),
    ),
)

_GPU_RE = re.compile(r"^([A-Za-z0-9_-]+?)(?::(\d+))?$")


@dataclass(frozen=True)
class LocalOverlay:
    local_path: str
    remote_path: str
    copy: bool = False
    ignore: tuple[str, ...] = ()


@dataclass(frozen=True)
class ModalImageSpec:
    registry_tag: str
    arch: Arch
    builder_version: str
    entrypoint: tuple[str, ...]
    env: dict[str, str]
    overlays: tuple[LocalOverlay, ...]


@dataclass(frozen=True)
class VolumeMount:
    name: str
    mount_path: str
    version: int = 2
    create_if_missing: bool = True


@dataclass(frozen=True)
class ModalDecisionPlan:
    app_name: str
    mode: Mode
    gpu: str
    gpu_type: str
    nproc: int
    hourly_usd_est: float
    timeout_seconds: int
    max_cost_usd_est: float
    commit_interval_seconds: int
    max_retries: int
    detach: bool
    secrets: tuple[str, ...]
    image: ModalImageSpec
    volume: VolumeMount
    base_config_rel: str
    base_config_in_container: str
    runtime_config_path: str
    output_dir: str
    yaml_overrides: dict[str, Any]
    commands: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_gpu_spec(gpu: str) -> tuple[str, int]:
    match = _GPU_RE.match(gpu.strip())
    if not match:
        raise ValueError(f"Invalid --gpu value {gpu!r}: expected forms like 'H200', 'B200', or 'B200:2'.")
    gpu_type = match.group(1).upper()
    count = int(match.group(2)) if match.group(2) is not None else 1
    if count < 1 or count > 8:
        raise ValueError(f"Invalid GPU count {count} in --gpu={gpu!r}: single-node Modal jobs support 1..8 GPUs.")
    return gpu_type, count


def validate_gpu_arch(gpu_type: str, arch: Arch) -> None:
    expected = GPU_EXPECTED_ARCH.get(gpu_type)
    if expected is not None and expected != arch:
        raise ValueError(
            f"GPU {gpu_type!r} requires --arch {expected} ({ARCH_IMAGES[expected]}), "
            f"not --arch {arch} ({ARCH_IMAGES[arch]})."
        )


def render_runtime_yaml(base_config_path: Path, yaml_overrides: dict[str, Any]) -> str:
    yaml = YAML(typ="safe")
    yaml.default_flow_style = False
    raw = yaml.load(base_config_path) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Base config {base_config_path} did not parse to a YAML mapping.")
    merged = {**raw, **yaml_overrides}
    buf = io.StringIO()
    yaml.dump(merged, buf)
    return buf.getvalue()


def build_plan(
    *,
    mode: Mode,
    arch: Arch = "blackwell",
    gpu: str = "B200",
    config_rel: str = "configs/critic/gemma4-31b-decision-v6-brier.yaml",
    model_name: str | None = None,
    data_dir: str | None = None,
    output_dir: str | None = None,
    adapter: str | None = None,
    eval_tag: str | None = None,
    volume_name: str = DEFAULT_VOLUME_NAME,
    mount_path: str = DEFAULT_MOUNT_PATH,
    app_name: str = DEFAULT_APP_NAME,
    hf_secret: str = DEFAULT_HF_SECRET,
    max_steps: int | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
    learning_rate: float | None = None,
    seed: int | None = None,
    timeout_seconds: int | None = None,
    commit_interval_seconds: int = 600,
    max_retries: int | None = None,
    resume: bool | None = None,
    detach: bool = False,
    skip_general_check: bool = False,
    repo_root: Path | None = None,
) -> ModalDecisionPlan:
    root = (repo_root or default_repo_root()).resolve()
    gpu_type, nproc = parse_gpu_spec(gpu)
    validate_gpu_arch(gpu_type, arch)

    if not mount_path.startswith("/") or mount_path == "/":
        raise ValueError(f"--mount-path must be a non-root absolute path, got {mount_path!r}.")
    mount_clean = mount_path.rstrip("/")

    cfg_path = (root / config_rel).resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Decision Model config not found at {cfg_path} (from {config_rel!r}).")
    base_cfg_data = YAML(typ="safe").load(cfg_path) or {}

    overlays: list[LocalOverlay] = []
    for rel_src, remote_dst, ignore in OVERLAY_SPECS:
        local_dir = (root / rel_src).resolve()
        if not local_dir.is_dir():
            raise FileNotFoundError(f"Required local overlay directory missing: {local_dir}")
        overlays.append(LocalOverlay(local_path=str(local_dir), remote_path=remote_dst, copy=False, ignore=ignore))

    default_timeouts: dict[Mode, int] = {"smoke": 2400, "train": 28800, "eval": 7200}
    resolved_timeout = timeout_seconds if timeout_seconds is not None else default_timeouts[mode]
    if resolved_timeout <= 0:
        raise ValueError(f"--timeout must be positive, got {resolved_timeout}.")
    if max_steps is not None and max_steps <= 0:
        raise ValueError(f"--max-steps must be positive, got {max_steps}.")
    if learning_rate is not None and learning_rate <= 0:
        raise ValueError(f"--learning-rate must be positive, got {learning_rate}.")

    resolved_data = data_dir or f"{mount_clean}/data/decision-v6-f8"
    cfg_stem = cfg_path.stem
    if output_dir is not None:
        resolved_output = output_dir
    elif mode == "smoke":
        resolved_output = f"{mount_clean}/checkpoints/{cfg_stem}-smoke"
    elif mode == "eval":
        resolved_output = f"{mount_clean}/logs/eval-{eval_tag or 'modal'}"
    else:
        resolved_output = str(base_cfg_data.get("output_dir") or f"{mount_clean}/checkpoints/{cfg_stem}")

    resolved_resume = (mode == "train") if resume is None else bool(resume)
    resolved_retries = (2 if mode == "train" else 0) if max_retries is None else max(0, int(max_retries))

    yaml_overrides: dict[str, Any] = {
        "train_dataset": f"{resolved_data}/train.jsonl",
        "eval_dataset": f"{resolved_data}/validation.jsonl",
        "priors_path": f"{resolved_data}/priors.json",
        "output_dir": resolved_output,
    }
    if model_name:
        yaml_overrides["model_name_or_path"] = model_name
    if mode == "smoke":
        yaml_overrides["max_steps"] = max_steps if max_steps is not None else 10
        yaml_overrides["eval_at_step_zero"] = False
        yaml_overrides["eval_steps"] = eval_steps if eval_steps is not None else yaml_overrides["max_steps"]
        yaml_overrides["save_steps"] = save_steps if save_steps is not None else yaml_overrides["max_steps"]
        yaml_overrides["max_eval_rows"] = 64
        yaml_overrides["save_total_limit"] = 2
        yaml_overrides["resume"] = False
        yaml_overrides["save_optimizer"] = False
    else:
        if max_steps is not None:
            yaml_overrides["max_steps"] = max_steps
        if eval_steps is not None:
            yaml_overrides["eval_steps"] = eval_steps
        if save_steps is not None:
            yaml_overrides["save_steps"] = save_steps
        if mode == "train":
            yaml_overrides["resume"] = resolved_resume
            yaml_overrides["save_optimizer"] = resolved_resume
    if learning_rate is not None:
        yaml_overrides["learning_rate"] = learning_rate
    if seed is not None:
        yaml_overrides["seed"] = seed

    # Container-local NVMe path so concurrent runs on the same Volume never overwrite each other's resolved YAML
    runtime_cfg = f"/tmp/decision-{mode}-resolved.yaml"
    commands: list[tuple[str, ...]] = []
    if mode in ("smoke", "train"):
        extra = ("--resume",) if (mode == "train" and resolved_resume) else ()
        if nproc == 1:
            commands.append(("python3", "-u", "scripts/critic/sft_decision.py", "--config", runtime_cfg, *extra))
        else:
            commands.append(
                (
                    "torchrun",
                    "--standalone",
                    f"--nproc_per_node={nproc}",
                    "scripts/critic/sft_decision.py",
                    "--config",
                    runtime_cfg,
                    *extra,
                )
            )
    else:
        if not adapter:
            raise ValueError("--adapter is required in --mode eval")
        eval_model = model_name or str(base_cfg_data.get("model_name_or_path", "google/gemma-4-31B-it"))
        tag = eval_tag or Path(adapter).name
        log_dir = resolved_output
        commands.extend(
            [
                (
                    "python3",
                    "-u",
                    "scripts/critic/eval_decision.py",
                    "--model",
                    eval_model,
                    "--adapter",
                    adapter,
                    "--dataset",
                    f"{mount_clean}/data/decision-v3-agree-f8/test.jsonl",
                    "--max-traces",
                    "512",
                    "--verify-parity",
                    "4",
                    "--dump-outcome",
                    f"{log_dir}/oof-test512-{tag}.jsonl",
                    "--out",
                    f"{log_dir}/eval-test512-{tag}.json",
                ),
                (
                    "python3",
                    "-u",
                    "scripts/critic/eval_decision.py",
                    "--model",
                    eval_model,
                    "--adapter",
                    adapter,
                    "--dataset",
                    f"{mount_clean}/data/decision-v3-agree-f8/test.jsonl",
                    "--hook",
                    "stop",
                    "--max-traces",
                    "1024",
                    "--dump-outcome",
                    f"{log_dir}/oof-test-stop1024-{tag}.jsonl",
                    "--out",
                    f"{log_dir}/eval-test-stop1024-{tag}.json",
                ),
                (
                    "python3",
                    "-u",
                    "scripts/critic/eval_decision.py",
                    "--model",
                    eval_model,
                    "--adapter",
                    adapter,
                    "--dataset",
                    f"{mount_clean}/data/fresh-s3-decision-f8.jsonl",
                    "--max-traces",
                    "256",
                    "--dump-outcome",
                    f"{log_dir}/oof-fresh256-{tag}.jsonl",
                    "--out",
                    f"{log_dir}/eval-fresh256-{tag}.json",
                ),
            ]
        )
        if not skip_general_check:
            commands.append(
                (
                    "python3",
                    "-u",
                    "scripts/critic/general_check.py",
                    "--model",
                    eval_model,
                    "--adapter",
                    adapter,
                    "--out",
                    f"{log_dir}/general-check-{tag}.json",
                )
            )

    env: dict[str, str] = {
        "PYTHONPATH": "/workspace",
        "HALO_IN_CONTAINER": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": f"{mount_clean}/hf",
        "HF_DATASETS_CACHE": f"{mount_clean}/hf/datasets",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "TRITON_CACHE_DIR": f"{mount_clean}/cache/triton",
        "TORCHINDUCTOR_CACHE_DIR": f"{mount_clean}/cache/inductor",
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "1",
        "TMPDIR": "/tmp",
        "HALO_DATA_ROOT": mount_clean,
    }
    if nproc > 1:
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"

    hourly_usd = GPU_HOURLY_USD.get(gpu_type, 6.25) * nproc
    max_cost_usd = round(hourly_usd * (resolved_timeout / 3600.0), 2)

    return ModalDecisionPlan(
        app_name=app_name,
        mode=mode,
        gpu=f"{gpu_type}:{nproc}" if nproc > 1 else gpu_type,
        gpu_type=gpu_type,
        nproc=nproc,
        hourly_usd_est=hourly_usd,
        timeout_seconds=resolved_timeout,
        max_cost_usd_est=max_cost_usd,
        commit_interval_seconds=commit_interval_seconds,
        max_retries=resolved_retries,
        detach=detach,
        secrets=(hf_secret,),
        image=ModalImageSpec(
            registry_tag=ARCH_IMAGES[arch],
            arch=arch,
            builder_version=MODAL_IMAGE_BUILDER_VERSION,
            entrypoint=(),
            env=env,
            overlays=tuple(overlays),
        ),
        volume=VolumeMount(
            name=volume_name,
            mount_path=mount_clean,
            version=2,
            create_if_missing=True,
        ),
        base_config_rel=config_rel,
        base_config_in_container=f"/workspace/{config_rel}",
        runtime_config_path=runtime_cfg,
        output_dir=resolved_output,
        yaml_overrides=yaml_overrides,
        commands=tuple(commands),
    )


def run_on_modal(plan: ModalDecisionPlan) -> int:
    os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", plan.image.builder_version)
    import modal  # noqa: PLC0415 — lazy import so --dry-run and unit tests require no Modal install

    app = modal.App(plan.app_name)
    image = (
        modal.Image.from_registry(plan.image.registry_tag)
        .entrypoint(list(plan.image.entrypoint))
        .env(dict(plan.image.env))
    )
    for overlay in plan.image.overlays:
        image = image.add_local_dir(
            overlay.local_path,
            remote_path=overlay.remote_path,
            copy=overlay.copy,
            ignore=list(overlay.ignore),
        )

    volume = modal.Volume.from_name(
        plan.volume.name,
        create_if_missing=plan.volume.create_if_missing,
        version=plan.volume.version,
    )
    secrets = [modal.Secret.from_name(name) for name in plan.secrets]
    plan_dict = plan.to_dict()
    retries = modal.Retries(max_retries=plan.max_retries, initial_delay=5.0) if plan.max_retries > 0 else None

    @app.function(
        image=image,
        gpu=plan.gpu,
        volumes={plan.volume.mount_path: volume},
        secrets=secrets,
        timeout=plan.timeout_seconds,
        retries=retries,
        serialized=True,
    )
    def _run_remote(spec: dict[str, Any]) -> dict[str, Any]:
        import io as _io  # noqa: PLC0415
        import json as _json  # noqa: PLC0415
        import os as _os  # noqa: PLC0415
        import subprocess as _subprocess  # noqa: PLC0415
        import threading as _threading  # noqa: PLC0415
        import time as _time  # noqa: PLC0415
        from pathlib import Path as _Path  # noqa: PLC0415

        from ruamel.yaml import YAML as _YAML  # noqa: PLC0415

        mount = _Path(spec["volume"]["mount_path"])
        for subdir in ("hf", "hf/datasets", "cache/triton", "cache/inductor", "checkpoints", "data", "logs"):
            (mount / subdir).mkdir(parents=True, exist_ok=True)
        out_dir = _Path(spec["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)

        _os.chdir("/workspace")
        model_id = ""
        if spec["mode"] in ("smoke", "train"):
            base_cfg = _Path(spec["base_config_in_container"])
            runtime_cfg = _Path(spec["runtime_config_path"])
            runtime_cfg.parent.mkdir(parents=True, exist_ok=True)
            _yml = _YAML(typ="safe")
            _yml.default_flow_style = False
            raw = _yml.load(base_cfg) or {}
            merged = {**raw, **spec["yaml_overrides"]}
            model_id = str(merged.get("model_name_or_path") or "")
            buf = _io.StringIO()
            _yml.dump(merged, buf)
            runtime_cfg.write_text(buf.getvalue(), encoding="utf-8")

        if model_id and "/" in model_id:
            cache_slug = "models--" + model_id.replace("/", "--")
            for cand in (mount / "cache/hf", mount / "hf_cache", mount / "hf"):
                if (cand / "hub" / cache_slug).is_dir():
                    _os.environ["HF_HOME"] = str(cand)
                    _os.environ["HUGGINGFACE_HUB_CACHE"] = str(cand / "hub")
                    print(f"[modal_decision] Reusing cached model in HF_HOME={cand}", flush=True)
                    break

        stop_evt = _threading.Event()
        interval = max(60, int(spec.get("commit_interval_seconds", 600)))
        sentinel = out_dir / ".commit_ready"

        def _commit_watcher() -> None:
            last_sentinel = sentinel.read_text(encoding="utf-8").strip() if sentinel.is_file() else ""
            last_commit_t = _time.monotonic()
            while not stop_evt.wait(15.0):
                cur_sentinel = sentinel.read_text(encoding="utf-8").strip() if sentinel.is_file() else ""
                due_checkpoint = bool(cur_sentinel) and cur_sentinel != last_sentinel
                due_periodic = (_time.monotonic() - last_commit_t) >= interval
                if due_checkpoint or due_periodic:
                    try:
                        volume.commit()
                        last_commit_t = _time.monotonic()
                        if due_checkpoint:
                            last_sentinel = cur_sentinel
                            print(f"[modal_decision] volume.commit() synced atomic checkpoint-{cur_sentinel}", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[modal_decision] volume.commit warning: {exc}", flush=True)

        committer = _threading.Thread(target=_commit_watcher, daemon=True)
        committer.start()
        t0 = _time.perf_counter()
        rc = 0
        try:
            for cmd in spec["commands"]:
                print(f"[modal_decision] RUN: {' '.join(cmd)}", flush=True)
                proc = _subprocess.run(list(cmd), cwd="/workspace", check=False)
                if proc.returncode != 0:
                    rc = int(proc.returncode)
                    break
        finally:
            stop_evt.set()
            volume.commit()

        elapsed = round(_time.perf_counter() - t0, 1)
        summary: dict[str, Any] = {
            "returncode": rc,
            "elapsed_seconds": elapsed,
            "est_cost_usd": round(float(spec["hourly_usd_est"]) * (elapsed / 3600.0), 3),
            "output_dir": spec["output_dir"],
        }
        metrics_path = out_dir / "decision_metrics.jsonl"
        if metrics_path.is_file():
            step_rows = [_json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            train_steps = [r for r in step_rows if "step_time_seconds" in r]
            if train_steps:
                steady = train_steps[1:] if len(train_steps) > 1 else train_steps
                avg_dt = sum(float(r["step_time_seconds"]) for r in steady) / len(steady)
                summary["steady_sec_per_step"] = round(avg_dt, 2)
                summary["peak_allocated_gb"] = max(float(r.get("peak_allocated_gb", 0.0)) for r in train_steps)
                summary["projected_800_steps_hours"] = round((avg_dt * 800) / 3600.0, 2)
                summary["projected_800_steps_usd"] = round(
                    float(spec["hourly_usd_est"]) * ((avg_dt * 800) / 3600.0), 2
                )
                summary["last_train_step"] = train_steps[-1]
            eval_rows = [r for r in step_rows if "eval_outcome_auroc" in r]
            if eval_rows:
                summary["last_eval"] = eval_rows[-1]
        print(f"[modal_decision] SUMMARY: {_json.dumps(summary, indent=2)}", flush=True)
        # Raise on non-zero in train mode when retries are configured so Modal auto-retries & resumes
        if rc != 0 and int(spec.get("max_retries", 0)) > 0:
            raise RuntimeError(f"Training command exited with rc={rc}; triggering Modal retry/resume")
        return summary

    if plan.detach:
        with app.run(detach=True):
            fc = _run_remote.spawn(plan_dict)
            print(
                json.dumps(
                    {
                        "detached": True,
                        "call_id": fc.object_id,
                        "app_name": plan.app_name,
                        "gpu": plan.gpu,
                        "timeout_seconds": plan.timeout_seconds,
                        "max_cost_usd_est": plan.max_cost_usd_est,
                        "output_dir": plan.output_dir,
                    },
                    indent=2,
                ),
                flush=True,
            )
            return 0

    with modal.enable_output(), app.run():
        res = _run_remote.remote(plan_dict)
        print(json.dumps(res, indent=2), flush=True)
        return int(res.get("returncode", 1))


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("smoke", "train", "eval"), default="smoke")
    ap.add_argument("--arch", choices=("hopper", "blackwell"), default="blackwell")
    ap.add_argument("--gpu", default="B200", help="Modal GPU spec, e.g. B200, H200, B200:2")
    ap.add_argument("--config", default="configs/critic/gemma4-31b-decision-v6-brier.yaml")
    ap.add_argument("--model", default=None, help="Override model_name_or_path")
    ap.add_argument("--data-dir", default=None, help="Volume directory holding train.jsonl, validation.jsonl, priors.json")
    ap.add_argument("--output-dir", default=None, help="Checkpoint/log output directory on Modal Volume")
    ap.add_argument("--adapter", default=None, help="Adapter path on Modal Volume (required for --mode eval)")
    ap.add_argument("--eval-tag", default=None, help="Tag for eval output filenames")
    ap.add_argument("--volume", default=DEFAULT_VOLUME_NAME)
    ap.add_argument("--mount-path", default=DEFAULT_MOUNT_PATH)
    ap.add_argument("--app-name", default=DEFAULT_APP_NAME)
    ap.add_argument("--hf-secret", default=DEFAULT_HF_SECRET)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--eval-steps", type=int, default=None)
    ap.add_argument("--save-steps", type=int, default=None)
    ap.add_argument("--learning-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=None)
    ap.add_argument("--commit-interval", type=int, default=600)
    ap.add_argument("--max-retries", type=int, default=None)
    ap.add_argument("--no-resume", action="store_true", help="Disable auto-resume from latest checkpoint in train mode")
    ap.add_argument("--detach", action="store_true", help="Spawn detached background job and print call_id")
    ap.add_argument("--skip-general-check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        plan = build_plan(
            mode=args.mode,
            arch=args.arch,
            gpu=args.gpu,
            config_rel=args.config,
            model_name=args.model,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            adapter=args.adapter,
            eval_tag=args.eval_tag,
            volume_name=args.volume,
            mount_path=args.mount_path,
            app_name=args.app_name,
            hf_secret=args.hf_secret,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            learning_rate=args.learning_rate,
            seed=args.seed,
            timeout_seconds=args.timeout,
            commit_interval_seconds=args.commit_interval,
            max_retries=args.max_retries,
            resume=False if args.no_resume else None,
            detach=args.detach,
            skip_general_check=args.skip_general_check,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(plan.to_dict(), indent=2))
        return 0
    return run_on_modal(plan)


if __name__ == "__main__":
    raise SystemExit(main())
