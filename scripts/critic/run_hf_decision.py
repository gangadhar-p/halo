"""Turnkey Hugging Face Jobs launcher for shared-prefix Gemma 4 Decision Model training.

Runs ``scripts/critic/sft_decision.py`` inside Halo's pinned ECR images
(``public.ecr.aws/whitecircle/halo:hopper-1.3.0`` for ``h200`` / ``:blackwell-1.3.0`` for ``rtx-pro-6000``)
with a private Hugging Face Storage Bucket mounted at ``/mnt/halo`` (datasets, adapters, checkpoints, HF cache)
and clean repo overlays (explicitly excluding private session tools & tests).

Examples::

    # Dry-run plan check (no HF API call):
    python scripts/critic/run_hf_decision.py \
      --config configs/critic/gemma4-26b-a4b-decision-v8-w1-warm.yaml \
      --bucket my-user/halo-runs --flavor h200 --dry-run

    # Launch detached 1x H200 training job using private HF bucket:
    python scripts/critic/run_hf_decision.py \
      --config configs/critic/gemma4-26b-a4b-decision-v85-w2b-hf.yaml \
      --bucket gangadhar-payyavula/halo-runs --flavor h200 --timeout 3h --sync-code
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shlex
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

HALO_IMAGE_VERSION = "1.3.0"
DEFAULT_MOUNT_PATH = "/mnt/halo"

Arch = Literal["hopper", "blackwell"]

ARCH_IMAGES: dict[Arch, str] = {
    "hopper": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_IMAGE_VERSION}",
    "blackwell": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_IMAGE_VERSION}",
}

FLAVOR_ARCH: dict[str, Arch] = {
    "h200": "hopper",
    "h200x2": "hopper",
    "h200x4": "hopper",
    "h200x8": "hopper",
    "rtx-pro-6000": "blackwell",
    "rtx-pro-6000x2": "blackwell",
    "rtx-pro-6000x4": "blackwell",
    "rtx-pro-6000x8": "blackwell",
}

FLAVOR_NPROC: dict[str, int] = {
    "h200": 1,
    "h200x2": 2,
    "h200x4": 4,
    "h200x8": 8,
    "rtx-pro-6000": 1,
    "rtx-pro-6000x2": 2,
    "rtx-pro-6000x4": 4,
    "rtx-pro-6000x8": 8,
}

FLAVOR_HOURLY_USD: dict[str, float] = {
    "h200": 5.00,
    "h200x2": 10.00,
    "h200x4": 20.00,
    "h200x8": 40.00,
    "rtx-pro-6000": 2.75,
    "rtx-pro-6000x2": 5.50,
    "rtx-pro-6000x4": 11.00,
    "rtx-pro-6000x8": 22.00,
}

OVERLAY_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("halo", ("__pycache__", "*.pyc", ".pytest_cache")),
    ("configs/critic", ("__pycache__", "*.pyc")),
    (
        "scripts/critic",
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


@dataclass(frozen=True)
class HfDecisionPlan:
    name: str
    bucket: str
    mount_path: str
    flavor: str
    arch: Arch
    image: str
    timeout: str
    estimated_hourly_usd: float
    config_rel_path: str
    env: dict[str, str]
    command: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def collect_clean_overlay_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Return ``(local_path, bucket_dest)`` pairs for clean ``halo/``, ``configs/critic/``, and ``scripts/critic/``."""
    root = repo_root.resolve()
    pairs: list[tuple[Path, str]] = []
    for rel_dir, ignores in OVERLAY_SPECS:
        base = root / rel_dir
        if not base.is_dir():
            raise FileNotFoundError(f"Required overlay directory not found: {base}")
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(base).parts
            if any(any(fnmatch.fnmatch(part, pat) for pat in ignores) for part in rel_parts):
                continue
            dest = f"code/{p.relative_to(root).as_posix()}"
            pairs.append((p, dest))
    return pairs


def build_plan(
    *,
    config_path: Path,
    bucket: str,
    flavor: str = "h200",
    name: str | None = None,
    timeout: str = "3h",
    mount_path: str = DEFAULT_MOUNT_PATH,
    extra_args: tuple[str, ...] = (),
    repo_root: Path | None = None,
) -> HfDecisionPlan:
    if flavor not in FLAVOR_ARCH:
        raise ValueError(f"Unsupported HF Jobs flavor {flavor!r}; expected one of {sorted(FLAVOR_ARCH)}")
    if "/" not in bucket:
        raise ValueError(f"Bucket must be '<namespace>/<bucket-name>', got {bucket!r}")
    root = (repo_root or default_repo_root()).resolve()
    cfg = config_path if config_path.is_absolute() else (root / config_path)
    cfg = cfg.resolve()
    if not cfg.is_file():
        raise FileNotFoundError(f"Config YAML not found: {cfg}")
    try:
        cfg_rel = cfg.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Config path must live inside repo root {root}: {cfg}") from exc

    arch = FLAVOR_ARCH[flavor]
    image = ARCH_IMAGES[arch]
    mount = mount_path.rstrip("/")
    job_name = name or f"halo-{cfg.stem}"[:63]

    env = {
        # Keep HF Hub cache on local container NVMe (3 TB on h200): HF Storage Bucket FUSE
        # does not preserve POSIX symlinks inside snapshots/ -> ../../blobs/, whereas local
        # NVMe downloads 52 GB at ~1.7 GB/s (~45s) and loads shards cleanly.
        "HF_HOME": "/tmp/hf_cache",
        "HUGGINGFACE_HUB_CACHE": "/tmp/hf_cache/hub",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TRITON_CACHE_DIR": "/tmp/triton_cache",
        "TORCHINDUCTOR_CACHE_DIR": "/tmp/inductor_cache",
        "PYTHONUNBUFFERED": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }

    nproc = FLAVOR_NPROC[flavor]
    extra_str = " ".join(shlex.quote(a) for a in extra_args)
    if nproc > 1:
        train_cmd = (
            f"torchrun --standalone --nproc_per_node={nproc} "
            f"/workspace/scripts/critic/sft_decision.py --config /workspace/{shlex.quote(cfg_rel)}"
        )
    else:
        train_cmd = f"python3 /workspace/scripts/critic/sft_decision.py --config /workspace/{shlex.quote(cfg_rel)}"
    if extra_str:
        train_cmd = f"{train_cmd} {extra_str}"
    bootstrap = (
        f"set -euo pipefail && "
        f"cp -r {shlex.quote(mount)}/code/halo /workspace/ && "
        f"mkdir -p /workspace/configs /workspace/scripts && "
        f"cp -r {shlex.quote(mount)}/code/configs/critic /workspace/configs/ && "
        f"cp -r {shlex.quote(mount)}/code/scripts/critic /workspace/scripts/ && "
        f"export PYTHONPATH=/workspace:${{PYTHONPATH:-}} && "
        f"{train_cmd}"
    )

    return HfDecisionPlan(
        name=job_name,
        bucket=bucket,
        mount_path=mount,
        flavor=flavor,
        arch=arch,
        image=image,
        timeout=timeout,
        estimated_hourly_usd=FLAVOR_HOURLY_USD[flavor],
        config_rel_path=cfg_rel,
        env=env,
        command=("bash", "-lc", bootstrap),
    )


def submit_hf_job(plan: HfDecisionPlan, *, sync_code: bool = False, repo_root: Path | None = None) -> dict[str, Any]:
    from huggingface_hub import HfApi, Volume, get_token, run_job  # noqa: PLC0415

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("HF_TOKEN not set and no cached HF login found.")

    if sync_code:
        api = HfApi(token=hf_token)
        pairs = collect_clean_overlay_files(repo_root or default_repo_root())
        api.batch_bucket_files(plan.bucket, add=[(str(src), dst) for src, dst in pairs])

    job = run_job(
        image=plan.image,
        command=list(plan.command),
        flavor=plan.flavor,
        timeout=plan.timeout,
        name=plan.name,
        env=dict(plan.env),
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=plan.bucket, mount_path=plan.mount_path)],
        token=hf_token,
    )
    return {
        "job_id": getattr(job, "id", None),
        "url": getattr(job, "url", None),
        "name": plan.name,
        "flavor": plan.flavor,
        "image": plan.image,
        "bucket": plan.bucket,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Launch shared-prefix Decision Model training on Hugging Face Jobs.")
    ap.add_argument("--config", type=Path, required=True, help="Config YAML path inside the repository")
    ap.add_argument("--bucket", required=True, help="Private HF bucket '<namespace>/<name>'")
    ap.add_argument("--flavor", default="h200", choices=sorted(FLAVOR_ARCH))
    ap.add_argument("--name", default=None)
    ap.add_argument("--timeout", default="3h")
    ap.add_argument("--mount-path", default=DEFAULT_MOUNT_PATH)
    ap.add_argument("--sync-code", action="store_true", help="Upload clean halo/ + configs/ + scripts/ overlay first")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg forwarded to sft_decision.py")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_plan(
        config_path=args.config,
        bucket=args.bucket,
        flavor=args.flavor,
        name=args.name,
        timeout=args.timeout,
        mount_path=args.mount_path,
        extra_args=tuple(args.extra_arg),
    )
    if args.dry_run:
        print(json.dumps(plan.to_dict(), indent=2))
        return 0
    res = submit_hf_job(plan, sync_code=args.sync_code)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
