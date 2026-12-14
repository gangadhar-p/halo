"""Resolve optional campaign paths and settings for `data_pipeline` from environment variables or `traj.toml`.

All paths default cleanly to `./data/...` when no environment variable or `traj.toml` is provided,
with zero host-specific or private paths.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

DEFAULT_FACTORY_TEACHER_LANES: tuple[str, ...] = (
    "muse-ember-1.1",
    "muse-ember-1.1-v2",
    "inkling-2-mini",
    "ternary-bonsai-27b",
)


def env_value(primary: str, legacy: str = "", default: str = "") -> str:
    for key in (primary, legacy):
        if key:
            val = os.environ.get(key, "").strip()
            if val:
                return val
    return default


def _find_upward(start: Path, filename: str) -> Path | None:
    cur = start.resolve()
    for parent in (cur, *cur.parents):
        cand = parent / filename
        if cand.is_file():
            return cand
    return None


def app_root(cwd: Path | None = None) -> Path | None:
    env_root = env_value("HALO_DATA_ROOT", "TRAJ_APP_DATA")
    if env_root:
        return Path(env_root).expanduser().resolve()
    found = _find_upward(cwd or Path.cwd(), "traj.toml")
    if found is not None:
        return found.parent
    return Path.cwd().resolve()


def load_config(root: Path | None = None) -> dict[str, Any]:
    r = root or app_root()
    if r is None:
        return {}
    cfg_path = r / "traj.toml"
    if not cfg_path.is_file():
        return {}
    with cfg_path.open("rb") as f:
        return tomllib.load(f)


def setting(
    key: str,
    default: Any = None,
    *,
    env: str = "",
    legacy_env: str = "",
    root: Path | None = None,
) -> Any:
    ev = env_value(env, legacy_env)
    if ev:
        return ev
    cfg = load_config(root)
    cur: Any = cfg
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return default
    return cur


def resolve_path(
    key: str,
    default_rel: str,
    *,
    env: str = "",
    legacy_env: str = "",
    root: Path | None = None,
) -> Path:
    raw = setting(key, default_rel, env=env, legacy_env=legacy_env, root=root)
    p = Path(str(raw)).expanduser()
    if p.is_absolute():
        return p
    base = root or app_root() or Path.cwd()
    return (base / p).resolve()


def sampler_prefix(root: Path | None = None) -> str:
    return str(setting("r2.sampler_prefix", "samples", env="HALO_R2_SAMPLER_PREFIX", root=root))


def factory_prefix(root: Path | None = None) -> str:
    return str(setting("r2.factory_prefix", "factory", env="HALO_R2_FACTORY_PREFIX", root=root))


def agent_name(root: Path | None = None) -> str:
    return str(setting("agent_name", "coding-agent", env="HALO_AGENT_NAME", root=root))


def sft_seed(root: Path | None = None) -> str:
    return str(setting("sft_seed", "20261201", env="HALO_SFT_SEED", root=root))


def factory_teacher_lanes(root: Path | None = None) -> tuple[str, ...]:
    val = setting("factory_teacher_lanes", list(DEFAULT_FACTORY_TEACHER_LANES), root=root)
    if isinstance(val, str):
        return tuple(x.strip() for x in val.split(",") if x.strip())
    return tuple(str(x) for x in val)


def samples_dir(root: Path | None = None) -> Path:
    return resolve_path("paths.samples", "data/samples", env="HALO_SAMPLES_DIR", root=root)


def factory_dir(root: Path | None = None) -> Path:
    return resolve_path("paths.factory", "data/factory", env="HALO_FACTORY_DIR", root=root)


def factory_cache_dir(root: Path | None = None) -> Path:
    return resolve_path("paths.factory_cache", "data/factory/cache", env="HALO_FACTORY_CACHE_DIR", root=root)


def factory_out_dir(root: Path | None = None) -> Path:
    return resolve_path("paths.stage1_factory_out", "data/samples/sft-stage1-factory", root=root)


def nebius_project_file(root: Path | None = None) -> Path:
    return resolve_path("paths.nebius_project_file", ".env.nebius", env="NEBIUS_PROJECT_FILE", root=root)


def keys_file(root: Path | None = None) -> Path:
    return resolve_path("paths.keys_file", ".env.keys", env="HALO_KEYS_FILE", root=root)


def r2_keys_file(root: Path | None = None) -> Path:
    return resolve_path("paths.r2_keys_file", ".env.r2", env="HALO_R2_KEYS_FILE", root=root)
