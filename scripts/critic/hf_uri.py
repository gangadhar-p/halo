"""Resolve `hf://` dataset URIs and Hugging Face Hub LoRA adapter IDs into local cached paths.

Allows configs and evaluation commands to run cleanly inside fresh stock Halo containers
(`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, `:hopper-1.3.0`, `:vllm-0.32.0-1.3.0`)
with zero host-specific volume mounts (e.g. `/mnt/halo`).

Supported forms:
  - Dataset files:
      `hf://<org>/<repo>/<path/in/repo>`
      `hf://datasets/<org>/<repo>/<path/in/repo>`
      `hf://<org>/<repo>@<revision>/<path/in/repo>`
      Any local filesystem path (returned unchanged as `Path`).
  - Adapter repos:
      Any existing local directory (returned unchanged as `str`).
      `<org>/<repo>` or `<org>/<repo>@<revision>` or `hf://<org>/<repo>` (snapshot-downloaded).
"""

from __future__ import annotations

import re
from pathlib import Path

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def is_hf_uri(raw: str | Path) -> bool:
    return str(raw).startswith("hf://")


def parse_hf_dataset_uri(uri: str) -> tuple[str, str, str | None]:
    """Parse `hf://[datasets/]<org>/<repo>[@<rev>]/<filename>` into `(repo_id, filename, revision)`."""
    if not uri.startswith("hf://"):
        raise ValueError(f"Not an hf:// URI: {uri!r}")
    rest = uri[len("hf://") :].lstrip("/")
    if rest.startswith("datasets/"):
        rest = rest[len("datasets/") :]
    parts = rest.split("/", 2)
    if len(parts) < 3 or not parts[0] or not parts[1] or not parts[2]:
        raise ValueError(
            f"Invalid hf:// dataset URI {uri!r}: expected hf://<org>/<repo>[@<rev>]/<path/in/repo>"
        )
    org, repo_part, filename = parts[0], parts[1], parts[2].lstrip("/")
    revision: str | None = None
    if "@" in repo_part:
        repo_name, revision = repo_part.split("@", 1)
        revision = revision.strip() or None
    else:
        repo_name = repo_part
    repo_id = f"{org}/{repo_name}"
    if not _HF_REPO_RE.match(repo_id) or not filename:
        raise ValueError(f"Invalid hf:// dataset URI {uri!r}: bad repo_id={repo_id!r} or filename={filename!r}")
    return repo_id, filename, revision


def resolve_dataset_uri(raw: str | Path) -> Path:
    """Return a local `Path` for a local file or an `hf://` dataset file URI."""
    s = str(raw).strip()
    if not s.startswith("hf://"):
        return Path(s)
    repo_id, filename, revision = parse_hf_dataset_uri(s)
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    local = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        revision=revision,
    )
    return Path(local)


def derive_sibling_uri(raw_uri: str | Path, filename: str) -> str | Path:
    """Given `hf://org/repo/dir/train.jsonl` and `priors.json`, return `hf://org/repo/priors.json` (or sibling local path)."""
    s = str(raw_uri).strip()
    if s.startswith("hf://"):
        repo_id, _, revision = parse_hf_dataset_uri(s)
        rev_suffix = f"@{revision}" if revision else ""
        return f"hf://{repo_id}{rev_suffix}/{filename.lstrip('/')}"
    return Path(s).parent / filename


def looks_like_hf_repo_id(raw: str) -> bool:
    s = raw.strip()
    if s.startswith("hf://"):
        return True
    base = s.split("@", 1)[0]
    return bool(_HF_REPO_RE.match(base)) and not s.startswith(("/", ".", "~"))


def resolve_adapter_uri(raw: str) -> str:
    """Return a local directory path for an adapter, downloading from Hugging Face Hub if not on disk."""
    s = raw.strip()
    if Path(s).exists():
        return s
    if not looks_like_hf_repo_id(s):
        return s
    cleaned = s[len("hf://") :].lstrip("/") if s.startswith("hf://") else s
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :]
    revision: str | None = None
    if "@" in cleaned:
        repo_id, revision = cleaned.split("@", 1)
        revision = revision.strip() or None
    else:
        repo_id = cleaned
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return str(snapshot_download(repo_id=repo_id, revision=revision))
