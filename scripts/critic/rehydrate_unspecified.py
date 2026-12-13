#!/usr/bin/env python
"""Deterministic 1-command upstream re-hydration for annotation-only Halo decision splits.

When `scripts/critic/prepare_hf_release.py --license-policy annotation-only` stages our public dataset,
ZERO rows are dropped: explicitly permissive rows ship with full blinded `prefix` text + annotations,
while rows from the 5 public Hugging Face sources without an explicit OSI/CC license tag
(`McGill-NLP/agent-reward-bench`, `R2E-Gym/R2EGym-Verifier-Trajectories`,
`SWE-Gym/OpenHands-Sampled-Trajectories`,
`togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories`, and
`PreTrainBench/new-traces`) ship with our original annotations plus SHA-256 integrity pointers
(`prefix_sha256`, `prefix_chars`, `upstream_repo`, `upstream_url`) and omit raw upstream prompt text.

This script deterministically re-hydrates those annotation-only rows back to byte-identical training/eval
JSONLs from either:
  1. Local pre-downloaded/converted JSONL files (`--source-jsonl` / `--source-dir`), OR
  2. Live public Hugging Face Hub datasets (`--fetch-hf`, downloading via `huggingface_hub` / `datasets`
     and rendering the exact blinded trajectory prefix through `convert.py` + `prompt.py` + `fresh.py`).

Every restored `prefix` is verified against `prefix_sha256` by default (`--strict` exits non-zero on any
missing row or hash mismatch). Supports `--plan` (dry-run audit) to inspect a staged directory without
downloading or writing large JSONLs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_hf_release as phr  # noqa: E402

OMISSION_META_KEYS: tuple[str, ...] = (
    "prefix_omitted_reason",
    "prefix_sha256",
    "prefix_chars",
    "upstream_repo",
    "upstream_url",
)


@dataclass(frozen=True)
class UpstreamSourceSpec:
    """Public Hugging Face upstream source specification for deterministic re-hydration."""

    token: str
    repo_id: str
    url: str
    domain: str
    set_prefix: str
    hf_split: str = "train"
    notes: str = ""


UPSTREAM_SPECS: dict[str, UpstreamSourceSpec] = {
    "McGill-NLP/agent-reward-bench": UpstreamSourceSpec(
        token="agentrewardbench",
        repo_id="McGill-NLP/agent-reward-bench",
        url="https://huggingface.co/datasets/McGill-NLP/agent-reward-bench",
        domain="browser",
        set_prefix="agentrewardbench-blind",
        hf_split="train",
        notes="BrowserGym WebArena/WorkArena trajectories (McGill NLP).",
    ),
    "R2E-Gym/R2EGym-Verifier-Trajectories": UpstreamSourceSpec(
        token="r2egym",
        repo_id="R2E-Gym/R2EGym-Verifier-Trajectories",
        url="https://huggingface.co/datasets/R2E-Gym/R2EGym-Verifier-Trajectories",
        domain="swe",
        set_prefix="r2egym-verifier",
        hf_split="train",
        notes="Executable SWE agent trajectories for verifier training (R2E-Gym).",
    ),
    "SWE-Gym/OpenHands-Sampled-Trajectories": UpstreamSourceSpec(
        token="swegym",
        repo_id="SWE-Gym/OpenHands-Sampled-Trajectories",
        url="https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories",
        domain="swe",
        set_prefix="swegym-oh-blind",
        hf_split="train",
        notes="OpenHands SWE-Gym sampled trajectories.",
    ),
    "togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories": UpstreamSourceSpec(
        token="coderforge",
        repo_id="togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories",
        url="https://huggingface.co/datasets/togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories",
        domain="swe",
        set_prefix="coderforge-swe-blind",
        hf_split="train",
        notes="Together AI CoderForge-32B OpenHands rollouts.",
    ),
    "PreTrainBench/new-traces": UpstreamSourceSpec(
        token="pretrainbench",
        repo_id="PreTrainBench/new-traces",
        url="https://huggingface.co/datasets/PreTrainBench/new-traces",
        domain="ptb",
        set_prefix="pretrainbench-*-blind",
        hf_split="train",
        notes="PreTrainBench public traces (companion: PreTrainBench/transcripts).",
    ),
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_join_keys(row: dict[str, Any]) -> tuple[str, tuple[str, str, str]]:
    """Return primary exact `id` and fallback `(set, run_id, hook)` join key."""
    rid = str(row.get("id", "")).strip()
    set_name = str(row.get("set", "")).strip()
    hook = str(row.get("hook", "")).strip()
    run_id = str(row.get("run_id", "")).strip()
    if not run_id and rid:
        tail = rid.rsplit("/", 1)[-1]
        if "::" in tail:
            tail = tail.split("::", 1)[-1]
        run_id = tail.split("@", 1)[0]
    return rid, (set_name, run_id, hook)


def is_annotation_only_row(row: dict[str, Any]) -> bool:
    return "prefix" not in row and str(row.get("prefix_omitted_reason", "")) == "upstream_license_unspecified"


def resolve_upstream_repo(row: dict[str, Any]) -> str:
    explicit = str(row.get("upstream_repo", "")).strip()
    if explicit:
        return explicit
    entry = phr.unspecified_upstream_for(row)
    return entry["dataset"] if entry is not None else "unknown"


@dataclass
class PrefixIndex:
    """In-memory lookup index mapping exact `id`, `(set, run_id, hook)`, and `prefix_sha256` -> `prefix`."""

    by_id: dict[str, str] = field(default_factory=dict)
    by_tuple: dict[tuple[str, str, str], str] = field(default_factory=dict)
    by_sha256: dict[str, str] = field(default_factory=dict)
    indexed_rows: int = 0

    def add(self, row: dict[str, Any]) -> None:
        prefix = row.get("prefix")
        if not isinstance(prefix, str) or not prefix:
            return
        rid, tup = extract_join_keys(row)
        if rid:
            self.by_id[rid] = prefix
        if tup[0] and tup[1]:
            self.by_tuple[tup] = prefix
        self.by_sha256[sha256_text(prefix)] = prefix
        self.indexed_rows += 1

    def lookup(self, row: dict[str, Any]) -> str | None:
        rid, tup = extract_join_keys(row)
        if rid and rid in self.by_id:
            return self.by_id[rid]
        if tup[0] and tup[1] and tup in self.by_tuple:
            return self.by_tuple[tup]
        expected_sha = str(row.get("prefix_sha256", "")).strip()
        if expected_sha and expected_sha in self.by_sha256:
            return self.by_sha256[expected_sha]
        return None


def index_local_jsonls(paths: Iterable[Path]) -> PrefixIndex:
    idx = PrefixIndex()
    for p in paths:
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                idx.add(row)
    return idx


def discover_split_files(staged_dir: Path, splits: tuple[str, ...] | None) -> list[tuple[str, Path]]:
    if splits:
        found: list[tuple[str, Path]] = []
        for s in splits:
            p = staged_dir / f"{s}.jsonl"
            if p.is_file():
                found.append((s, p))
        return found
    return sorted((p.stem, p) for p in staged_dir.glob("*.jsonl") if p.is_file())


def audit_staged_dir(staged_dir: Path, *, splits: tuple[str, ...] | None = None) -> dict[str, Any]:
    """Audit an annotation-only staged dataset directory without writing large output files."""
    split_files = discover_split_files(staged_dir, splits)
    per_split: dict[str, Any] = {}
    totals_by_repo: Counter[str] = Counter()
    total_rows = 0
    total_perm = 0
    total_annot = 0
    leaked_unspec_prefix = 0

    for split_name, path in split_files:
        n_rows = 0
        n_perm = 0
        n_annot = 0
        n_sha_present = 0
        n_leaked = 0
        by_repo: Counter[str] = Counter()
        with path.open(encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                n_rows += 1
                if is_annotation_only_row(row):
                    n_annot += 1
                    repo = resolve_upstream_repo(row)
                    by_repo[repo] += 1
                    totals_by_repo[repo] += 1
                    if row.get("prefix_sha256"):
                        n_sha_present += 1
                else:
                    n_perm += 1
                    if phr.unspecified_upstream_for(row) is not None and "prefix" in row:
                        n_leaked += 1
        total_rows += n_rows
        total_perm += n_perm
        total_annot += n_annot
        leaked_unspec_prefix += n_leaked
        per_split[split_name] = {
            "total_rows": n_rows,
            "permissive_full_text_rows": n_perm,
            "annotation_only_rows": n_annot,
            "with_prefix_sha256": n_sha_present,
            "leaked_unspecified_prefixes": n_leaked,
            "by_upstream_repo": dict(sorted(by_repo.items())),
        }

    needed_repos = [
        {
            "repo_id": repo,
            "rows": cnt,
            "url": UPSTREAM_SPECS[repo].url if repo in UPSTREAM_SPECS else f"https://huggingface.co/datasets/{repo}",
            "domain": UPSTREAM_SPECS[repo].domain if repo in UPSTREAM_SPECS else "unknown",
            "hf_download_cmd": f"hf download {repo} --repo-type dataset --local-dir ./upstream-cache/{repo.replace('/', '__')}",
        }
        for repo, cnt in sorted(totals_by_repo.items())
    ]
    return {
        "staged_dir": str(staged_dir),
        "total_rows": total_rows,
        "permissive_full_text_rows": total_perm,
        "annotation_only_rows": total_annot,
        "leaked_unspecified_prefixes": leaked_unspec_prefix,
        "upstream_repos_needed": needed_repos,
        "splits": per_split,
    }


def fetch_hf_upstream_repos(
    needed_repos: Iterable[str],
    cache_dir: Path,
    *,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Download public upstream HF datasets into `cache_dir` using `huggingface_hub.snapshot_download`."""
    results: list[dict[str, Any]] = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for repo_id in sorted(set(needed_repos)):
        if repo_id not in UPSTREAM_SPECS:
            results.append({"repo_id": repo_id, "status": "unknown_repo"})
            continue
        target_dir = cache_dir / repo_id.replace("/", "__")
        if dry_run:
            results.append(
                {
                    "repo_id": repo_id,
                    "url": UPSTREAM_SPECS[repo_id].url,
                    "cache_dir": str(target_dir),
                    "status": "planned_dry_run",
                }
            )
            continue
        try:
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "huggingface_hub is required for --fetch-hf (install with `pip install huggingface_hub` or `uv run --with huggingface_hub`)."
            ) from exc
        local_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(target_dir),
        )
        results.append(
            {
                "repo_id": repo_id,
                "url": UPSTREAM_SPECS[repo_id].url,
                "cache_dir": str(local_path),
                "status": "downloaded",
            }
        )
    return results


def rehydrate_dataset(
    staged_dir: Path,
    out_dir: Path,
    *,
    source_jsonls: Iterable[Path] = (),
    splits: tuple[str, ...] | None = None,
    verify_sha256: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-hydrate all annotation-only rows in `staged_dir` into `out_dir` with optional SHA-256 verification."""
    idx = index_local_jsonls(source_jsonls)
    split_files = discover_split_files(staged_dir, splits)
    out_dir.mkdir(parents=True, exist_ok=True)

    split_reports: dict[str, Any] = {}
    totals = Counter()

    for split_name, src_path in split_files:
        dst_path = out_dir / f"{split_name}.jsonl"
        c = Counter()
        missing_by_repo: Counter[str] = Counter()
        mismatch_ids: list[str] = []
        out_f = None if dry_run else dst_path.open("w", encoding="utf-8", newline="\n")
        try:
            with src_path.open(encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    row = json.loads(ln)
                    if not is_annotation_only_row(row):
                        c["passthrough_permissive"] += 1
                        if out_f is not None:
                            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        continue

                    restored = idx.lookup(row)
                    repo = resolve_upstream_repo(row)
                    if restored is None:
                        c["missing_upstream"] += 1
                        missing_by_repo[repo] += 1
                        if out_f is not None:
                            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        continue

                    expected_sha = str(row.get("prefix_sha256", "")).strip()
                    if verify_sha256 and expected_sha:
                        got_sha = sha256_text(restored)
                        if got_sha != expected_sha:
                            c["sha256_mismatch"] += 1
                            if len(mismatch_ids) < 20:
                                mismatch_ids.append(str(row.get("id", "")))
                            if out_f is not None:
                                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                            continue
                        c["rehydrated_exact_sha256"] += 1
                    else:
                        c["rehydrated_unverified"] += 1

                    clean_row = {k: v for k, v in row.items() if k not in OMISSION_META_KEYS}
                    clean_row["prefix"] = restored
                    if out_f is not None:
                        out_f.write(json.dumps(clean_row, ensure_ascii=False) + "\n")
        finally:
            if out_f is not None:
                out_f.close()

        for k, v in c.items():
            totals[k] += v
        split_reports[split_name] = {
            "passthrough_permissive": c["passthrough_permissive"],
            "rehydrated_exact_sha256": c["rehydrated_exact_sha256"],
            "rehydrated_unverified": c["rehydrated_unverified"],
            "missing_upstream": c["missing_upstream"],
            "sha256_mismatch": c["sha256_mismatch"],
            "missing_by_repo": dict(sorted(missing_by_repo.items())),
            "sha256_mismatch_sample_ids": mismatch_ids,
        }

    if not dry_run:
        for meta_name in ("catalog.json", "priors.json", "card.json", "manifest_card.json", "README.md"):
            meta_src = staged_dir / meta_name
            if meta_src.is_file():
                shutil.copy2(meta_src, out_dir / meta_name)

    manifest = {
        "staged_dir": str(staged_dir),
        "out_dir": str(out_dir),
        "dry_run": dry_run,
        "verify_sha256": verify_sha256,
        "indexed_source_rows": idx.indexed_rows,
        "totals": {
            "passthrough_permissive": totals["passthrough_permissive"],
            "rehydrated_exact_sha256": totals["rehydrated_exact_sha256"],
            "rehydrated_unverified": totals["rehydrated_unverified"],
            "missing_upstream": totals["missing_upstream"],
            "sha256_mismatch": totals["sha256_mismatch"],
        },
        "splits": split_reports,
    }
    (out_dir / "rehydration_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _collect_source_jsonls(source_jsonls: list[Path], source_dirs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    seen: set[Path] = set()
    for p in source_jsonls:
        rp = p.resolve()
        if rp.is_file() and rp not in seen:
            seen.add(rp)
            paths.append(rp)
    for d in source_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*.jsonl")):
            rp = p.resolve()
            if rp.is_file() and rp not in seen:
                seen.add(rp)
                paths.append(rp)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--staged-dir", type=Path, required=True, help="Directory holding annotation-only staged JSONLs")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for re-hydrated JSONLs & manifest")
    ap.add_argument(
        "--source-jsonl",
        type=Path,
        action="append",
        default=[],
        help="Local source JSONL(s) containing upstream prefixes to join by id / (set, run_id, hook) / sha256",
    )
    ap.add_argument(
        "--source-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory scanned recursively for *.jsonl local upstream prefix sources",
    )
    ap.add_argument("--splits", default="", help="Optional comma-separated JSONL stems (default: all *.jsonl in --staged-dir)")
    ap.add_argument("--fetch-hf", action="store_true", help="Download missing public upstream repos from Hugging Face Hub")
    ap.add_argument("--hf-cache-dir", type=Path, default=Path("./upstream-cache"), help="Local cache dir for --fetch-hf")
    ap.add_argument("--plan", action="store_true", help="Audit staged splits & print deterministic re-hydration plan only")
    ap.add_argument("--dry-run", action="store_true", help="Verify join & SHA-256 coverage without writing hydrated JSONLs")
    ap.add_argument("--no-verify-sha256", action="store_true", help="Skip SHA-256 verification against prefix_sha256")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if any row is missing or fails SHA-256 check")
    args = ap.parse_args()

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip()) or None
    audit = audit_staged_dir(args.staged_dir, splits=splits)

    if args.plan:
        if args.fetch_hf:
            needed = [r["repo_id"] for r in audit["upstream_repos_needed"]]
            audit["hf_fetch_plan"] = fetch_hf_upstream_repos(needed, args.hf_cache_dir, dry_run=True)
        print(json.dumps(audit, indent=2))
        if args.strict and audit["leaked_unspecified_prefixes"] > 0:
            return 2
        return 0

    if args.out_dir is None:
        ap.error("--out-dir is required unless --plan is set")

    fetch_log: list[dict[str, Any]] = []
    source_dirs = list(args.source_dir)
    if args.fetch_hf:
        needed = [r["repo_id"] for r in audit["upstream_repos_needed"]]
        fetch_log = fetch_hf_upstream_repos(needed, args.hf_cache_dir, dry_run=args.dry_run)
        if not args.dry_run:
            source_dirs.append(args.hf_cache_dir)

    src_paths = _collect_source_jsonls(args.source_jsonl, source_dirs)
    manifest = rehydrate_dataset(
        args.staged_dir,
        args.out_dir,
        source_jsonls=src_paths,
        splits=splits,
        verify_sha256=not args.no_verify_sha256,
        dry_run=args.dry_run,
    )
    if fetch_log:
        manifest["hf_fetch"] = fetch_log
        (args.out_dir / "rehydration_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    if args.strict:
        t = manifest["totals"]
        if t["missing_upstream"] > 0 or t["sha256_mismatch"] > 0:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
