#!/usr/bin/env python
"""Local dry-run / staging packager for Hugging Face Model (LoRA adapter) and Dataset release.

Writes a complete, auditable local release bundle (model card, adapter weights, license-filtered
dataset splits + dataset card) under `--out-dir` and prints a JSON manifest for owner review.

License & privacy enforcement (non-negotiable):
  1. Hard-excludes ALL privileged (`-priv`) and non-public/internal sources using `check_submission.FORBIDDEN_CONTENT_PATTERNS`
     plus non-public dataset prefixes (`nvidia-step-round4`, `deep-swe-bench`, `code-decision-dump`).
  2. Tracks all 25 public upstream datasets (`23` permissive OSI/CC — 19 HF-tagged + 4 GitHub SPDX verified —
     plus `2` public research datasets without an upstream SPDX tag: `McGill-NLP/agent-reward-bench` and
     `togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories`):
       - `--license-policy full-public` (default): keeps all 25 public sources with full attribution + takedown notice.
       - `--license-policy annotation-only`: keeps our original taxonomy/decision annotations (`id`, `source`, `hook`,
         `questions`, `targets`, `weights`, `tiers`) while stripping upstream `prefix` text on `unspecified` rows.
       - `--license-policy permissive-only`: drops `unspecified (public)` rows completely.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_submission  # noqa: E402

_PRIVATE_DATA_PATTERNS = tuple(
    getattr(check_submission, "PRIVATE_DATA_PATTERNS", check_submission.FORBIDDEN_CONTENT_PATTERNS)
) + tuple(
    p for p in check_submission.FORBIDDEN_CONTENT_PATTERNS
    if any(k in p[0].lower() for k in ("hf", "token", "key", "secret"))
)
_COMBINED_PRIVATE_DATA_RE = re.compile(
    "|".join(f"(?:{rx.pattern})" for _, rx in _PRIVATE_DATA_PATTERNS),
    re.IGNORECASE,
)

# Hard-blocked non-public substrings (paired with `check_submission.FORBIDDEN_CONTENT_PATTERNS`)
NON_PUBLIC_PATTERNS: tuple[str, ...] = (
    "-priv",
    "nvidia-step-round4",
    "deep-swe-bench",
    "code-decision-dump",
)

# Upstream datasets whose HF cards currently list "unspecified (public)" rather than an explicit OSI/CC license.
# Under `--license-policy annotation-only`, ZERO rows are dropped: upstream `prefix` text is stripped and replaced
# with SHA-256 + upstream repo provenance so users can deterministically re-hydrate locally via
# `scripts/critic/rehydrate_unspecified.py`.
UNSPECIFIED_UPSTREAM_REGISTRY: tuple[dict[str, str], ...] = (
    {
        "token": "agentrewardbench",
        "dataset": "McGill-NLP/agent-reward-bench",
        "url": "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench",
        "domain": "Browser GUI (WebArena / WorkArena)",
        "set_prefix": "agentrewardbench-blind",
    },
    {
        "token": "r2egym",
        "dataset": "R2E-Gym/R2EGym-Verifier-Trajectories",
        "url": "https://huggingface.co/datasets/R2E-Gym/R2EGym-Verifier-Trajectories",
        "domain": "SWE (R2E-Gym verifier rollouts)",
        "set_prefix": "r2egym-verifier",
    },
    {
        "token": "r2e-gym",
        "dataset": "R2E-Gym/R2EGym-Verifier-Trajectories",
        "url": "https://huggingface.co/datasets/R2E-Gym/R2EGym-Verifier-Trajectories",
        "domain": "SWE (R2E-Gym verifier rollouts)",
        "set_prefix": "r2egym-verifier",
    },
    {
        "token": "swegym",
        "dataset": "SWE-Gym/OpenHands-Sampled-Trajectories",
        "url": "https://huggingface.co/datasets/SWE-Gym/OpenHands-Sampled-Trajectories",
        "domain": "SWE (OpenHands SWE-Gym)",
        "set_prefix": "swegym-oh-blind",
    },
    {
        "token": "coderforge",
        "dataset": "togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories",
        "url": "https://huggingface.co/datasets/togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories",
        "domain": "SWE (Together CoderForge-32B)",
        "set_prefix": "coderforge-swe-blind",
    },
    {
        "token": "pretrainbench",
        "dataset": "PreTrainBench/traces",
        "url": "https://huggingface.co/datasets/PreTrainBench/traces",
        "domain": "Post-training / ML engineering (PreTrainBench)",
        "set_prefix": "pretrainbench-*-blind",
    },
)

UNSPECIFIED_LICENSE_PREFIXES: tuple[str, ...] = tuple(e["token"] for e in UNSPECIFIED_UPSTREAM_REGISTRY)

# Upstream GitHub repository SPDX licenses verified for public HF datasets whose HF card omits a YAML license tag.
VERIFIED_GITHUB_LICENSES: dict[str, tuple[str, str]] = {
    "R2E-Gym/R2EGym-Verifier-Trajectories": ("Apache-2.0", "https://github.com/R2E-Gym/R2E-Gym"),
    "SWE-Gym/OpenHands-Sampled-Trajectories": ("Apache-2.0", "https://github.com/SWE-Gym/SWE-Gym"),
    "PreTrainBench/traces": ("MIT", "https://github.com/PreTrainBench/PreTrainBench"),
}

MODEL_ALLOWLIST_FILES: frozenset[str] = frozenset(
    {
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "soup_meta.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "chat_template.jinja",
    }
)

PERMISSIVE_PROVENANCE: list[dict[str, str]] = [
    {"dataset": "nvidia/Open-SWE-Traces", "license": "CC BY 4.0", "domain": "SWE (5 harnesses)"},
    {"dataset": "AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k", "license": "CC BY 4.0", "domain": "SWE (Scale-SWE distilled)"},
    {"dataset": "nvidia/Nemotron-Agentic-v1", "license": "CC BY 4.0", "domain": "Multi-turn agentic / tool calling"},
    {"dataset": "nebius/SWE-rebench-openhands-trajectories", "license": "CC BY 4.0", "domain": "SWE (OpenHands)"},
    {"dataset": "nebius/SWE-agent-trajectories", "license": "CC BY 4.0", "domain": "SWE (SWE-agent)"},
    {"dataset": "SWE-bench/SWE-smith-trajectories", "license": "MIT", "domain": "SWE (SWE-smith)"},
    {"dataset": "ByteDance-Seed/Multi-SWE-bench", "license": "CC0-1.0", "domain": "Multilingual SWE"},
    {"dataset": "bigcode/bigcodebench", "license": "Apache-2.0", "domain": "Code synthesis (blind rollouts)"},
    {"dataset": "HuggingFaceSwarms/pybot-traces", "license": "Apache-2.0", "domain": "Multi-agent review/swarm"},
    {"dataset": "aisa-group/PostTrainBench-Trajectories", "license": "MIT (GitHub verified)", "domain": "Post-training (8 CLIs)"},
    {"dataset": "open-thoughts/AgentTrove", "license": "Apache-2.0", "domain": "Multi-env Harbor"},
    {"dataset": "yoonholee/terminalbench-trajectories", "license": "Apache-2.0", "domain": "Terminal / CLI"},
    {"dataset": "harborframework/terminal-bench-2-leaderboard", "license": "Apache-2.0", "domain": "Terminal / CLI (incl. TB2.1)"},
    {"dataset": "xz-Sean/cli_trajectory_analysis", "license": "CC BY 4.0", "domain": "Terminal failure anatomy"},
    {"dataset": "AI45Research/ATBench", "license": "Apache-2.0", "domain": "Agent safety"},
    {"dataset": "openguardrails/OpenGuardrails", "license": "Apache-2.0", "domain": "Agent safety / guardrails"},
    {"dataset": "nace-ai/osworld-judge-probe", "license": "MIT", "domain": "Desktop GUI (OSWorld)"},
    {"dataset": "xlangai/ubuntu_osworld_verified_trajs", "license": "MIT", "domain": "Desktop GUI (OSWorld-Verified)"},
    {"dataset": "mercor/ApexAgentsRecipe-TBench2_1-EvalTraces", "license": "MIT", "domain": "Terminal / CLI (ApexAgents TB2.1)"},
    {"dataset": "thuml/webarena-world-model-cot", "license": "MIT", "domain": "Browser GUI"},
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _iter_strings(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            yield from _iter_strings(item)


def _is_forbidden(row: dict[str, Any], *, raw_line: str | None = None) -> str | None:
    hay = " ".join(
        str(row.get(k, ""))
        for k in ("id", "run_id", "set", "wave_id", "source", "dataset")
    )
    hay_l = hay.lower()
    for pat in NON_PUBLIC_PATTERNS:
        if pat in hay_l:
            return pat
    if raw_line is not None:
        if not _COMBINED_PRIVATE_DATA_RE.search(raw_line):
            return None
        for label, rx in _PRIVATE_DATA_PATTERNS:
            if rx.search(raw_line):
                return label
        return None
    for text in _iter_strings(row):
        if not _COMBINED_PRIVATE_DATA_RE.search(text):
            continue
        for label, rx in _PRIVATE_DATA_PATTERNS:
            if rx.search(text):
                return label
    return None


def _sanitize_soup_meta(raw: Any) -> Any:
    """Strip any host-specific absolute filesystem paths from `soup_meta.json` to clean basenames."""
    if isinstance(raw, str):
        if raw.startswith("/"):
            parts = [p for p in Path(raw).parts if p not in ("/",)]
            return "/".join(parts[-2:]) if len(parts) >= 2 else Path(raw).name
        return raw
    if isinstance(raw, dict):
        return {k: _sanitize_soup_meta(v) for k, v in raw.items()}
    if isinstance(raw, list):
        return [_sanitize_soup_meta(v) for v in raw]
    return raw


def unspecified_upstream_for(row: dict[str, Any]) -> dict[str, str] | None:
    hay = " ".join(str(row.get(k, "")) for k in ("id", "run_id", "set", "wave_id", "dataset")).lower()
    for entry in UNSPECIFIED_UPSTREAM_REGISTRY:
        if entry["token"] in hay:
            return entry
    return None


def _is_unspecified_license(row: dict[str, Any]) -> bool:
    return unspecified_upstream_for(row) is not None


def render_model_card(
    *,
    repo_id: str,
    base_model: str,
    dataset_repo: str,
    metrics: dict[str, Any],
    writeup_url: str = "",
) -> str:
    writeup_line = f"- **Writeup:** {writeup_url}\n" if writeup_url else ""
    return f"""---
base_model: {base_model}
library_name: peft
license: apache-2.0
pipeline_tag: text-generation
tags:
  - halo-competition
  - gemma-4
  - agent-critic
  - decision-model
  - trajectory-evaluation
  - lora
datasets:
  - {dataset_repo}
---

# {repo_id}

> **Competition Submission:** Post-trained for the [White Circle Halo Competition](https://github.com/whitecircle/halo) (`ft-gemma` track) using [Halo](https://github.com/whitecircle/halo) (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and `:vllm-0.32.0-1.3.0`).
{writeup_line}
Plain stock causal `{base_model}` (`apache-2.0`, ungated) post-trained with a standard vLLM-servable BF16 PEFT LoRA adapter (`r=64, alpha=128`) using **single-forward-pass shared-prefix multi-question decision decoding** across our full `v1.4.3` agent-trajectory taxonomy (`outcome.holds` + 9 core heads + 32 parent groups + 32 within-group choices + 175 leaves = `249` single-token decision tasks).

## Highlights

- **100% Stock Causal Inference:** Zero custom inference layers; single-forward-pass shared-prefix decoding serves directly in stock vLLM 0.32.0 Automatic Prefix Caching (`--strict-logprobs`, `0` imputed margins; dense E4B BF16 standalone parity `max_option_logit_diff <= 0.25`, MoE 26B-A4B verified end-to-end under stock vLLM and HF).
- **Multi-Domain Agent Coverage:** Evaluated on strictly repo/task-held-out traces across 7 domains (SWE, terminal, post-training, multi-agent code review, safety, browser, desktop) plus fresh unseen `nvidia/Open-SWE-Traces` shards.
- **General-Capability Audit:** Benchmarked on `scripts/critic/general_check.py` (60 tasks across instruction following, JSON schema, code tracing, math, general knowledge, and tool use; see exact per-category scores in Verified Results below).

## Verified Results

```json
{json.dumps(metrics, indent=2)}
```

## Reproduction & Serving

```bash
# Paired base-vs-adapter evaluation on canonical test512_v3 + fresh unseen Open-SWE-Traces
bash competition/eval.sh

# Stock vLLM 0.32.0 serving benchmark (direct HF Hub adapter load, zero imputed margins)
python scripts/critic/eval_vllm_decision.py --model {base_model} --strict-logprobs \\
  --adapter base --adapter ours={repo_id} \\
  --split test512_v3=hf://{dataset_repo}/eval/test512_v3.jsonl:512 \\
  --out-dir /tmp/vllm-eval
```

For stock vLLM 0.32.0 serving of Gemma 4 LoRA adapters, load the 284 MiB (297.4 MB) adapter directly with `--enable-lora --lora-modules critic={repo_id}` (zero merge required) or merge with `scripts/critic/merge_adapter.py`, and request `logprobs` over the single option token (`Yes`/`No` or `A`..`P`) with `enable_prefix_caching=True`.
"""


def render_dataset_card(
    *,
    dataset_repo: str,
    license_policy: str,
    split_stats: dict[str, Any],
    writeup_url: str = "",
) -> str:
    prov_rows = "\n".join(
        f"| `{p['dataset']}` | {p['license']} | {p['domain']} |" for p in PERMISSIVE_PROVENANCE
    )
    seen_unspec: set[str] = set()
    unspec_entries = []
    for entry in UNSPECIFIED_UPSTREAM_REGISTRY:
        if entry["dataset"] not in seen_unspec:
            seen_unspec.add(entry["dataset"])
            unspec_entries.append(entry)
    policy_note_rows = []
    for u in unspec_entries:
        gh_lic = VERIFIED_GITHUB_LICENSES.get(u["dataset"])
        if gh_lic:
            lic_desc = f"{gh_lic[0]} ([GitHub]({gh_lic[1]}))"
        else:
            lic_desc = "Public HF (no SPDX tag; attribution + takedown notice)"
        mode_desc = (
            "Full public text + annotations"
            if license_policy == "full-public"
            else ("Annotation-only (re-hydrate via script)" if license_policy == "annotation-only" else "Omitted")
        )
        policy_note_rows.append(f"| `{u['dataset']}` | `{u['set_prefix']}` | {u['domain']} | {lic_desc} | {mode_desc} |")
    unspec_rows = "\n".join(policy_note_rows)
    writeup_line = f"- **Writeup:** {writeup_url}\n" if writeup_url else ""
    rehydrate_cmd = (
        """
Re-hydrate all annotation-only rows locally in one deterministic, SHA-256-verified command:

```bash
python scripts/critic/rehydrate_unspecified.py \\
  --staged-dir ./staged-dataset \\
  --out-dir ./hydrated-dataset \\
  --fetch-hf --strict
```
"""
        if license_policy == "annotation-only"
        else ""
    )
    extra_sources_block = f"""
## Additional Public Sources & Verified Upstream Licenses

Zero public datasets are dropped from our training or evaluation splits under `full-public` / `annotation-only`. Three of the five public Hugging Face sources without an HF card SPDX tag carry explicit OSI licenses on their official upstream GitHub repositories (`R2E-Gym`: Apache-2.0, `SWE-Gym`: Apache-2.0, `PreTrainBench`: MIT); the remaining two (`McGill-NLP/agent-reward-bench`, `togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories`) are public academic/research Hugging Face datasets included for competition reproducibility with full attribution (contact team lead `@gangadhar-p` for immediate removal/annotation-only conversion upon any upstream maintainer request):

| Upstream Public Dataset | Set Prefix | Domain | Upstream License | Release Mode |
|---|---|---|---|---|
{unspec_rows}
{rehydrate_cmd}"""
    return f"""---
license: other
task_categories:
  - text-classification
language:
  - en
tags:
  - halo-competition
  - agent-trajectories
  - decision-model
  - trajectory-critic
---

# {dataset_repo}

> **Competition Submission:** Decision-model training and held-out evaluation dataset built for the [White Circle Halo Competition](https://github.com/whitecircle/halo) (`ft-gemma` track) using [Halo](https://github.com/whitecircle/halo).
{writeup_line}
Full-taxonomy (`v1.4.3`, 249 tasks / 175 leaves) shared-prefix decision dataset for evaluating autonomous coding, terminal, post-training, multi-agent review, safety, browser, and desktop agents.

- **License policy applied:** `{license_policy}` (strictly excludes all privileged `-priv` oracle traces, private sessions, and non-public archives; every original decision annotation and taxonomy label is released under Apache-2.0, while upstream trajectory text remains subject to each upstream dataset's license listed below).
- **Teacher provenance:** Three blind labeling teachers (`Muse-Ember-1.1` via Nebius, `thinkingmachines/Inkling-2-Mini` via Tinker, and `Prism-ML/Ternary-Bonsai-27B` via Together), Fireworks (`thinkingmachines/Inkling-2-Small`, 594B-param MoE) for execution-verified blind coding rollouts, plus selective verified White Circle Guardrails Policy (`halo-agent-critic`) tie-breaker labels, aligned against objective ground-truth verifier outcomes.
- **Split hygiene:** Strict repo/task-grouped train/validation/test splits (`repo_overlaps = 0`).

## Split Summary

```json
{json.dumps(split_stats, indent=2)}
```

## Upstream Explicit Permissive Sources

| Upstream Dataset | License | Domain |
|---|---|---|
{prov_rows}
{extra_sources_block}"""


DEFAULT_RELEASE_SPLITS: tuple[str, ...] = (
    "train/decision-v8.5-f8",
    "train/mix_A",
    "train/mix_B",
    "train/mix_unseen_w2a",
    "train/mix_unseen_w2a_v2",
    "train/mix_unseen_w2a_v3_bal",
    "train/mix_RL",
    "eval/validation",
    "eval/test512_v3",
    "eval/test512_v6",
    "eval/val_stop1024",
    "eval/test_stop1024",
    "eval/fresh_s3",
)


def stage_dataset(
    dataset_dir: Path,
    out_dir: Path,
    *,
    dataset_repo: str,
    license_policy: str,
    dry_run: bool,
    splits: tuple[str, ...] = DEFAULT_RELEASE_SPLITS,
    writeup_url: str = "",
    fail_on_forbidden: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [str(dataset_dir / f"{s}.jsonl") for s in splits if not (dataset_dir / f"{s}.jsonl").is_file()]
    if missing:
        raise FileNotFoundError(f"Requested dataset split(s) missing under {dataset_dir}: {', '.join(missing)}")
    split_stats: dict[str, Any] = {}
    for split_name in splits:
        src = dataset_dir / f"{split_name}.jsonl"
        dst = out_dir / f"{split_name}.jsonl"
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
        kept = 0
        dropped_forbidden = 0
        dropped_unspec = 0
        stripped_unspec = 0
        by_src: Counter[str] = Counter()
        by_unspec_repo: Counter[str] = Counter()
        out_f = None if dry_run else dst.open("w", encoding="utf-8", newline="\n")
        try:
            with src.open(encoding="utf-8") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    row = json.loads(ln)
                    forb = _is_forbidden(row, raw_line=ln)
                    if forb is not None:
                        dropped_forbidden += 1
                        continue
                    unspec = unspecified_upstream_for(row)
                    if unspec is not None and license_policy != "full-public":
                        if license_policy == "permissive-only":
                            dropped_unspec += 1
                            continue
                        orig_prefix = str(row.get("prefix", ""))
                        row = {k: v for k, v in row.items() if k not in ("prefix", "messages")}
                        row["prefix_omitted_reason"] = "upstream_license_unspecified"
                        row["prefix_sha256"] = hashlib.sha256(orig_prefix.encode("utf-8")).hexdigest()
                        row["prefix_chars"] = len(orig_prefix)
                        row["upstream_repo"] = unspec["dataset"]
                        row["upstream_url"] = unspec["url"]
                        stripped_unspec += 1
                        by_unspec_repo[unspec["dataset"]] += 1
                    kept += 1
                    by_src[str(row.get("source", "unknown"))] += 1
                    if out_f is not None:
                        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            if out_f is not None:
                out_f.close()
        if fail_on_forbidden and dropped_forbidden > 0:
            raise RuntimeError(
                f"Forbidden/private rows detected in {src} ({dropped_forbidden} rows); refusing to stage!"
            )
        split_stats[split_name] = {
            "kept_rows": kept,
            "dropped_forbidden": dropped_forbidden,
            "dropped_unspecified_license": dropped_unspec,
            "annotation_only_unspecified": stripped_unspec,
            "by_source": dict(sorted(by_src.items())),
            "by_unspecified_repo": dict(sorted(by_unspec_repo.items())),
        }

    if not split_stats:
        raise FileNotFoundError(
            f"No requested split files found under {dataset_dir} for splits={list(splits)}; refusing to emit an empty release."
        )

    for meta_name in ("catalog.json", "priors.json", "card.json", "manifest_card.json"):
        meta_src = dataset_dir / meta_name
        if meta_src.is_file() and not dry_run:
            shutil.copy2(meta_src, out_dir / meta_name)

    readme = render_dataset_card(
        dataset_repo=dataset_repo,
        license_policy=license_policy,
        split_stats=split_stats,
        writeup_url=writeup_url,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return split_stats


def stage_model(
    adapter_dir: Path,
    out_dir: Path,
    *,
    model_repo: str,
    base_model: str,
    dataset_repo: str,
    metrics: dict[str, Any],
    dry_run: bool,
    writeup_url: str = "",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    copied: list[dict[str, Any]] = []
    if adapter_dir.is_dir():
        for item in sorted(adapter_dir.iterdir()):
            if not item.is_file() or item.name not in MODEL_ALLOWLIST_FILES:
                continue
            info = {"name": item.name, "bytes": item.stat().st_size}
            if not dry_run:
                dst_path = out_dir / item.name
                if item.name == "soup_meta.json":
                    cleaned = _sanitize_soup_meta(json.loads(item.read_text(encoding="utf-8")))
                    dst_path.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
                    info["bytes"] = dst_path.stat().st_size
                else:
                    shutil.copy2(item, dst_path)
                info["sha256"] = _sha256_file(dst_path)
            copied.append(info)
    readme = render_model_card(
        repo_id=model_repo,
        base_model=base_model,
        dataset_repo=dataset_repo,
        metrics=metrics,
        writeup_url=writeup_url,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    return {"adapter_dir": str(adapter_dir), "files": copied, "readme": str(out_dir / "README.md")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset-dir", type=Path, required=True, help="Local decision dataset dir (e.g. decision-v8.5-f8)")
    ap.add_argument("--adapter-dir", type=Path, default=None, help="Optional local LoRA adapter dir to stage")
    ap.add_argument("--out-dir", type=Path, required=True, help="Local staging output directory")
    ap.add_argument("--model-repo", default="gangadhar-payyavula/trace-critic-26b")
    ap.add_argument("--dataset-repo", default="gangadhar-payyavula/trace-critic-data")
    ap.add_argument("--base-model", default="google/gemma-4-26B-A4B-it")
    ap.add_argument(
        "--license-policy",
        choices=("full-public", "annotation-only", "permissive-only"),
        default="full-public",
    )
    ap.add_argument(
        "--splits",
        default=",".join(DEFAULT_RELEASE_SPLITS),
        help="Comma-separated JSONL stems to stage (defaults to all 13 released train/* and eval/* splits)",
    )
    ap.add_argument("--writeup-url", default="", help="Optional public writeup URL to include in both HF cards")
    ap.add_argument("--fail-on-forbidden", action="store_true", help="Exit non-zero if any forbidden/private row is encountered")
    ap.add_argument("--metrics-json", type=Path, default=None, help="Optional eval JSON to embed in model card")
    ap.add_argument("--dry-run", action="store_true", help="Audit splits & write cards only without copying large files")
    args = ap.parse_args()

    metrics: dict[str, Any] = {}
    if args.metrics_json and args.metrics_json.is_file():
        metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    ds_stats = stage_dataset(
        args.dataset_dir,
        args.out_dir / "dataset",
        dataset_repo=args.dataset_repo,
        license_policy=args.license_policy,
        dry_run=args.dry_run,
        splits=splits,
        writeup_url=args.writeup_url,
        fail_on_forbidden=args.fail_on_forbidden,
    )
    model_stats: dict[str, Any] | None = None
    if args.adapter_dir is not None:
        model_stats = stage_model(
            args.adapter_dir,
            args.out_dir / "model",
            model_repo=args.model_repo,
            base_model=args.base_model,
            dataset_repo=args.dataset_repo,
            metrics=metrics,
            dry_run=args.dry_run,
            writeup_url=args.writeup_url,
        )

    manifest = {
        "dry_run": args.dry_run,
        "published": False,
        "license_policy": args.license_policy,
        "dataset_repo": args.dataset_repo,
        "model_repo": args.model_repo,
        "dataset": ds_stats,
        "model": model_stats,
    }
    (args.out_dir / "release_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
