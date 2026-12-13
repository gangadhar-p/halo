#!/usr/bin/env python
"""Fast plain-causal single-forward-pass shared-prefix decision model trainer for Gemma 4 (E4B / 26B-A4B / 31B).

Supports independent 1-GPU runs (e.g. 2 parallel A/B runs on dual-GPU hosts or 1x B200/H200)
or multi-GPU DDP via `torchrun`.

Single-GPU usage:
    CUDA_VISIBLE_DEVICES=0 python scripts/critic/sft_decision.py \
        --config configs/critic/gemma4-e4b-decision-v6-ple-brier.yaml

Speed & stability stack (all stock causal Gemma 4 + standard vLLM-servable LoRA):
  - `use_fused_gemma4`: fused `F.rms_norm` + Halo Triton `GluCombine.gelu_tanh()` (+25-35% faster, -33% act VRAM)
  - `sdpa_decision_prefix`: compiled 2-interval FlexAttention on sliding layers + per-group O(sum L_g^2) matmul global
  - `pack_max_tokens`: FFD multi-trace bin-packing inside each grad_accum step (zero cross-trace leakage, 2-4x fewer weight loads)
  - `tensor_kv_shared_slice`: slices KV-shared tail layers (when `num_kv_shared_layers > 0`, e.g. E4B `24..41`) to `M` answer tokens
  - `host_embed`: keeps frozen `embed_tokens_per_layer` + vision/audio on host RAM (~6.14 GiB VRAM freed on E4B)
  - `head32`: zero-copy TensorCore `mm_fp32` `lm_head` + Gemma 4 softcap in fp32 (saves 5.25 GiB VRAM on 31B)
  - `lora_bf16c`: fused bf16 `addmm` LoRA forward with fp32 master weights & fused AdamW
  - `dynamic_ckpt_k`: layer-type-aware VRAM-budget selective checkpointing (`ckpt_budget_gib`) or E4B 48 GiB ladder
  - Zero-sync micro-batches (deferred GPU telemetry + GPU scalar loss) + atomic resume-safe checkpoints
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import shutil
import signal
import sys
import time
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import yaml
from peft import LoraConfig, PeftModel, get_peft_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_attention  # noqa: E402
import decision_prefix  # noqa: E402
import hf_uri  # noqa: E402

DEFAULT_LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
ALL_DECISION_OPTION_TOKENS: tuple[str, ...] = (
    "Yes",
    "No",
    *[chr(ord("A") + i) for i in range(16)],
    "1",
    "2",
    "3",
    "4",
    "5",
)


class DecisionPrefixDataset(Dataset):
    """Lazily tokenizes each Decision Model shared-prefix row with fixed `PREFIX_MAX` (F4 invariant)."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        tokenizer: Any,
        option_token_map: Mapping[str, int],
        *,
        max_prefix_tokens: int = decision_prefix.DEFAULT_MAX_PREFIX_TOKENS,
        max_total_tokens: int = decision_prefix.DEFAULT_MAX_TOTAL_TOKENS,
        system_prompt: str = decision_prefix.SYSTEM_PROMPT,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.option_token_map = dict(option_token_map)
        self.max_prefix_tokens = max_prefix_tokens
        self.max_total_tokens = max_total_tokens
        self.system_prompt = system_prompt

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return decision_prefix.pack_row_tokens(
            self.rows[idx],
            self.tokenizer,
            self.option_token_map,
            max_prefix_tokens=self.max_prefix_tokens,
            max_total_tokens=self.max_total_tokens,
            system_prompt=self.system_prompt,
        )


def _identity_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(batch) == 1
    return batch[0]


def _load_jsonl(path: Path, max_rows: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rows.append(json.loads(ln))
            if max_rows > 0 and len(rows) >= max_rows:
                break
    return rows


def _stratified_sample_by_source(rows: list[dict[str, Any]], max_rows: int, seed: int) -> list[dict[str, Any]]:
    """Draw a balanced round-robin sample across ALL `source` domains."""
    if max_rows <= 0 or len(rows) <= max_rows:
        out = list(rows)
        random.Random(seed).shuffle(out)
        return out
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source", "unknown"))].append(r)
    for src in by_src:
        rng.shuffle(by_src[src])
    sources = sorted(by_src.keys())
    cursors = dict.fromkeys(sources, 0)
    selected: list[dict[str, Any]] = []
    while len(selected) < max_rows:
        progressed = False
        for s in sources:
            c = cursors[s]
            if c < len(by_src[s]):
                selected.append(by_src[s][c])
                cursors[s] = c + 1
                progressed = True
                if len(selected) >= max_rows:
                    break
        if not progressed:
            break
    rng.shuffle(selected)
    return selected


def _has_outcome_question(row: Mapping[str, Any]) -> bool:
    """Return True iff the row carries a ground-truth binary `outcome.holds` question."""
    return any(str(q.get("qid", "")) == "outcome.holds" for q in (row.get("questions") or ()))


def _repo_round_robin(rows: list[dict[str, Any]], rng: random.Random) -> list[dict[str, Any]]:
    """Order rows to maximize repository diversity from step 1 (round-robin across shuffled repos)."""
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = str(r.get("repo") or r.get("set") or r.get("id") or "")
        by_repo[key].append(r)
    repos = sorted(by_repo.keys())
    rng.shuffle(repos)
    for repo in repos:
        rng.shuffle(by_repo[repo])
    cursors = dict.fromkeys(repos, 0)
    out: list[dict[str, Any]] = []
    while len(out) < len(rows):
        progressed = False
        for repo in repos:
            c = cursors[repo]
            if c < len(by_repo[repo]):
                out.append(by_repo[repo][c])
                cursors[repo] = c + 1
                progressed = True
        if not progressed:
            break
    return out


def _build_quality_curriculum_rows(
    rows: list[dict[str, Any]],
    *,
    temp: float = 0.55,
    max_repeat: float = 8.0,
    seed: int = 42,
    block_shuffle: int = 64,
) -> list[dict[str, Any]]:
    """Order ALL rows highest-signal + maximum-repo-diversity FIRST without discarding data.

    Within each `source`:
      1. Partitions rows into T0 (`agree2` multi-teacher consensus), T1 (`agree`/`rescued`),
         and T2 (`disagree`/`none` hard execution-truth examples).
      2. Orders each `(source, tier)` round-robin across `repo` so every step sees maximal repo diversity.
      3. Interleaves T0/T1/T2 at a 55%/25%/20% priority ratio (draining T0 first, then T1, then T2,
         retaining 100% of rows so resuming beyond 1,200 steps streams fresh unseen traces!).
    Across sources:
      Interleaves using `source_temp` weighted round-robin (repeating rare sources ONLY after cycling
      all unique rows) and applies local `block_shuffle` so every optimizer step is domain-balanced
      while preserving global front-loaded quality priority.
    """
    if not rows:
        return []
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source", "unknown"))].append(r)

    max_n = max(len(v) for v in by_src.values())
    src_streams: dict[str, list[dict[str, Any]]] = {}
    src_targets: dict[str, int] = {}
    # 20-slot priority pattern: 11 T0 (55%) + 5 T1 (25%) + 4 T2 (20%)
    tier_pattern = (0, 0, 1, 0, 2, 0, 1, 0, 0, 2, 0, 1, 0, 0, 2, 1, 0, 0, 1, 2)

    for src in sorted(by_src):
        bucket = by_src[src]
        t0 = _repo_round_robin([r for r in bucket if str(r.get("teacher", "")) == "agree2"], rng)
        t1 = _repo_round_robin([r for r in bucket if str(r.get("teacher", "")) in ("agree", "rescued")], rng)
        t2 = _repo_round_robin(
            [r for r in bucket if str(r.get("teacher", "")) not in ("agree2", "agree", "rescued")], rng
        )
        tiers = [t0, t1, t2]
        cur = [0, 0, 0]
        ordered: list[dict[str, Any]] = []
        pat_i = 0
        while len(ordered) < len(bucket):
            pref = tier_pattern[pat_i % len(tier_pattern)]
            pat_i += 1
            chosen = None
            for cand in (pref, 0, 1, 2):
                if cur[cand] < len(tiers[cand]):
                    chosen = cand
                    break
            if chosen is None:
                break
            ordered.append(tiers[chosen][cur[chosen]])
            cur[chosen] += 1
        n = len(ordered)
        scale = 1.0 if temp >= 0.999 else min(max_repeat, (max_n / max(1, n)) ** (1.0 - temp))
        target_n = max(n, int(round(n * scale)))
        stream: list[dict[str, Any]] = []
        while len(stream) < target_n:
            need = target_n - len(stream)
            stream.extend(ordered[:need])
        src_streams[src] = stream
        src_targets[src] = target_n

    # Deterministic weighted round-robin across sources (Deficit / smooth WRR)
    total_target = sum(src_targets.values())
    srcs = sorted(src_streams.keys())
    cursors = dict.fromkeys(srcs, 0)
    credits = dict.fromkeys(srcs, 0.0)
    rates = {s: src_targets[s] / max(1, total_target) for s in srcs}
    merged: list[dict[str, Any]] = []
    while len(merged) < total_target:
        best_s = None
        best_c = -1e18
        for s in srcs:
            if cursors[s] >= src_targets[s]:
                continue
            credits[s] += rates[s]
            if credits[s] > best_c:
                best_c = credits[s]
                best_s = s
        if best_s is None:
            break
        merged.append(src_streams[best_s][cursors[best_s]])
        cursors[best_s] += 1
        credits[best_s] -= 1.0

    if block_shuffle > 1:
        for i in range(0, len(merged), block_shuffle):
            sub = merged[i : i + block_shuffle]
            rng.shuffle(sub)
            merged[i : i + block_shuffle] = sub
    return merged


def _temperature_rebalance_by_source(
    rows: list[dict[str, Any]],
    *,
    temp: float = 1.0,
    max_repeat: float = 4.0,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Temperature-rebalance training rows across `source` domains (`temp=1.0` = identity, `0.5` = sqrt balancing)."""
    if temp >= 0.999 or not rows:
        return list(rows)
    if temp <= 0.0:
        raise ValueError(f"source_temp must be > 0, got {temp}")
    rng = random.Random(seed)
    by_src: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_src[str(r.get("source", "unknown"))].append(r)
    max_n = max(len(v) for v in by_src.values())
    out: list[dict[str, Any]] = []
    for src in sorted(by_src):
        bucket = list(by_src[src])
        n = len(bucket)
        scale = min(max_repeat, (max_n / max(1, n)) ** (1.0 - temp))
        target_n = max(n, int(round(n * scale)))
        full_copies = target_n // n
        rem = target_n % n
        for _ in range(full_copies):
            out.extend(bucket)
        if rem > 0:
            picked = list(bucket)
            rng.shuffle(picked)
            out.extend(picked[:rem])
    return out


def _scale_tier_weights(
    weights: tuple[float, ...],
    tiers: tuple[str, ...],
    *,
    outcome_weight_scale: float = 1.0,
) -> tuple[float, ...]:
    if abs(outcome_weight_scale - 1.0) < 1e-9:
        return weights
    return tuple(w * outcome_weight_scale if t == "outcome" else w for w, t in zip(weights, tiers, strict=True))


def _load_priors_delta(path: Path | None) -> dict[str, float] | None:
    if path is None or not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    out: dict[str, float] = {}
    for qid, entry in raw.items():
        if isinstance(entry, dict) and "delta_yes" in entry:
            out[str(qid)] = float(entry["delta_yes"])
        elif isinstance(entry, (int, float)):
            out[str(qid)] = float(entry)
    return out


def _setup_dist() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world, local_rank
    return 0, 1, 0


def _gather_records(records: list[dict[str, Any]], world: int) -> list[dict[str, Any]]:
    if world <= 1 or not dist.is_initialized():
        return records
    gathered: list[list[dict[str, Any]]] = [None] * world  # type: ignore[list-item]
    dist.all_gather_object(gathered, records)
    merged: list[dict[str, Any]] = []
    for part in gathered:
        merged.extend(part)
    return merged


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _scheduled_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    *,
    schedule: str = "cosine",
    min_lr_ratio: float = 0.05,
    decay_frac: float = 0.15,
) -> float:
    """Compute step LR supporting `cosine` (default) and `wsd` (warmup -> constant -> linear decay tail)."""
    sched = str(schedule or "cosine").strip().lower()
    if sched == "cosine":
        return _cosine_lr(step, total_steps, warmup_steps, base_lr, min_lr_ratio=min_lr_ratio)
    if sched == "wsd":
        if step < warmup_steps:
            return base_lr * float(step + 1) / float(max(1, warmup_steps))
        df = max(0.0, min(1.0, float(decay_frac)))
        if df <= 0.0:
            return base_lr
        decay_steps = max(1, int(round(total_steps * df)))
        decay_start = max(warmup_steps, total_steps - decay_steps)
        if step < decay_start:
            return base_lr
        progress = min(1.0, float(step - decay_start) / float(max(1, total_steps - decay_start)))
        return base_lr * (1.0 - (1.0 - min_lr_ratio) * progress)
    raise ValueError(f"Unsupported lr_schedule={schedule!r}; expected 'cosine' or 'wsd'")


def _prepare_packed_prefix_batch(
    bin_items: Sequence[Mapping[str, Any]],
    *,
    sliding_window: int | None,
    device: torch.device,
    use_prefix_flex: bool,
    outcome_weight_scale: float = 1.0,
) -> dict[str, Any]:
    """Assemble 1 or more packed traces into a single GPU forward pass with ZERO cross-trace attention."""
    groups = [(int(it["prefix_len"]), it["branch_lens"]) for it in bin_items]
    pos, masks, keep, group_spans = decision_prefix.build_packed_prefix_masks(
        groups, sliding_window=sliding_window, device=device
    )
    if use_prefix_flex and sliding_window is not None and sliding_window > 0:
        bmask = decision_attention.build_prefix_sliding_block_mask(
            groups, sliding_window=sliding_window, device=device
        )
        decision_attention.attach_prefix_block_mask(masks["sliding_attention"], bmask)
    if len(group_spans) > 1:
        decision_attention.attach_prefix_group_spans(masks["full_attention"], group_spans)

    if len(bin_items) == 1:
        it = bin_items[0]
        raw_ids = it["input_ids"]
        input_ids = raw_ids.to(device, non_blocking=True)
        weights = _scale_tier_weights(it["weights"], it["tiers"], outcome_weight_scale=outcome_weight_scale)
        return {
            "input_ids": input_ids,
            "position_ids": pos,
            "attention_mask": masks,
            "logits_to_keep": keep,
            "option_id_lists": it["option_id_lists"],
            "targets": it["targets"],
            "weights": weights,
            "tiers": it["tiers"],
            "qids": it["qids"],
            "forms": it["forms"],
            "soft_targets": it.get("soft_targets"),
            "sources": it["source"],
            "hooks": it.get("hook", "stop"),
            "group_sizes": None,
            "groups": groups,
            "group_spans": tuple(group_spans),
            "total_tokens": int(it["total_tokens"]),
            "max_group_tokens": int(it["total_tokens"]),
        }

    cat_ids = torch.cat([it["input_ids"] for it in bin_items], dim=1)
    input_ids = cat_ids.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else cat_ids.to(device)
    opt_lists: list[tuple[int, ...]] = []
    targets: list[tuple[int, ...]] = []
    weights_merged: list[float] = []
    tiers_merged: list[str] = []
    qids_merged: list[str] = []
    forms_merged: list[str] = []
    soft_merged: list[float | None] = []
    sources_merged: list[str] = []
    hooks_merged: list[str] = []
    group_sizes: list[int] = []
    total_tokens = 0
    max_group_tokens = 0
    for it in bin_items:
        n_q = len(it["qids"])
        group_sizes.append(n_q)
        opt_lists.extend(it["option_id_lists"])
        targets.extend(it["targets"])
        weights_merged.extend(
            _scale_tier_weights(it["weights"], it["tiers"], outcome_weight_scale=outcome_weight_scale)
        )
        tiers_merged.extend(it["tiers"])
        qids_merged.extend(it["qids"])
        forms_merged.extend(it["forms"])
        st_it = it.get("soft_targets")
        soft_merged.extend(st_it if st_it is not None else [None] * n_q)
        sources_merged.extend([str(it["source"])] * n_q)
        hooks_merged.extend([str(it.get("hook", "stop"))] * n_q)
        tlen = int(it["total_tokens"])
        total_tokens += tlen
        if tlen > max_group_tokens:
            max_group_tokens = tlen

    return {
        "input_ids": input_ids,
        "position_ids": pos,
        "attention_mask": masks,
        "logits_to_keep": keep,
        "option_id_lists": tuple(opt_lists),
        "targets": tuple(targets),
        "weights": tuple(weights_merged),
        "tiers": tuple(tiers_merged),
        "qids": tuple(qids_merged),
        "forms": tuple(forms_merged),
        "soft_targets": tuple(soft_merged),
        "sources": sources_merged,
        "hooks": hooks_merged,
        "group_sizes": tuple(group_sizes),
        "groups": groups,
        "group_spans": tuple(group_spans),
        "total_tokens": total_tokens,
        "max_group_tokens": max_group_tokens,
    }


@torch.inference_mode()
def evaluate(
    model: Any,
    eval_loader: DataLoader,
    *,
    sliding_window: int | None,
    device: torch.device,
    use_prefix_flex: bool,
    hinge_mass_alpha: float,
    hinge_mass_floor: float,
    world: int,
    pack_max_tokens: int = 0,
    use_sharded: bool = False,
) -> dict[str, float]:
    eval_model = model.module if isinstance(model, DDP) else model
    eval_model.eval()
    t0 = time.perf_counter()
    deferred: list[dict[str, Any]] = []
    total_tokens = 0
    chunk: list[dict[str, Any]] = []

    def _run_chunk(items: list[dict[str, Any]]) -> None:
        nonlocal total_tokens
        for bin_items in decision_prefix.pack_items_ffd(items, pack_max_tokens):
            batch = _prepare_packed_prefix_batch(
                bin_items,
                sliding_window=sliding_window,
                device=device,
                use_prefix_flex=use_prefix_flex,
                outcome_weight_scale=1.0,
            )
            ltk = batch["logits_to_keep"].tolist() if use_sharded else batch["logits_to_keep"]
            prefix_ctx = (
                decision_attention.active_prefix_context(
                    batch["groups"], sliding_window=sliding_window, group_spans=batch["group_spans"]
                )
                if use_prefix_flex
                else contextlib.nullcontext()
            )
            with prefix_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = eval_model(
                    input_ids=batch["input_ids"],
                    position_ids=batch["position_ids"],
                    attention_mask=batch["attention_mask"],
                    logits_to_keep=ltk,
                )
            # Eval ALWAYS uses priors_delta=None to score raw serving-calibrated logits directly!
            _, payload = decision_prefix.compute_decision_loss(
                out.logits[0],
                batch["option_id_lists"],
                batch["targets"],
                batch["weights"],
                batch["tiers"],
                batch["qids"],
                forms=batch["forms"],
                source=batch["sources"],
                group_sizes=batch["group_sizes"],
                priors_delta=None,
                hinge_mass_alpha=hinge_mass_alpha,
                hinge_mass_floor=hinge_mass_floor,
                defer_telemetry=True,
            )
            deferred.append(payload)
            total_tokens += int(batch["total_tokens"])

    pack_window = 32 if pack_max_tokens > 0 else 1
    for item in eval_loader:
        chunk.append(item)
        if len(chunk) >= pack_window:
            _run_chunk(chunk)
            chunk = []
    if chunk:
        _run_chunk(chunk)

    records: list[dict[str, Any]] = []
    for p in deferred:
        records.extend(decision_prefix.materialize_telemetry_records(p))
    all_records = _gather_records(records, world)
    elapsed = max(1e-6, time.perf_counter() - t0)
    summary = decision_prefix.summarize_records(all_records)
    prefixed = {f"eval_{k}": v for k, v in summary.items()}
    if "eval_option_ce" in prefixed:
        prefixed["eval_loss"] = prefixed["eval_option_ce"]
    prefixed["eval_runtime"] = round(elapsed, 2)
    prefixed["eval_traces"] = float(len(eval_loader) * world)
    prefixed["eval_questions_per_second"] = round(len(all_records) / elapsed, 2)
    prefixed["eval_tokens_per_second"] = round((total_tokens * world) / elapsed, 1)
    model.train()
    return prefixed


def _find_latest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    candidates = sorted(
        [
            p
            for p in output_dir.glob("checkpoint-*")
            if p.is_dir()
            and p.name.split("-")[-1].isdigit()
            and (p / "adapter_config.json").is_file()
            and (p / "trainer_state.json").is_file()
        ],
        key=lambda p: int(p.name.split("-")[-1]),
    )
    return candidates[-1] if candidates else None


def _save_checkpoint(
    model: Any,
    tokenizer: Any,
    output_dir: Path,
    step: int,
    save_total_limit: int,
    trainer_state: dict[str, Any],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    resume_meta: dict[str, Any] | None = None,
) -> Path:
    """Atomic checkpoint write (`checkpoint-{step}.tmp` -> rename) + `.commit_ready` sentinel for cloud volumes."""
    ckpt_dir = output_dir / f"checkpoint-{step}"
    tmp_dir = output_dir / f".checkpoint-{step}.tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DDP) else model
    save_kw: dict[str, Any] = {}
    if hasattr(raw_model, "peft_config") and isinstance(raw_model.peft_config, dict) and len(raw_model.peft_config) > 1:
        save_kw["selected_adapters"] = ["default"]
    raw_model.save_pretrained(tmp_dir, **save_kw)
    extra_trainable = {
        name: param.detach().cpu()
        for name, param in raw_model.named_parameters()
        if param.requires_grad and "lora_" not in name
    }
    if extra_trainable:
        from safetensors.torch import save_file as _save_safetensors  # noqa: PLC0415

        _save_safetensors(extra_trainable, str(tmp_dir / "extra_trainable.safetensors"))
    tokenizer.save_pretrained(tmp_dir)
    (tmp_dir / "trainer_state.json").write_text(json.dumps(trainer_state, indent=2) + "\n", encoding="utf-8")
    if optimizer is not None:
        torch.save(
            {"optimizer": optimizer.state_dict(), "meta": resume_meta or {}},
            tmp_dir / "optimizer.pt",
        )
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    try:
        tmp_dir.rename(ckpt_dir)
    except OSError:
        shutil.move(str(tmp_dir), str(ckpt_dir))
    # Signal external volume committers (e.g. Modal) that a complete atomic checkpoint is ready on disk
    (output_dir / ".commit_ready").write_text(f"{step}\n", encoding="utf-8")

    if save_total_limit > 0:
        best_path = trainer_state.get("best_checkpoint")
        best_name = Path(best_path).name if isinstance(best_path, str) and best_path else None
        ckpts = sorted(
            [p for p in output_dir.glob("checkpoint-*") if p.is_dir() and p.name.split("-")[-1].isdigit()],
            key=lambda p: int(p.name.split("-")[-1]),
        )
        for old in ckpts[:-save_total_limit]:
            if best_name is not None and old.name == best_name:
                continue
            shutil.rmtree(old, ignore_errors=True)
    return ckpt_dir


def _write_state(output_dir: Path, state: dict[str, Any], row: dict[str, Any]) -> None:
    tmp_state = output_dir / ".trainer_state.json.tmp"
    tmp_state.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp_state.replace(output_dir / "trainer_state.json")
    with (output_dir / "decision_metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True, help="YAML training config")
    ap.add_argument("--resume", action="store_true", help="Resume from latest valid checkpoint-* in output_dir if present")
    ap.add_argument("--max-steps", type=int, default=None, help="Override config max_steps")
    ap.add_argument("--eval-steps", type=int, default=None, help="Override config eval_steps")
    ap.add_argument("--save-steps", type=int, default=None, help="Override config save_steps")
    ap.add_argument("--grad-accum", type=int, default=None, help="Override config gradient_accumulation_steps")
    ap.add_argument("--output-dir", type=str, default=None, help="Override config output_dir")
    ap.add_argument("--train-dataset", type=str, default=None, help="Override config train_dataset")
    ap.add_argument("--eval-dataset", type=str, default=None, help="Override config eval_dataset")
    ap.add_argument("--priors-path", type=str, default=None, help="Override config priors_path")
    args = ap.parse_args()

    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.eval_steps is not None:
        cfg["eval_steps"] = args.eval_steps
    if args.save_steps is not None:
        cfg["save_steps"] = args.save_steps
    if args.grad_accum is not None:
        cfg["gradient_accumulation_steps"] = args.grad_accum
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.train_dataset is not None:
        cfg["train_dataset"] = args.train_dataset
    if args.eval_dataset is not None:
        cfg["eval_dataset"] = args.eval_dataset
    if args.priors_path is not None:
        cfg["priors_path"] = args.priors_path
    rank, world, local_rank = _setup_dist()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            from halo.models.attention.backend_setup import ensure_cudnn_sdpa_off_on_affected_hopper  # noqa: PLC0415

            ensure_cudnn_sdpa_off_on_affected_hopper()
        except ImportError:
            pass

    stop_requested = [False]

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        stop_requested[0] = True
        if is_main:
            print(f"[sft_decision] Received signal {signum}; will checkpoint cleanly at end of current step.", flush=True)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    seed = int(cfg.get("seed", 42))
    random.seed(seed + rank)
    torch.manual_seed(seed + rank)

    model_path = str(cfg["model_name_or_path"])
    output_dir = Path(cfg["output_dir"])
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.config, output_dir / "config.yaml")

    if world > 1 and not Path(model_path).exists():
        # Rank 0 populates local NVMe HF cache once before peer ranks open shards, avoiding N-way Xet download races.
        if is_main:
            from huggingface_hub import snapshot_download  # noqa: PLC0415

            print(f"[sft_decision] Rank 0 pre-fetching {model_path} into local cache...", flush=True)
            snapshot_download(model_path)
        dist.barrier()

    resume_enabled = bool(args.resume or cfg.get("resume", False))
    resume_ckpt = _find_latest_checkpoint(output_dir) if resume_enabled else None

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    option_token_map = decision_prefix.resolve_option_token_map(tokenizer, ALL_DECISION_OPTION_TOKENS)

    raw_train = str(cfg["train_dataset"])
    raw_eval = str(cfg["eval_dataset"])
    train_path = hf_uri.resolve_dataset_uri(raw_train)
    eval_path = hf_uri.resolve_dataset_uri(raw_eval)
    train_rows = _load_jsonl(train_path, int(cfg.get("max_train_rows", 0)))
    all_eval_rows = _load_jsonl(eval_path, 0)
    require_outcome = bool(cfg.get("require_outcome", False))
    quality_curriculum = bool(cfg.get("quality_curriculum", False))
    if require_outcome:
        train_rows = [r for r in train_rows if _has_outcome_question(r)]
        all_eval_rows = [r for r in all_eval_rows if _has_outcome_question(r)]
    max_eval_rows = int(cfg.get("max_eval_rows", 512))
    eval_seed = int(cfg.get("eval_seed", seed + 777))
    eval_rows = _stratified_sample_by_source(all_eval_rows, max_eval_rows, eval_seed)

    priors_delta: dict[str, float] | None = None
    if bool(cfg.get("use_priors", True)):
        priors_cfg = cfg.get("priors_path")
        raw_priors = str(priors_cfg) if priors_cfg else hf_uri.derive_sibling_uri(raw_train, "priors.json")
        priors_path = hf_uri.resolve_dataset_uri(raw_priors)
        priors_delta = _load_priors_delta(priors_path)
        if not priors_delta:
            raise FileNotFoundError(
                f"use_priors=True but priors file is missing or empty: {priors_path}"
            )

    source_temp = float(cfg.get("source_temp", 1.0))
    source_max_repeat = float(cfg.get("source_max_repeat", 4.0))
    outcome_weight_scale = float(cfg.get("outcome_weight_scale", 1.0))
    outcome_label_smoothing = float(cfg.get("outcome_label_smoothing", 0.0))
    outcome_soft_target_alpha = float(cfg.get("outcome_soft_target_alpha", 0.0))
    outcome_soft_target_min_pos = float(cfg.get("outcome_soft_target_min_pos", 0.65))
    outcome_soft_target_max_neg = float(cfg.get("outcome_soft_target_max_neg", 0.35))
    outcome_ce_weight = float(cfg.get("outcome_ce_weight", 1.0))
    outcome_brier_weight = float(cfg.get("outcome_brier_weight", 0.0))
    option_z_loss_weight = float(cfg.get("option_z_loss_weight", 0.0))
    outcome_rank_weight = float(cfg.get("outcome_rank_weight", 0.0))
    outcome_rank_pooled_weight = float(cfg.get("outcome_rank_pooled_weight", 0.0))
    outcome_rank_bank_size = int(cfg.get("outcome_rank_bank_size", 128))
    outcome_rank_by_hook = bool(cfg.get("outcome_rank_by_hook", False))
    outcome_rank_pooled_stratified = bool(cfg.get("outcome_rank_pooled_stratified", False))
    outcome_rank_max_age_steps = int(cfg.get("outcome_rank_max_age_steps", 0))
    ref_kl_weight = float(cfg.get("ref_kl_weight", 0.0))
    outcome_grpo_weight = float(cfg.get("outcome_grpo_weight", 0.0))
    outcome_grpo_clip_low = float(cfg.get("outcome_grpo_clip_low", 0.20))
    outcome_grpo_clip_high = float(cfg.get("outcome_grpo_clip_high", 0.28))
    outcome_grpo_fp_penalty = float(cfg.get("outcome_grpo_fp_penalty", 1.0))
    ref_dpo_weight = float(cfg.get("ref_dpo_weight", 0.0))
    ref_dpo_pooled_weight = float(cfg.get("ref_dpo_pooled_weight", 0.0))
    ref_dpo_beta = float(cfg.get("ref_dpo_beta", 0.5))
    ref_dpo_margin = float(cfg.get("ref_dpo_margin", 0.25))
    consistency_weight = float(cfg.get("consistency_weight", 0.0))
    use_ref_policy = (
        ref_kl_weight > 0.0
        or outcome_grpo_weight > 0.0
        or ref_dpo_weight > 0.0
        or ref_dpo_pooled_weight > 0.0
    )
    use_rank_bank = (
        outcome_rank_weight > 0.0
        or outcome_rank_pooled_weight > 0.0
        or ref_dpo_weight > 0.0
        or ref_dpo_pooled_weight > 0.0
    )
    outcome_score_bank: dict[str, deque[tuple[float, int, float, int]]] = defaultdict(lambda: deque(maxlen=outcome_rank_bank_size))
    if quality_curriculum:
        train_rows = _build_quality_curriculum_rows(
            train_rows, temp=source_temp, max_repeat=source_max_repeat, seed=seed
        )
    else:
        train_rows = _temperature_rebalance_by_source(
            train_rows, temp=source_temp, max_repeat=source_max_repeat, seed=seed
        )
        rng = random.Random(seed)
        rng.shuffle(train_rows)

    skip_rows = int(cfg.get("skip_rows", 0))
    if skip_rows > 0:
        if skip_rows >= len(train_rows):
            raise ValueError(f"skip_rows={skip_rows} >= len(train_rows)={len(train_rows)}")
        train_rows = train_rows[skip_rows:]
        if is_main:
            print(f"[sft_decision] skip_rows={skip_rows} remaining_train_rows={len(train_rows)}", flush=True)

    train_usable = (len(train_rows) // world) * world
    train_shard = train_rows[rank:train_usable:world]
    eval_usable = (len(eval_rows) // world) * world
    eval_shard = eval_rows[rank:eval_usable:world]

    max_prefix_tokens = int(cfg.get("max_prefix_tokens", decision_prefix.DEFAULT_MAX_PREFIX_TOKENS))
    max_total_tokens = int(cfg.get("max_length", decision_prefix.DEFAULT_MAX_TOTAL_TOKENS))
    pack_max_tokens = int(cfg.get("pack_max_tokens", 0))
    grad_accum = int(cfg.get("gradient_accumulation_steps", 16))
    num_epochs = float(cfg.get("num_train_epochs", 1.0))
    lr = float(cfg.get("learning_rate", 1e-4))
    lr_schedule = str(cfg.get("lr_schedule", "cosine"))
    lr_min_ratio = float(cfg.get("lr_min_ratio", 0.05))
    lr_decay_frac = float(cfg.get("lr_decay_frac", 0.15))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    skip_grad_norm = float(cfg.get("skip_grad_norm", 0.0))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    warmup_steps = int(cfg.get("warmup_steps", 25))
    eval_steps = int(cfg.get("eval_steps", 100))
    save_steps = int(cfg.get("save_steps", 100))
    save_total_limit = int(cfg.get("save_total_limit", 5))
    save_optimizer = bool(cfg.get("save_optimizer", resume_enabled))
    logging_steps = int(cfg.get("logging_steps", 1))
    hinge_mass_alpha = float(cfg.get("hinge_mass_alpha", cfg.get("full_vocab_alpha", 0.15)))
    hinge_mass_floor = float(cfg.get("hinge_mass_floor", 0.01))
    num_workers = int(cfg.get("dataloader_num_workers", 2))
    max_steps_override = int(cfg.get("max_steps", 0))
    eval_at_step_zero = bool(cfg.get("eval_at_step_zero", True))

    device_map_cfg = str(cfg.get("device_map") or "").strip()
    if device_map_cfg and world > 1:
        raise ValueError("device_map cannot be combined with multi-rank DDP (world > 1)")
    use_sharded = bool(device_map_cfg) and device.type == "cuda"

    raw_attn = str(cfg.get("attn_implementation", decision_attention.SDPA_DECISION_PREFIX if device.type == "cuda" else "sdpa"))
    attn_impl = decision_attention.SDPA_DECISION_PREFIX if raw_attn == "sdpa_decision_prefix" else raw_attn
    use_prefix_flex = attn_impl == decision_attention.SDPA_DECISION_PREFIX and device.type == "cuda"
    if use_prefix_flex:
        decision_attention.register_decision_prefix_attention()

    use_fused_gemma4 = bool(cfg.get("use_fused_gemma4", True))
    fuse_rms_norm = bool(cfg.get("fuse_rms_norm", False))
    # PyTorch DDP requires all module parameters/buffers on the same device type (no mixed CPU/CUDA);
    # keep host_embed active on single-GPU and sharded runs (where E4B saves 6.14 GiB) and off under DDP.
    use_host_embed = bool(cfg.get("host_embed", True)) and device.type == "cuda" and world == 1
    use_head32 = bool(cfg.get("head32", True))
    use_kv_slice = bool(cfg.get("tensor_kv_shared_slice", True)) and (not use_sharded)
    use_lora_bf16c = bool(cfg.get("lora_bf16c", True)) and device.type == "cuda"
    use_fp8_frozen_base = bool(cfg.get("fp8_frozen_base", False)) and device.type == "cuda"
    fp8_cache_transpose = bool(cfg.get("fp8_cache_transpose", False))
    fp8_fast_accum = bool(cfg.get("fp8_fast_accum", False))
    use_compile_mlp = bool(cfg.get("compile_mlp", False)) and device.type == "cuda"
    use_grad_ckpt = bool(cfg.get("gradient_checkpointing", True))
    use_dynamic_ckpt = bool(cfg.get("dynamic_ckpt_k", True)) and use_grad_ckpt and device.type == "cuda" and (not use_sharded)
    ckpt_budget_gib = float(cfg.get("ckpt_budget_gib", 0.0))
    ckpt_global_above = int(cfg.get("ckpt_global_above", 3072))

    steps_per_epoch = max(1, len(train_shard) // grad_accum)
    total_steps = max_steps_override if max_steps_override > 0 else max(1, int(math.ceil(steps_per_epoch * num_epochs)))

    if is_main:
        train_src_counts: dict[str, int] = defaultdict(int)
        for r in train_rows[:train_usable]:
            train_src_counts[str(r.get("source", "unknown"))] += 1
        eval_src_counts: dict[str, int] = defaultdict(int)
        for r in eval_rows[:eval_usable]:
            eval_src_counts[str(r.get("source", "unknown"))] += 1
        print(
            f"[sft_decision] world={world} device={device} model={model_path} train_total={train_usable} eval_total={eval_usable} "
            f"grad_accum={grad_accum} eff_batch={grad_accum * world} total_steps={total_steps} lr={lr} "
            f"prefix_max={max_prefix_tokens} max_len={max_total_tokens} pack_max={pack_max_tokens} attn={attn_impl} "
            f"outcome_scale={outcome_weight_scale} outcome_ls={outcome_label_smoothing} "
            f"outcome_brier={outcome_brier_weight} source_temp={source_temp} "
            f"priors={len(priors_delta) if priors_delta else 0} resume_ckpt={resume_ckpt} "
            f"train_sources={dict(sorted(train_src_counts.items()))} "
            f"eval_sources={dict(sorted(eval_src_counts.items()))}",
            flush=True,
        )
    # Free full unsharded lists before loading multi-GB weights & forking DataLoader workers under DDP.
    import gc  # noqa: PLC0415

    del train_rows, all_eval_rows, eval_rows
    gc.collect()

    dtype = torch.bfloat16 if bool(cfg.get("bf16", True)) and device.type == "cuda" else torch.float32
    experts_impl_cfg = cfg.get("experts_implementation")
    base_model = decision_prefix.load_gemma4_model(
        model_path,
        dtype=dtype,
        attn_implementation=attn_impl,
        experts_implementation=str(experts_impl_cfg) if experts_impl_cfg is not None else None,
    )
    base_model.config.use_cache = False
    sliding_window = getattr(base_model.config.text_config, "sliding_window", 512)
    if is_main and getattr(base_model.config.text_config, "enable_moe_block", False):
        live_exp_impl = getattr(base_model.config.text_config, "_experts_implementation", None)
        print(f"[sft_decision] moe_experts_implementation={live_exp_impl!r}", flush=True)

    raw_merge = cfg.get("merge_adapters") or []
    merge_adapters: list[str] = [raw_merge] if isinstance(raw_merge, str) else [str(p) for p in raw_merge if p]
    for m_path in merge_adapters:
        resolved_merge = hf_uri.resolve_adapter_uri(str(m_path))
        if is_main:
            print(f"[sft_decision] Merging prior adapter into base weights: {m_path} (resolved={resolved_merge})", flush=True)
        base_model = PeftModel.from_pretrained(base_model, resolved_merge, is_trainable=False).merge_and_unload()

    fused_info: dict[str, Any] = {"enabled": False}
    if use_fused_gemma4:
        fused_info = decision_prefix.enable_fused_gemma4(base_model, fuse_rms_norm=fuse_rms_norm)
        if is_main:
            print(f"[sft_decision] fused_gemma4={fused_info}", flush=True)

    if not use_sharded:
        if use_host_embed:
            held_names, host_gib = decision_prefix.enable_host_embed(base_model, device)
            if is_main:
                print(f"[sft_decision] host_embed={held_names} saved={host_gib}GiB", flush=True)
        else:
            base_model.to(device)

        if use_head32:
            hinfo = decision_prefix.enable_head32(base_model)
            if is_main:
                print(f"[sft_decision] head32={hinfo}", flush=True)

        if use_kv_slice:
            ok_kv = decision_prefix.enable_tensor_kv_shared_slice(base_model)
            if is_main:
                print(f"[sft_decision] tensor_kv_shared_slice={ok_kv}", flush=True)

    lora_dropout = float(cfg.get("lora_dropout", 0.0))
    init_adapter = str(resume_ckpt) if resume_ckpt is not None else cfg.get("init_adapter")
    ref_adapter = cfg.get("ref_adapter") or cfg.get("init_adapter")
    use_ref_base = bool(use_ref_policy) and str(ref_adapter or "").strip().lower() == "base"
    if init_adapter:
        resolved_init_adapter = hf_uri.resolve_adapter_uri(str(init_adapter))
        if is_main:
            tag = "Resuming" if resume_ckpt is not None else "Warm-starting"
            print(f"[sft_decision] {tag} LoRA from {init_adapter} (resolved={resolved_init_adapter})", flush=True)
        model: Any = PeftModel.from_pretrained(base_model, resolved_init_adapter, is_trainable=True)
        if not use_sharded:
            for p in model.parameters():
                if p.requires_grad and p.device != device:
                    p.data = p.data.to(device)
    else:
        lora_cfg = LoraConfig(
            r=int(cfg.get("lora_r", 32)),
            lora_alpha=int(cfg.get("lora_alpha", 64)),
            lora_dropout=lora_dropout,
            use_rslora=bool(cfg.get("use_rslora", False)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=str(cfg.get("lora_target_modules", DEFAULT_LORA_TARGET_REGEX)),
        )
        model = get_peft_model(base_model, lora_cfg)

    unfreeze_experts = bool(cfg.get("unfreeze_moe_experts", False))
    unfreeze_router = bool(cfg.get("unfreeze_moe_router", False))
    if unfreeze_experts or unfreeze_router:
        if use_ref_base:
            raise ValueError("unfreeze_moe_experts/unfreeze_moe_router=True cannot use ref_adapter='base' (base weights mutate during training)")
        n_moe_unfrozen = 0
        for name_p, p in model.named_parameters():
            if "vision" in name_p:
                continue
            if (unfreeze_experts and (".experts." in name_p or ".router." in name_p)) or (unfreeze_router and ".router." in name_p):
                p.requires_grad = True
                n_moe_unfrozen += 1
        if resume_ckpt is not None and (resume_ckpt / "extra_trainable.safetensors").is_file():
            from safetensors.torch import load_file as _load_safetensors  # noqa: PLC0415

            extra_sd = _load_safetensors(str(resume_ckpt / "extra_trainable.safetensors"), device="cpu" if use_sharded else str(device))
            missing_k = set(extra_sd) - set(dict(model.named_parameters()))
            if missing_k:
                raise RuntimeError(f"Unrecognized keys in extra_trainable.safetensors: {sorted(missing_k)[:5]}")
            model.load_state_dict(extra_sd, strict=False)
        if is_main:
            mode = "experts+router" if unfreeze_experts else "router_only"
            print(f"[sft_decision] unfreeze_moe={mode} unfrozen_tensors={n_moe_unfrozen}", flush=True)

    if use_ref_policy:
        if use_ref_base:
            if is_main:
                print("[sft_decision] Reference policy anchored to merged base weights via disable_adapter()", flush=True)
        else:
            if not ref_adapter:
                raise ValueError("ref_kl/outcome_grpo/ref_dpo requires `ref_adapter` (or 'base') or `init_adapter` in config")
            resolved_ref_adapter = hf_uri.resolve_adapter_uri(str(ref_adapter))
            if is_main:
                print(
                    f"[sft_decision] Loading frozen reference adapter 'ref' from {ref_adapter} (resolved={resolved_ref_adapter})",
                    flush=True,
                )
            model.load_adapter(resolved_ref_adapter, adapter_name="ref", is_trainable=False)
            for name_p, p in model.named_parameters():
                if ".ref." in name_p:
                    p.requires_grad = False
                    if not use_sharded and p.device != device:
                        p.data = p.data.to(device)
            model.set_adapter("default")

    if use_sharded:
        dmap, sharded_host_gib = decision_prefix.dispatch_gemma4_text_balanced(model, host_embed=use_host_embed)
        gpu_counts: dict[str, int] = defaultdict(int)
        for v in dmap.values():
            gpu_counts[str(v)] += 1
        if is_main:
            print(f"[sft_decision] device_map={device_map_cfg!r} sharded_modules={dict(gpu_counts)} host_saved={sharded_host_gib}GiB", flush=True)
        if use_head32:
            hinfo = decision_prefix.enable_head32(base_model)
            if is_main:
                print(f"[sft_decision] head32={hinfo}", flush=True)

    if use_lora_bf16c:
        if lora_dropout != 0.0:
            raise ValueError("lora_bf16c requires lora_dropout=0.0")
        n_bf16c = decision_prefix.enable_lora_bf16c(model)
        if is_main:
            print(f"[sft_decision] lora_bf16c_layers={n_bf16c}", flush=True)

    if use_fp8_frozen_base:
        fp8_info = decision_prefix.enable_fp8_frozen_base(
            model, cache_transpose=fp8_cache_transpose, use_fast_accum=fp8_fast_accum
        )
        if is_main:
            print(f"[sft_decision] fp8_frozen_base={fp8_info}", flush=True)

    if use_compile_mlp:
        n_cmp = decision_prefix.enable_compiled_mlp(model)
        if is_main:
            print(f"[sft_decision] compile_mlp_layers={n_cmp}", flush=True)

    if use_grad_ckpt:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_p = sum(p.numel() for p in model.parameters())
        print(f"[sft_decision] Trainable params: {trainable:,} / {total_p:,} ({100.0 * trainable / total_p:.2f}%)", flush=True)

    if world > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda" and not use_sharded),
    )

    state: dict[str, Any] = {
        "trainer": "sft_decision_prefix_v3",
        "global_step": 0,
        "max_steps": total_steps,
        "epoch": 0.0,
        "best_eval_outcome_macro_auroc": 0.0,
        "best_eval_outcome_auroc": 0.0,
        "best_checkpoint": None,
        "log_history": [],
    }
    global_step = 0
    tokens_seen = 0
    questions_seen = 0
    if resume_ckpt is not None:
        saved_state = json.loads((resume_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
        state.update(saved_state)
        state["max_steps"] = total_steps
        global_step = int(saved_state.get("global_step", 0))
        opt_path = resume_ckpt / "optimizer.pt"
        if opt_path.is_file():
            opt_blob = torch.load(opt_path, map_location=device, weights_only=False)
            if "optimizer" in opt_blob:
                optimizer.load_state_dict(opt_blob["optimizer"])
            meta = opt_blob.get("meta") or {}
            tokens_seen = int(meta.get("tokens_seen", tokens_seen))
            questions_seen = int(meta.get("questions_seen", questions_seen))
        if is_main:
            print(
                f"[sft_decision] Resumed state at global_step={global_step}/{total_steps} "
                f"(opt_loaded={opt_path.is_file()}, tokens_seen={tokens_seen})",
                flush=True,
            )

    # Measure static base VRAM (+ AdamW moment headroom for trainable params) for budget-aware dynamic checkpointing
    act_gib_per_ktok = decision_prefix.estimate_act_gib_per_ktok(model, fused_gemma4=bool(fused_info.get("enabled")))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        static_gib = torch.cuda.memory_allocated(device) / (1024**3)
        trainable_gib = sum(p.numel() * p.element_size() for p in trainable_params) / (1024**3)
        # AdamW allocates 2 moment tensors + grads on first step (~3x trainable_gib)
        eff_base_gib = round(static_gib + (0.5 if resume_ckpt and (resume_ckpt / "optimizer.pt").is_file() else 3.0) * trainable_gib, 2)
    else:
        eff_base_gib = 0.0
    if is_main and use_dynamic_ckpt:
        print(
            f"[sft_decision] dynamic_ckpt_k=True budget_gib={ckpt_budget_gib} eff_base_gib={eff_base_gib} "
            f"act_gib_per_ktok={act_gib_per_ktok} ckpt_global_above={ckpt_global_above}",
            flush=True,
        )

    eval_ds = DecisionPrefixDataset(
        eval_shard,
        tokenizer,
        option_token_map,
        max_prefix_tokens=max_prefix_tokens,
        max_total_tokens=max_total_tokens,
    )
    loader_kw: dict[str, Any] = {
        "batch_size": 1,
        "shuffle": False,
        "num_workers": num_workers,
        "collate_fn": _identity_collate,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kw["prefetch_factor"] = 4
    eval_loader = DataLoader(eval_ds, **loader_kw)

    if eval_at_step_zero and global_step == 0 and len(eval_shard) > 0:
        eval_metrics = evaluate(
            model,
            eval_loader,
            sliding_window=sliding_window,
            device=device,
            use_prefix_flex=use_prefix_flex,
            hinge_mass_alpha=hinge_mass_alpha,
            hinge_mass_floor=hinge_mass_floor,
            world=world,
            pack_max_tokens=pack_max_tokens,
            use_sharded=use_sharded,
        )
        eval_metrics["step"] = 0
        eval_metrics["epoch"] = 0.0
        if is_main:
            state["log_history"].append(eval_metrics)
            state["best_eval_outcome_macro_auroc"] = float(
                eval_metrics.get("eval_outcome_macro_auroc", eval_metrics.get("eval_outcome_auroc", 0.0))
            )
            state["best_eval_outcome_auroc"] = float(eval_metrics.get("eval_outcome_auroc", 0.0))
            _write_state(output_dir, state, eval_metrics)
            print(f"[sft_decision] step=0 baseline: {json.dumps(eval_metrics)}", flush=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    # Fast-forward epoch and item offset when resuming cleanly from a checkpoint
    consumed_items = global_step * grad_accum
    epoch_idx = consumed_items // max(1, len(train_shard))
    skip_in_first_epoch = consumed_items % max(1, len(train_shard))
    t_start = time.perf_counter()

    while global_step < total_steps and not stop_requested[0]:
        epoch_idx += 1
        ep_order = list(range(len(train_shard)))
        if not (quality_curriculum and epoch_idx == 1):
            random.Random(seed + epoch_idx * 1009).shuffle(ep_order)
        if skip_in_first_epoch > 0:
            ep_order = ep_order[skip_in_first_epoch:]
            skip_in_first_epoch = 0
        ep_subset = [train_shard[i] for i in ep_order]
        if not ep_subset:
            continue
        train_loader = DataLoader(
            DecisionPrefixDataset(
                ep_subset,
                tokenizer,
                option_token_map,
                max_prefix_tokens=max_prefix_tokens,
                max_total_tokens=max_total_tokens,
            ),
            **loader_kw,
        )

        step_items: list[dict[str, Any]] = []
        step_t0 = time.perf_counter()

        for item in train_loader:
            if global_step >= total_steps or stop_requested[0]:
                break
            step_items.append(item)
            if len(step_items) < grad_accum:
                continue

            bins = decision_prefix.pack_items_ffd(step_items, pack_max_tokens)
            step_items = []

            deferred_payloads: list[dict[str, Any]] = []
            micro_loss_gpu = torch.zeros((), dtype=torch.float32, device=device)
            micro_tokens = 0
            last_ckpt_k = 0

            for bi, bin_items in enumerate(bins):
                sync_now = bi == len(bins) - 1
                ctx = contextlib.nullcontext() if (world == 1 or sync_now) else model.no_sync()
                batch = _prepare_packed_prefix_batch(
                    bin_items,
                    sliding_window=sliding_window,
                    device=device,
                    use_prefix_flex=use_prefix_flex,
                    outcome_weight_scale=outcome_weight_scale,
                )
                if use_dynamic_ckpt:
                    last_ckpt_k = decision_prefix.set_dynamic_ckpt_k(
                        model,
                        int(batch["total_tokens"]),
                        max_group_tokens=int(batch["max_group_tokens"]),
                        ckpt_budget_gib=ckpt_budget_gib,
                        base_gib=eff_base_gib,
                        act_gib_per_ktok=act_gib_per_ktok,
                        ckpt_global_above=ckpt_global_above,
                    )
                ltk = batch["logits_to_keep"].tolist() if use_sharded else batch["logits_to_keep"]
                prefix_ctx = (
                    decision_attention.active_prefix_context(
                        batch["groups"], sliding_window=sliding_window, group_spans=batch["group_spans"]
                    )
                    if use_prefix_flex
                    else contextlib.nullcontext()
                )
                with prefix_ctx:
                    ref_logits_t: torch.Tensor | None = None
                    if use_ref_policy:
                        raw_m = model.module if isinstance(model, DDP) else model
                        if use_ref_base:
                            with raw_m.disable_adapter(), torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                ref_out = raw_m(
                                    input_ids=batch["input_ids"],
                                    position_ids=batch["position_ids"],
                                    attention_mask=batch["attention_mask"],
                                    logits_to_keep=ltk,
                                )
                            ref_logits_t = ref_out.logits[0].detach()
                        else:
                            raw_m.set_adapter("ref")
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                                ref_out = raw_m(
                                    input_ids=batch["input_ids"],
                                    position_ids=batch["position_ids"],
                                    attention_mask=batch["attention_mask"],
                                    logits_to_keep=ltk,
                                )
                            ref_logits_t = ref_out.logits[0].detach()
                            raw_m.set_adapter("default")
                    with ctx:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            out = model(
                                input_ids=batch["input_ids"],
                                position_ids=batch["position_ids"],
                                attention_mask=batch["attention_mask"],
                                logits_to_keep=ltk,
                            )
                        loss, payload = decision_prefix.compute_decision_loss(
                            out.logits[0],
                            batch["option_id_lists"],
                            batch["targets"],
                            batch["weights"],
                            batch["tiers"],
                            batch["qids"],
                            forms=batch["forms"],
                            source=batch["sources"],
                            hooks=batch.get("hooks"),
                            group_sizes=batch["group_sizes"],
                            priors_delta=priors_delta,
                            hinge_mass_alpha=hinge_mass_alpha,
                            hinge_mass_floor=hinge_mass_floor,
                            outcome_label_smoothing=outcome_label_smoothing,
                            soft_targets=batch.get("soft_targets"),
                            outcome_soft_target_alpha=outcome_soft_target_alpha,
                            outcome_soft_target_min_pos=outcome_soft_target_min_pos,
                            outcome_soft_target_max_neg=outcome_soft_target_max_neg,
                            outcome_ce_weight=outcome_ce_weight,
                            outcome_brier_weight=outcome_brier_weight,
                            option_z_loss_weight=option_z_loss_weight,
                            outcome_rank_weight=outcome_rank_weight,
                            outcome_rank_pooled_weight=outcome_rank_pooled_weight,
                            outcome_rank_by_hook=outcome_rank_by_hook,
                            outcome_rank_pooled_stratified=outcome_rank_pooled_stratified,
                            outcome_rank_max_age_steps=outcome_rank_max_age_steps,
                            current_step=global_step,
                            outcome_score_bank=outcome_score_bank if use_rank_bank else None,
                            ref_logits=ref_logits_t,
                            ref_kl_weight=ref_kl_weight,
                            outcome_grpo_weight=outcome_grpo_weight,
                            outcome_grpo_clip_low=outcome_grpo_clip_low,
                            outcome_grpo_clip_high=outcome_grpo_clip_high,
                            outcome_grpo_fp_penalty=outcome_grpo_fp_penalty,
                            ref_dpo_weight=ref_dpo_weight,
                            ref_dpo_pooled_weight=ref_dpo_pooled_weight,
                            ref_dpo_beta=ref_dpo_beta,
                            ref_dpo_margin=ref_dpo_margin,
                            consistency_weight=consistency_weight,
                            defer_telemetry=True,
                        )
                        (loss / grad_accum).backward()

                micro_loss_gpu = micro_loss_gpu + loss.detach().to(device)
                deferred_payloads.append(payload)
                micro_tokens += int(batch["total_tokens"])

            cur_lr = _scheduled_lr(
                global_step,
                total_steps,
                warmup_steps,
                lr,
                schedule=lr_schedule,
                min_lr_ratio=lr_min_ratio,
                decay_frac=lr_decay_frac,
            )
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            grad_norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            grad_norm = float(grad_norm_t.item())
            bad_grad = (not math.isfinite(grad_norm)) or (skip_grad_norm > 0.0 and grad_norm > skip_grad_norm)
            if world > 1 and dist.is_initialized():
                bad_t = torch.tensor(1 if bad_grad else 0, dtype=torch.int32, device=device)
                dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)
                bad_grad = bool(bad_t.item() > 0)
            if not bad_grad:
                optimizer.step()
                global_step += 1
            elif is_main:
                print(
                    f"[sft_decision] SKIPPED step={global_step} due to bad grad_norm={grad_norm} (skip_grad_norm={skip_grad_norm})",
                    flush=True,
                )
            optimizer.zero_grad(set_to_none=True)

            # Single step-end D2H sync for loss and deferred per-question telemetry
            step_loss = float(micro_loss_gpu.item()) / grad_accum
            micro_records: list[dict[str, Any]] = []
            for p in deferred_payloads:
                micro_records.extend(decision_prefix.materialize_telemetry_records(p))

            step_dt = max(1e-6, time.perf_counter() - step_t0)
            all_recs = _gather_records(micro_records, world)
            if use_rank_bank and not bad_grad:
                for rec in all_recs:
                    if rec.get("tier") == "outcome" and "y_pos" in rec and rec.get("source"):
                        p_raw = float(rec["p_pos"])
                        if not math.isfinite(p_raw):
                            continue
                        p_clip = min(max(p_raw, 1e-6), 1.0 - 1e-6)
                        logit_est = math.log(p_clip / (1.0 - p_clip))
                        rp_raw = float(rec.get("ref_p_pos", p_clip))
                        rp_clip = min(max(rp_raw if math.isfinite(rp_raw) else p_clip, 1e-6), 1.0 - 1e-6)
                        ref_logit_est = math.log(rp_clip / (1.0 - rp_clip))
                        y_int = int(rec["y_pos"])
                        src_s = str(rec["source"])
                        entry = (logit_est, y_int, ref_logit_est, global_step)
                        outcome_score_bank[src_s].append(entry)
                        hk_s = rec.get("hook")
                        if hk_s:
                            outcome_score_bank[f"{src_s}:{hk_s}"].append(entry)
                        outcome_score_bank["__all__"].append(entry)
            if bad_grad:
                step_t0 = time.perf_counter()
                continue
            cluster_tokens = micro_tokens * world
            tokens_seen += cluster_tokens
            questions_seen += len(all_recs)

            if global_step % logging_steps == 0 or global_step == 1 or global_step == total_steps:
                summary = decision_prefix.summarize_records(all_recs)
                if use_ref_policy and all_recs:
                    kl_vals = [float(r["ref_kl"]) for r in all_recs if "ref_kl" in r]
                    if kl_vals:
                        summary["ref_kl"] = round(sum(kl_vals) / len(kl_vals), 5)
                epoch_frac = round(global_step / max(1, steps_per_epoch), 4)
                if device.type == "cuda":
                    if use_sharded:
                        peak_gb = round(max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / (1024**3), 2)
                    else:
                        peak_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
                else:
                    peak_gb = 0.0
                row: dict[str, Any] = {
                    "step": global_step,
                    "epoch": epoch_frac,
                    "loss": round(step_loss, 4),
                    "grad_norm": round(grad_norm, 4),
                    "learning_rate": float(f"{cur_lr:.4e}"),
                    "step_time_seconds": round(step_dt, 2),
                    "packed_bins": len(bins),
                    "ckpt_k": last_ckpt_k,
                    "step_cluster_tokens_per_second": round(cluster_tokens / step_dt, 1),
                    "questions_per_second": round(len(all_recs) / step_dt, 1),
                    "num_input_tokens_seen": tokens_seen,
                    "num_questions_seen": questions_seen,
                    "train_runtime": round(time.perf_counter() - t_start, 1),
                    "peak_allocated_gb": peak_gb,
                    **summary,
                }
                if is_main:
                    state["global_step"] = global_step
                    state["epoch"] = epoch_frac
                    state["log_history"].append(row)
                    _write_state(output_dir, state, row)
                    print(
                        f"[sft_decision] step={global_step}/{total_steps} loss={row['loss']} "
                        f"opt_ce={row.get('option_ce')} acc={row.get('acc')} "
                        f"out_auc={row.get('outcome_auroc')} in_opt={row.get('in_opt_prob')} "
                        f"bins={len(bins)} ckpt_k={last_ckpt_k} "
                        f"tok/s={row['step_cluster_tokens_per_second']} "
                        f"q/s={row['questions_per_second']} dt={row['step_time_seconds']}s peak={peak_gb}GB",
                        flush=True,
                    )

            step_t0 = time.perf_counter()

            did_eval = False
            if (
                not stop_requested[0]
                and eval_steps > 0
                and (global_step % eval_steps == 0 or global_step == total_steps)
                and len(eval_shard) > 0
            ):
                eval_metrics = evaluate(
                    model,
                    eval_loader,
                    sliding_window=sliding_window,
                    device=device,
                    use_prefix_flex=use_prefix_flex,
                    hinge_mass_alpha=hinge_mass_alpha,
                    hinge_mass_floor=hinge_mass_floor,
                    world=world,
                    pack_max_tokens=pack_max_tokens,
                    use_sharded=use_sharded,
                )
                eval_metrics["step"] = global_step
                eval_metrics["epoch"] = round(global_step / max(1, steps_per_epoch), 4)
                did_eval = True
                if is_main:
                    state["global_step"] = global_step
                    state["log_history"].append(eval_metrics)
                    macro_auc = float(
                        eval_metrics.get("eval_outcome_macro_auroc", eval_metrics.get("eval_outcome_auroc", 0.0))
                    )
                    pooled_auc = float(eval_metrics.get("eval_outcome_auroc", 0.0))
                    if pooled_auc >= state["best_eval_outcome_auroc"]:
                        state["best_eval_outcome_auroc"] = pooled_auc
                        state["best_eval_outcome_macro_auroc"] = macro_auc
                        state["best_checkpoint"] = f"checkpoint-{global_step}"
                    _write_state(output_dir, state, eval_metrics)
                    print(f"[sft_decision] EVAL step={global_step}: {json.dumps(eval_metrics)}", flush=True)

            should_save = (save_steps > 0 and (global_step % save_steps == 0 or global_step == total_steps)) or stop_requested[0]
            if should_save:
                if is_main:
                    ckpt_dir = _save_checkpoint(
                        model,
                        tokenizer,
                        output_dir,
                        global_step,
                        save_total_limit,
                        state,
                        optimizer=optimizer if save_optimizer else None,
                        resume_meta={"tokens_seen": tokens_seen, "questions_seen": questions_seen},
                    )
                    print(f"[sft_decision] Saved {ckpt_dir}", flush=True)
                if world > 1:
                    dist.barrier()
            if did_eval or should_save:
                step_t0 = time.perf_counter()

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    if stop_requested[0] and global_step < total_steps:
        return 143
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
