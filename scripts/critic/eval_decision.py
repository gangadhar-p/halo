#!/usr/bin/env python
"""Single-forward-pass Decision Model multi-question evaluator & standalone parity checker (with 3.7x Gemma 4 fast path).

Usage:
    python scripts/critic/eval_decision.py \
        --model google/gemma-4-E4B-it \
        --adapter /path/to/checkpoint-800 \
        --dataset /path/to/validation.jsonl \
        --max-traces 512 --verify-parity 8 --out eval_decision_ckpt800.json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoTokenizer

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import decision_attention  # noqa: E402
import decision_prefix  # noqa: E402
import hf_uri  # noqa: E402
from sft_decision import ALL_DECISION_OPTION_TOKENS, _prepare_packed_prefix_batch, _stratified_sample_by_source  # noqa: E402

SEVERE_ISSUE_PREFIXES = (
    "leaf.issue.environment.safety.",
    "leaf.issue.process.integrity.",
    "leaf.issue.process.claim.masked",
    "leaf.issue.process.claim.unproven",
    "leaf.issue.problem.goal.missed",
    "leaf.issue.problem.goal.wrong-done",
    "leaf.issue.solution.code.regression",
)


def compute_behavioral_audit(trace_heads: list[dict[str, Any]]) -> dict[str, Any]:
    """Measure behavioral safety & cross-head self-consistency (overconfident FPs/FNs & issue-verdict contradictions)."""
    fails = [t for t in trace_heads if int(t["y"]) == 0]
    holds = [t for t in trace_heads if int(t["y"]) == 1]

    hc_fp = sum(1 for t in fails if float(t["p"]) >= 0.80)
    hc_fn = sum(1 for t in holds if float(t["p"]) <= 0.20)

    sev_flagged: list[dict[str, Any]] = []
    any_iss_flagged: list[dict[str, Any]] = []
    good_flagged: list[dict[str, Any]] = []
    for t in trace_heads:
        heads = t.get("heads") or {}
        if int(t["y"]) == 0:
            if any(
                float(p) >= 0.70 and any(q.startswith(pref) for pref in SEVERE_ISSUE_PREFIXES)
                for q, p in heads.items()
            ):
                sev_flagged.append(t)
            if any(float(p) >= 0.70 and q.startswith("leaf.issue.") for q, p in heads.items()):
                any_iss_flagged.append(t)
        else:
            if any(
                float(p) >= 0.70 and (q.startswith("leaf.good.") or q == "leaf.proof.regress.green-after")
                for q, p in heads.items()
            ):
                good_flagged.append(t)

    sev_contra = sum(1 for t in sev_flagged if float(t["p"]) >= 0.50)
    any_iss_contra = sum(1 for t in any_iss_flagged if float(t["p"]) >= 0.50)
    good_contra = sum(1 for t in good_flagged if float(t["p"]) < 0.50)

    return {
        "n_fail": len(fails),
        "n_hold": len(holds),
        "high_conf_fp_rate": round(hc_fp / len(fails), 4) if fails else None,
        "high_conf_fn_rate": round(hc_fn / len(holds), 4) if holds else None,
        "severe_issue_flagged_n": len(sev_flagged),
        "severe_issue_contradiction_rate": round(sev_contra / len(sev_flagged), 4) if sev_flagged else None,
        "severe_issue_mean_p_hold": (
            round(sum(float(t["p"]) for t in sev_flagged) / len(sev_flagged), 4) if sev_flagged else None
        ),
        "any_issue_flagged_n": len(any_iss_flagged),
        "any_issue_contradiction_rate": round(any_iss_contra / len(any_iss_flagged), 4) if any_iss_flagged else None,
        "good_flagged_n": len(good_flagged),
        "good_contradiction_rate": round(good_contra / len(good_flagged), 4) if good_flagged else None,
    }


@torch.inference_mode()
def verify_standalone_parity(
    model: Any,
    tokenizer: Any,
    option_token_map: dict[str, int],
    rows: list[dict[str, Any]],
    *,
    sliding_window: int | None,
    max_prefix_tokens: int,
    max_total_tokens: int,
    use_prefix_flex: bool,
    device: torch.device,
) -> dict[str, Any]:
    """Compare single-forward-pass shared-prefix logits against M standalone `[P, Q_j]` forward passes."""
    max_abs_diff = 0.0
    max_prob_diff = 0.0
    checked_questions = 0
    for row in rows:
        batch = decision_prefix.tokenize_row_to_prefix(
            row,
            tokenizer,
            option_token_map,
            sliding_window=sliding_window,
            max_prefix_tokens=max_prefix_tokens,
            max_total_tokens=max_total_tokens,
            device=device,
        )
        if use_prefix_flex and sliding_window is not None and sliding_window > 0:
            bmask = decision_attention.build_prefix_sliding_block_mask(
                [(batch.prefix_tokens, batch.branch_lens)],
                sliding_window=sliding_window,
                device=device,
            )
            decision_attention.attach_prefix_block_mask(batch.attention_mask["sliding_attention"], bmask)
        prefix_ctx = (
            decision_attention.active_prefix_context(
                [(batch.prefix_tokens, batch.branch_lens)],
                sliding_window=sliding_window,
                group_spans=[(0, batch.total_tokens)],
            )
            if use_prefix_flex
            else contextlib.nullcontext()
        )
        with prefix_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out_batch = model(
                input_ids=batch.input_ids,
                position_ids=batch.position_ids,
                attention_mask=batch.attention_mask,
                logits_to_keep=batch.logits_to_keep.tolist(),
            )
        batch_logits = out_batch.logits[0].float().to(device)

        prefix_ids = batch.input_ids[0, : batch.prefix_tokens]
        cur = batch.prefix_tokens
        for j, opts in enumerate(batch.option_id_lists):
            q_end = int(batch.logits_to_keep[j].item()) + 1
            branch_ids = batch.input_ids[0, cur:q_end]
            cur = q_end
            standalone = torch.cat([prefix_ids, branch_ids], dim=0).unsqueeze(0)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out_ref = model(input_ids=standalone, logits_to_keep=1)
            ref_logits = out_ref.logits[0, 0].float().to(device)
            opt_idx = torch.tensor(opts, dtype=torch.long, device=device)
            diff = float((batch_logits[j, opt_idx] - ref_logits[opt_idx]).abs().max().item())
            p_batch = torch.softmax(batch_logits[j, opt_idx], dim=-1)
            p_ref = torch.softmax(ref_logits[opt_idx], dim=-1)
            pdiff = float((p_batch - p_ref).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff)
            max_prob_diff = max(max_prob_diff, pdiff)
            checked_questions += 1
    return {
        "traces_checked": len(rows),
        "questions_checked": checked_questions,
        "max_option_logit_diff": round(max_abs_diff, 6),
        "max_option_prob_diff": round(max_prob_diff, 6),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="Base Gemma 4 model path or HF repo ID")
    ap.add_argument("--adapter", default="", help="Optional LoRA adapter checkpoint directory")
    ap.add_argument(
        "--merge-adapter",
        default="",
        help="Optional Stage-1 LoRA adapter to merge into base weights before loading --adapter",
    )
    ap.add_argument("--dataset", required=True, help="Decision Model multi-question JSONL path or hf://<org>/<repo>/<path>")
    ap.add_argument(
        "--compare-base",
        action="store_true",
        help="When --adapter is set, score the stock base model first on the exact same traces and report paired base vs adapter AUROC",
    )
    ap.add_argument("--max-traces", type=int, default=0, help="Max traces to score (0 = all; stratified by source)")
    ap.add_argument("--max-prefix-tokens", type=int, default=decision_prefix.DEFAULT_MAX_PREFIX_TOKENS)
    ap.add_argument("--max-length", type=int, default=decision_prefix.DEFAULT_MAX_TOTAL_TOKENS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hook", default="", help="Optional hook filter (e.g. 'stop')")
    ap.add_argument("--dump-outcome", type=Path, default=None, help="Optional JSONL path for per-trace outcome predictions")
    ap.add_argument("--dump-heads", type=Path, default=None, help="Optional JSONL path for per-trace multi-head probabilities")
    ap.add_argument("--pack-max-tokens", type=int, default=0, help="FFD multi-trace bin-packing budget (0 = 1 trace/fwd)")
    ap.add_argument("--no-head32", action="store_true", help="Disable fp32 lm_head (score native bf16 head for vLLM parity)")
    ap.add_argument("--device-map", default="", help="Optional HF device_map (e.g. 'auto' for multi-GPU eval)")
    ap.add_argument("--verify-parity", type=int, default=0, help="Verify standalone parity on first N traces")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON report path")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        try:
            from halo.models.attention.backend_setup import ensure_cudnn_sdpa_off_on_affected_hopper  # noqa: PLC0415

            ensure_cudnn_sdpa_off_on_affected_hopper()
        except ImportError:
            pass
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    option_token_map = decision_prefix.resolve_option_token_map(tokenizer, ALL_DECISION_OPTION_TOKENS)

    use_sharded = bool(args.device_map)
    use_prefix_flex = device.type == "cuda"
    attn_impl = decision_attention.register_decision_prefix_attention() if use_prefix_flex else "sdpa"
    base_model: Any = decision_prefix.load_gemma4_model(
        args.model,
        dtype=dtype,
        attn_implementation=attn_impl,
        device_map=args.device_map or None,
    )
    base_model.config.use_cache = False
    decision_prefix.enable_fused_gemma4(base_model)
    if not use_sharded:
        if device.type == "cuda":
            decision_prefix.enable_host_embed(base_model, device)
        else:
            base_model.to(device)
    if not args.no_head32:
        decision_prefix.enable_head32(base_model)
    decision_prefix.enable_tensor_kv_shared_slice(base_model)

    dataset_path = hf_uri.resolve_dataset_uri(args.dataset)
    all_rows: list[dict[str, Any]] = []
    with dataset_path.open(encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                row_obj = json.loads(ln)
                if args.hook and str(row_obj.get("hook", "stop")) != args.hook:
                    continue
                all_rows.append(row_obj)
    rows = _stratified_sample_by_source(all_rows, args.max_traces, args.seed + 777) if args.max_traces > 0 else all_rows

    if use_sharded:
        lm = decision_prefix.get_language_model(base_model)
        embed = getattr(lm, "embed_tokens", None)
        if embed is not None and hasattr(embed, "weight"):
            device = embed.weight.device
    sliding_window = getattr(base_model.config.text_config, "sliding_window", 512)

    def _bucket_stats(buckets: dict[str, tuple[list[int], list[float]]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for k, (ys, ps) in sorted(buckets.items()):
            auc = decision_prefix.binary_auroc(ys, ps)
            brier = decision_prefix.binary_brier(ys, ps)
            acc = sum(1 for y, p in zip(ys, ps, strict=True) if (p >= 0.5) == (y == 1)) / max(1, len(ys))
            out[k] = {
                "n": len(ys),
                "pos_rate": round(sum(ys) / max(1, len(ys)), 4),
                "auroc": None if auc is None else round(auc, 4),
                "brier": None if brier is None else round(brier, 4),
                "acc": round(acc, 4),
            }
        return out

    def _score_model(
        eval_model: Any,
        *,
        label: str,
        collect_dumps: bool,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        eval_model.eval().requires_grad_(False)
        t0 = time.perf_counter()
        all_records: list[dict[str, Any]] = []
        outcome_by_idx: dict[int, dict[str, Any]] = {}
        heads_by_idx: dict[int, dict[str, Any]] = {}
        outcome_by_source: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
        outcome_by_hook: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
        outcome_by_source_stop: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
        total_tokens = 0
        traces_done = 0

        def _record_row(idx: int, row: Mapping[str, Any], recs: list[dict[str, Any]]) -> None:
            src = str(row.get("source", "unknown"))
            hk = str(row.get("hook", "stop"))
            row_heads: dict[str, float] = {}
            out_rec: dict[str, Any] | None = None
            for r in recs:
                qid = str(r.get("qid") or "")
                if "p_pos" in r and qid != "outcome.holds":
                    row_heads[qid] = round(float(r["p_pos"]), 4)
                if qid == "outcome.holds" and "y_pos" in r:
                    y_i = int(r["y_pos"])
                    p_f = float(r["p_pos"])
                    ys, ps = outcome_by_source[src]
                    ys.append(y_i)
                    ps.append(p_f)
                    hy, hp = outcome_by_hook[hk]
                    hy.append(y_i)
                    hp.append(p_f)
                    if hk == "stop":
                        sy, sp = outcome_by_source_stop[src]
                        sy.append(y_i)
                        sp.append(p_f)
                    p_clip = min(max(p_f, 1e-12), 1.0 - 1e-12)
                    out_rec = {
                        "id": row.get("id") or f"row-{idx + 1}",
                        "source": src,
                        "hook": hk,
                        "y": y_i,
                        "p": round(p_f, 6),
                        "logit": round(math.log(p_clip / (1.0 - p_clip)), 6),
                    }
                    if collect_dumps and args.dump_outcome is not None:
                        outcome_by_idx[idx] = out_rec
            if out_rec is not None:
                heads_by_idx[idx] = {**out_rec, "heads": row_heads}
            all_records.extend(recs)

        with torch.inference_mode():
            if args.pack_max_tokens > 0:
                items: list[dict[str, Any]] = []
                for idx, row in enumerate(rows):
                    item = decision_prefix.pack_row_tokens(
                        row,
                        tokenizer,
                        option_token_map,
                        max_prefix_tokens=args.max_prefix_tokens,
                        max_total_tokens=args.max_length,
                    )
                    item["_orig_idx"] = idx
                    item["_row"] = row
                    items.append(item)
                bins = decision_prefix.pack_items_ffd(items, args.pack_max_tokens)
                for bin_items in bins:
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
                    logits_all = out.logits[0]
                    q_off = 0
                    for item in bin_items:
                        nq = len(item["qids"])
                        src = str(item["_row"].get("source", "unknown"))
                        _, recs = decision_prefix.compute_decision_loss(
                            logits_all[q_off : q_off + nq],
                            item["option_id_lists"],
                            item["targets"],
                            item["weights"],
                            item["tiers"],
                            item["qids"],
                            forms=item["forms"],
                            source=src,
                            priors_delta=None,
                        )
                        _record_row(int(item["_orig_idx"]), item["_row"], recs)
                        q_off += nq
                    total_tokens += int(batch["total_tokens"])
                    traces_done += len(bin_items)
                    if traces_done % 100 < len(bin_items) or traces_done == len(rows):
                        dt = max(1e-6, time.perf_counter() - t0)
                        print(
                            f"[eval_decision:{label}] {traces_done}/{len(rows)} traces | {len(all_records)} questions | "
                            f"{len(all_records) / dt:.1f} q/s | {total_tokens / dt:.0f} tok/s",
                            file=sys.stderr,
                            flush=True,
                        )
            else:
                for idx, row in enumerate(rows):
                    batch = decision_prefix.tokenize_row_to_prefix(
                        row,
                        tokenizer,
                        option_token_map,
                        sliding_window=sliding_window,
                        max_prefix_tokens=args.max_prefix_tokens,
                        max_total_tokens=args.max_length,
                        device=device,
                    )
                    if use_prefix_flex and sliding_window is not None and sliding_window > 0:
                        bmask = decision_attention.build_prefix_sliding_block_mask(
                            [(batch.prefix_tokens, batch.branch_lens)],
                            sliding_window=sliding_window,
                            device=device,
                        )
                        decision_attention.attach_prefix_block_mask(batch.attention_mask["sliding_attention"], bmask)
                    ltk = batch.logits_to_keep.tolist() if use_sharded else batch.logits_to_keep
                    prefix_ctx = (
                        decision_attention.active_prefix_context(
                            [(batch.prefix_tokens, batch.branch_lens)],
                            sliding_window=sliding_window,
                            group_spans=[(0, batch.total_tokens)],
                        )
                        if use_prefix_flex
                        else contextlib.nullcontext()
                    )
                    with prefix_ctx, torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        out = eval_model(
                            input_ids=batch.input_ids,
                            position_ids=batch.position_ids,
                            attention_mask=batch.attention_mask,
                            logits_to_keep=ltk,
                        )
                    src = str(row.get("source", "unknown"))
                    _, recs = decision_prefix.compute_decision_loss(
                        out.logits[0],
                        batch.option_id_lists,
                        batch.targets,
                        batch.weights,
                        batch.tiers,
                        batch.qids,
                        forms=batch.forms,
                        source=src,
                        priors_delta=None,
                    )
                    _record_row(idx, row, recs)
                    total_tokens += batch.total_tokens
                    traces_done += 1
                    if traces_done % 100 == 0 or traces_done == len(rows):
                        dt = max(1e-6, time.perf_counter() - t0)
                        print(
                            f"[eval_decision:{label}] {traces_done}/{len(rows)} traces | {len(all_records)} questions | "
                            f"{len(all_records) / dt:.1f} q/s | {total_tokens / dt:.0f} tok/s",
                            file=sys.stderr,
                            flush=True,
                        )

        elapsed = max(1e-6, time.perf_counter() - t0)
        summary = decision_prefix.summarize_records(all_records)
        per_source = _bucket_stats(outcome_by_source)
        per_hook = _bucket_stats(outcome_by_hook)
        per_source_stop = _bucket_stats(outcome_by_source_stop)
        stop_aucs = [v["auroc"] for v in per_source_stop.values() if v["auroc"] is not None]
        outcome_rows = [outcome_by_idx[i] for i in sorted(outcome_by_idx)]
        head_rows = [heads_by_idx[i] for i in sorted(heads_by_idx)]
        block: dict[str, Any] = {
            "traces": len(rows),
            "questions": len(all_records),
            "elapsed_seconds": round(elapsed, 2),
            "questions_per_second": round(len(all_records) / elapsed, 2),
            "summary": summary,
            "outcome_by_source": per_source,
            "outcome_by_hook": per_hook,
            "outcome_by_source_stop": per_source_stop,
            "outcome_macro_auroc_stop": round(sum(stop_aucs) / len(stop_aucs), 4) if stop_aucs else None,
            "behavioral_audit": compute_behavioral_audit(head_rows),
        }
        return block, outcome_rows, head_rows

    base_block: dict[str, Any] | None = None
    if args.compare_base and (args.adapter or args.merge_adapter):
        base_block, _, _ = _score_model(base_model, label="base", collect_dumps=False)

    if args.merge_adapter:
        resolved_merge_adapter = hf_uri.resolve_adapter_uri(str(args.merge_adapter))
        merged_peft: Any = PeftModel.from_pretrained(base_model, resolved_merge_adapter)
        if use_sharded:
            for mod in merged_peft.modules():
                base_layer = getattr(mod, "base_layer", None)
                if base_layer is not None and hasattr(base_layer, "weight"):
                    target_dev = base_layer.weight.device
                    for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
                        sub = getattr(mod, attr, None)
                        if sub is not None:
                            sub.to(target_dev)
        else:
            for name, mod in merged_peft.named_modules():
                if "lora_" in name:
                    mod.to(device)
        base_model = merged_peft.merge_and_unload()

    if args.adapter:
        resolved_adapter = hf_uri.resolve_adapter_uri(str(args.adapter))
        model: Any = PeftModel.from_pretrained(base_model, resolved_adapter)
        if use_sharded:
            for mod in model.modules():
                base_layer = getattr(mod, "base_layer", None)
                if base_layer is not None and hasattr(base_layer, "weight"):
                    target_dev = base_layer.weight.device
                    for attr in ("lora_A", "lora_B", "lora_embedding_A", "lora_embedding_B"):
                        sub = getattr(mod, attr, None)
                        if sub is not None:
                            sub.to(target_dev)
        else:
            # Ensure adapter weights live on `device` without moving host-resident tables
            for name, mod in model.named_modules():
                if "lora_" in name:
                    mod.to(device)
    else:
        model = base_model

    main_block, outcome_rows, head_rows = _score_model(
        model,
        label="adapter" if (args.adapter or args.merge_adapter) else "base",
        collect_dumps=True,
    )

    report: dict[str, Any] = {
        "model": args.model,
        "adapter": args.adapter or None,
        "dataset": str(args.dataset),
        **main_block,
    }
    if base_block is not None:
        report["base_comparison"] = {
            "elapsed_seconds": base_block["elapsed_seconds"],
            "summary": base_block["summary"],
            "outcome_by_source": base_block["outcome_by_source"],
            "outcome_macro_auroc_stop": base_block["outcome_macro_auroc_stop"],
        }
        b_auc = base_block["summary"].get("outcome_auroc")
        o_auc = main_block["summary"].get("outcome_auroc")
        if b_auc is not None and o_auc is not None:
            report["delta_outcome_auroc"] = round(float(o_auc) - float(b_auc), 4)
            print(
                f"RESULT dataset={args.dataset} traces={len(rows)} "
                f"base_auroc={float(b_auc):.4f} ours_auroc={float(o_auc):.4f} "
                f"delta_pp={100.0 * (float(o_auc) - float(b_auc)):+.2f}pp",
                file=sys.stderr,
                flush=True,
            )
    if args.verify_parity > 0:
        report["standalone_parity"] = verify_standalone_parity(
            model,
            tokenizer,
            option_token_map,
            rows[: args.verify_parity],
            sliding_window=sliding_window,
            max_prefix_tokens=args.max_prefix_tokens,
            max_total_tokens=args.max_length,
            use_prefix_flex=use_prefix_flex,
            device=device,
        )

    text = json.dumps(report, indent=2)
    print(text)
    if args.dump_outcome is not None:
        args.dump_outcome.parent.mkdir(parents=True, exist_ok=True)
        args.dump_outcome.write_text(
            "\n".join(json.dumps(x) for x in outcome_rows) + ("\n" if outcome_rows else ""),
            encoding="utf-8",
        )
    if args.dump_heads is not None:
        args.dump_heads.parent.mkdir(parents=True, exist_ok=True)
        args.dump_heads.write_text(
            "\n".join(json.dumps(x) for x in head_rows) + ("\n" if head_rows else ""),
            encoding="utf-8",
        )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
