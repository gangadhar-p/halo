#!/usr/bin/env bash
# End-to-end paired base-vs-adapter evaluation script for stock Halo 1.3.0 containers
# (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` or `:hopper-1.3.0`, zero host mounts, zero installs).
#
# Scores:
#   1. Canonical held-out 7-domain benchmark (`test512_v3`, 512 traces; seed 42 is one of the 3 seeds 42/43/44 behind `result.*`).
#   2. Fresh unseen `nvidia/Open-SWE-Traces` shard (`fresh.py`, seed 20261207, take 256) + standalone causal parity check.
set -euo pipefail

# Prefer this repository's `halo/` package over any older editable install baked into a base image.
export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${MODEL:-google/gemma-4-26B-A4B-it}"
ADAPTER="${ADAPTER:-gangadhar-payyavula/trace-critic-26b}"
# Immutable 40-char HF commit SHAs prevent future Hub main updates (e.g., Push #2) from mutating a pinned eval.
# Override to empty (ADAPTER_REV="") to resolve the repo's moving main branch, or pass org/repo@rev directly.
ADAPTER_REV="${ADAPTER_REV-f93c67c2304b2addef5306a5345680d86c4f3faa}"
DATASET_REPO="${DATASET_REPO:-gangadhar-payyavula/trace-critic-data}"
DATASET_REV="${DATASET_REV-aae61b3ffcee5a8644879767ee858deab1eb1e20}"
OUT_DIR="${OUT_DIR:-/tmp/halo-eval-out}"
SEED="${SEED:-42}"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"

# Append @<rev> cleanly only for Hub IDs without an explicit revision and when not pointing at a local directory.
ADAPTER_REF="$ADAPTER"
if [ -n "$ADAPTER_REV" ] && [ ! -e "$ADAPTER" ] && [[ "$ADAPTER" != *"@"* ]]; then
  ADAPTER_REF="${ADAPTER}@${ADAPTER_REV}"
fi
DATASET_REF="$DATASET_REPO"
if [ -n "$DATASET_REV" ] && [[ "$DATASET_REPO" != *"@"* ]]; then
  DATASET_REF="${DATASET_REPO}@${DATASET_REV}"
fi

# Auto-shard across multiple <65 GiB GPUs (e.g. 2x 48 GiB A6000); keep single-GPU fast path on >=70 GiB (H100/H200/B200).
DEVICE_MAP="${DEVICE_MAP:-}"
PACK_MAX_TOKENS="${PACK_MAX_TOKENS:-}"
if [ -z "$DEVICE_MAP" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPU_MEMS=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)
  GPU_COUNT=$(printf '%s\n' "$GPU_MEMS" | awk 'END{print NR}')
  GPU0_MIB=$(printf '%s\n' "$GPU_MEMS" | awk 'NR==1{print $1}')
  if [ "${GPU_COUNT:-1}" -ge 2 ] && [ "${GPU0_MIB:-80000}" -lt 65000 ]; then
    DEVICE_MAP="auto"
    PACK_MAX_TOKENS="${PACK_MAX_TOKENS:-8192}"
  fi
fi
PACK_MAX_TOKENS="${PACK_MAX_TOKENS:-16384}"
EXTRA_ARGS=()
if [ -n "$DEVICE_MAP" ]; then
  EXTRA_ARGS+=(--device-map "$DEVICE_MAP")
fi

mkdir -p "$OUT_DIR"

echo "=== [1/2] Canonical held-out 7-domain test512_v3 (base vs adapter=${ADAPTER_REF}, seed=${SEED}) ==="
"$PYTHON" scripts/critic/eval_decision.py \
  --model "$MODEL" \
  --adapter "$ADAPTER_REF" \
  --compare-base \
  --dataset "hf://${DATASET_REF}/eval/test512_v3.jsonl" \
  --max-traces 512 \
  --seed "$SEED" \
  --max-prefix-tokens 6144 \
  --max-length 8192 \
  --pack-max-tokens "$PACK_MAX_TOKENS" \
  --no-head32 \
  --verify-parity 4 \
  "${EXTRA_ARGS[@]}" \
  --out "$OUT_DIR/test512_v3.json"

echo "=== [2/2] Fresh unseen Open-SWE-Traces shard (base vs adapter, seed=20261207) ==="
"$PYTHON" scripts/critic/fresh.py \
  --prompt decision-f8 \
  --seed 20261207 \
  --take 256 \
  --out "$OUT_DIR/fresh-decision-f8.jsonl"

"$PYTHON" scripts/critic/eval_decision.py \
  --model "$MODEL" \
  --adapter "$ADAPTER_REF" \
  --compare-base \
  --dataset "$OUT_DIR/fresh-decision-f8.jsonl" \
  --max-traces 256 \
  --seed "$SEED" \
  --max-prefix-tokens 6144 \
  --max-length 8192 \
  --pack-max-tokens "$PACK_MAX_TOKENS" \
  --no-head32 \
  --verify-parity 4 \
  "${EXTRA_ARGS[@]}" \
  --out "$OUT_DIR/fresh_s3.json"

"$PYTHON" - "$OUT_DIR/test512_v3.json" "$OUT_DIR/fresh_s3.json" <<'PY'
import json, math, sys
from pathlib import Path

for path_s, min_n in ((sys.argv[1], 512), (sys.argv[2], 256)):
    p = Path(path_s)
    if not p.is_file():
        raise SystemExit(f"[ERROR] Missing eval output: {p}")
    d = json.loads(p.read_text(encoding="utf-8"))
    n = int(d.get("traces") or d.get("n_traces") or d.get("n") or 0)
    if n < min_n:
        raise SystemExit(f"[ERROR] {p}: expected >= {min_n} traces, got {n}")
    ours_auc = (d.get("summary") or {}).get("outcome_auroc")
    base_auc = ((d.get("base_comparison") or {}).get("summary") or {}).get("outcome_auroc")
    for name, val in (("base", base_auc), ("adapter", ours_auc)):
        if val is None or not math.isfinite(float(val)):
            raise SystemExit(f"[ERROR] {p}: missing/non-finite {name} outcome_auroc ({val!r})")
print("[verify] eval.sh outputs validated: test512_v3 (>=512) and live fresh256 (>=256) contain finite paired base & adapter AUROCs.")
PY

echo "=== DONE: reports written to $OUT_DIR/test512_v3.json (n=512) and $OUT_DIR/fresh_s3.json (live fresh.py n=256 OOD SWE, distinct from static 157-trace eval/fresh_s3.jsonl) ==="
