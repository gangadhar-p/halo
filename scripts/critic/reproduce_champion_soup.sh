#!/usr/bin/env bash
# End-to-end zero-mount reproduction script for Trace Critic 26B (v3-soup345, Gemma 4 26B-A4B).
# Runs cleanly inside unmodified stock Halo 1.3.0 containers
# (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` or `:hopper-1.3.0`) with zero host mounts.
#
# Modes:
#   bash scripts/critic/reproduce_champion_soup.sh              # Full chain: Stage-2 14k -> QR-SVD -> Stage-3 v3_bal -> QR-SVD r=64
#   bash scripts/critic/reproduce_champion_soup.sh --from-parent # Fast path: Stage-3 v3_bal from 40-char HF-pinned Stage-2 parent -> QR-SVD r=64
#   bash scripts/critic/reproduce_champion_soup.sh --dry-run     # Validate configs, 40-char HF pins, and print exact execution plan (CPU-safe)
#
# Environment overrides:
#   WORK_DIR   Base working directory for checkpoints & soups (default: ./work/repro-champion)
#   OUT_DIR    Final r=64 champion adapter output directory   (default: ${WORK_DIR}/champion-svd64)
#   MAX_STEPS  Optional max_steps override for smoke tests    (default: unset -> uses YAML max_steps)
#   MIN_ENERGY Minimum required QR-SVD spectral energy        (default: 0.9999)
set -euo pipefail

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-$(command -v python3 || command -v python)}"

# ============================================================================
# CHAMPION_RECIPE — single block to update when locking Push #1 / Push #2
# ============================================================================
RECIPE_NAME="stage3-v3bal-cont-soup345-r64"

# Stage-2 parent chain (used in default full-chain mode; skipped with --from-parent)
STAGE2_CONFIGS=(
  "configs/critic/gemma4-26b-a4b-decision-v12-unseen-14k.yaml"
)
STAGE2_CKPTS=(
  "0:checkpoint-300"
  "0:checkpoint-400"
)
STAGE2_WEIGHTS=(0.45 0.55)

# Stage-3 balanced KL-anchored continuation (ref_kl=0.05, lr=8e-6, WSD, mix_unseen_w2a_v3_bal.jsonl)
STAGE3_CONFIGS=(
  "configs/critic/gemma4-26b-a4b-decision-v12-unseen-v3bal-cont.yaml"
)
STAGE3_CKPTS=(
  "0:checkpoint-300"
  "0:checkpoint-400"
  "0:checkpoint-500"
)
STAGE3_WEIGHTS=(0.25 0.35 0.40)
SVD_RANK=64
# ============================================================================

FROM_PARENT=0
DRY_RUN=0
for arg in "$@"; do
  case "$arg" in
    --from-parent) FROM_PARENT=1 ;;
    --dry-run)     DRY_RUN=1 ;;
    -h|--help)
      sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg (use --from-parent, --dry-run, or --help)" >&2
      exit 2
      ;;
  esac
done

WORK_DIR="${WORK_DIR:-./work/repro-champion}"
OUT_DIR="${OUT_DIR:-${WORK_DIR}/champion-svd64}"
MIN_ENERGY="${MIN_ENERGY:-0.9999}"
MAX_STEPS="${MAX_STEPS:-}"

echo "=== HALO Champion Reproduction (${RECIPE_NAME}) ==="
echo "  mode:       $([ "$FROM_PARENT" -eq 1 ] && echo "from-parent (40-char HF-pinned Stage-2 parent)" || echo "full-chain (Stage-2 + Stage-3)")"
echo "  work_dir:   ${WORK_DIR}"
echo "  out_dir:    ${OUT_DIR}"
echo "  svd_rank:   ${SVD_RANK} (min_energy >= ${MIN_ENERGY})"

# Validate every referenced YAML exists, has zero host-specific paths, and uses 40-char HF SHAs
"$PYTHON" - "${STAGE2_CONFIGS[@]}" "--" "${STAGE3_CONFIGS[@]}" <<'PY'
import re, sys
from pathlib import Path

args = sys.argv[1:]
sep = args.index("--")
all_cfgs = args[:sep] + args[sep + 1 :]
bad_host = re.compile(r"(^|[\s'\"])/(mnt|home|Users)/")
sha40 = re.compile(r"hf://[^@\s]+@[0-9a-f]{40}(?:/|\s|$)")

for p_str in all_cfgs:
    p = Path(p_str)
    if not p.is_file():
        raise SystemExit(f"[ERROR] Missing config: {p}")
    txt = p.read_text(encoding="utf-8")
    if bad_host.search(txt):
        raise SystemExit(f"[ERROR] Host-specific path/name leaked in {p}")
    for key in ("init_adapter:", "ref_adapter:", "train_dataset:", "eval_dataset:", "priors_path:"):
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith(key) and "hf://" in s:
                if not sha40.search(s):
                    raise SystemExit(f"[ERROR] Unpinned hf:// URI in {p}: {s}")
print(f"[verify] {len(all_cfgs)} config(s) verified: zero host paths, all hf:// URIs pinned to 40-char SHAs.")
PY

run_sft() {
  local cfg="$1"
  local out="$2"
  local cmd=("$PYTHON" "scripts/critic/sft_decision.py" "--config" "$cfg" "--output-dir" "$out")
  if [ -n "$MAX_STEPS" ]; then
    cmd+=("--max-steps" "$MAX_STEPS")
  fi
  echo "+ ${cmd[*]}"
  if [ "$DRY_RUN" -eq 0 ]; then
    "${cmd[@]}"
  fi
}

run_soup_and_verify() {
  local out="$1"
  shift
  local cmd=("$PYTHON" "scripts/critic/soup_lora.py" "--svd-rank" "$SVD_RANK" "--out" "$out" "$@")
  echo "+ ${cmd[*]}"
  if [ "$DRY_RUN" -eq 0 ]; then
    "${cmd[@]}"
    "$PYTHON" - "$out" "$MIN_ENERGY" <<'PY'
import hashlib, json, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
min_e = float(sys.argv[2])
meta_p = out_dir / "soup_meta.json"
st_p = out_dir / "adapter_model.safetensors"
if not meta_p.is_file() or not st_p.is_file():
    raise SystemExit(f"[ERROR] Expected soup outputs missing under {out_dir}")
meta = json.loads(meta_p.read_text(encoding="utf-8"))
e_min = float(meta.get("svd_energy_min", 1.0))
if e_min < min_e:
    raise SystemExit(f"[ERROR] svd_energy_min={e_min:.6f} < required {min_e:.6f}")
h = hashlib.sha256()
with st_p.open("rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
print(
    f"[verify] {out_dir}: r_out={meta.get('r_out')} svd_energy_min={e_min:.6f} "
    f"max_rel_err={meta.get('verify_max_rel_err')} bytes={st_p.stat().st_size} "
    f"adapter_sha256={h.hexdigest()}"
)
PY
  fi
}

STAGE2_PARENT_DIR=""
if [ "$FROM_PARENT" -eq 0 ]; then
  echo "=== [Stage 2] Training parent branch(es) from 40-char HF-pinned w2a-svd-679 ==="
  STAGE2_RUN_DIRS=()
  for i in "${!STAGE2_CONFIGS[@]}"; do
    run_dir="${WORK_DIR}/stage2-b${i}"
    STAGE2_RUN_DIRS+=("$run_dir")
    run_sft "${STAGE2_CONFIGS[$i]}" "$run_dir"
  done

  if [ -n "$MAX_STEPS" ] && [ "$MAX_STEPS" -lt 400 ]; then
    echo "=== SMOKE MODE (MAX_STEPS=${MAX_STEPS} < 400): skipping Stage-2 steps 300/400 QR-SVD merge ==="
    STAGE2_PARENT_DIR="${STAGE2_RUN_DIRS[0]}/checkpoint-${MAX_STEPS}"
  else
    STAGE2_ADAPTERS=()
    for spec in "${STAGE2_CKPTS[@]}"; do
      idx="${spec%%:*}"
      ckpt="${spec#*:}"
      STAGE2_ADAPTERS+=("${STAGE2_RUN_DIRS[$idx]}/${ckpt}")
    done
    STAGE2_PARENT_DIR="${WORK_DIR}/stage2-parent-svd64"
    run_soup_and_verify "$STAGE2_PARENT_DIR" --adapters "${STAGE2_ADAPTERS[@]}" --weights "${STAGE2_WEIGHTS[@]}"
  fi
else
  echo "=== [Stage 2] Skipped (--from-parent: using 40-char HF-pinned parent in Stage-3 YAML) ==="
fi

echo "=== [Stage 3] Training KL-anchored balanced v3_bal continuation(s) ==="
STAGE3_RUN_DIRS=()
for i in "${!STAGE3_CONFIGS[@]}"; do
  cfg="${STAGE3_CONFIGS[$i]}"
  run_dir="${WORK_DIR}/stage3-b${i}"
  STAGE3_RUN_DIRS+=("$run_dir")
  if [ "$FROM_PARENT" -eq 0 ]; then
    override_cfg="${WORK_DIR}/stage3-b${i}-from-local-parent.yaml"
    if [ "$DRY_RUN" -eq 0 ]; then
      mkdir -p "$WORK_DIR"
      "$PYTHON" - "$cfg" "$override_cfg" "$STAGE2_PARENT_DIR" <<'PY'
import sys
from pathlib import Path

src, dst, parent_dir = Path(sys.argv[1]), Path(sys.argv[2]), str(Path(sys.argv[3]).resolve())
lines = []
for line in src.read_text(encoding="utf-8").splitlines():
    if line.lstrip().startswith("init_adapter:"):
        lines.append(f"init_adapter: {parent_dir}")
    elif line.lstrip().startswith("ref_adapter:"):
        lines.append(f"ref_adapter: {parent_dir}")
    else:
        lines.append(line)
dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
    else
      echo "# (dry-run) override init_adapter & ref_adapter -> ${STAGE2_PARENT_DIR} in ${override_cfg}"
    fi
    cfg="$override_cfg"
  fi
  run_sft "$cfg" "$run_dir"
done

if [ -n "$MAX_STEPS" ] && [ "$MAX_STEPS" -lt 500 ]; then
  echo "=== SMOKE MODE (MAX_STEPS=${MAX_STEPS} < 500): skipping steps 300/400/500 QR-SVD merge ==="
  if [ "$DRY_RUN" -eq 0 ]; then
    smoke_ckpt="${STAGE3_RUN_DIRS[0]}/checkpoint-${MAX_STEPS}"
    if [ ! -f "${smoke_ckpt}/adapter_model.safetensors" ]; then
      echo "[ERROR] Expected smoke checkpoint missing: ${smoke_ckpt}/adapter_model.safetensors" >&2
      exit 1
    fi
    echo "[verify] Smoke checkpoint verified: ${smoke_ckpt}/adapter_model.safetensors"
  fi
  echo "=== DONE (smoke test): ${STAGE3_RUN_DIRS[0]} ==="
  exit 0
fi

echo "=== [Soup] Building exact QR-SVD r=${SVD_RANK} champion adapter ==="
STAGE3_ADAPTERS=()
for spec in "${STAGE3_CKPTS[@]}"; do
  idx="${spec%%:*}"
  ckpt="${spec#*:}"
  STAGE3_ADAPTERS+=("${STAGE3_RUN_DIRS[$idx]}/${ckpt}")
done

if [ "${#STAGE3_ADAPTERS[@]}" -eq 1 ]; then
  echo "+ copy single checkpoint ${STAGE3_ADAPTERS[0]} -> ${OUT_DIR}"
  if [ "$DRY_RUN" -eq 0 ]; then
    mkdir -p "$OUT_DIR"
    cp -a "${STAGE3_ADAPTERS[0]}/." "$OUT_DIR/"
    sha256sum "${OUT_DIR}/adapter_model.safetensors" 2>/dev/null || shasum -a 256 "${OUT_DIR}/adapter_model.safetensors"
  fi
else
  run_soup_and_verify "$OUT_DIR" --adapters "${STAGE3_ADAPTERS[@]}" --weights "${STAGE3_WEIGHTS[@]}"
fi

echo "=== DONE: reproduced champion adapter at ${OUT_DIR} ==="
