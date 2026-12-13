# Trace Critic 26B

A Gemma 4 LoRA adapter that reads an agent trace and predicts whether the work holds, what went wrong, and what to do next.

- **Competition:** White Circle Halo Competition · track `ft-gemma` · [Halo](https://github.com/whitecircle/halo) 1.3.0
- **Best-use tracks:** `nebius`, `modal`, `white-circle`, `lovable`
- **Team lead:** `@gangadhar-p`
- **Model:** `google/gemma-4-26B-A4B-it` → **Trace Critic 26B** (`v3-soup345`, HF commit `f93c67c2304b2addef5306a5345680d86c4f3faa`)
- **Code:** [gangadhar-p/halo](https://github.com/gangadhar-p/halo) · branch `submit` · `base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`
- **Interactive report:** [https://agent-trace-critic.lovable.app](https://agent-trace-critic.lovable.app)

## What changed and why

Agents often claim a task is done on broken work, skip verification, or drift over long runs. **Trace Critic 26B** is one BF16 PEFT LoRA (`r=64`, `alpha=128`, `284 MB`) that scores a trace at `pre`, `post`, and `stop` hooks in unmodified `vLLM 0.32.0` with no custom serving layers.

| Area | Change | Measured effect |
|---|---|---|
| One pass, many questions | Evidence-last prefix (`6,144` tokens in an `8,192` budget) so local sliding-window layers read final check outputs directly; scores up to 20 one-token questions per pass across 249 taxonomy tasks (`175` leaves). | `16.4–17.0k tok/s` training (`1× B200`, compiled FlexAttention + packing); `35.3k tok/s` stock vLLM serving |
| Stock vLLM precision fix | Pure option CE pushed logits near `+28`, where Gemma 4's `30·tanh(x/30)` softcap and `bf16` rounding collapsed scores into 21 bins (`−5.8pp`). Added `option_z_loss_weight=0.0008–0.001`, pairwise rank loss, and Brier loss. | `21 → 446` distinct margins (`0.06%` ties); HF (`0.8598`) and stock vLLM (`0.8610`) agree (`0` imputed rows) |
| Anchored continuation & merge | Continued from Stage-2 parent `u14k-2092-s300400` (`52f22abd`) on `32,000` balanced rows (`mix_unseen_w2a_v3_bal.jsonl`) with `ref_kl=0.05`, `lr=8e-6`, WSD decay, `seed=3107`. Merged steps `300/400/500` (`0.25/0.35/0.40`) via QR-SVD `r=64` (`svd_energy_min=1.0`). | Selection split `val_union1269`: `0.8124 → 0.8311` (`+1.87pp`, 95% CI `[+1.21, +2.56]`, `P=100%`, 7-dom macro `0.8021`) |
| Halo GRPO & public data | Ran unmodified `halo run score-offline-grpo` (`72/72` White Circle policy rows) and `halo launch grpo/offline` (`10/10` steps, `1.98 s/step`). Released full dataset + `hf://` loader. | `410,931` rows, `12` splits, `8.47 GiB`, `24` public sources (`0` overlap, `100/100` audit); `820s` clean-room `hf://` retrain passed |

## Platforms used

| Platform | Work |
|---|---|
| Modal (`1× B200`) | Stage-1 training (`M1`–`W2a`), CPU QR-SVD merges, `halo launch grpo/offline`, Stage-1 stock vLLM evals |
| Nebius Token Factory | ConTree sandboxes running Meta `Muse-Ember-1.1` (latest free open model) for teacher labeling and `muse-code-*` blind coding rollouts |
| Tinker, Meta, Together | **Tinker** (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) for teacher sampling, **Meta** (`Muse-Ember-1.1`) for free open labeling & coding rollouts, and **Together** (`Ternary-Bonsai-27B`) for third-teacher consensus (`872k+` banked factory / `1.19M` combined blind answers, `3.37M+` findings across `175/175` leaves) |
| White Circle | Guardrails policy pack (`halo-agent-critic`): `10,148` matched / `1,761` enriched rows (`0` eval overlap); live GRPO rewards |
| Lovable | Interactive report: [https://agent-trace-critic.lovable.app](https://agent-trace-critic.lovable.app) |
| Google Colab | Stage-2/3 training (`2× RTX 6000 PRO`, `2× A100`), `820s` clean-room `hf://` retrain, 3-repeat `eval.sh` (`12.8 min` avg), `general_check.py`, `test512_v6`, `test_stop1024` |
| HF Jobs (`1× H200`) | `W2b` desktop ablation |
| Local workstations | Compact `E4B` (`0.8398`), Dense `31B` (`0.8351`), and stock ECR `vllm-0.32.0` checks |

## Result

Metric: pooled outcome AUROC (except `general_check.py`). Model selection used frozen `val_union1269` before scoring test splits.

| Split & Runner | `n` | Base 26B | Stage-1 `w2a_svd_679` | **Trace Critic 26B** | vs Base / Stage-1 |
|---|---:|---:|---:|---:|---|
| `test512_v3` (`eval.sh`, `1× RTX 6000 PRO`, 3 repeats, `12.8 min`) | `512` | `0.6953 ± 0.0164` | `0.8619` *(1 rep)* | **`0.8617 ± 0.0061`** | `+16.64pp` / tie |
| `test512_v3` (stock vLLM 0.32.0 `--strict-logprobs`, `imp=0`) | `512` | `0.7130` | `0.8618` | **`0.8610`** (`77.73%` acc) | `+14.80pp` / tie (`−0.08pp`) |
| `test512_v6` (7-dom extended, HF paired `1× A100`, `seed=42`) | `512` | `0.6975` | `0.8587` | **`0.8688`** (`0.1474` Brier) | `+17.13pp` / **`+1.01pp`** |
| `test_stop1024` (pre-stop, HF paired `1× A100`, `seed=42`) | `1,024` | `0.6963` | `0.8365` | **`0.8389`** (`0.8218` macro) | `+14.26pp` / **`+0.24pp`** |
| `fresh.py` (live unseen SWE in `eval.sh`, `1× RTX 6000 PRO`, 3 reps) | `256` | `0.5154` | `0.6857` | **`0.6978 ± 0.0003`** | `+18.25pp` / **`+1.21pp`** |
| `fresh_s3` (static unseen SWE, stock vLLM 0.32.0) | `157` | `0.5956` | `0.7724` | **`0.7720`** | `+17.64pp` / tie |
| `general_check.py` (`1× RTX 6000 PRO`, `44.4s`) | `60` | `57/60 (95.0%)` | `54/60 (90.0%)` | **`54/60 (90.0%)`** | `−3/60` vs base; same as Stage-1 |
| `val_union1269` (validation selection only, stock vLLM) | `1,269` | — | `0.8124` | **`0.8311`** | **`+1.87pp`** (`P=100%`) |

- **Additional metrics (`test512_v3` 3-rep HF):** Brier `0.1528`, `macro_stop` `0.8295`, leaf AUROC `0.9552`, group AUROC `0.9203`. On `test512_v6`: `macro_stop` `0.8267` (`+1.65pp` vs Stage-1), leaf `0.9622`, group `0.9219`.
- **Negative controls on `val_union1269`:** unanchored `ref_kl=0.0` (`0.8191`, Brier `0.1772`), `v2_42k + consistency=0.25` (`0.8175`), offline GRPO RL (`0.8148`). Dense `31B` reached `0.8351` on `test512_v3` at 600 steps (hardware-limited, `5.5–7×` slower per step).

## How to reproduce

```bash
# 1. Judged rerun (1x RTX 6000 PRO, ~12.8 min): paired base vs Trace Critic 26B
#    Writes test512_v3.json (~0.862) and fresh_s3.json (live fresh.py n=256 ~0.698; distinct from static eval/fresh_s3.jsonl)
bash competition/eval.sh

# 2. Stock vLLM 0.32.0 strict-logprobs check + 60-task general check
python3 scripts/critic/eval_vllm_decision.py --model google/gemma-4-26B-A4B-it --strict-logprobs \
  --adapter base --adapter ours=gangadhar-payyavula/trace-critic-26b@f93c67c2304b2addef5306a5345680d86c4f3faa \
  --split test512_v3=hf://gangadhar-payyavula/trace-critic-data@aae61b3ffcee5a8644879767ee858deab1eb1e20/eval/test512_v3.jsonl:512 \
  --out-dir /tmp/vllm-eval && \
python3 scripts/critic/general_check.py --model google/gemma-4-26B-A4B-it \
  --adapter gangadhar-payyavula/trace-critic-26b@f93c67c2304b2addef5306a5345680d86c4f3faa --out /tmp/general-check.json

# 3. Rebuild Trace Critic 26B from pinned Stage-2 parent (or full Stage-2 + Stage-3 chain without --from-parent)
bash scripts/critic/reproduce_champion_soup.sh --from-parent

# Optional: Halo + White Circle offline GRPO check (requires WHITE_CIRCLE_API_KEY; not needed for eval.sh)
python3 scripts/critic/build_decision_offline_grpo.py hf://gangadhar-payyavula/trace-critic-data@aae61b3ffcee5a8644879767ee858deab1eb1e20/train/mix_RL.jsonl --out /tmp/offline_grpo_pairs --max-traces 72 && \
halo run score-offline-grpo configs/critic/whitecircle-offline-grpo-reward.yaml --input /tmp/offline_grpo_pairs/train.jsonl --output /tmp/offline_grpo_wc_scored.jsonl --answer_field answer && \
halo launch grpo/offline configs/critic/gemma4-26b-a4b-offline-grpo-wc.yaml
```

## Release artifacts & what it builds on

| Artifact | Link | Pinned revision |
|---|---|---|
| Adapter (`284 MB` LoRA) | [trace-critic-26b](https://huggingface.co/gangadhar-payyavula/trace-critic-26b) | `f93c67c2304b2addef5306a5345680d86c4f3faa` (`v3-soup345`) |
| Dataset (`410,931` rows, `12` splits, `8.47 GiB`) | [trace-critic-data](https://huggingface.co/datasets/gangadhar-payyavula/trace-critic-data) | `aae61b3ffcee5a8644879767ee858deab1eb1e20` |
| Redacted agent traces (`12,628` turns) | [trace-critic-trajectories](https://huggingface.co/datasets/gangadhar-payyavula/trace-critic-trajectories) | `dea88aa6484012158ae23824cb6a2bad977d72d2` |

- **Models & rollouts:** `google/gemma-4-26B-A4B-it` (Apache-2.0), `google/gemma-4-E4B-it` (Apache-2.0); open teachers **Meta** `Muse-Ember-1.1`, **Tinker** `thinkingmachines/Inkling-2-Mini:peft:65536:free`, **Together** `Prism-ML/Ternary-Bonsai-27B`; execution-verified coding rollouts (`muse-code-*`, `fireworks-i2s-*`).
- **22 permissive public datasets (OSI/CC, none dropped):** `nvidia/Open-SWE-Traces`, `nvidia/Nemotron-Agentic-v1`, `nebius/SWE-rebench-openhands-trajectories`, `nebius/SWE-agent-trajectories`, `SWE-bench/SWE-smith-trajectories`, `ByteDance-Seed/Multi-SWE-bench`, `bigcode/bigcodebench` (Apache-2.0), `HuggingFaceSwarms/pybot-traces`, `aisa-group/PostTrainBench-Trajectories` (MIT), `open-thoughts/AgentTrove`, `yoonholee/terminalbench-trajectories`, `harborframework/terminal-bench-2-leaderboard`, `xz-Sean/cli_trajectory_analysis`, `AI45Research/ATBench`, `openguardrails/OpenGuardrails`, `nace-ai/osworld-judge-probe`, `xlangai/ubuntu_osworld_verified_trajs` (MIT), `mercor/ApexAgentsRecipe-TBench2_1-EvalTraces` (MIT), `thuml/webarena-world-model-cot` (MIT), `R2E-Gym/R2EGym-Verifier-Trajectories` (Apache-2.0), `SWE-Gym/OpenHands-Sampled-Trajectories` (Apache-2.0), `PreTrainBench/traces` (MIT).
- **2 attributed public research datasets (with takedown notice):** `McGill-NLP/agent-reward-bench`, `togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories`.

## Limits

- On `test512_v3`, Trace Critic 26B is statistically tied with Stage-1 `w2a_svd_679`; gains over Stage-1 appear on `test512_v6` (`+1.01pp`), `fresh.py` (`+1.21pp`), and `test_stop1024` (`+0.24pp`).
- General capability fell `−3/60` vs base (`54/60` vs `57/60`: math `8→6`, tool use `10→9`), unchanged from Stage-1.
- `fresh.py` tests unseen SWE stops only; other domains are checked on repo-disjoint held-out splits (`0` overlaps).
- Prefix budget is `6,144` tokens inside `8,192`; longer traces use evidence-last head+tail clipping.
- `28` `held=True` runs (`29` rows) in upstream PostTrainBench have unflagged integrity issues (`competition/ptb-rule9-audit.tsv`); upstream labels are left unchanged.

## Acknowledgment

- Rules read and accepted by: `@gangadhar-p`, 2026-12-01
