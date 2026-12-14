# Trace Critic 26B

A Gemma 4 LoRA adapter that reads an agent trace and predicts whether the work holds, what went wrong, and what to do next.

- **Competition:** White Circle Halo Competition · track `ft-gemma` · [Halo](https://github.com/whitecircle/halo) 1.3.0
- **Best-use tracks:** `nebius`, `modal`, `white-circle`, `lovable`
- **Team lead:** `@gangadhar-p`
- **Model:** `google/gemma-4-26B-A4B-it` → **Trace Critic 26B** (`v3-soup345`, HF commit `f93c67c2304b2addef5306a5345680d86c4f3faa`)
- **Branch of the public fork that holds the final code:** `submit` ([gangadhar-p/halo/tree/submit](https://github.com/gangadhar-p/halo/tree/submit), `base_commit: b33183caa566f75af85d7d9d71b53f28ac91bd47`)
- **Interactive report:** [https://agent-trace-critic.lovable.app](https://agent-trace-critic.lovable.app) *(connected Lovable repo kept private)*
- **X post (`finetune.post`):** [Reply with writeup & artifact links](https://x.com/Gangadhar_P/status/2132175548420075579) · [Thread opener](https://x.com/Gangadhar_P/status/2132175011653861756)

## What changed and why

Agents often claim a task is done on broken work, skip verification, or drift over long runs. **Trace Critic 26B** is one BF16 PEFT LoRA (`r=64`, `alpha=128`, `284 MiB` / `297.4 MB`) that scores a trace at `pre`, `post`, and `stop` hooks in unmodified `vLLM 0.32.0` with no custom serving layers.

| Area | Change | Measured effect |
|---|---|---|
| One pass, many questions | Evidence-last prefix (`6,144` tokens in an `8,192` budget) places recent check output near the question branches (sliding layers attend to the trailing `1,024` logical positions including question tokens; global layers keep full prefix); scores up to 20 one-token questions per pass across 249 taxonomy tasks (`175` leaves). | `11.0k → 16.3–17.0k tok/s` training (`1× B200`, compiled FlexAttention + packing); `35.3k tok/s` Stage-1 B200 / `6,426 tok/s` released `2× A6000` stock vLLM serving |
| Stock vLLM precision fix | Pure option CE pushed logits near `+28`, where Gemma 4's `30·tanh(x/30)` softcap and `bf16` rounding collapsed scores into 21 bins (`−5.8pp`). Added an option-logit centering penalty (`option_z_loss_weight=0.0008–0.001`), pairwise rank loss, and Brier loss. | `21 → 446` distinct margins (`0.06%` ties); HF (`0.8598`) and stock vLLM (`0.8610`) closely match (`0` imputed rows) |
| Anchored continuation & merge | Stage-1 `w2a-warm` (`configs/critic/gemma4-26b-a4b-decision-v85-w2a-warm.yaml`, `seed=2034`, `train/decision-v8.5-f8.jsonl`) → Stage-2 `u14k-2092-s300400` (`52f22abd`, `seed=2092`) → Stage-3 on `32,000` balanced rows (`mix_unseen_w2a_v3_bal.jsonl`, `ref_kl=0.05`, `lr=8e-6`, WSD, `seed=3107`). Merged steps `300/400/500` (`0.25/0.35/0.40`) via QR-SVD `r=64` (`svd_energy_min=1.0`). | Selection split `val_union1269`: `0.8124 → 0.8311` (`+1.87pp`, 95% CI `[+1.21, +2.56]`, `100%` paired bootstrap, 7-dom macro `0.8021`, lowest Brier `0.1568` among candidates within `0.1pp` of `s300` `0.8317`) |
| Halo GRPO & public data | Ran unmodified `halo run score-offline-grpo` (`72/72` White Circle rows under `View.FINAL`) and `halo launch grpo/offline` (`10/10` steps, `1.98 s/step`). Released full dataset, data-pipeline scripts (`scripts/critic/data_pipeline/`, `audit_dataset_contamination.py`), and `hf://` loader. | `472,404` rows, `13` splits, `9.86 GiB` (`10.59 GB`), `25` public sources (`0` overlap, `100/100` audit); `820s` clean-room 20-step `hf://` smoke retrain passed |

## Platforms used

| Platform | Work |
|---|---|
| Modal (`1× B200`) | Stage-1 training (`M1`–`W2a`, `11.0k → 16.3–17.0k tok/s`), CPU QR-SVD merges, `halo launch grpo/offline`, Stage-1 stock vLLM evals (`35.3k tok/s`) |
| Nebius Token Factory | ConTree sandboxes running Meta `Muse-Ember-1.1` for teacher labeling and `muse-code-*` blind coding rollouts; Token Factory inference API for 6 zero-shot frontier open API baseline evaluations (`zai-org/GLM-5.4`, `deepseek-ai/DeepSeek-V4-Pro-0813`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`, and `zai-org/GLM-5.3-Flash`, non-thinking and thinking, on `test512_v3`) |
| Tinker, Meta, Together, Fireworks | 3 blind labeling teachers (**Tinker** `thinkingmachines/Inkling-2-Mini:peft:65536:free`, **Meta** `Muse-Ember-1.1`, **Together** `Prism-ML/Ternary-Bonsai-27B`) plus **Fireworks** (`thinkingmachines/Inkling-2-Small`, `594B`-param MoE) for `fireworks-i2s-*` blind coding rollouts (`872k+` banked factory / `1.19M` combined blind answers, `3.37M+` findings across `175/175` leaves) |
| White Circle | Guardrails policy pack (`halo-agent-critic`): `10,148` matched / `1,761` enriched rows (`0` eval overlap); live GRPO rewards (`View.FINAL`) |
| Lovable | Interactive report (Main Report + 7-chapter appendix): [https://agent-trace-critic.lovable.app](https://agent-trace-critic.lovable.app) |
| HF Jobs (`1× H200`) | `W2b` desktop ablation; HF Hub hosts public model, dataset, and trajectories |
| Additional GPU compute | Single-GPU NVIDIA `RTX 6000 PRO` (`96 GiB`) and `A100` (`80 GiB`) instances for Stage-2/3 continuation, `820s` 20-step clean-room `hf://` smoke retrain, 3-repeat `eval.sh` (`12.8 min` warm-cache avg), `general_check.py`, `test512_v6`, and `test_stop1024`; local workstations (`2× RTX A6000`, `4090`, `4080`) for compact `E4B` (`0.8398`), Dense `31B` (`0.8351`), and stock ECR `vllm-0.32.0` checks (`6,426 tok/s`) |

## Result

Metric: pooled outcome AUROC (except `general_check.py`). Model selection used frozen `val_union1269` before scoring test splits.

| Split & Runner | `n` | Base 26B | Stage-1 `w2a_svd_679` | **Trace Critic 26B** | vs Base / Stage-1 |
|---|---:|---:|---:|---:|---|
| `test512_v3` (`eval.sh`, `1× RTX 6000 PRO`, 3 repeats, `12.8 min`) | `512` | `0.6953 ± 0.0164` | `0.8619` *(1 rep)* | **`0.8617 ± 0.0061`** | `+16.64pp` / tie |
| `test512_v3` (stock vLLM 0.32.0 `--strict-logprobs`, `imp=0`) | `512` | `0.7130` | `0.8618` | **`0.8610`** (`77.73%` acc) | `+14.80pp` / tie (`−0.08pp`) |
| `test512_v6` (7-dom extended, HF paired `1× A100`, `seed=42`) | `447 / 512` | `0.6975` | `0.8587` | **`0.8688`** (`0.1474` Brier) | `+17.13pp` / **`+1.01pp`** |
| `test_stop1024` (pre-stop, HF paired `1× A100`, `seed=42`) | `1,024` | `0.6963` | `0.8365` | **`0.8389`** (`0.8218` macro) | `+14.26pp` / **`+0.24pp`** |
| `fresh.py` (live unseen SWE in `eval.sh`, `1× RTX 6000 PRO`, 3 reps) | `256` | `0.5154` | `0.6857` | **`0.6978 ± 0.0003`** | `+18.25pp` / **`+1.21pp`** |
| `fresh_s3` (static unseen SWE, stock vLLM 0.32.0) | `157` | `0.5956` | `0.7724` | **`0.7720`** | `+17.64pp` / tie |
| `general_check.py` (`1× RTX 6000 PRO`, `44.4s`) | `60` | `57/60 (95.0%)` | `54/60 (90.0%)` | **`54/60 (90.0%)`** | `−3/60` vs base; same as Stage-1 |
| `val_union1269` (validation selection only, stock vLLM) | `1,269` | — | `0.8124` | **`0.8311`** | **`+1.87pp`** (`100%` bootstrap) |

- **Additional metrics (`test512_v3` 3-rep HF):** Brier `0.1528`, `macro_stop` `0.8295`, leaf AUROC `0.9552`, group AUROC `0.9203`. On `test512_v6`: `macro_stop` `0.8267` (`+1.65pp` vs Stage-1), leaf `0.9622`, group `0.9219`.
- **Negative controls on `val_union1269`:** unanchored `ref_kl=0.0` (`0.8191`, Brier `0.1772`), `v2_42k + consistency=0.25` (`0.8175`), offline GRPO RL (`0.8148`). Dense `31B` reached `0.8351` on `test512_v3` at 600 steps (hardware-limited, `5.5–7×` slower per step).

### Zero-shot frontier API baselines (`test512_v3`, `n=512`, `seed=42`, Nebius Token Factory + OpenAI)

Evaluated via `scripts/critic/eval_api_baseline.py` on the exact same `512` traces (`0` truncated prefixes; no `<Answer>` prefill — exact same zero-prefill assistant turn start as Base 26B and Trace Critic 26B; full receipt + SHA-256 digests of all 16 canonical raw/OOF JSONL files in `competition/evidence/flash_api_baselines_test512_v3.json`, with verbatim raw/OOF archives hosted at [trace-critic-eval-baselines](https://huggingface.co/datasets/gangadhar-payyavula/trace-critic-eval-baselines) @ `13c0546b64b9d237ef837fda4ede9f9debd014a7`). Δ is Trace Critic 26B minus the row, paired on the same traces (2,000-replicate source-stratified bootstrap, computed from unrounded scores; `p < 0.001` is the two-sided resolution floor at `B=2,000`). On all `512` traces, Trace Critic 26B stock vLLM scores `0.8610` pooled / `0.8092` macro / `0.1530` Brier. Thinking rows lead with the consistent **all-512** metric (imputing neutral `p=0.5` for traces that hit the `16,384`-token cap at greedy `T=0` before answering).

| Model & Mode | Valid `n` | Pooled AUROC *(all-512)* | 7-Dom Macro *(all-512)* | Brier (↓) *(all-512)* | Reasoning Toks *(all-512)* | Trace Critic 26B Δ Pooled (`p`) |
|---|---:|---:|---:|---:|---:|---|
| Base `gemma-4-26B-A4B-it` (vLLM logprobs) | `512/512` | `0.7130` | `0.6454` | `0.3047` | `0` | `+14.80pp` |
| `DeepSeek-V4-Pro-0813` (no-think `</think>` logprobs) | `512/512` | `0.7192` | `0.7111` | `0.2538` | `0` (`1.7s/tr`) | **`+14.18pp`** (`[+9.86, +18.44]`, `p < 0.001`) |
| `GLM-5.4` (no-think logprobs) | `512/512` | `0.7307` | `0.7181` | `0.2618` | `0` (`2.3s/tr`) | **`+13.03pp`** (`[+8.85, +17.01]`, `p < 0.001`) |
| `DeepSeek-V4.1-Flash-1017` (no-think logprobs) | `512/512` | `0.7765` | `0.7192` | `0.2754` | `0` (`1.3s/tr`) | **`+8.45pp`** (`[+5.01, +12.03]`, `p < 0.001`) |
| `DeepSeek-V4.1-Flash-1017` (thinking, 16k cap, `T=0`) | `473/512` *(39 hit cap)* | `0.7272` *(valid: `0.7361`)* | `0.7001` *(valid: `0.7068`)* | `0.2477` | `2.01M` (`38.4s/tr`) | **`+13.38pp`** (`[+9.01, +17.58]`, `p < 0.001`) |
| `GLM-5.3-Flash` (no-think `<think></think>` logprobs) | `512/512` | `0.7910` | `0.7462` | `0.2015` | `0` (`1.3s/tr`) | **`+7.01pp`** (`[+3.64, +10.55]`, `p < 0.001`) |
| `GLM-5.3-Flash` (thinking `high`, 16k cap, `T=0`) | `506/512` *(6 hit cap)* | `0.7348` *(valid: `0.7348`)* | `0.7138` *(valid: `0.7138`)* | `0.2228` | `325.1k` (`7.5s/tr`) | **`+12.62pp`** (`[+8.37, +16.65]`, `p < 0.001`) |
| `gpt-6.3-astra` (OpenAI, `low`, JSON prob, `T=1`) | `512/512` | `0.8202` | `0.8032` | `0.2053` | `1.0k` (`2.4s/tr`) | **`+4.09pp`** (`[+0.58, +7.43]`, `p=0.023`) |
| `gpt-6.3-astra` (OpenAI, `xhigh`, JSON prob, `T=1`) | `512/512` | `0.8221` | `0.7978` | `0.2040` | `313.9k` (`15.2s/tr`) | **`+3.89pp`** (`[+0.36, +7.30]`, `p=0.035`) |
| **Trace Critic 26B (`v3-soup345`)** *(1-pass LoRA)* | **`512/512`** | **`0.8610`** | **`0.8092`** | **`0.1530`** | **`0`** (`6.4k tok/s`) | — *(3-rep HF: `0.8617 ± 0.0061`)* |

- **vs Base, Open-Weight & Proprietary Frontier APIs:** Without thinking, both Nebius Flash models beat untuned Base 26B (`+6.35pp` DeepSeek-V4.1-Flash `p=0.001`, `+7.79pp` GLM-5.3-Flash `p < 0.001`), while both open flagship models (`DeepSeek-V4-Pro-0813` `+0.62pp` `p=0.74`, `GLM-5.4` `+1.77pp` `p=0.30`) and both thinking Flash runs (`p=0.77` / `p=0.50` on valid rows) are statistically tied with Base 26B on pooled AUROC (though flagships lift 7-dom macro by `+6.6pp` to `+7.3pp`). OpenAI's proprietary flagship `gpt-6.3-astra` (default `T=1`, `512/512`, `0` cap hits; `logprobs`, `reasoning_effort=none`, and `T=0` are unsupported by the API) is the strongest external baseline at `0.8202` pooled / `0.8032` macro (`low`, `86` distinct `p`) and `0.8221` pooled / `0.7978` macro (`xhigh`, `103` distinct `p`). Scaling `gpt-6.3-astra` from `low` to `xhigh` (`300×` more reasoning tokens, `1.0k → 313.9k`, `2.4s → 15.2s/tr`) yielded no significant lift (`+0.19pp` pooled `p=0.814`, `−0.54pp` macro `p=0.655`, `−0.0014` Brier `p=0.865`). **Trace Critic 26B still beats `gpt-6.3-astra` at both `low` (`+4.09pp`, `p=0.023`; Brier `−0.0523`, `p < 0.001`) and maximum `xhigh` (`+3.89pp`, `[+0.36, +7.30]`, `p=0.035`; Brier `−0.0510`, `25.0%` lower, `p < 0.001`), while tying on 7-domain macro (`0.8092` vs `0.7978` `xhigh`, `+1.14pp`, `p=0.654` — Trace Critic leads 4/7 domains: `safety` `+14.7pp`, `pybot` `+4.3pp`, `browser` `+2.7pp`, `ptb` `+1.6pp`; `gpt-6.3-astra xhigh` leads `desktop` `+7.0pp`, `swe` `+5.1pp`, `terminal` `+3.1pp`)**, and beats all six open-weight Nebius configurations by **`+7.01pp` to `+14.18pp`** pooled AUROC (all `p < 0.001`) while lowering uncalibrated zero-shot Brier error across all eight external runs by `0.049–0.122` (`24–44%`).
- **Valid-only subset note:** On the `473` traces where DeepSeek-V4.1-Flash thinking terminated, Trace Critic 26B scores `0.8744` vs `0.7361` (`+13.83pp`); on GLM-5.3-Flash thinking's `506` valid traces, Trace Critic 26B scores `0.8649` vs `0.7348` (`+13.01pp`).
- **Protocol & logprob notes:** On open Flash models, thinking mode (`mode=thinking-json`, greedy `T=0`) scored lower than one-token logprobs on all `512` traces (paired `−4.93pp` DeepSeek `p=0.019`, `−5.61pp` GLM `p=0.006`), uses a JSON-probability prompt with coarse verbalized `p` (`37` distinct `p` values on DeepSeek, `44` on GLM), and hit the `16,384`-token cap on `39/512` DeepSeek and `6/512` GLM traces (mostly `swe` and `terminal`). Top-20 `Yes`/`No` coverage in non-thinking logprob runs: `512/512` for `GLM-5.3-Flash` (`/v1/completions` closed `<think></think>`) and `DeepSeek-V4-Pro-0813` (`/v1/completions` closed `</think>`), `481/512` for `GLM-5.4` (`enable_thinking=False`), and `466/512` for `DeepSeek-V4.1-Flash-1017` (`enable_thinking=False`; missing option floored at `min_lp - 5`).

## How to reproduce

```bash
# 1. Judged rerun (1x RTX 6000 PRO, ~12.8 min per seed): paired base vs Trace Critic 26B
#    Default seed=42 reproduces 0.7104 -> 0.8598 (test512_v3.json) and live fresh.py n=256 ~0.698 (fresh_s3.json)
bash competition/eval.sh

# 1b. Exact 3-repeat mean reported above (0.6953 +/- 0.0164 -> 0.8617 +/- 0.0061)
for seed in 42 43 44; do
  SEED="$seed" OUT_DIR="/tmp/halo-eval-$seed" bash competition/eval.sh || break
done

# 2. Stock vLLM 0.32.0 strict-logprobs check (2x 48 GiB A6000; omit --tensor-parallel-size 2 on 1x >=80 GiB GPU) + 60-task general check (add --device-map auto on 2x A6000; measured on 1x RTX 6000 PRO)
python3 scripts/critic/eval_vllm_decision.py --model google/gemma-4-26B-A4B-it --strict-logprobs --tensor-parallel-size 2 \
  --adapter base --adapter ours=gangadhar-payyavula/trace-critic-26b@f93c67c2304b2addef5306a5345680d86c4f3faa \
  --split test512_v3=hf://gangadhar-payyavula/trace-critic-data@aae61b3ffcee5a8644879767ee858deab1eb1e20/eval/test512_v3.jsonl:512 \
  --out-dir /tmp/vllm-eval && \
python3 scripts/critic/general_check.py --model google/gemma-4-26B-A4B-it --device-map auto \
  --adapter gangadhar-payyavula/trace-critic-26b@f93c67c2304b2addef5306a5345680d86c4f3faa --out /tmp/general-check.json

# 3. Rebuild Trace Critic 26B from pinned Stage-2 parent (or full Stage-2 + Stage-3 chain without --from-parent)
bash scripts/critic/reproduce_champion_soup.sh --from-parent

# Optional: Frontier open Flash API baselines on exact same test512_v3 draw (requires NEBIUS_API_KEY)
python3 scripts/critic/eval_api_baseline.py --model deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  --raw-out /tmp/deepseek_raw.jsonl --oof-out /tmp/deepseek_oof.jsonl --out /tmp/deepseek_summary.json

# Optional: Halo + White Circle offline GRPO check (requires WHITECIRCLE_API_KEY & your White Circle policy IDs; not needed for eval.sh)
python3 scripts/critic/build_decision_offline_grpo.py hf://gangadhar-payyavula/trace-critic-data@aae61b3ffcee5a8644879767ee858deab1eb1e20/train/mix_RL.jsonl --out /tmp/offline_grpo_pairs --max-traces 72 --boxed && \
halo run score-offline-grpo configs/critic/whitecircle-offline-grpo-reward.yaml --input /tmp/offline_grpo_pairs/train.jsonl --output /tmp/offline_grpo_wc_scored.jsonl --answer_field answer && \
halo launch grpo/offline configs/critic/gemma4-26b-a4b-offline-grpo-wc.yaml
```

## Release artifacts & what it builds on

| Artifact | Link | Pinned revision |
|---|---|---|
| Adapter (`284 MiB` / `297.4 MB` LoRA) | [trace-critic-26b](https://huggingface.co/gangadhar-payyavula/trace-critic-26b) | `f93c67c2304b2addef5306a5345680d86c4f3faa` (`v3-soup345`) |
| Dataset (`472,404` rows, `13` splits, `9.86 GiB`) | [trace-critic-data](https://huggingface.co/datasets/gangadhar-payyavula/trace-critic-data) | `aae61b3ffcee5a8644879767ee858deab1eb1e20` *(eval pin; train pin `2ba0db90`; full 13 splits incl. Stage-1 on `main`)* |
| Redacted agent traces (`12,628` turns) | [trace-critic-trajectories](https://huggingface.co/datasets/gangadhar-payyavula/trace-critic-trajectories) | `dea88aa6484012158ae23824cb6a2bad977d72d2` |
| Zero-shot frontier API baselines (`16` raw/OOF JSONLs) | [trace-critic-eval-baselines](https://huggingface.co/datasets/gangadhar-payyavula/trace-critic-eval-baselines) | `13c0546b64b9d237ef837fda4ede9f9debd014a7` |

- **Data-generation & audit scripts:** `scripts/critic/data_pipeline/` (all entry scripts, helper modules, `taxonomy.yaml`, and `prompts/`), `scripts/critic/audit_dataset_contamination.py`, and `scripts/critic/prepare_hf_release.py`.
- **Models & rollouts:** `google/gemma-4-26B-A4B-it` (Apache-2.0), `google/gemma-4-E4B-it` (Apache-2.0), `google/gemma-4-31B-it` (Apache-2.0, dense comparison); 3 blind labeling teachers (**Meta** `Muse-Ember-1.1` on Nebius, **Tinker** `thinkingmachines/Inkling-2-Mini:peft:65536:free`, **Together** `Prism-ML/Ternary-Bonsai-27B`); execution-verified blind coding rollouts from **Meta** `Muse-Ember-1.1` (`muse-code-*`) and **Fireworks** `thinkingmachines/Inkling-2-Small` (`594B`-param MoE, `fireworks-i2s-*`).
- **23 permissive public datasets (OSI/CC, none dropped):** `nvidia/Open-SWE-Traces`, `AweAI-Team/Scale-SWE-Distilled-DeepSeek-v4-Pro-High-41k` (CC BY 4.0), `nvidia/Nemotron-Agentic-v1`, `nebius/SWE-rebench-openhands-trajectories`, `nebius/SWE-agent-trajectories`, `SWE-bench/SWE-smith-trajectories`, `ByteDance-Seed/Multi-SWE-bench`, `bigcode/bigcodebench` (Apache-2.0), `HuggingFaceSwarms/pybot-traces`, `aisa-group/PostTrainBench-Trajectories` (MIT), `open-thoughts/AgentTrove`, `yoonholee/terminalbench-trajectories`, `harborframework/terminal-bench-2-leaderboard`, `xz-Sean/cli_trajectory_analysis`, `AI45Research/ATBench`, `openguardrails/OpenGuardrails`, `nace-ai/osworld-judge-probe`, `xlangai/ubuntu_osworld_verified_trajs` (MIT), `mercor/ApexAgentsRecipe-TBench2_1-EvalTraces` (MIT), `thuml/webarena-world-model-cot` (MIT), `R2E-Gym/R2EGym-Verifier-Trajectories` (Apache-2.0), `SWE-Gym/OpenHands-Sampled-Trajectories` (Apache-2.0), `PreTrainBench/traces` (MIT).
- **2 public research datasets (no upstream SPDX tag; attribution + takedown notice):** `McGill-NLP/agent-reward-bench`, `togethercomputer/CoderForge-Preview-32B-SWE-Bench-Verified-Evaluation-trajectories`.

## Limits

- On `test512_v3` and `fresh_s3`, Trace Critic 26B is statistically tied with Stage-1 `w2a_svd_679`; gains over Stage-1 appear on `test512_v6` (`+1.01pp`), `fresh.py` (`+1.21pp`), and `test_stop1024` (`+0.24pp`).
- General capability fell `−3/60` vs base (`54/60` vs `57/60`: math `8→6`, tool use `10→9`), unchanged from Stage-1.
- `fresh.py` tests unseen SWE stops only (3 evaluation orders on one deterministic `256`-trace draw); other domains are checked on repo-disjoint held-out splits (`0` overlaps).
- Prefix budget is `6,144` tokens inside `8,192`; longer traces use evidence-last head+tail clipping.
- `28` `held=True` runs (`29` rows) in upstream PostTrainBench have unflagged integrity issues (`competition/ptb-rule9-audit.tsv`); upstream labels are left unchanged.

## Acknowledgment

- Rules read and accepted by: `@gangadhar-p`, 2026-12-01
