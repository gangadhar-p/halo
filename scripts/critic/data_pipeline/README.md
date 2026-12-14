# Trace Critic Data-Generation & Verification Pipeline

All scripts and shared helpers used to generate, enrich, filter, audit, and package `gangadhar-payyavula/trace-critic-data` (`13` splits across `25` public upstream sources, `0` dropped, `0` eval leaks):

| Stage | Script / Asset | Purpose |
|---|---|---|
| Taxonomy & prompts | `taxonomy.yaml`, `prompts/{teacher,critic,agent}.md` | `v1.4.3` 4-facet / 32-group / 175-offered-leaf behavioral taxonomy (`249` decision heads) and blind multi-teacher rubric prompts |
| Shared pipeline helpers | `appdata.py`, `export.py`, `fold.py`, `items.py`, `jev_pack.py`, `pybot.py`, `r2.py`, `sft.py`, `sources.py` | Environment-configured path resolution, canonical trace folding, PyBot parser, multi-teacher consensus packing, and S3/R2 mirroring (reuses `../judge.py`, `../rules.py`, `../taxonomy.py`, `../build.py`, `../convert.py`) |
| Teacher labeling | `stage1_teacher_labeling.py`, `factory_teacher_runner.py` | Blind 3-teacher labeling (`Muse-Ember-1.1` on Nebius, `Inkling-2-Mini` on Tinker, `Ternary-Bonsai-27B` on Together) over public upstream traces plus execution-verified blind coding rollouts (`muse-code-*` from Meta `Muse-Ember-1.1` and `fireworks-i2s-*` from Fireworks `Inkling-2-Small` 594B-param MoE) |
| Guardrails enrichment | `enrich_whitecircle.py` | Domain-routed White Circle Guardrails policy enrichment (zero outcome-truth mutation) |
| Stage-1 training set | `build_stage1_v85.py` | Builds Stage-1 `train/decision-v8.5-f8.jsonl` (`61,473` rows, clipped domain priors, `10,148` White Circle matched rows) |
| Stage-2 / Stage-3 / RL splits | `build_v12_manifests.py`, `build_mix_unseen_v2.py`, `build_mix_unseen_v3_bal.py`, `build_mix_rl.py` | `build_v12_manifests.py` builds `mix_A` (`72,000`), `mix_B` (`72,000`), `mix_unseen_w2a` (`15,200` with PTB), and the released `mix_RL` (`3,100`); `build_mix_unseen_v2.py` builds `mix_unseen_w2a_v2` (`42,023`); `build_mix_unseen_v3_bal.py` builds Stage-3 `mix_unseen_w2a_v3_bal` (`32,000`, `desktop yes_rate=0.38`); `build_mix_rl.py` builds the experimental `16,000`-row `mix_RL_v2` pool |
| Leak & contamination audit | `../audit_dataset_contamination.py` | Multi-key zero-overlap verification (`trace_id`, normalized `run_key`, `repo`, `task`/`instance_id`, `prefix_sha256`, `prompt_head512`) + planted-leak self-test (`4/4` TP, `0/1` FP) + full split & 100-row random schema audit (exits non-zero on any leak or schema error) |
| Hugging Face release packager | `../prepare_hf_release.py` | License-policy filtering (`--license-policy full-public --fail-on-forbidden` or `--license-policy annotation-only`), strict 13-split missing-file checks, metadata cards, and upload staging |

## Running Locally

All entry scripts import cleanly without private infrastructure (`HALO_DATA_ROOT` defaults to `.`, and split builders read `STAGE_DIR`, `V85_TRAIN`, `V12_SRC`, and `OUT_DIR` environment variables; note that re-harvesting raw upstream archives from scratch via `sources.py` requires the optional upstream dataset downloaders, whereas all 13 curated splits can be audited, remixed, and retrained directly from `gangadhar-payyavula/trace-critic-data`):

```bash
python3 -c "import sys; sys.path[:0]=['scripts/critic','scripts/critic/data_pipeline']; import build_stage1_v85, enrich_whitecircle, factory_teacher_runner, stage1_teacher_labeling, build_v12_manifests, build_mix_unseen_v2, build_mix_unseen_v3_bal, build_mix_rl; print('OK')"
```
