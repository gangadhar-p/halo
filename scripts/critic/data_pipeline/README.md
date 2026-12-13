# Trace Critic Data-Generation & Verification Pipeline

All scripts used to generate, enrich, filter, audit, and package `gangadhar-payyavula/trace-critic-data` (`13` splits across `24` public upstream sources, `0` dropped, `0` eval leaks):

| Stage | Script / Asset | Purpose |
|---|---|---|
| Taxonomy & prompts | `taxonomy.yaml`, `prompts/{teacher,critic,agent}.md` | 4-part / 15-facet / 175-offered-leaf behavioral taxonomy and blind multi-teacher rubric prompts |
| Teacher labeling | `stage1_teacher_labeling.py`, `factory_teacher_runner.py` | Blind multi-teacher labeling (`Muse-Ember-1.1` on Nebius, `Inkling-2-Mini` on Tinker, `Ternary-Bonsai-27B` on Together, plus `Inkling-2-Small` on Fireworks for blind coding rollouts) |
| Guardrails enrichment | `enrich_whitecircle.py` | Domain-routed White Circle Guardrails policy enrichment (zero outcome-truth mutation) |
| Stage-1 training set | `build_stage1_v85.py` | Builds Stage-1 `train/decision-v8.5-f8.jsonl` (`61,473` rows, clipped domain priors, `10,148` White Circle matched rows) |
| Stage-2 / Stage-3 / RL splits | `build_v12_manifests.py`, `build_mix_unseen_v2.py`, `build_mix_unseen_v3_bal.py`, `build_mix_rl.py` | Builds `mix_A`, `mix_B`, `mix_unseen_w2a` (`15,200`), `mix_unseen_w2a_v2` (`42,023`), Stage-3 `mix_unseen_w2a_v3_bal` (`32,000`, `desktop yes_rate=0.38`), and `mix_RL` (`3,100`) |
| Leak & contamination audit | `../audit_dataset_contamination.py` | 4-key zero-overlap proof (`trace_id`, `instance_id`, `prefix_sha256`, `prompt_head512`) + planted-leak self-test (`3/3` TP, `0/1` FP) + 100-row random audit |
| Hugging Face release packager | `../prepare_hf_release.py` | License-policy filtering (`--license-policy full-public --fail-on-forbidden` or `--license-policy annotation-only`), metadata cards, and upload staging |
