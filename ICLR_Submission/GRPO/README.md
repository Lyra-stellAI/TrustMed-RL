# GRPO — self-contained training arm (hand-off package)

The complete GRPO(+KL) RL arm for TrustMed: **everything needed to run lives in
this folder** except four external mounts (below). GRPO and GiGPO share one
launcher, one env, one reward — `ALGO=grpo|gigpo` flips only the advantage
estimator (GRPO = episode-level group advantage; no step credit). Smoke-validated 2026-08-26/27 on an A100 (8 steps, 576 multimodal
episodes: reward −0.18→+0.03, KL 0.001→0.013 bounded, reward-health 7/8 PASS).

## Layout

```
GRPO/
├── core/                  # the FULL runtime (Long-Horizon shape — sys.path shims work as-is)
│   ├── sp_consult.py            # 54-turn consult env (reward charge sites incl. forfeit)
│   ├── sp_consult_gym.py        # reset/step facade; terminal composition
│   ├── live_panel.py            # judge-in-the-loop dx scorer (binary @0.85, parse-retry)
│   ├── judge_adapter.py / panel_judge.py / score_records.py
│   ├── export_gigpo.py          # V3 reward matrix + terminal_reward + export
│   ├── export_sft.py / curriculum.py / analyze_ab.py / prompts_*.py
│   ├── osce_taxonomy/           # lexicons + ontology_map the env imports
│   ├── tools/                   # gigpo_sim.py (advantage reference), rollout_probe.py
│   ├── tests/                   # portable no-network suites (run from core/)
│   └── verl_integration/        # fork patches: patch_fork.py, setup_rl_box.sh,
│                                #   env_package/ (envs+manager), curriculum_sampler, schedulers
├── reward/                # eval legs = TRUSTMED_EVAL_DIR target: Reward.py (judge rubric),
│                          #   verdict_fusion, ontology_check, ontology_local,
│                          #   diagnostic_eval_accuracy, build_ontology_db + reward README
├── launch/                # run_rl.sh (ALGO switch), smoke.sh, reward_health.py,
│                          #   analyze_run.py, merge_ckpt.sh
└── data/                  # schedules (search ALWAYS on), v4 pools (tasks_*_v4.jsonl: serving rule v2
                           #   2026-08-30 plan section 9 -- rows carry records_expected AND victims_expected),
                           #   donors_v3.jsonl (train) + donors_val_v3.jsonl (held-out val donors,
                           #   case-disjoint; victim-eligible rows only), pack_manifest.json, profiles.parquet,
                           #   panel_assets.parquet (pack: crop + single_plate + composite_plate; composites
                           #   are SERVED evidence, never victims/donors); _archive/ = v2 + v3
```

## External mounts (the only things not inside)

| what | where to put it | why not in git |
|---|---|---|
| `ontology_local.db` (843 MB, sha256 ad66d38a…) | `GRPO/reward/` (or `TRUSTMED_ONTOLOGY_DB`) | HF dataset `Lyra-stellAI/trustmed-full-pack-v4`; `launch/bootstrap_box.sh` pulls + verifies it (rebuild: `reward/build_ontology_db.py`) |
| RareArena figure tree | `IMAGES_DIR` | `full_images_v4.tar` (3.28 GB, 38,841 files = every serve row of the full256/canary pools + donor bank) from the same HF pack; the bootstrap extracts it to `/workspace/images` |
| panel crop tree | `PANEL_ASSETS_DIR` (registry parquet already in `data/`) | same extracted tree (`PANEL_ASSETS_DIR=IMAGES_DIR`) |
| medical search corpus | `search/pull_prebuilt.sh` (HF `Lyra-stellAI/trustmed-medical-retrieval-2026-07` + `trustmed-local-corpus-2026-07`) | 65–100 GB; **search is mandatory — never off** |
| secrets | `OPENAI_API_KEY` (judge+patient); HF token for the SFT model `Lyra-stellAI/TrustMed-Qwen3-VL-2B-SFT-seed1` | secrets |

## Run (box: A100 80GB, image pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime; vastai WITHOUT --direct)

```bash
bash core/verl_integration/setup_rl_box.sh      # fork@20bd331 + deps + patches + suites
# search corpus (MANDATORY, shipped in search/): pull -> serve -> probe must PASS
# FAST PATH -- the full PREBUILT corpus, no index rebuild (~15 min on a 9 Gbps box):
#   pubmed+wikipedia from public HF, statpearls+textbooks from private HF (HF_TOKEN read); md5-verified vs the Drive tar.
HF_TOKEN=hf_... SOURCES=pubmed,statpearls,textbooks bash search/pull_prebuilt.sh   # -> /workspace/corpus/local_corpus
MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus SOURCES=pubmed_local,statpearls_local,textbooks_local bash search/serve_search.sh &
#   ...or, to BUILD a corpus from raw sources instead: CORPUS=textbooks SOURCE=hf bash search/stage_corpus.sh
#   ...or, for smokes only, borrow the always-on store: source <(bash search/use_store.sh)  -> SEARCH_URL
python3 search/smoke_search.py
# smoke (8 steps, search ramp 1/2/3/3, checkpoints at the final step)
export RUN_DIR=/workspace/runs/smoke_grpo_seed1        # set it HERE so the post-run commands see it
SFT_CKPT=/workspace/ckpts/sft2b IMAGES_DIR=... PANEL_ASSETS_DIR=... \
OPENAI_API_KEY=... ALGO=grpo bash launch/smoke.sh
# save EVERYTHING before destroying the box
bash launch/merge_ckpt.sh "$RUN_DIR"            # shards -> HF + base-diff check
python3 launch/analyze_run.py --run "$RUN_DIR"  # group/within-group/batch diagnosis
```

## Validate the package locally (no GPU)

```bash
python -m compileall -q core
cd core
export SP_CONSULT_HOME=$PWD TRUSTMED_EVAL_DIR=$PWD/../reward TRUSTMED_ONTOLOGY_DB=<db>
python tests/test_live_panel.py
python tests/test_gigpo_wiring.py
python tools/rollout_probe.py --pmcid PMC555544 --group 4 --out /tmp/probe.json
```

## Saved diagnosis data + reward design

See `launch/README.md` (per-run data contract: slim records with group keys,
ckpt/metrics.jsonl, ckpt/advantages.jsonl, config.json) and `reward/README.md`
(component→file ownership map; per-turn forfeit is episode-sum, NOT step
credit). The upstream GRPO math is `langfengQ/verl-agent@20bd331`
(`compute_grpo_outcome_advantage`), reproduced onto a fresh clone by
`core/verl_integration/patch_fork.py`.

### Disease-specific diagnostic evidence reward

New GiGPO and GRPO runs use key-evidence reward v6 with `data/key_evidence_rl_train.jsonl`. The submitted diagnosis earns `S * ((1 - rho) + rho * C)` with `KEY_EVIDENCE_RHO=0.10` by default. When both evidence tiers are obtainable, defining coverage has 75% weight and the square root of major coverage has 25% weight. A single obtainable tier gets full weight. Cases without obtainable evidence receive the base diagnosis score $S$. The patient map shipped with the bank identifies the indexed patient in archived multi-patient papers. [Formula and worked examples](docs/key-evidence-reward.md)

For the optional required-test experiment, set `REQUIRED_TEST_RUBRICS` to an absolute path to a JSONL pathway bank accessible to every worker. `MISSING_TEST_PENALTY=0.25` is its initial coefficient. The run records the bank's SHA-256. An explicitly empty `REQUIRED_TEST_RUBRICS` selects the historical image-report objective.

The small [pilot bank](launch/configs/required_tests_pilot.jsonl) contains source-linked engineering examples from the training split. A full-cohort experiment requires independent clinical review and coverage reporting on both training and held-out cases.

Each row contains `pmcid`, the exact `gold` label used by the diagnosis scorer, a `source` for the diagnostic criteria, and `pathways`. Each pathway lists required groups. Each group lists interchangeable, exact record names in the case profile. For example, `[[["A", "A-equivalent"], ["B"]], [["C"]]]` means either A plus B, or C alone, suffices. Case annotations should account for the presentation, tests already documented at entry, and acceptable alternative approaches. Include only tests that this encounter still needs. Use an empty pathway list for an explicitly clinical diagnosis with no required test. The rubric stays on the scoring side of the environment.

For each pathway with at least one identifiable chart result per required group, count groups whose results the policy actually received. The clean answer-task terminal reward is the ordinary outcome reward minus `MISSING_TEST_PENALTY ? min(missing_groups / required_groups)` across these pathways. A textual result or a released written interpretation can satisfy a group. An image pending interpretation, a missing chart result, and repeated retrieval cannot increase the score. If all pathways are unassessable or the case lacks a rubric, the auxiliary term is skipped, the outcome reward still applies, and the measurement status records why. Corruption and out-of-knowledge tasks retain their existing outcome rules. Report rubric coverage separately for each split.

For the optional action-level ablation set `LOCAL_REDUNDANT_ORDERS=1 PEN_LOCAL=1 FORFEIT_PENALTY=-0.01`. The trainer uses its existing per-action penalty coefficient once for a fully repeated diagnostic order. If a rubric explicitly sets `stop_after_confirmation` to true, a further diagnostic-only order after a sufficient pathway has already been observed also qualifies on clean answer tasks. Use this annotation only if further tests serve no remaining diagnostic requirement in this encounter. A first unavailable request before confirmation is neutral. A mixed order containing a new test is exempt from the repeat-only rule. The model can continue working and the observations retain their usual wording.

For an efficiency comparison, train the published objective, the required-test objective, and the required-test objective with the local penalty on matched cases, initialization, seeds, training budget and action menus. Report all-case diagnosis accuracy, omitted required groups on assessable cases, total and unavailable items per episode, repeated and post-confirmation orders, and budget exhaustion. For an outcome-only control, set the missing-test coefficient to zero with the same bank and the local penalty off. Compare accuracy at matched test-item budgets and pair uncertainty estimates by case across runs. For order-reason counts, a full repeat takes precedence over an order after confirmation. Diagnose a rise in immediate guessing by checking zero-workup diagnoses and accuracy on cases that require several groups.
