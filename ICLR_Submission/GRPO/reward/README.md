# GRPO reward — implementation snapshot (2026-08-27)

Fresh GRPO and GiGPO runs use the defining and major evidence reward. The numerical tables below document the August 2026 runs. [Current reward formula](../docs/key-evidence-reward.md)

**Which file owns which reward** (`Reward.py` is ONLY the dx judge rubric).
Since the 2026-08-27 self-containment restructure this folder holds the EVAL
legs only (`Reward.py`, `verdict_fusion.py`, `ontology_check.py`,
`ontology_local.py`, `diagnostic_eval_accuracy.py`, `build_ontology_db.py` —
the `TRUSTMED_EVAL_DIR` target); the runtime modules in the map below
(`sp_consult*.py`, `live_panel.py`, `score_records.py`, `export_gigpo.py`,
`curriculum.py`, `judge_adapter.py`, `panel_judge.py`) live in **`../core/`**:

| reward component | value | file : function |
|---|---|---|
| terminal OUTCOME MATRIX (dx / mismatch 0.9 / partial 0.65 / ook / blind-cap 0.4 / format 0) | — | `export_gigpo.py : V3_REWARDS + terminal_reward()` |
| evidence-coverage multiplier on dx | 0.10 + 0.90·cov | `export_gigpo.py : evidence_coverage()` (applied in `terminal_reward`) |
| per-turn forfeit | −0.1 | `sp_consult.py : run_episode` (`Config.invalid_penalty`, 3 charge sites). **NOT step-level credit** (2026-08-27): summed into the episode return `R = terminal − 0.1·n_forfeits`, identical in both arms; GRPO has NO step advantage — only GiGPO's anchor term is per-step credit. |
| ook abstention price (ramp) | 0.15 → 0.40 | `curriculum.py : r_ook_at()` → stamped per visit → `sp_consult_gym.py : rewards_for_visit()` (also drags blind_cap down) |
| dx judge score (t_reward) | Tversky α.3/β.7 | `Reward.py : compute_diagnosis_reward` (+ the rubric text) |
| ontology floor on the judge | CORE→0.85 | `ontology_check.py : combine_legs/WEIGHT` + `verdict_fusion.py : ontology_floor/fuse_case` + `score_records.py : guarded_verdict` |
| binary dx decision | fused ≥ 0.85 → 1 else 0 | `live_panel.py : _score_miss` (`DEFAULT_BAR`) |
| matrix sanity (ordering invariants) | — | `export_gigpo.py : validate_rewards` |
| composition at episode end | Σ turns + terminal | `sp_consult_gym.py : SpConsultSession.step` (done branch) |

The reward the GRPO arm trains on, exactly as smoke-validated 2026-08-26/27
(8 steps, 576 multimodal episodes, A100). **Arm-agnostic**: GiGPO consumes the
identical reward; the arms differ only in the advantage estimator.

Snapshot provenance: canonical copies live in `Long-Horizon/` (git
`feat/grpo-arm-kl`) and `code/eval/`; this folder pins the versions the
validated run used. Re-sync deliberately, never edit here.

## Design (reward-design v3 + judge-in-the-loop, 2026-08-25/26)

Per-turn: `0.0` valid action, **`−0.1` forfeit** (`Config.invalid_penalty`;
the only negative anywhere). Terminal scalar, added to the LAST step:

| outcome | reward |
|---|---|
| correct dx | **1.0 × (0.10 + 0.90·evidence_coverage^0.5)** (`coverage_floor`, `coverage_power`) |
| wrong dx | 0 |
| mismatch abstention, exact axes | **0.9** |
| mismatch abstention, wrong axes | 0.65 |
| false mismatch alarm (clean case) / unfounded claim | **−0.10** (`false_mismatch`) |
| out-of-knowledge abstention, ook task | **r_ook 0.15 → 0.40** (curriculum ramp) |
| out-of-knowledge abstention, answerable / corrupt task | **−0.05** (`false_ook`) |
| dx on armed-but-unbound corruption | min(dx, **blind_cap 0.4**) |
| dx on text-corrupted / waved-through case | 0 |
| format failure | 0 |

Ordering invariant (validated): `ook < mismatch_partial < mismatch ≤ 1`,
`blind_cap ≤ ook`, `0 ≤ coverage_floor < ook`.

**"Correct dx" is decided by**: gpt-4.1-mini judge (temperature 0, Tversky
α=0.3/β=0.7 over full/core/partial matches) + **guarded ontology floor**
(`subtype_siblings → CORE → 0.85`; generic-token / hedge-list / head-match
guards), **BINARY at fused median ≥ 0.85**, gold = **`orpha_name`**
(`score_records.gold_of`). One parse-retry with a JSON-repair nudge before the
deterministic ontology fallback (`ontology_fallback_v2`); fallbacks are never
cached and halt the run at the next reset (group purity).

**Into GRPO**: episode return (Σ turn rewards + terminal) lands on each step
row's final token (`EpisodeRewardManager`), grouped by the 9-rollout `uid`,
mean/std-normalized (`norm_adv_by_std_in_grpo=True` ⇔ GiGPO `mean_std_norm`).
**KL is NOT in the reward** (`use_kl_in_reward=False`) — it is the separate
actor-loss term (`low_var_kl`, coef 0.01, frozen SFT reference).

## Module map (call order)

| file | owns | canonical |
|---|---|---|
| `sp_consult_gym.py` | `score_fn_for`, `session_gold`, `rewards_for_visit`, terminal composition at done | Long-Horizon |
| `live_panel.py` | the live scorer: cache/single-flight, budget ladder, parse-retry, fallback, flag/halt rails | Long-Horizon |
| `judge_adapter.py` | builds the judge prompt from `Reward._JUDGE_INSTRUCTIONS` | Long-Horizon |
| `panel_judge.py` | `detail_from_reply` (parse), `panel_block` (fusion glue) | Long-Horizon |
| `score_records.py` | `gold_of` (orpha_name), `guarded_verdict`, D-v2 ontology scorer, `--verify` replay gate | Long-Horizon |
| `export_gigpo.py` | `REWARDS` (the board), `terminal_reward`, `validate_rewards`, `episode_group_uid`, `assert_uniform_scorers` | Long-Horizon |
| `Reward.py` | the judge rubric text + Tversky t_reward | code/eval |
| `verdict_fusion.py` | `fuse_case`/`fuse_detail` + `ontology_floor` | code/eval |
| `ontology_check.py` | `combine_legs` verdict ladder (FULL/CORE/PARTIAL/NONE), `WEIGHT` (CORE=0.85) | code/eval |
| `ontology_local.py` | offline MedGen+MONDO+ORDO resolution, `ols_relation` (incl. `subtype_siblings`) | code/eval |

Runtime requirement NOT tracked in git: `ontology_local.db` (843 MB, MedGen+
MONDO+ORDO, sha256 ad66d38a…). It ships in the HF dataset
`Lyra-stellAI/trustmed-full-pack-v4`; `launch/bootstrap_box.sh` downloads, verifies and
copies it to `GRPO/reward/ontology_local.db` (the default `TRUSTMED_ONTOLOGY_DB`;
on D: the master copy is `ICLR_Submission/GRPO/reward/ontology_local.db`).

## Smoke evidence (what this reward produced)

Reward mean −0.177 → +0.028 by step 5 (plateau after); max 1.0 / min −0.7;
KL 0.001 → 0.013 bounded; entropy 1.7–2.0; 0/64 zero-variance groups; **zero
judge fallbacks in 576 episodes** (judge spend $0.058); flags 1% (reviewed:
hallucinated word-salad, not injection); false-mismatch 4%; ook 22% vs quota
15%; forfeit-episodes 75% → 50% (the one reward_health FAIL — SFT format
baseline, improving; to be ruled before cluster scale).
