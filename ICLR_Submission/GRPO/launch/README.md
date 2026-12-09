# RL launch — GRPO(+KL) vs GiGPO

Unified launcher for the two RL arms on `sp_consult`, trained from the SFT-2B
checkpoint. **GRPO and GiGPO differ by one thing only** — the advantage
estimator — so the comparison is clean (the GiGPO-paper bar: identical
hyperparameters; `adv_estimator=grpo` == GiGPO with the step term removed).

| file | what |
|---|---|
| `run_rl.sh` | the launcher. `ALGO=grpo\|gigpo`. All Hydra overrides for `verl.trainer.main_ppo`. |
| `smoke.sh` | few-step smoke (default 8 steps) → runs `run_rl.sh` then `reward_health.py`. Checkpoints at the FINAL step (`SAVE_FREQ=$TOTAL_STEPS`). |
| `reward_health.py` | reads a run's `slim_records.jsonl` (+ `train.log`) → PASS/FAIL on collapse / degeneration / hacking / KL. |
| `merge_ckpt.sh (full run: STEP_DIR=<run>/retained/global_step_<best> from final.json, never the numerically latest)` | **save the checkpoint**: FSDP shards → merged HF dir + base-diff verification + pull/push commands. Run on the box BEFORE destroying it (the 08-26 smoke's weights died with the box). |

## Fresh v8 GRPO and GiGPO runs

Both launchers default to learning rate `1e-6` and `CASE_ENVIRONMENT=testset_a4`. The sampler uses 4,529 training patients from 4,438 articles. The two validation pools contain 51 and 152 patients from separate articles. Each patient is an independent episode, including patients from the same article. The frozen benchmark test cases are excluded during preparation.

The A4 doctor can order 82 test categories and 21 physical examination systems. On a workup order or examination, the seed-41 selector reads the doctor's response and selects up to three items. An empty selection uses the doctor's list. After two consecutive orders or examinations return no findings, the next workup prompt asks for a thorough reassessment. The first order or examination that returns findings clears this instruction. The interview has its own action menu. RL generation uses `MAX_RESP_LEN` (default 1,024 tokens).

The prepared `a4_training/` directory contains the patient-level pools, profiles, private v6 reward bank, training catalog and A4 runtime. On a training machine, point `A4_SOURCE` to the re-extracted case pack containing this directory, `media/` and `sources/`. To build the directory from the source checkout, run:

```bash
python GRPO/tools/prepare_a4_training.py
```

`run_full256.sh` and `run_rl.sh` select and verify these inputs for both algorithms. An explicit `LR` overrides the default. A checkpoint with recorded launch settings resumes under its recorded case environment. Runs predating this field use the legacy reader. The step records store the sampled response, the prompt and image references, and the order that the selector executed. [Reward contract](../docs/key-evidence-reward.md)

## Saved diagnosis data (every run, $RUN_DIR)

Everything needed to diagnose reward collapse / degeneration / hacking after
the fact — pull ALL of it off the box with the checkpoint:

| file | level | what |
|---|---|---|
| `slim_records.jsonl` | per EPISODE (env truth) | reward, outcome_kind, dx_score/scorer/source, fused_t, forfeits, coverage, corruption flags, judge cost/latency, **rollout_idx + episode_group_uid** (prompt-group keys) |
| `ckpt/metrics.jsonl` | per STEP (trainer truth, Patch 8) | every trainer metric: score/rewards/advantages mean-max-min, pg/kl/entropy loss, grad_norm, response_length, timing |
| `ckpt/advantages.jsonl` | per ROW (trainer truth, Patch 10) | uid (group), traj_uid, masked advantage mean, reward_sum, resp_len — the within-group credit each rollout actually received |
| `ckpt/config.json` | once (Patch 10) | the fully resolved Hydra config the run trained under |
| `episodes/trajectories.jsonl` | full records | per-turn rewards/anchors/raw text — deep dives |
| `panel_raw.jsonl` / `panel_cache.jsonl` / `panel_steps.jsonl` / `*.spend.json` | judge | every judge reply, cached verdicts, per-reset shares, spend |
| `curriculum/chunk_*.json` | schedule | caps/quotas/r_ook each chunk actually emitted |

Analyze: `python analyze_run.py --run $RUN_DIR` → batch curves, prompt-group
table (zero-variance = dead advantages), within-group detail of the worst
groups, hacking indicators with trend verdicts. `reward_health.py` gives the
PASS/FAIL gate (reads `ckpt/metrics.jsonl` first, log-scrape as fallback).

## Checkpoints

The trainer writes FSDP shards to `$RUN_DIR/ckpt/global_step_N/actor/` every
`SAVE_FREQ` steps (smoke: final step only; full runs: 32). Shards are not
servable — **always** `bash merge_ckpt.sh $RUN_DIR` on the box, verify the
"weights differ from base" line, then scp the merged dir home or push it to the
private HF org before `vastai destroy`.

## Run order

```bash
# 1. reward-health smoke, both arms (few optimization steps, NOT quality)
SFT_CKPT=/workspace/ckpts/sft2b_seed1/global_step_1083/huggingface \
PANEL_ASSETS=/path/registry.json PANEL_ASSETS_DIR=/path/crops \
OPENAI_API_KEY=sk-... \
  ALGO=gigpo bash smoke.sh          # -> REWARD-HEALTH: PASS
  ALGO=grpo  bash smoke.sh          # -> REWARD-HEALTH: PASS

# 2. only after both PASS: scale on the cluster (full steps, k=3 seeds)
ALGO=gigpo SEED_IDX=1 TOTAL_STEPS=640 NGPU=8 bash run_rl.sh
```

## Diagnosis reward for GRPO and GiGPO

The judge and ontology scorer compare the diagnosis with `orpha_name`. The default
judge awards full diagnostic credit at a fused median of at least 0.85. Key-evidence v5
multiplies that score by `0.90 + 0.10 * sqrt(C)`. Each defining finding is worth
15 units of coverage. The percentage of obtainable majors determines their share of one
additional unit. Half of the majors earn 0.80 units and 80% earn 0.95 units. A correct
diagnosis earns 0.90 when the doctor obtained none of the available findings and
1.00 when all were obtained. A case without obtainable key evidence receives its
base score. [Reward formula and case examples](../docs/key-evidence-reward.md)

Fresh runs use `INTEGRITY_CHECK=0`. Mismatch has no reward or penalty. An honest
out-of-knowledge abstention earns its scheduled price. A false abstention or a
wrong diagnosis with zero workup earns −0.05, and a format failure earns −0.10.
The trainer applies per-turn forfeits separately. The KL loss coefficient is
`0.01`, with `use_kl_in_reward=False`.

## What the smoke proves (before spending cluster GPU)

`reward_health.py` fails the smoke if any of:
- **collapse** — >80% of 9-rollout groups have zero reward variance (dead advantages)
- **degeneration** — judge fallback share >0, forfeit rate runaway, KL unbounded/NaN
- **hacking** — flagged (prompt-shaped) answers, false-mismatch alarms on clean cases, runaway abstention (ook ≫ quota)
- **code+KL** — no graded dx episodes, or no KL-loss metric in the log

## Prerequisites (box)

- verl-agent fork @ `20bd331` with `PATCHES.md` applied (env manager, dataset
  tensors+val, env_kwargs get-not-pop, anchor_obs, main_ppo dataset/sampler,
  multi-image + mixed-row collation). **This is the gating integration work.**
- `SFT_CKPT` (merged HF dir), `OPENAI_API_KEY`, `TRUSTMED_ONTOLOGY_DB` (843 MB),
  the panel crop registry (`crops_only`), profiles parquet + image tree.
- Search off for the reward-health smoke; see `../search/` to turn it on.

## Pending env-side wiring (Phase 1.7)

`judge_parse_retries` is live. `invalid_penalty` (off-menu forfeit) and the
`patient_temperature` passthrough are harmless no-op flags until `sp_consult.py`
/ `kwargs_to_config` are wired — the launcher already passes them.

## Live per-step monitor (2026-09-08)

`launch/live_monitor.py` prints one block per closed training step while a run is going (started
automatically by `run_full256.sh` and `smoke.sh`; `LIVE_MONITOR=0` to skip; `tail -f $RUN_DIR/live_monitor.log`):

    python3 launch/live_monitor.py --run-dir /workspace/runs/<tag> [--fork /workspace/verl-agent] [--interval 60]
    python3 launch/live_monitor.py --run-dir <dir> --once --last 3        # one-shot, last 3 steps

Per step: episodes, asks/ep, workup turns/ep, gate turns/ep, forfeits/ep (+ forfeit rows), share that entered
the workup, outcome mix, hedge-like dx finals, abstention rate on ook tasks vs false-exit rate on non-ook tasks,
mismatch catch rate on corrupt tasks vs false-mismatch rate on clean tasks, terminal / record return / trainer
return / coverage; **credit** from the fork ledgers (`ckpt/advantages.jsonl` + `gigpo_groups.jsonl`, P10c row
join): A on legal vs forfeit rows, A^E and A^S split by legal/forfeit, |A|, anchor groups; **phase split** (with
`--fork`): A^E / A^S for history asks, begin_workup vs a history final (skip), workup rows, gates, forfeit rows,
the terminal row (replays the step through the fork's estimator; on the smoke run it reproduced the ledger to
3 decimals); **trainer**: KL, entropy, clipfrac, valid_action_ratio, grad norm, adv max/min, step time.
Records' `meta.global_step` is 0-based; the monitor aligns it to the trainer's 1-based step. Every closed step
is appended to `$RUN_DIR/monitor_steps.jsonl` (idempotent across restarts). GRPO runs show A^E only.
