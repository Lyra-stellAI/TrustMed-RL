# verl-agent fork patches — sp_consult GiGPO × ScalingInter × dynamic sampler

Target: langfengQ/verl-agent @ master (vendored verl 0.3.1.dev — v0.8.x
semantics do NOT apply). Every anchor below was verified against the repo on
2026-08-16. New files come from this staging dir; the five in-fork edits are
listed with their exact anchors. Group size **9** (`env.rollout.n=9`), k=3
pipeline seeds.

## New files (copy from this dir into the clone)

| from | to |
|---|---|
| `env_package/sp_consult/` | `agent_system/environments/env_package/sp_consult/` |
| `schedulers.py`, `curriculum_sampler.py` | `agent_system/curriculum/` (new pkg; add `__init__.py`) |

Both import `Long-Horizon/` modules (`sp_consult`, `sp_consult_gym`,
`curriculum`) by path — set `SP_CONSULT_HOME` or keep the `sys.path` shims
(they resolve relative to this staging dir; adjust after copying).

## Patch 1 — env registration: `agent_system/environments/env_manager.py`

`make_envs(config)` gains a branch (mirror the `search` branch — the pattern
whose task identity flows batch row → env_kwargs → reset; alfworld-style
internal task sampling would bypass the curriculum):

```python
elif config.env.env_name == "sp_consult":
    from agent_system.environments.env_package.sp_consult import (
        build_sp_consult_envs, sp_consult_projection)
    _envs = build_sp_consult_envs(
        seed=config.env.seed, env_num=config.data.train_batch_size,
        group_n=config.env.rollout.n, is_train=True,
        env_config=config.env.sp_consult)
    _val_envs = build_sp_consult_envs(
        seed=config.env.seed + 1, env_num=config.data.val_batch_size,
        group_n=1, is_train=False, env_config=config.env.sp_consult)
    envs = SpConsultEnvironmentManager(_envs, sp_consult_projection, config)
    val_envs = SpConsultEnvironmentManager(_val_envs, sp_consult_projection,
                                           config)
```

`SpConsultEnvironmentManager(EnvironmentManagerBase)`: `reset(kwargs)` must
REPEAT each task row's env_kwargs `env.rollout.n` times **in the same
interleaved order the collector repeats gen_batch** (uid grouping is "one
uuid per consecutive rollout.n rows") and pass the flat list to
`self.envs.reset(kwargs=...)`; `step` passes texts through; expose
`success_evaluator` by delegating to the env object (it reads the last
step's `info['won']`, stock-shape return `{"success_rate": ...}`).

Config block (`ppo_trainer.yaml` or CLI): `env.sp_consult.{profiles,
out_dir, records_out, patient_model, patient_base_url, search_url,
gate_bank_dir, images_dir, post_baseline, panel_assets, panel_assets_dir}`.
`post_baseline` (2026-08-17 grid) and the panel overlay are run-family
serving constants: budgets record them per episode, replay/QC follow.

## Patch 2 — scheduler + loop guard: `verl/trainer/ppo/ray_trainer.py` + `agent_system/multi_turn_rollout/rollout_loop.py`

AgentGym-RL's consult points (their `rounds_ctrl`), our stateless scheduler:

- `_create_dataloader` (after `total_training_steps` resolves):
  `self.phase_scheduler = PhaseScheduler(config.curriculum.schedule, self.total_training_steps)`
- top of the `for batch_dict in self.train_dataloader:` loop in `fit()`,
  after `gen_batch = batch.pop(...)`:
  ```python
  caps = self.phase_scheduler.caps_at(self.global_steps)
  gen_batch.meta_info["phase_caps"] = caps
  gen_batch.meta_info["max_policy_calls"] = \
      self.phase_scheduler.loop_guard(self.global_steps)
  gen_batch.meta_info["global_steps"] = self.global_steps
  metrics["train/phase"] = caps["phase"]
  metrics["train/max_workup_turns"] = caps["max_workup_turns"]
  ```
- `_load_checkpoint`, after `self.global_steps = int(...folder name...)`:
  nothing — the scheduler is a pure function of the step (AgentGym's
  `set_global_steps` re-sync, for free).
- `rollout_loop.py` `vanilla_multi_turn_loop`: the single
  `for _step in range(self.config.env.max_steps):` becomes
  ```python
  max_steps = gen_batch.meta_info.get("max_policy_calls",
                                      self.config.env.max_steps)
  for _step in range(max_steps):
  ```
  Validation keeps `config.env.max_steps` (full budget — eval always runs at
  P4 caps).

Note: per-episode CAPS travel in `env_kwargs` (the env builds its own
Config); the meta_info guard only bounds the collector's policy-call loop —
env `must_end` always fires first.

2026-09-07 (chunked image delivery, plan section 1.4): one workup action may
now produce up to `MAX_BATCHES_PER_ORDER` gate turns (a later batch of the
same order is its own gate turn, no doctor action between). `loop_guard`
reads that env var (launcher export; default 1 = legacy) and returns
`max_asks + 1 + (1 + b) * max_workup_turns + 2`; `env.max_steps` is derived
in run_rl.sh from the schedule's largest caps with the same formula (legacy
54, chunked x3 94). No further trainer edit.

## Patch 3 — env_kwargs destructive-pop fix: `rollout_loop.py` (REQUIRED)

`vanilla_multi_turn_loop` does
`envs.reset(kwargs=gen_batch.non_tensor_batch.pop('env_kwargs', None))` —
destructive, so `dynamic_multi_turn_loop`'s regeneration retries reset with
`None`. **Blocker for `filter_groups` + sp_consult.** Change to get-then-
reuse:

```python
env_kwargs = gen_batch.non_tensor_batch.get('env_kwargs', None)
obs, infos = envs.reset(kwargs=env_kwargs)
```

(the dynamic loop re-rolls the SAME gen_batch, so the same kwargs apply; pop
only after the last try if memory matters).

## Patch 4 — anchor_obs + records already env-side

`core_gigpo.compute_gigpo_outcome_advantage` clusters step groups by
EXACT-MATCH `to_hashable(obs)` of `anchor_obs` within the uid group. The env
package returns `info["anchor_obs"]` = sp_consult's semantic `anchor_key`
(sampled patient wording never collides as raw text — without this GiGPO
silently degrades to GRPO). Wire the collector's `preprocess_single_sample`
to take `anchor_obs` from the step's info for this env (the search env takes
it from observations). Slim mastery records are appended by the env package
itself (`records_out`) pre-filter — no collector dump needed; keep
`filter_groups` regeneration counting in mind when reading them (every try
is real evidence).

## Patch 5 — dataset/sampler wiring: `verl/trainer/main_ppo.py` + config

```python
from agent_system.curriculum.curriculum_sampler import (
    CurriculumPlan, SpConsultRLDataset, CurriculumSequentialSampler)
plan = CurriculumPlan(pool_path=config.curriculum.pool,
                      schedule_path=config.curriculum.schedule,
                      records_path=config.env.sp_consult.records_out,
                      state_dir=config.curriculum.state_dir,
                      seed=config.curriculum.seed,
                      total_steps=config.trainer.total_training_steps)
if resuming:                       # folder-name step, before trainer init
    plan.resync_to(resumed_global_step)
train_dataset = SpConsultRLDataset(plan)
train_sampler = CurriculumSequentialSampler(
    plan, start_row=resumed_global_step * plan.per_step)
RayPPOTrainer(..., train_dataset=train_dataset, train_sampler=train_sampler)
```

Hard config requirements (verified footguns):
- `data.dataloader_num_workers=0` (prefetch would materialize rows before
  their chunk is emitted).
- `trainer.total_training_steps` explicit (fork recomputes len×epochs).
- `trainer.save_freq` = a chunk multiple (fork default −1 = never).
- On resume DELETE `data.pt` in the checkpoint dir (StatefulDataLoader naive
  fast-forward vs the regenerated plan) — `resync_to` + `start_row` replace
  it deterministically (state = pure fold over the records log,
  tests/test_curriculum_loop.py asserts resume-equality).
- `actor_rollout_ref.actor.use_invalid_action_penalty` follows `PEN_LOCAL`
  (2026-09-08, plan section 5 P15-lite): with PEN_LOCAL=1 the env emits NO
  penalty in the trainer-facing reward, flags the forfeit row
  (`is_action_valid=False`), and the fork deducts `invalid_action_penalty_coef`
  (= −FORFEIT_PENALTY) on that row alone — after the discounted returns are
  computed, so nothing propagates to earlier rows or to the episode return.
  PEN_LOCAL=0 is the pre-v5 path (env −0.1 in the reward stream, flag off);
  turning both on would double-charge, which run_rl.sh makes impossible.
- `algorithm.filter_groups` in THIS fork has **no `metric` option** (the
  keep rule is hard-coded nonzero variance of episode rewards per uid);
  the old `+algorithm.filter_groups.metric=acc` flag in the superseded
  `medical_search/training/run_medconsult_gigpo_*.sh` scripts does not exist.

## Patch 6 — multi-image + mixed-row collation: `rollout_loop.py`

Two collector edits (applied by `patch_fork.py`):

- **6a multi-image**: `preprocess_single_sample` assumes ONE `obs_image`;
  sp_consult serves a LIST (every returned study's crop batch). Wrap:
  `_imgs = obs_image if isinstance(obs_image, (list, tuple)) else [obs_image]`
  and process each.
- **6b mixed rows**: a text-only step in a multimodal run takes the plain
  `compute_position_id_with_mask` branch, whose position-id rank (seq,) does
  not match the image rows' mrope (1, 4, seq) built from `input_ids` — the
  batch then fails to collate (same class as SFT Patch S1). Give text rows the
  (1, 4, seq) rank (text positions repeated over the 4 mrope dims, empty
  `multi_modal_data['image']`). Launch knobs the pilot pins because fork
  defaults assume an 8-GPU node: `data.val_batch_size` (val runs group_n=1)
  and the explicit micro-batch sizes (`ppo_micro_batch_size_per_gpu`,
  `log_prob_micro_batch_size_per_gpu`).

## Canary (extends master-plan Task 3.2 Step 4)

100 steps spanning ≥1 phase transition + 1 kill/resume mid-phase: assert the
caps staircase in metrics, `resync_to` reproduces the pre-kill plan rows
(byte-compare `chunk_*.json` headers), anchor-collision rate > 0
(`analyze_ab.py` on exported records), no env_kwargs loss with
`filter_groups.enable=True`, and reward parity of 20 episodes vs
`score_records.py` (judge-free proxy contract).

---

# SFT stage patch — UPSTREAM verl v0.9.0 (not the verl-agent fork)

The SFT stage (`sft_training/run_sft_qwen3vl.sh`) runs upstream
`verl.trainer.sft_trainer`. One in-place patch is required until fixed
upstream; without it training crashes at the first micro-batch that mixes an
image pair with a text-only pair (`KeyError: 'multi_modal_inputs'` in the
DataLoader worker) — 93% of our pairs are text-only, so that is step 2.

## Patch S1 — `verl/utils/dataset/dataset_utils.py`, `SFTTensorCollator.collate_variable_batch`

The collator probes `batch[0][key]` for every key in the UNION of the
batch's keys; a text-only row lacks `multi_modal_inputs`, so the probe
itself raises. The engine already supports the mixed case
(`extract_multi_modal_inputs` skips `None` entries — its own comment says
"Mixed pure text and multi-modal dataset"); only the probe is broken:

```python
# before
for key in tensor_keys:
    if isinstance(batch[0][key], torch.Tensor):
# after
for key in tensor_keys:
    probe = next(item[key] for item in batch if key in item)
    if isinstance(probe, torch.Tensor):
```

Missing keys then flow through the non-tensor branch (`item.get(key)` →
`NonTensorData(None)`), which is exactly what the engine expects. Verified
2026-08-19 on a 10-step canary (RTX PRO 4500, verl v0.9.0, flash-attn 2.8.3
wheel, Qwen3-VL-8B + LoRA r16): loss 1.99→1.22, val 1.39→1.31, checkpoint +
model_merger + adapter merge all green. Worth filing upstream.

## Patch numbering — READ FIRST (2026-08-28)

Two families of patches carry numbers, in two files. They do NOT overlap:

| number | file | what |
|---|---|---|
| 1, 3, 5/5a, 6/6a/6b/6b2/6c, 7, 8, 9, 10 | `patch_fork.py` (this dir) | env registration, curriculum dataset/sampler, multimodal collation, metrics/advantages sidecars |
| 10-telemetry, 10b, **10c**, 11, 12b, **12c**, 13a/13b/13c, 8b, 8fix, **14a** | `patch_fork_extra.py` (this dir) | GiGPO-side: group telemetry, **11 = anchor_obs alignment** (rollout_loop), per-trajectory A^E (both estimators), **12c = the per-trajectory vote is the max over its rows = the UNPENALISED episode score, so a forfeit row reordered first by balance_batch cannot leak `term−coef` into the group mean (P15-lite, 2026-09-08)**, **10c = ledgers carry the batch row key + `is_action_valid` + post-penalty step return**, pad-duplicate masking, KL logged as a micro-batch mean, **14a = mixed-row multimodal gather** |
| 2a/2b | `../../../../Long-Horizon/results/pilot_box/remote_patches.py` only | phase scheduler + loop guard (2B pilot; NOT applied to the 8B runs) |
| 11a/11b/11c *(old name)* | `docs/2026-08-27-grpo-8b-box2-serving-v1.plan.md` | **renumbered to 14a/14b/14c** on 2026-08-28 — "11" was already the anchor-alignment patch |

## Patch 14a — mixed text/image micro-batch gather: `verl/workers/actor/dp_actor.py::_forward_micro_batch`

Applied by `patch_fork_extra.py` (marker `Patch 14a`). Was "11a" in the 08-27 8B serving plan.

**Bug.** The fork gathers `multi_modal_inputs` from ROW 0's keys:
`for key in micro_batch["multi_modal_inputs"][0].keys(): torch.cat([inputs[key] for inputs in rows])`.
Since Patch 6b2 text rows carry `{}`, any micro-batch that mixes text and image rows either raises
`KeyError` (image row first) or silently drops every image (text row first). Only 1.3 % of turns carry
images, so a micro-batch of 8 rows mixes them almost every time — that is why every run so far used
`ppo_micro_batch_size_per_gpu=1` (the update phase was 33-35 % of step time with SMs mostly idle).

**Fix.** Gather over the union of keys of the rows that have them, in row order:
`_mm_rows = [r for r in rows if r]; for key in sorted({k for r in _mm_rows for k in r}): cat([r[key] for r in _mm_rows if key in r])`.
With `use_remove_padding` the packed sequence is in row order and Qwen3-VL scatters image embeddings into the
`<|image_pad|>` positions in sequence order, so text rows contribute no image tokens and the concatenation stays aligned.

**Verification.** `core/tests/test_patch14a_mm_gather.py` (no GPU, no verl): exec's the exact inserted snippet on
hand-built micro-batches — [text, image, text, image] → pixel rows 3+5 in row order, both old failure modes
reproduced, all-text → `{}`, per-key union, micro=1 unchanged. 12/12 checks passed 2026-08-28 06:00 EDT.
**Not yet exercised in a live training step** (the fp32 20-step run launched before it existed, at micro=1).
Before the first `PPO_MICRO>1` run: smoke 2 steps and confirm `actor/pg_loss` / `actor/kl_loss` land and no
`KeyError` in `_forward_micro_batch`. `PPO_MICRO` must divide `ppo_mini_batch_size` (72 → 8; 144 → 8/16).

**Still deferred:** 14b (token-budget dynamic micro-batches for multimodal rows — the 08-27 draft built a bare
dict micro-batch that crashes `update_policy`, codex C1) and 14c (optional optimizer in the checkpoint).

## Patch 26 — DX_ADV_SCALE: post-normalisation A^E boost on full-credit correct diagnoses (2026-09-11, Amber)

`rollout_loop.py` lifts the env's terminal-row `dx_boost` (P26a); `ray_trainer.compute_advantage` OR-s it over
`traj_uid` (rollout identity, never the case uid), drops forfeit rows (`is_action_valid` False) and pad dups, and
passes `boost_mask` / `boost_scale` to both estimators (P26b GRPO, P26c GiGPO); `core_gigpo.compute_gigpo_outcome_advantage`
scales `episode_advantages` on rows with `boost_mask & tokens>0 & A^E>0 & joint>0` BEFORE the joint sum (A^S untouched);
`core_algos.compute_grpo_outcome_advantage` scales its row scores the same way. `DX_ADV_SCALE` is read from the environment
in the trainer driver (like `GIGPO_STD_FLOOR`); 1.0 = byte-identical. Env side: `envs.py` sets `dx_boost` = judge full score
and `export_gigpo.dx_credit_branch(rec) == "full"` and the task has an answer (not `ook`). Test: `core/tests/test_dx_boost.py`.

**Anchor rule (2026-09-11 23:xx fix).** `patch_fork_extra.main()` counts every anchor against the fork BEFORE the pass
writes anything, so an edit must not anchor on another edit's output. The 21:25 version anchored P26b on P13c's
`index=_uid` call and P26g on P12b's `compute_mean_std_cross_steps: bool = False` line: both counted x0 on a pristine
clone, the whole pass aborted (`anchor count != 1 ... nothing written`, P10-P26 all unapplied) and `setup_rl_box.sh:70`
killed every fresh box bootstrap; the already-patched local clone reads x1 for everything and hid it. Now P26b anchors
on the four-line head of the GRPO call (P13c rewrites the call but keeps those lines verbatim; the kwargs go in after
`response_mask=`) and P26g on the signature tail P12b preserves (the P24a / P26a trick). The mask block is tagged per
branch (`Patch 26b` / `Patch 26c: dx boost mask` / `Patch 26c (kwargs)`) so no edit's marker is introduced by another
edit (a shared tag made the GiGPO mask read as `already` once the GRPO branch carried its copy: a rerun after a partial
apply would have skipped it and left P26c's kwargs pointing at an undefined `_bm26`). `run_rl.sh` refuses a fork
without the P26 markers, and `test_dx_boost.py` D4 replays the box flow (`git archive` FORK_SHA + both scripts) so a
chained anchor fails before commit. New fork edits: anchor on pristine text, on text an earlier edit preserves, or fold
into the earlier edit's replacement (P10b2 carries P10c) -- and verify on a `git archive` of FORK_SHA, never on the
patched local clone.
