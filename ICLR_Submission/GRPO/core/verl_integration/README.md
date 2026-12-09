# verl_integration — GiGPO × ScalingInter × dynamic-curriculum training

Staging package for the langfengQ/verl-agent fork (Task 3.2). Everything here
runs against the REAL env: `sp_consult_gym.SpConsultSession` executes
`run_episode` itself on a worker thread (parity by construction —
`tests/test_sp_consult_gym.py` asserts record equality), so the trainer's
step loop, the offline collectors, QC and the exporters all see the same
episodes.

| file | role | runs locally? |
|---|---|---|
| `../sp_consult_gym.py` | stepwise reset()/step() facade + env_kwargs→Config bridge + judge-free terminal proxy | YES (tested) |
| `schedulers.py` | ScalingInter phase caps as a pure function of global_step (AgentGym-RL `rounds_ctrl` pattern, multi-budget) | YES (tested) |
| `curriculum_sampler.py` | `CurriculumPlan` (state + lazily-emitted visit plan, resume = re-ingest records log) + plan-backed Dataset + sequential Sampler | YES (tested) |
| `env_package/sp_consult/` | verl-agent env package (thread-backed sessions, `anchor_obs` = semantic `anchor_key`, slim mastery records, `info['won']`) | needs patient API + policy server |
| `PATCHES.md` | the 5 anchored in-fork edits (registration, scheduler consult + loop guard, env_kwargs pop fix, anchor wiring, dataset/sampler wiring + config footguns) | — |
| `run_sp_consult_gigpo_scalinginter.sh` | launcher: group 9, k=3 pipeline seeds, SFT'd Qwen3-VL-8B policy, single in-process run per seed | on the training box |

Key constants: `env.rollout.n=9` (GiGPO group; every group member shares one
task-visit's env_kwargs — one jittered cap set, one corrupt_seed, one frozen
opening), `data.train_batch_size=16` tasks/step, 640 steps = 20 chunks of 32,
seeds 20260814/15/16 (k=3). Schedule + sampler constants live ONLY in
`Training/RL/schedule_v1.json`.

Local test: `python tests/test_verl_integration.py` (scheduler staircase,
plan growth + resync determinism, dataset/sampler contract, obs projection).
