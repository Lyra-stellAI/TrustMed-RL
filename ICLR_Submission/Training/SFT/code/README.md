# SFT pipeline code — paper snapshot

Snapshot of every module the SFT generation pipeline runs on, copied from the
LIVE working repo **`D:\TrustMed-RL\Long-Horizon`** (git HEAD `ecf38b9` plus
the 2026-08-17 uncommitted wave: post_baseline grid, ook ruling in qc_filter,
min_asks drop / ScalingInter search caps from the concurrent session).
Snapshot taken 2026-08-17 ~17:00 EDT, mid-collection of `results/sft_full_v1`.

**Long-Horizon stays the single working copy.** Edit THERE, re-copy here; the
running collectors, the QC pass and the exporters all execute from
Long-Horizon. This directory exists so the paper artifact tree carries the
exact code its data was produced with.

## Pipeline order

| stage | entry point | what it does |
|---|---|---|
| 0 env | `sp_consult.py` (+ `gate_engine_bridge.py`) | two-phase SP env: history -> begin_workup -> workup/gate/consult -> terminal; corruption arming/binding; truthful menus; serving (incl. `--post-baseline` grid, panel-crop overlay); replay |
| 0 prompts | `prompts_sft.py` (re-exported by `prompts_rl.py`), `prompts_eval.py`, `prompts_v3.py` | contract-3 SFT/RL profile vs frozen eval baselines |
| 1 draw | `sft_sampler.py` | quota draw B1-B6 from `../cases.parquet` (tercile spread, floor feasibility, B6 kind plan) -> `sample_manifest.json` |
| 1b top-up | `topup_b5.py` | deeper draw from one bucket's unused pool into the SAME manifest (pool-hash guarded) |
| 2 collect | `collect_sft.py` | thread-per-episode teacher collection; `--transport batch` = one OpenAI Batch job per model per wave; done-key resume |
| 3 judge | `panel_judge.py` (+ `judge_adapter.py`) | canonical 3-judge panel (gpt-4o / claude-sonnet-5 / MedGemma) + ontology floor via `eval_canon` fusion; writes fused_t_reward into records |
| 4 QC | `qc_filter.py` (+ `score_records.py`) | three-stage keep/drop/escalate: trajectory gates -> terminal gates -> fused >= 0.85 by outcome kind (answered-ook episodes included per the 2026-08-17 ruling); emits qc_manifest + escalate.jsonl |
| 5 export | `export_sft.py`, `split_sft.py` | byte-replay export to (prompt, response, images) pairs; 95/5 pmcid split |
| 6 review | `build_review.py`, `render_contract3.py` | reviewer pack + rendered prompt set |

## eval_canon/

Read-only copies of the project's scoring canon (`D:\TrustMed-RL\code\eval`):
`Reward.py` (Tversky t_reward + judge instructions), `verdict_fusion.py`
(ontology floor-never-ceiling), `ontology_check.py` (MedGen/UMLS + MONDO +
ORDO). The pipeline imports them from `code\eval` via sys.path — these copies
are for the artifact only.

## tests/

The suites that gate the pipeline (run from Long-Horizon, all 15 PASS at
snapshot time; the 7 SFT-relevant ones are copied here):
`test_sft_tooling` (tooling + byte-replay), `test_post_baseline` (post-treatment
grid), `test_panel_assets` (panel-crop overlay), `test_v4_redesign` (env
contract), `test_modular_prompts`, `test_gate_flow`, `test_gate_loop`.

## Data neighbours (this directory's parents)

`../cases.parquet` — the pool (LIVE, mutated by sessions; the run's true pool
is frozen at `../cases.pool_a4fb84c2.parquet` — QC must pass `--cases` that
file). `../rows_hard.parquet`, `../rows_l0_easy_medium.parquet` — funnel
reference. Collected episodes land at `../episodes_v1/` after QC + export.
