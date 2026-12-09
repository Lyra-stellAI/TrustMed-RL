# code/ — module map

Flat layout, same convention as `Training/SFT/code`: no packages, no
`__init__.py`. Each entry point inserts its own directory on `sys.path`, so
every module imports its siblings by bare name. Run things from **inside this
directory**.

There is nothing to configure and no import order to respect: the scoring
canon sits flat beside the modules that import it, so `from Reward import
...` resolves off the directory `panel_judge.py` already puts on `sys.path`.

## Entry points

| file | what it does |
|---|---|
| `run_baseline.py` | ① one model through the frozen environment → `trajectories.jsonl` |
| `run_eval.py` | ② score + 3-judge panel + summary → `*.summary.json` |
| `tests/test_package_smoke.py` | offline end-to-end check of this package |

Both runners are thin: they pin the contract and delegate. The research CLIs
underneath (`sp_consult.py`, `panel_judge.py`, `score_records.py`) remain
usable directly if you need a knob the wrappers deliberately do not expose —
but then the comparability of the resulting number is on you.

## The environment

| file | role |
|---|---|
| `sp_consult.py` | the whole environment: two phases (history → workup), truthful menus, evidence serving, the integrity gate, corruption arming, byte-exact replay |
| ↳ panel serving | `serve_asset` / `resolve_panel_asset` / `panel_coverage`: evidence is the record's OWN single-panel crop, under `<parent image_id>#<panel_id>`, never a composite plate. `panel_policy` decides the uncovered case (`crops_only` withholds the picture and releases the written report; `strict` refuses the run). `--panel-coverage` audits a selection without running it |
| `prompts_v3.py` | profile shim — re-exports the active prompt set |
| `prompts_eval.py` | the frozen evaluation prompts |
| `prompts_sft.py` | contract-3 collection prompts (`prompts_rl.py` re-exports these) |
| `gate_engine_bridge.py` | corruption bank, imported lazily by `--gate-bank-dir` |
| `osce_taxonomy/` | lexicons + ontology map that classify findings into the orderable grid |

Every episode records the exact configuration it ran under in
`budgets`, so any downstream reader can prove which harness produced a
number, and replay reconstructs the prompts byte for byte.

## Scoring

| file | role |
|---|---|
| `score_records.py` | deterministic: how the episode ended (`outcome_kind`) + lexical reward. No model calls. |
| `judge_adapter.py` | fills the judge rubric, extracts JSON from replies |
| `panel_judge.py` | the 3-judge panel, the ontology floor, and the guard that neutralizes a floor whose legs resolved onto a different concept |
| the canon (flat) | verbatim from the project's `code/eval` |

The canon is `Reward.py` (rubric + Tversky), `verdict_fusion.py` (floor +
`fuse_case`), `ontology_check.py` (equivalence legs + backend dispatch),
`ontology_local.py` (SQLite backend), `build_ontology_db.py` (builds it),
`diagnostic_eval_accuracy.py` (`score_judge_result`, imported by fusion).

Flat on purpose. These files are unmodified snapshots, so they still carry
the working tree's absolute default for `TRUSTMED_EVAL_DIR` — but that
default is only consulted to *append* a path, and `from Reward import ...`
already resolves from this directory. A subdirectory would have made the
package depend on setting that variable before `panel_judge` is first
imported, which is precisely why the older `Training/SFT/code/eval_canon`
snapshot is documented as artifact-only and does not actually load.

## Search

`search/medical_search/` is the importable server package;
`search/scripts/` holds the twelve corpus builders with all machine-specific
paths removed, and its `README.md` is the corpus runbook. The environment
talks to the server over HTTP only (`POST /retrieve`), so the server may run
anywhere — a different box, a different Python, a tunnel.

## Re-syncing

Do not edit files here. They are copies. Change the working tree and re-run
`../sync_from_working_tree.ps1`, which lists every file explicitly — a new
module has to be added to that list by hand, deliberately.

**2026-09-07 caveat.** `panel_judge.py`, `judge_adapter.py` and `score_records.py`
in this directory have DIVERGED from `Long-Horizon/` (the rubric-v2 judge path —
`PANEL_V2`, `openai_reasoning`, `normalize_reply`, `judge_prompt(..., rubric=)` —
was implemented here, in the harness copy, and `panel_judge.py` /
`score_records.py` already differed before that). Running the sync script now
would overwrite them; port the changes to the working tree first, or keep
treating this directory as the source of the baseline harness.
