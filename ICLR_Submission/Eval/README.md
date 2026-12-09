# Eval — baseline harness package

Everything needed to run a model through the TrustMed-RL diagnostic
environment and score it exactly the way the paper does: the environment
itself, the 3-judge evaluation panel with the ontology floor, and the
self-built medical-search corpus server.

Send this directory to a collaborator and they can produce a comparable
baseline row without access to any of the source repositories.

```
Eval/
├── README.md                    this file — the runbook
├── requirements.txt
├── sync_from_working_tree.ps1   regenerates code/ from the live trees
└── code/
    ├── run_baseline.py          ① run one model through the environment
    ├── run_eval.py              ② score it: 3 judges + ontology + summary
    ├── sp_consult.py            the environment (single module)
    ├── prompts_*.py             prompt profiles (eval / sft / rl)
    ├── osce_taxonomy/           finding classification the env serves through
    ├── panel_judge.py           the 3-judge panel + ontology guard
    ├── judge_adapter.py         judge prompt fill / reply parsing
    ├── score_records.py         deterministic outcome classification
    ├── Reward.py …              the scoring canon, flat (see below)
    ├── search/                  medical-search server + corpus builders
    └── tests/                   package smoke test
```

Everything is flat and there is **nothing to configure**: no `PYTHONPATH`, no
environment variables, no install step. Run the two entry points from inside
`code/`.

## What you must supply

Four things do not ship in this package, for size or licensing reasons.

| # | What | Why not shipped | How to get it |
|---|---|---|---|
| 1 | **API keys** | secrets | `Eval/.env` — see below |
| 2 | **Case profiles** (`profiles.parquet`) | the dataset | from the dataset release referenced in the paper; collaborators: the public HF dataset `Lyra-stellAI/trustmed-testset-pack-v1` carries the frozen 2,500-case split + panel manifest + the test crops (`code/baselines/cluster/setup_node.sh` lays it out) |
| 3 | **Panel crops** (`panel_assets.parquet` + the crop tree) | size | from the dataset release — the harness serves single-panel crops and **refuses to start without them** (§1, *Cropped evidence*) |
| 4 | **Ontology DB** (`ontology_local.db`, ~843 MB) | size | build it: one command, all sources are keyless public downloads — see §3 |
| 5 | **Search corpus** (~110 GB served) | size + licensing | prebuilt download, or rebuild — see §4. **Optional**: omit `--search-url` and the search action is simply absent for every arm |

`Eval/.env` (the environment and the judges both read it):

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
```

## Install

```bash
pip install -r requirements.txt
```

The base runner and the judges need only the first block. `fastapi`,
`uvicorn`, `pydantic`, `faiss-cpu`, `bm25s`, `numba` matter only if you serve
retrieval yourself.

## 1. Run a model

```bash
cd code
python run_baseline.py \
    --profiles /path/to/profiles.parquet \
    --out runs/my-model \
    --doctor-model my-model \
    --doctor-base-url http://127.0.0.1:8000/v1 \
    --limit 200
```

Any OpenAI-compatible endpoint works — vLLM, SGLang, TGI, the OpenAI or
Anthropic APIs. `--doctor-base-url` omitted means the OpenAI API.

Output: `runs/my-model/trajectories.jsonl` (one record per episode, with the
full transcript, the served evidence, env metrics) plus `arm.json` recording
exactly what was run.

**The frozen contract.** `run_baseline.py` pins the environment
configuration and exposes only what may legitimately differ between arms
(which model, where it is served, which cases). This is deliberate: if two
arms run different budgets or different prompts, their numbers are not
comparable and the table is meaningless.

```
prompt_version 3 · prompt_contract 3 · menu_version 2
budgets: 10 asks / 20 workup turns / 3 searches
floors:  none (min_asks 0, min_workup_actions 0)
eval mode: validation retries ON (never the zero-retry RL mode)
abstention available
evidence: single-panel crops only (panel_policy crops_only)
```

Three settings are *not* pinned because they are experiment-wide choices —
fix them once and use the same value for every arm: `--post-baseline`,
`--corrupt-rate`, `--patient-model`.

**Modality.** The environment returns images at order time as vision parts.
A text-only model is blind exactly where the imaging evidence and the
integrity gate live, so its score measures the modality mismatch rather than
the model. `run_baseline.py` refuses obvious text-only names unless you pass
`--allow-text-only` and report that caveat. Text-only policies belong on
text-only benchmarks.

### Cropped evidence

A journal figure is a composite plate: one JPEG carrying Figure 1A, 1B and 1C
— three different studies, ordered by three different departments. Serving
that plate makes the ordered study ambiguous (the doctor is graded on 1B while
looking at all three), makes the integrity gate ungradable (a corruption swap
hits the plate, not the study), and shows the rest of the workup before it is
ordered.

So this harness serves **each record its own single-panel crop**, from a frozen
registry built offline. Every crop is served under an asset id that names its
parent figure:

```
PMC1131917_img_1#FIG1A     ← <parent image_id>#<panel_id>
```

That id is what the integrity gate, the asset alias (`IMG-n`), the attach
dedupe and the corruption record all key on, so the whole chain operates per
panel with no special cases — and any served crop can be traced back to its
plate by splitting on the `#`.

Point the runner at the registry (or set `TRUSTMED_PANEL_DIR`; by default it
looks for `../../Image/panel_assets.parquet` beside this package):

```bash
python run_baseline.py ... \
    --panel-assets /path/to/panel_assets.parquet \
    --panel-assets-dir /path/to/crops
```

There is **no fallback to whole figures.** If the manifest is missing the
runner refuses to start rather than quietly run a different benchmark under
this one's name.

**When a figure has no crop.** A registry may not cover every figure — a
detector declines, a plate is vetoed by hand, a delivery is still in flight.
The pinned policy is `crops_only`: that study is still returned, as its
written report, and only the picture is withheld. Two things make this
visible rather than silent:

| | |
|---|---|
| `--panel-coverage` | reports crop coverage of the selected cases and runs nothing. Use it before an experiment, and after a crop delivery lands. |
| preflight + metrics | every run logs its crop rate before spending a token, and each record carries `metrics.panel_serving` (`{crop: n, unbound: n}`) plus `budgets.panel_policy` and `budgets.panel_assets_sha1`. |

```bash
python run_baseline.py --doctor-model X --profiles ... --out ... --panel-coverage
```

`--panel-policy strict` refuses to run until every referenced panel has a
crop. Switch to it once coverage reads 100%; until then `crops_only` is the
honest setting.

**Report the crop rate.** An arm scored on 29%-cropped evidence and an arm
scored on 100% are not the same benchmark. Keep the registry fixed across
arms, exactly like the prompts and the budgets.

## 2. Score it

```bash
python run_eval.py \
    --records runs/my-model/trajectories.jsonl \
    --profiles /path/to/profiles.parquet \
    --medgemma-url http://127.0.0.1:8001/v1 --mode live
```

Three stages: deterministic outcome classification (`score_records`, free) →
the paid 3-judge panel (`panel_judge`) → a summary table.

**The panel is frozen.** The judges score only the *(predicted diagnosis,
gold diagnosis)* pair — they never see the transcript, the workup, or any
context. Everything context-dependent (turns, orders, search use, abstention
correctness, gate behaviour) comes from environment metrics instead.

| judge | transport | needs |
|---|---|---|
| `gpt-4.1-mini` | OpenAI API | `OPENAI_API_KEY` |
| `claude-sonnet-5` | Anthropic API | `ANTHROPIC_API_KEY` |
| `medgemma-27b` | local vLLM, OpenAI-compatible | `--medgemma-url` |

Per judge, the reward is Tversky (α=0.3, β=0.7) over FULL / CORE / PARTIAL
concept matches. The ontology leg is then applied as a **floor and never a
ceiling** — it can raise a judge that missed a true synonym, never lower one
that was right. The panel number is the **median** of the three floored
scores; the diagnostic pass bar is **0.85**.

`claude-sonnet-5` is never an evaluated arm. The `medgemma-27b` arm is graded
by the full panel with its own vote included (one of three under the median
and the ontology floor) - there is no leave-own-judge-out number.

**Cost.** Judging is billed per *unique* (prediction, gold) pair, so dedupe
across arms and passes before paying — a pair that recurs in another arm is
free. `--mode batch` uses the OpenAI/Anthropic batch APIs (roughly half
price, 24-hour window); `--mode live` is immediate and is the only mode for
a locally served MedGemma.

MedGemma is served like any other vLLM model:

```bash
vllm serve google/medgemma-27b-text-it --port 8001
```

## 3. Ontology database

The ontology leg resolves whether two disease names denote the same concept,
across MedGen/UMLS, MONDO and ORDO. It runs against a local SQLite database
(~843 MB, 314k concepts / 1.5M names). Without it the code falls back to
live NCBI + EBI OLS4 lookups automatically — correct, but ~1 s per pair.

Build it once; every source is a keyless public download:

```bash
cd code
python build_ontology_db.py --download          # ~130 MB of sources
```

This writes `ontology_local.db` beside the script, which is exactly where
`ontology_local.py` looks for it — no path to configure. The build is idempotent and resumable.
`run_eval.py` prints `ontology backend: local` before it starts; if the database
is `missing` it refuses to judge (the ontology floor is mandatory - there is no
network fallback), so a number is never produced without it.

## 4. Medical-search corpus (mandatory for the paper arms)

Every paper arm runs with the `search` action, served under ONE contract —
`code/baselines/search_contract.json` — so that the search a baseline sees is
exactly the search the RL policy trained and is evaluated with. `run_arm.py`
refuses a server whose `/health.serve_contract` differs. (`--no-search` still
exists for dry runs; it is never a paper arm.)

Four corpora exist, hybrid BM25 + MedCPT-dense retrieval fused by RRF; the
contract serves the first, second and fourth (Wikipedia is not in the frozen
serve set):

| corpus | rows | notes |
|---|---|---|
| PubMed | 29,166,067 | NLM 2026 baseline + updates ≤ 2026-07-30 |
| StatPearls | 358,500 | paragraph chunks with heading paths |
| Wikipedia (medical) | 267,852 | MedRAG dump filtered to Wikidata medical titles |
| Textbooks | 125,847 | MedRAG / MedQA 18 books |

Serve it:

```bash
export MEDICAL_SEARCH_LOCAL_ROOT=/path/to/local_corpus
export MEDICAL_SEARCH_RERANKER=none MEDICAL_SEARCH_REWRITER=rule MEDICAL_SEARCH_BM25_BACKEND=numba
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 python -m medical_search.server \
    --host 0.0.0.0 --port 8130 \
    --sources pubmed_local,statpearls_local,textbooks_local
python code/baselines/search_contract.py check --url http://127.0.0.1:8130   # must print OK
```

then pass `--search-url http://127.0.0.1:8130` to `run_baseline.py`.
`GET /health` reports row counts, the recall gate each corpus is serving at,
and `serve_contract` (sort mode per corpus, backend, encoder device, code
digest) — the block the contract check compares. Retrieval search is CPU-only
on purpose: GPU floats are not identical box to box, and identical queries
must return byte-identical results (`code/search/scripts/determinism_check.py
--url ... --repeats 8`, and `--url-b` for cross-server parity).

To build the corpora from scratch, `code/search/scripts/README.md` is the
full runbook — twelve steps, every one resumable, each printing a
`GATE ... -> PASS|FAIL` line. Budget roughly a day of wall-clock and ~250 GB
of peak disk (~110 GB finished). A GPU is strongly recommended for the
MedCPT encoding steps.

**Licensing — read before redistributing anything you build.** PubMed/MEDLINE
is public domain (NLM asks for a "not current" disclaimer). MedCPT is US
federal, public domain. Wikipedia is CC BY-SA. **StatPearls is CC BY-NC-ND
4.0 and the chunked corpus is a derivative that may not be redistributed** —
each site must rebuild it locally, non-commercially. **MedRAG textbooks are
research-use only and likewise not redistributed.**

## The scoring canon

Copied verbatim from the project's `code/eval`, and deliberately **flat**
alongside the modules that import it:

| file | role |
|---|---|
| `Reward.py` | the judge rubric (FULL/CORE/PARTIAL) + Tversky arithmetic |
| `verdict_fusion.py` | the ontology floor + `fuse_case` |
| `ontology_check.py` | concept-equivalence legs, weights, backend dispatch |
| `ontology_local.py` | the local SQLite backend |
| `build_ontology_db.py` | builds that database from MedGen / MONDO / ORDO |
| `diagnostic_eval_accuracy.py` | `score_judge_result`, imported by fusion |

They sit flat, not in a subdirectory, and that is load-bearing rather than
cosmetic: `panel_judge.py` and `judge_adapter.py` put their own directory on
`sys.path` and then `from Reward import ...`, so a flat layout resolves with
no environment variable and no import-order rule. `ontology_local.py`
likewise defaults its database to `Path(__file__).parent /
"ontology_local.db"`. Nothing here is patched — the snapshot stays a faithful
copy of what produced the paper's numbers, and it still works unconfigured on
any machine. (Both settings remain overridable via `TRUSTMED_EVAL_DIR` and
`TRUSTMED_ONTOLOGY_DB` if you want the canon or the database elsewhere.)

## Troubleshooting

**`ModuleNotFoundError: No module named 'Reward'`** — the scoring canon is
not beside `panel_judge.py`. Re-run `sync_from_working_tree.ps1`, or check
that `TRUSTMED_EVAL_DIR` (if you set it) points at a directory that really
contains `Reward.py`.

**`RuntimeError` about a missing API key** — the judges read `Eval/.env`
(one directory above `code/`), not `code/.env`.

**Ontology backend prints `network`** — `ontology_local.db` is not where the
package looks. Build it (§3) or set `TRUSTMED_ONTOLOGY_DB` to it. Numbers
are still correct on the network backend, just ~1 s per pair.

**Three eval passes** are three separate runs into three `--out` directories.
There is no seed flag; pass-to-pass variation comes from sampling at
`--doctor-temperature` > 0. `--rollouts` repeats cases *within* one run,
which is a different thing.

## Verify the install

```bash
cd code && python tests/test_package_smoke.py
```

Runs a scripted episode end to end with no network and no API keys: imports
resolve, the environment serves evidence, a diagnosis is classified and
scored. It does not exercise the judges (those need keys) or retrieval.

## Provenance

Assembled by `sync_from_working_tree.ps1` from `Long-Horizon` @ `ecf38b9`
(+ the 2026-08-18 working wave) and `medical_search` @ `fa9fe3a`.
The working trees remain the single working copy: edit there, re-run the
sync, do not patch files here.
