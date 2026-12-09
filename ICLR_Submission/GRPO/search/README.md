# Local medical corpus search (for RL rollouts)

The RL doctor can `search` a local medical corpus during a consult. The corpus
(MedRAG/MedCorp — PubMed ~65 GB, Wikipedia ~43 GB, Textbooks 212 MB, StatPearls
build-locally) is the archive kept on **Google Drive**; these scripts stage it
onto the box, serve it co-located at `:8130`, and prove retrieval works before
the RL launcher turns search on.

| file | what |
|---|---|
| `stage_corpus.sh` | Drive→box (rclone) or HF download, then build the BM25 index. |
| `serve_search.sh` | serve the staged corpus (`*_local` sources → no live NCBI leg); defaults == the contract. |
| `smoke_search.py` | `/health` + `/retrieve` + exclusion checks → PASS/FAIL. |
| `search_contract.json` | **THE search contract** (2026-08-27: baseline search == GiGPO search, exactly): sources trio, reranker none, rewriter rule, BM25 numba, encoder CPU, per-corpus sort/rows/nprobe, code digest. |
| `search_contract.py` | `check --url` diffs a live `/health.serve_contract` against the pin (run_rl.sh gates on it); `pin --package` after a deliberate code change. |
| `use_store.sh` | the always-on storage box as the server: reconnecting tunnel + health + contract gate → `SEARCH_URL`. |
| `scripts/determinism_check.py` | byte-identity of repeats (`rewrite:true`, the policy's request shape) and `--url-b` cross-server parity. |

## Validate the pipeline (cheapest first)

```bash
# textbooks = 212 MB: proves stage -> index -> serve -> retrieve end to end
CORPUS=textbooks SOURCE=hf bash stage_corpus.sh
CORPUS=textbooks bash serve_search.sh &        # serves on :8130
python smoke_search.py --url http://127.0.0.1:8130   # -> SEARCH: PASS
```

## Production corpus (Hugging Face, prebuilt indexes -- no rebuild, no Google Drive)

```bash
# frozen contract trio; md5-verified; idempotent (skips what is already staged). statpearls/textbooks
# live in Lyra-stellAI/trustmed-local-corpus-2026-07 -> HF_TOKEN with read access.
HF_TOKEN=hf_... SOURCES=pubmed,statpearls,textbooks MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus   bash pull_prebuilt.sh
MEDICAL_SEARCH_LOCAL_ROOT=/workspace/corpus/local_corpus   SOURCES=pubmed_local,statpearls_local,textbooks_local bash serve_search.sh &
python smoke_search.py
```

`launch/bootstrap_box.sh` runs the pull for you (step 6). `stage_corpus.sh` (`SOURCE=hf|drive`) is the
older build-or-fetch path kept for corpus rebuilds; the Drive remote it mentions is no longer maintained.

**Best practice:** stage + index onto a **persistent volume once**, mount it on
every ephemeral RL box -- do not re-pull 65-100 GB per run. Never FUSE-mount a
remote for serving (FAISS/BM25 need the index resident).

## Turn search on in RL

```bash
# server up + smoke PASS, then (needs a schedule with max_searches>0 — the pilot
# schedule pins 0; use schedule_v1.json or a custom smoke schedule):
SEARCH_URL=http://127.0.0.1:8130 SCHEDULE=$RL_DIR/schedule_v1.json \
  ALGO=gigpo bash ../launch/run_rl.sh
```

## Leakage guard (already implemented)

`sp_consult` search **excludes the episode's own pmcid** (RareArena case reports
can be in PubMed → retrieving the source article would leak the diagnosis).
`smoke_search.py` exercises the same `exclude:[{pmcids:[...]}]` path the env uses.

## Contract (server, verified @ medical_search)

- `POST /retrieve` `{"queries":[q], "topk":3, "exclude":[{"pmcids":[...]}], "rewrite":true}`
  → `{"result":[{"evidence":[...], "excluded":N, "errors":[], "evidence_text":"<information>…"}]}`
- `GET /health` → `{"status":"ok", "sources":[...], "reranker":"none", "local_corpora":{...},
  "serve_contract": {sources, reranker(+device), rewriter, bm25_backend, encoder_device,
  package_sha256, versions, local.<name>.{sort,rows,nprobe,refine_depth,manifest_sha256}}}`
  — `serve_contract` is what `search_contract.py` compares; note a corpus whose FAISS
  index is missing serves `sort: "bm25_only"` silently and only this field shows it.
- Env vars (contract values): `MEDICAL_SEARCH_LOCAL_ROOT` (corpus root),
  `MEDICAL_SEARCH_RERANKER=none`, `MEDICAL_SEARCH_REWRITER=rule`,
  `MEDICAL_SEARCH_BM25_BACKEND=numba`, `CUDA_VISIBLE_DEVICES=""` (encoder on CPU).
