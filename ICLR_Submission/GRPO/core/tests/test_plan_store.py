"""verl_integration/plan_store.py: persisted chunk plans reload byte-identically, chunks after the
resume point are re-emitted identically (same records), lineage-aware stale-record filtering,
resume-step resolution incl. the tracker file. Torch-free."""
from pathlib import Path as _P
_FIX = _P(__file__).resolve().parent / "data"
import json
import os
import sys
import tempfile
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ.setdefault("SP_CONSULT_HOME", str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.path.insert(0, str(LH))
import curriculum as cur  # noqa: E402
import plan_store as ps  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


tmp = Path(tempfile.mkdtemp(prefix="planstore_"))
sched = cur.load_schedule(_FIX / "schedule_smoke_search_v1.json")     # chunk 4, 8 tasks/step
rows = [{"pmcid": f"PMC{i:03d}", "task_kind": "ook" if i % 8 == 0 else ("corrupt" if i % 3 == 0 else "answer"),
         "spectrum_rank": 1 + i % 5, "curriculum_score": 0.5, "ir_workup": 2 + i % 3, "ir_searches": 0} for i in range(120)]
TOTAL = 48


def synth(plan, gen=0):
    return [{"pmcid": r["pmcid"], "task_kind": r["task_kind"], "global_step": r["step"], "reward": 0.5 * ((hash((r["pmcid"], r["step"])) % 3) / 2),
             "workup_turns": 3, "searches": 0, "run_generation": gen} for r in plan for _ in range(3)]


# --- the original run: chunks 0..9, records ingested chunk by chunk (as the trainer does), plans persisted
state = cur.init_state(rows, sched, 7, TOTAL)
records, plans = [], []
for k in range(10):
    out = cur.emit_chunk(state, k)
    ps.save_chunk(tmp, k, out["header"], out["plan"])
    plans.append(out["plan"])
    recs = synth(out["plan"])
    records += recs
    cur.ingest(state, recs)
check(ps.persisted_chunks(tmp) == list(range(10)), f"persisted chunks {ps.persisted_chunks(tmp)}")
for k in range(10):
    check(ps.load_chunk(tmp, k)["plan"] == plans[k], f"chunk {k} reloads byte-identically")

# --- resume at step 32 (checkpoint after batch 32 = 8 chunks consumed): reload chunks 0-7 and
#     re-emit chunk 8 from the reconstructed state -> identical to the original chunk 8
state2 = cur.init_state(rows, sched, 7, TOTAL)
res = ps.resync(state2, tmp, records, 32, sched, [(0, 0)], cur.ingest, cur.emit_chunk)
check(res["chunks"] == 8 and len(res["plan"]) == 8 * 4 * 8, f"8 chunks reloaded: {res['chunks']} {len(res['plan'])}")
check(res["plan"] == [r for p in plans[:8] for r in p], "reloaded plan == the plans the run trained on")
check(res["records"] == 3 * 32 * 8 and res["stale"] == 3 * 8 * 8, f"records of curriculum steps 0..31 ingested, later ones skipped: {res['records']} {res['stale']}")
re8 = cur.emit_chunk(state2, 8)
check(re8["plan"] == plans[8], "chunk 8 re-emitted after the resume is byte-identical to the original")
# a chunk emitted under another contract is refused
ct = {"pool_sha256": "a", "schedule_sha256": "b", "seed": 7, "total_steps": TOTAL, "tasks_per_step": 8, "chunk_steps": 4}
for k in range(8):  # the sampler always persists the contract; re-save the consumed chunks with it
    ps.save_chunk(tmp, k, {}, plans[k], ct)
try:
    ps.resync(cur.init_state(rows, sched, 7, TOTAL), tmp, records, 32, sched, None, cur.ingest, cur.emit_chunk, contract=dict(ct, seed=8))
    fails.append("a chunk from another curriculum contract must be refused")
except RuntimeError:
    pass
ps.resync(cur.init_state(rows, sched, 7, TOTAL), tmp, records, 32, sched, None, cur.ingest, cur.emit_chunk, contract=ct)
ps.save_chunk(tmp, 0, {}, plans[0])
try:
    ps.resync(cur.init_state(rows, sched, 7, TOTAL), tmp, records, 32, sched, None, cur.ingest, cur.emit_chunk, contract=ct)
    fails.append("a contract-less chunk must be refused when a contract is expected")
except RuntimeError:
    pass
# a missing persisted chunk is fatal
ps.chunk_path(tmp, 3).unlink()
try:
    ps.resync(cur.init_state(rows, sched, 7, TOTAL), tmp, records, 32, sched, None, cur.ingest, cur.emit_chunk)
    fails.append("a missing persisted chunk must be fatal")
except RuntimeError:
    pass
ps.save_chunk(tmp, 3, {}, plans[3])
# a legacy header-only file is not a persisted plan
ps.chunk_path(tmp, 40).write_text(json.dumps({"chunk": 40}), encoding="utf-8")
check(ps.load_chunk(tmp, 40) is None and 40 not in ps.persisted_chunks(tmp), "legacy header-only chunk files are ignored")

# --- lineage: generation 0 up to step 32, rolled back, generation 1 from step 32 (steps > 32),
#     rolled back again at 48, generation 2 from 48
lineage = [(0, 0), (32, 1), (48, 2)]
check([ps.active_generation(lineage, s) for s in (1, 31, 32, 47, 48, 100)] == [0, 0, 1, 1, 2, 2], "active generation per curriculum step (a relaunch from N re-rolls steps >= N)")
recs = [{"pmcid": "P", "task_kind": "answer", "global_step": s, "run_generation": g, "reward": 0.0}
        for s, g in [(10, 0), (33, 0), (33, 1), (40, 1), (49, 1), (49, 2), (60, 2)]]
keep, stale = ps.split_records(recs, 64, lineage)
check([(r["global_step"], r["run_generation"]) for r in keep] == [(10, 0), (33, 1), (40, 1), (49, 2), (60, 2)] and stale == 2,
      f"only the lineage's records survive: {[(r['global_step'], r['run_generation']) for r in keep]}")
keep2, _ = ps.split_records(recs, 40, lineage)
check([(r["global_step"], r["run_generation"]) for r in keep2] == [(10, 0), (33, 1)], "resume at checkpoint 40 keeps curriculum steps < 40")
check(ps.load_lineage(None) == [(0, 0)], "no lineage file -> generation 0 from step 0")
lp = tmp / "lineage.json"
lp.write_text(json.dumps({"lineage": [{"from_step": 32, "generation": 1}, {"from_step": 0, "generation": 0}]}), encoding="utf-8")
check(ps.load_lineage(lp) == [(0, 0), (32, 1)], "lineage file sorted")

# --- resume step follows the trainer's resolution (tracker file first)
ck = tmp / "ckpt"
for s in (32, 64):
    (ck / f"global_step_{s}").mkdir(parents=True)
(ck / "global_step_96").mkdir()                     # a directory the tracker does not vouch for (partial save)
(ck / "latest_checkpointed_iteration.txt").write_text("64")
check(ps.resume_step_from_config("auto", None, str(ck)) == 64, "auto -> the tracker file, not the newest directory")
(ck / "latest_checkpointed_iteration.txt").unlink()
check(ps.resume_step_from_config("auto", None, str(ck)) == 0, "auto without a tracker -> 0 (the trainer starts from scratch too)")
check(ps.resume_step_from_config("resume_path", str(ck / "global_step_32"), str(ck)) == 32, "resume_path -> the named checkpoint")
check(ps.resume_step_from_config("disable", None, str(ck)) == 0, "disable -> 0")
try:
    ps.resume_step_from_config("resume_path", None, str(ck))
    fails.append("resume_path without a path must raise")
except ValueError:
    pass
check(ps.chunks_needed(32, 4, 48) == 8 and ps.chunks_needed(33, 4, 48) == 9 and ps.chunks_needed(0, 4, 48) == 0 and ps.chunks_needed(48, 4, 48) == 12, "chunks_needed")

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("plan store: PASSED (persist/reload byte-identical, post-resume chunk re-emitted identically, missing chunk fatal, lineage-aware stale filter (curriculum step < checkpoint step), tracker-first resume step)")
