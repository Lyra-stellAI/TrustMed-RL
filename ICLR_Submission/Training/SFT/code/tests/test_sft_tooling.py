"""SFT collection tooling: sampler, wave-batch gateway, panel judge, QC filter.

No network and no API keys. The one real-corpus dependency is the 30-case
profile sample every other suite already uses; the SFT pool parquets are
FEATURE-DETECTED and their checks print a SKIP note when absent, so the suite
runs on a machine that has the env but not the ICLR data.
"""
import copy
import hashlib
import json
import sys
import tempfile
import threading
import types
from pathlib import Path

sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m
import sft_sampler as sam
import collect_sft as col
import panel_judge as pj
import qc_filter as qc
import export_sft as x

PROFILES = m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl")
SFT_DIR = Path(r"D:\TrustMed-RL\ICLR_Submission\Training\SFT")
TMP = Path(tempfile.mkdtemp())
rows = m.load_profiles(PROFILES)
by_pmcid = {r["pmcid"]: r for r in rows}


# =========================================================================== #
# 1. sft_sampler
# =========================================================================== #

# ---- allocate: spread, not proportion -------------------------------------
big = {"short": 500, "medium": 500, "long": 500}
assert sam.allocate(300, big) == {"short": 100, "medium": 100, "long": 100}
assert sam.allocate(5, big) == {"short": 2, "medium": 2, "long": 1}
# the offset rotates which tercile gets the odd one, so B6's three tier slices
# together still span all three even at 2/2/1
assert sam.allocate(1, big, 0) == {"short": 1, "medium": 0, "long": 0}
assert sam.allocate(1, big, 2) == {"short": 0, "medium": 0, "long": 1}
# scarcity degrades instead of returning an infeasible plan
assert sum(sam.allocate(10, {"short": 2, "medium": 2, "long": 2}).values()) == 6
assert sam.allocate(4, {"short": 10, "medium": 0, "long": 10}) == \
    {"short": 2, "medium": 0, "long": 2}
print("sampler: allocate spreads, rotates and degrades")


# ---- content_categories: the audit's chain + a content filter --------------
n_real = sam.content_categories(by_pmcid["PMC555544"])
assert n_real == 8, n_real                    # 8 orderable pairs with findings
# a row whose only test carries neither findings nor an image contributes 0
empty_row = {"pmcid": "PMCX", "images": [],
             "Laboratory_Test_Results": [{"test_name": "Hemoglobin",
                                          "findings": ""}],
             "Physical_Examination_Findings": {}}
assert sam.content_categories(empty_row) == 0
empty_row["Laboratory_Test_Results"][0]["findings"] = "12.1 g/dL"
assert sam.content_categories(empty_row) == 1
# an image with no findings text still returns something
img_row = {"pmcid": "PMCY",
           "images": [{"image_id": "I1", "local_path": "a.png"}],
           "Imaging_Results": [{"test_name": "CT abdomen", "modality": "CT",
                                "findings": "", "image_id": "I1"}],
           "Physical_Examination_Findings": {}}
assert sam.content_categories(img_row) == 1
# PE contributes ORDER NAMES, so two records under one name count once
pe_row = {"pmcid": "PMCZ", "images": [], "Physical_Examination_Findings": {
    "Abdomen": [{"location": "abdomen", "findings": "soft"},
                {"location": "abdomen", "findings": "no guarding"}]}}
assert sam.content_categories(pe_row) == 1
print("sampler: content_categories counts orderable items that return content")


# ---- the draw: quotas, disjointness, floors, terciles ---------------------
def synth_pool():
    """A mini pool with every bucket, tier and tercile represented."""
    cases, content = [], {}
    plan = [("easy_answer", "easy", 40), ("medium_answer", "medium", 40),
            ("hard_onpolicy", "hard", 40), ("hard_distill", "hard", 40),
            ("ook_abstain", "hard", 40), ("rl_sweetspot_reserved", "hard", 12)]
    n = 0
    for bucket, tier, count in plan:
        for i in range(count):
            n += 1
            pid = f"PMC{9000000 + n}"
            cases.append({"pmcid": pid, "tier": tier, "sft_bucket": bucket,
                          "eval_holdout": (i % 20 == 0),
                          "profile_len_bucket": ("short", "medium",
                                                 "long")[i % 3]})
            content[pid] = {
                # every 11th case is floor-infeasible for a 3-floor tier
                "n": 1 if i % 11 == 0 else 6,
                # ...every 5th carries no image (image corruption unreachable)
                "image": 0 if i % 5 == 0 else 2,
                # ...and every 7th has one findings category (no text donor)
                "findings": 1 if i % 7 == 0 else 4}
    return cases, content


cases, content = synth_pool()
mini = sam.sample(cases, content, dry_run=True, seed=7)
assert mini["dry_run"] is True
for batch in ("B1", "B2", "B3", "B4", "B5", "B6"):
    assert mini["counts"][batch]["n"] == 5, (batch, mini["counts"][batch])
assert mini["counts"]["B6"]["tiers"] == {"easy": 2, "hard": 1, "medium": 2}
# every B6 pick is the image channel (modality / anatomy bank cells)
assert mini["counts"]["B6"]["channels"] == {"image": 5}
assert {c["flags"]["corrupt_axis"] for c in mini["cases"] if c["batch"] == "B6"} <= {"modality", "anatomy"}
picked = [c["pmcid"] for c in mini["cases"]]
assert len(picked) == len(set(picked)) == 30
holdout = {c["pmcid"] for c in cases if c["eval_holdout"]}
reserved = {c["pmcid"] for c in cases
            if c["sft_bucket"] == "rl_sweetspot_reserved"}
assert not (set(picked) & holdout) and not (set(picked) & reserved)
b6 = {c["pmcid"] for c in mini["cases"] if c["batch"] == "B6"}
rest = {c["pmcid"] for c in mini["cases"] if c["batch"] != "B6"}
assert not (b6 & rest), "B6 must be pmcid-disjoint from B1-B5"
for c in mini["cases"]:
    floor = sam.TIER_BUDGETS[c["tier"]]["min_workup_actions"]
    assert c["n_content_categories"] >= floor
    assert content[c["pmcid"]]["n"] >= floor     # the infeasible ones stayed out
print("sampler: quotas, disjointness and floor feasibility hold on the mini pool")

# ---- B6 reachability: an armed corruption that could never bind ------------
# The channel is decided BEFORE the draw, so each pick is drawn from the pool
# its own channel can actually bind in — an image swap needs an image, a text
# swap needs a second findings-bearing category to donate the wrong report.
for c in mini["cases"]:
    if c["batch"] != "B6":
        assert "n_image_categories" in c        # reported for every case
        continue
    channel = c["flags"]["corrupt_channel_weights"].split("=")[0]
    field, req = sam.B6_CHANNEL_FLOOR[channel]
    assert c[f"n_{field}_categories"] >= req, c
    assert content[c["pmcid"]][field] >= req, c
# ...and it is a REQUIREMENT: a pool where no case can bind the image channel
# must not silently produce image picks
no_images = {k: dict(v, image=0) for k, v in content.items()}
starved = sam.sample(cases, no_images, dry_run=True, seed=7)
assert not [c for c in starved["cases"] if c["batch"] == "B6"
            and c["flags"]["corrupt_channel_weights"].startswith("image")], \
    "an image pick was drawn from a pool with no image-bearing case"
# a legacy int content index still drives the FLOOR, and is refused for B6
try:
    sam.sample(cases, {k: v["n"] for k, v in content.items()},
               dry_run=True, seed=7)
    raise SystemExit("a content index without the breakdown must not draw B6")
except AssertionError as e:
    assert "reachability" in str(e), e
print("sampler: B6 draws only cases whose corruption can actually bind")

# tercile spread, per bucket (the assert lives in sample(); re-checked here)
for batch, cnt in mini["counts"].items():
    assert all(cnt["terciles"][t] for t in sam.TERCILES), (batch, cnt)
# ...and it is a REQUIREMENT: a pool with one tercile must fail the draw
one_tercile = [dict(c, profile_len_bucket="short") for c in cases]
try:
    sam.sample(one_tercile, content, dry_run=True, seed=7)
    raise SystemExit("a single-tercile pool must not pass the spread assert")
except AssertionError as e:
    assert "tercile" in str(e)
print("sampler: tercile spread is enforced, not merely reported")

# determinism + leakage exclusion
assert sam.sample(cases, content, dry_run=True, seed=7)["cases"] == mini["cases"]
assert sam.sample(cases, content, dry_run=True, seed=8)["cases"] != mini["cases"]
leak = {mini["cases"][0]["pmcid"]}
after = sam.sample(cases, content, dry_run=True, seed=7, leakage=frozenset(leak))
assert not ({c["pmcid"] for c in after["cases"]} & leak)
print("sampler: seeded draws reproduce; gold_in_prompt cases are excluded")

# per-tier flags land on the manifest exactly as the plan's table states
flags = {c["batch"]: c["flags"] for c in mini["cases"]}
assert flags["B1"]["max_asks"] == 6 and flags["B1"]["max_workup_turns"] == 8
assert flags["B1"]["min_workup_actions"] == 1 and flags["B1"]["search"] is False
assert flags["B2"]["max_workup_turns"] == 14 and flags["B3"]["max_workup_turns"] == 20
for f in flags.values():
    assert f["prompt_version"] == 3 and f["prompt_contract"] == 3
    assert f["menu_version"] == 2 and f["allow_defer"] is True
    assert f["rl_mode"] is False and f["validation_retries"] == 2
b6_flags = [c["flags"] for c in mini["cases"] if c["batch"] == "B6"]
assert all(f["corrupt_rate"] == 1.0 for f in b6_flags)
assert all(f["corrupt_seed"] == "sft-B6" for f in b6_flags)
assert {f["corrupt_channel_weights"] for f in b6_flags} == {"image=1.0"}
assert all(f["corrupt_rate"] == 0.0 for b, f in flags.items() if b != "B6")
print("sampler: per-tier budgets and B6 corruption flags match the plan table")
# ---- fix wave 2: the B6 KIND plan, and the withdrawn early stop ------------
# mismatch episodes in equal halves over the contract-3 axes (modality /
# anatomy), image channel throughout: the text channel left the pipeline on
# 2026-09-23. Checked on the PLAN itself (a mini pool cannot fill the full
# quota), because the plan is what the draw and the collection both read.
from collections import Counter                                    # noqa: E402
plan = sam._b6_slot_plan(sam.BATCHES["B6"]["tier_quota"])
slots = [s for t in sam.TIERS for s in plan[t]]
# derived from the LIVE table, not a frozen literal: the 2026-08-19 v2 draw
# halved every quota (B6 300 -> 150) and the old hardcoded 300/225/75 went
# stale with it. The invariants are the ratios, not the totals.
n_b6 = sum(sam.BATCHES["B6"]["tier_quota"].values())
assert len(slots) == n_b6
assert Counter(ch for ch, _ in slots) == {"image": n_b6}
ax_counts = Counter(ax for _, ax in slots)
assert set(ax_counts) == set(sam.B6_AXES)
assert abs(ax_counts["modality"] - ax_counts["anatomy"]) <= 1, ax_counts
# every tier gets the same mix rather than one tier absorbing a whole axis
for t in sam.TIERS:
    per = Counter(ax for _, ax in plan[t])
    assert set(per) == set(sam.B6_AXES), (t, per)
    assert abs(per["modality"] - per["anatomy"]) <= 1, (t, per)
# laterality and patient are not on the plan and cannot be: both left the pipeline
assert "laterality" not in sam.B6_AXES and "patient" not in sam.B6_AXES
# this tree's sp_consult.py is the 2026-08-26 copy (its GATE_AXES_C3 still lists
# patient); the plan's axes must stay inside that vocabulary
assert set(sam.B6_AXES) <= set(m.GATE_AXES_C3)
# the dry run gets a proportional slice of the same plan (remainder to modality)
dry_slots = [s for t in sam.TIERS
             for s in sam._b6_slot_plan(sam.DRY_RUN_B6_TIERS)[t]]
assert len(dry_slots) == sam.DRY_RUN_QUOTA
assert Counter(ax for _, ax in dry_slots) == {"modality": 3, "anatomy": 2}
# ...and it reaches the manifest, per case and in the counts
b6_axes = [c["flags"]["corrupt_axis"] for c in mini["cases"]
           if c["batch"] == "B6"]
assert b6_axes and all(a in sam.B6_AXES for a in b6_axes), b6_axes
assert mini["counts"]["B6"]["axes"] == dict(sorted(Counter(b6_axes).items()))
for c in mini["cases"]:
    if c["batch"] != "B6":
        assert c["flags"]["corrupt_axis"] is None, c
    else:
        assert c["flags"]["corrupt_axis"] in sam.B6_AXES, c
# the early stop is withdrawn for B5 and B6 only: their defining event is in
# the workup, and a history final_diagnosis is a legal episode of the wrong
# bucket (dry run 2 lost PMC4441737 to exactly that)
for c in mini["cases"]:
    want = c["batch"] not in ("B5", "B6")
    assert c["flags"]["allow_history_final"] is want, c
print("sampler: B6's kind plan holds over the contract-3 axes, and "
      "B5/B6 collect with the history early stop withdrawn")


# full-size quotas on the same pool: quotas are capped by what is eligible, and
# the manifest reports both so a short bucket is visible rather than silent.
# Read from the LIVE table — the campaign quotas change per draw
full = sam.sample(cases, content, seed=7)
for b_ in ("B1", "B5"):
    q_ = sam.BATCHES[b_]["quota"]
    assert full["counts"][b_]["quota"] == q_ and full["counts"][b_]["n"] <= q_
print("sampler: full-run quotas are reported against what was actually drawn")


# ---- the REAL pool, when it is on this machine ----------------------------
if (SFT_DIR / "cases.parquet").is_file():
    real = sam.load_cases(SFT_DIR / "cases.parquet")
    assert {c["sft_bucket"] for c in real} >= set(
        b["bucket"] for b in sam.BATCHES.values() if b["bucket"] != "mismatch")
    print(f"sampler: real cases.parquet loads ({len(real)} cases)")
else:
    print("sampler: SKIP real-pool check — cases.parquet not on this machine")


# =========================================================================== #
# 2. collect_sft: the wave-batching gateway
# =========================================================================== #

class FakeFiles:
    def __init__(self, backend):
        self.backend = backend

    def create(self, file=None, purpose=None):
        payload = file.read().decode()
        fid = f"file-{len(self.backend.uploads)}"
        self.backend.uploads[fid] = payload
        return types.SimpleNamespace(id=fid)

    def content(self, fid):
        return types.SimpleNamespace(text=self.backend.outputs[fid])


class FakeBatches:
    def __init__(self, backend):
        self.backend = backend

    def create(self, input_file_id=None, endpoint=None, completion_window=None):
        jid = f"batch-{len(self.backend.jobs)}"
        out_id = f"out-{jid}"
        reqs = [json.loads(r)
                for r in self.backend.uploads[input_file_id].splitlines()
                if r.strip()]
        models = sorted({r["body"]["model"] for r in reqs})
        self.backend.job_models.append(models)
        # THE REAL API'S RULE, reproduced: a job whose lines do not all name one
        # model is rejected as `mismatched_model` and fails validation whole —
        # no output file and no error file, so every request in it comes back
        # simply unanswered. This is the defect the per-model grouping fixes,
        # and without it here the mixed-wave test would pass on broken code.
        if len(models) > 1:
            self.backend.jobs[jid] = None
            self.backend.wave_sizes.append(0)
            return types.SimpleNamespace(id=jid, status="validating",
                                         output_file_id=None,
                                         error_file_id=None)
        lines = []
        for req in reqs:
            cid = req["custom_id"]
            self.backend.seen.append(cid)
            if self.backend.fail_once and cid.endswith(self.backend.fail_once):
                self.backend.fail_once = None      # fails exactly once
                lines.append(json.dumps({"custom_id": cid,
                                         "error": {"message": "boom"}}))
                continue
            lines.append(json.dumps({"custom_id": cid, "response": {"body": {
                "id": cid, "object": "chat.completion", "created": 0,
                "model": req["body"]["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant",
                    "content": f"reply::{req['body']['messages'][0]['content']}"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 4,
                          "total_tokens": 7}}}}))
        self.backend.outputs[out_id] = "\n".join(lines)
        self.backend.jobs[jid] = out_id
        self.backend.wave_sizes.append(len(lines))
        return types.SimpleNamespace(id=jid, status="validating",
                                     output_file_id=None, error_file_id=None)

    def retrieve(self, jid):
        out_id = self.backend.jobs[jid]
        if out_id is None:                       # the mismatched_model job
            return types.SimpleNamespace(id=jid, status="failed",
                                         output_file_id=None,
                                         error_file_id=None)
        return types.SimpleNamespace(id=jid, status="completed",
                                     output_file_id=out_id,
                                     error_file_id=None)


class FakeBackend:
    """A batch API that answers instantly and can fail one custom_id once.

    `job_models` records the distinct models each job was given, which is what
    the one-model-per-job invariant is asserted against.
    """

    def __init__(self, fail_once=None):
        self.uploads, self.outputs, self.jobs = {}, {}, {}
        self.seen, self.wave_sizes, self.job_models = [], [], []
        self.fail_once = fail_once
        self.files = FakeFiles(self)
        self.batches = FakeBatches(self)


DOCTOR_M, PATIENT_M = "gpt-5-mini", "gpt-4.1-mini"


def _kwargs(text, model=DOCTOR_M):
    return {"model": model,
            "messages": [{"role": "user", "content": text}],
            "max_completion_tokens": 16}


backend = FakeBackend()
gw = col.BatchGateway(backend, wave_size=8, wave_max_wait=5.0, poll_seconds=0.0)
got: dict[int, str] = {}
errors: list[BaseException] = []


# every worker registers BEFORE any of them submits: a staggered start would
# let the first request flush a wave of one against a live count of one, which
# is correct behaviour and useless as a test of the barrier
start = threading.Barrier(4)


def worker(i, turns=3):
    gw.worker_started()
    try:
        start.wait(timeout=30)
        for t in range(turns):                      # a 3-turn "episode"
            r = gw.submit(_kwargs(f"w{i}-t{t}"))
            got[(i, t)] = r.choices[0].message.content
    except BaseException as e:                      # noqa: BLE001
        errors.append(e)
    finally:
        gw.worker_finished()


threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
gw.close()
assert not errors, errors
assert len(got) == 12, got
assert got[(0, 0)] == "reply::w0-t0"
# the BARRIER: four workers x three turns should land in ~three waves of four,
# never twelve waves of one — that is the whole economic claim of this design
assert gw.stats["waves"] <= 5, gw.stats
assert max(backend.wave_sizes) >= 3, backend.wave_sizes
assert gw.stats["requests"] == 12 and gw.stats["failed"] == 0
# a SINGLE-model run is unchanged by the per-model grouping: still one job per
# wave, not one per request
assert gw.stats["jobs"] == gw.stats["waves"], gw.stats
assert all(len(ms) == 1 for ms in backend.job_models), backend.job_models
print(f"gateway: 4 threads x 3 turns -> {gw.stats['waves']} wave(s) "
      f"{backend.wave_sizes}, {gw.stats['jobs']} job(s)")


# ---- one model per JOB: the chunker, directly ------------------------------
# OpenAI Batch rejects a job whose lines name more than one model
# (`mismatched_model`), so a wave carrying doctor and patient turns must split.
mixed_wave = [col._Pending(kwargs=_kwargs("d0", DOCTOR_M)),
              col._Pending(kwargs=_kwargs("p0", PATIENT_M)),
              col._Pending(kwargs=_kwargs("d1", DOCTOR_M)),
              col._Pending(kwargs=_kwargs("p1", PATIENT_M))]
_chunks = col.BatchGateway._chunks          # pure of self: a dummy one will do
chunks = _chunks(types.SimpleNamespace(), 9, mixed_wave)
assert len(chunks) == 2, chunks
assert [sorted({i.kwargs["model"] for _, i in c}) for c in chunks] == \
    [[DOCTOR_M], [PATIENT_M]], chunks
# every request still ships exactly once, and custom_ids stay unique ACROSS the
# wave's jobs — that uniqueness is what lets _settle route replies home
cids = [cid for c in chunks for cid, _ in c]
assert len(cids) == len(set(cids)) == 4, cids
assert {id(i) for c in chunks for _, i in c} == {id(i) for i in mixed_wave}
# a single-model wave still yields exactly one job
assert len(_chunks(types.SimpleNamespace(), 9, mixed_wave[::2])) == 1
print("gateway: _chunks splits a wave into one job per model, ids unique")


# ---- one model per job, end to end through a real wave ---------------------
backend4 = FakeBackend()
gw4 = col.BatchGateway(backend4, wave_size=4, wave_max_wait=5.0,
                       poll_seconds=0.0)
got4: dict[str, str] = {}
errors4: list[BaseException] = []
start4 = threading.Barrier(4)


def mixed_worker(i):
    model = DOCTOR_M if i % 2 == 0 else PATIENT_M
    gw4.worker_started()
    try:
        start4.wait(timeout=30)
        r = gw4.submit(_kwargs(f"m{i}", model))
        got4[f"m{i}"] = r.choices[0].message.content
        assert r.model == model, (r.model, model)
    except BaseException as e:                                    # noqa: BLE001
        errors4.append(e)
    finally:
        gw4.worker_finished()


mixed_threads = [threading.Thread(target=mixed_worker, args=(i,))
                 for i in range(4)]
for t in mixed_threads:
    t.start()
for t in mixed_threads:
    t.join()
gw4.close()
assert not errors4, errors4
# the four requests rode ONE wave (the barrier still consolidates) that shipped
# as TWO jobs, and both settled: no retry, no failure, every reply home
assert gw4.stats["waves"] == 1 and gw4.stats["jobs"] == 2, gw4.stats
assert gw4.stats["retries"] == 0 and gw4.stats["failed"] == 0, gw4.stats
assert got4 == {f"m{i}": f"reply::m{i}" for i in range(4)}, got4
assert sorted(backend4.job_models) == [[PATIENT_M], [DOCTOR_M]], \
    backend4.job_models
print(f"gateway: a mixed-model wave ships {gw4.stats['jobs']} single-model "
      f"job(s) and all 4 replies settle")

# ---- the retry path: one errored line rides the NEXT wave -----------------
backend2 = FakeBackend(fail_once="-0")             # first request of any wave
gw2 = col.BatchGateway(backend2, wave_size=2, wave_max_wait=2.0,
                       poll_seconds=0.0)
gw2.worker_started()
a = gw2.submit(_kwargs("retry-me"))
gw2.worker_finished()
gw2.close()
assert a.choices[0].message.content == "reply::retry-me"
assert gw2.stats["retries"] == 1 and gw2.stats["failed"] == 0, gw2.stats
print("gateway: an errored batch line is re-enqueued into the next wave")

# ---- retries exhausted: the call raises, it does not hang -----------------
import logging                                                     # noqa: E402
logging.getLogger("collect_sft").setLevel(logging.CRITICAL)   # the next wave
backend3 = FakeBackend()                                      # fails on purpose
backend3.batches.create = lambda **kw: (_ for _ in ()).throw(
    RuntimeError("provider down"))
gw3 = col.BatchGateway(backend3, wave_size=1, wave_max_wait=0.2,
                       poll_seconds=0.0, max_retries=1)
gw3.worker_started()
try:
    gw3.submit(_kwargs("doomed"))
    raise SystemExit("a permanently failing wave must raise, not hang")
except RuntimeError as e:
    assert "attempt" in str(e), e
finally:
    gw3.worker_finished()
    gw3.close()
assert gw3.stats["failed"] == 1
print("gateway: a request that never lands raises after its retry budget")

# ---- the transport seam does not change live behaviour -------------------
cfg_live = m.Config(profiles=m.Path("x"), out=TMP / "seam")
agent = m.LLMAgent(cfg_live, "doctor", "gpt-4.1-mini", None, 0.7, lambda u: None)
assert agent.transport is None and agent._create.__self__ is agent
seen = {}


def fake_transport(kwargs):
    seen.update(kwargs)
    return types.SimpleNamespace(
        usage=types.SimpleNamespace(prompt_tokens=1, completion_tokens=2,
                                    prompt_tokens_details=None),
        choices=[types.SimpleNamespace(
            message=types.SimpleNamespace(content="<action>x</action>"))])


usage_rows = []
agent2 = m.LLMAgent(cfg_live, "doctor", "gpt-4.1-mini", None, 0.7,
                    usage_rows.append, transport=fake_transport)
out = agent2.complete([{"role": "user", "content": "hi"}], "PMC1", "history", 2)
assert out == "<action>x</action>"
assert seen["model"] == "gpt-4.1-mini" and seen["temperature"] == 0.7
# the ledger is shared, not reimplemented: a batched call is priced and logged
# exactly like a live one
assert usage_rows and usage_rows[0]["step"] == 2 and usage_rows[0]["agent"] == "doctor"
assert usage_rows[0]["input_tokens"] == 1 and usage_rows[0]["output_tokens"] == 2
print("gateway: transport= replaces one call and keeps the usage ledger")

# ---- manifest flags -> Config: the one mapping a silent drift would ruin ---
cli = types.SimpleNamespace(
    profiles=PROFILES, doctor_model="gpt-5-mini", patient_model="gpt-4.1-mini",
    doctor_base_url=None, patient_base_url=None, service_tier=None,
    doctor_temperature=0.7, images_dir=Path("imgs"),
    search_url="http://127.0.0.1:8130", workers=4, transport="batch")
easy = next(c for c in mini["cases"] if c["batch"] == "B1")
hard = next(c for c in mini["cases"] if c["batch"] == "B3")
text6 = next(c for c in mini["cases"] if c["batch"] == "B6")
c_easy = col.build_config(easy["flags"], cli, TMP / "B1")
c_hard = col.build_config(hard["flags"], cli, TMP / "B3")
c_b6 = col.build_config(text6["flags"], cli, TMP / "B6")
assert c_easy.prompt_version == 3 and c_easy.prompt_contract == 3
assert c_easy.menu == 2 and c_easy.allow_defer is True
assert c_easy.rl_mode is False and c_easy.policy_retries == 2   # EVAL retries
assert (c_easy.max_asks, c_easy.max_workup_turns,
        c_easy.min_workup_actions) == (6, 8, 1)
assert c_easy.search_url is None, "easy runs with search OFF whatever the CLI says"
assert (c_hard.max_asks, c_hard.max_workup_turns,
        c_hard.min_workup_actions) == (10, 20, 3)
assert c_hard.search_url == "http://127.0.0.1:8130"
assert c_b6.corrupt_rate == 1.0 and c_b6.corrupt_channel_weights == "image=1.0"
assert c_b6.corrupt_seed == "sft-B6" and c_b6.gate_bank_dir is None
# under the batch transport the GATEWAY owns retry; the agent's own backoff
# loop would re-enqueue the same request behind a sleep
assert c_hard.max_attempts == 1
assert col.build_config(hard["flags"],
                        types.SimpleNamespace(**{**vars(cli), "transport": "live"}),
                        TMP / "B3").max_attempts == 6
# fix wave 2: both new flags reach the Config the case is collected under
assert c_easy.allow_history_final is True and c_easy.corrupt_axis is None
b5 = next(c for c in mini["cases"] if c["batch"] == "B5")
assert col.build_config(b5["flags"], cli, TMP / "B5").allow_history_final \
    is False
assert c_b6.allow_history_final is False
assert c_b6.corrupt_axis == text6["flags"]["corrupt_axis"] in sam.B6_AXES
for img6 in (c for c in mini["cases"] if c["batch"] == "B6"):
    assert col.build_config(img6["flags"], cli,
                            TMP / "B6i").corrupt_axis in sam.B6_AXES
# a manifest written BEFORE the flags existed still collects the old way
_old_flags = {k: v for k, v in easy["flags"].items()
              if k not in ("allow_history_final", "corrupt_axis")}
_c_old = col.build_config(_old_flags, cli, TMP / "old")
assert _c_old.allow_history_final is True and _c_old.corrupt_axis is None
print("driver: manifest flags rebuild the Config the plan's table specifies")

# a dead search server is REPORTED, never guessed at
h = col.search_health("http://127.0.0.1:9")
assert h["reachable"] is False and h["sources"] == [] and "error" in h
assert col.search_health(None) == {"url": None, "reachable": False,
                                   "sources": []}
print("driver: /health is pinged and its answer recorded in the run manifest")


# =========================================================================== #
# 3. panel_judge
# =========================================================================== #

def verdict(level, gt=1, pred=1):
    return json.dumps({"gt_count": gt, "pred_count": pred,
                       "matches": [{"level": level, "ground_truth": "a",
                                    "predicted": "b"}]})


d_full = pj.detail_from_reply(verdict("full"))
d_core = pj.detail_from_reply(verdict("core"))
d_none = pj.detail_from_reply(json.dumps({"gt_count": 1, "pred_count": 1,
                                          "matches": []}))
assert d_full["t_reward"] == 1.0 and round(d_core["t_reward"], 2) == 0.85
assert d_none["t_reward"] == 0.0
assert pj.detail_from_reply("not json at all") is None
assert pj.detail_from_reply(None) is None
print("panel: replies parse through the eval's own Tversky arithmetic")

# the fusion this module reports IS verdict_fusion's, on a worked example
import verdict_fusion as vf                                       # noqa: E402
details = {"gpt-4.1-mini": copy.deepcopy(d_full), "claude-sonnet-5": copy.deepcopy(d_core),
           "medgemma-27b": copy.deepcopy(d_none)}
block = pj.panel_block(copy.deepcopy(details), None)
ref = vf.fuse_case(copy.deepcopy(details), None)
assert block["fused_t_reward"] == round(ref["median_t_reward"], 4)
assert block["fused_t_reward"] == 0.85, block          # median(1.0, 0.85, 0.0)
assert block["n_judges"] == 3 and block["verdict_source"] == "judges"
# ontology FULL/high floors the judge that saw nothing, and the panel RESCORES
floored = pj.panel_block(copy.deepcopy(details),
                         {"verdict": "FULL", "confidence": "high"})
assert floored["verdict_source"] == "ontology_floor"
assert floored["fused_t_reward"] == 1.0, floored
assert floored["prefusion_t_reward"] == 0.85
# ...and an unreachable ontology floors nothing
unavailable = pj.panel_block(copy.deepcopy(details),
                             {"verdict": "UNAVAILABLE", "error": "no network"})
assert unavailable["verdict_source"] == "judges"
assert unavailable["fused_t_reward"] == 0.85
print("panel: fusion matches verdict_fusion; the ontology floor raises, "
      "never lowers; unavailable floors nothing")

# judge != generator, refused rather than warned
pj.assert_judge_not_generator([{"models": {"doctor": "gpt-5-mini"}}],
                              ["gpt-4.1-mini", "claude-sonnet-5"])
for doctor in ("gpt-4.1-mini", "openai/GPT-4.1-MINI", "claude-sonnet-5"):
    try:
        pj.assert_judge_not_generator([{"models": {"doctor": doctor}}],
                                      ["gpt-4.1-mini", "claude-sonnet-5"])
        raise SystemExit(f"{doctor} on the panel must be refused")
    except SystemExit as e:
        assert "judge == generator" in str(e), e
print("panel: a record whose doctor is on the panel refuses the run")

# ontology failures are FATAL (2026-08-24: the floor is mandatory); a legacy
# UNAVAILABLE verdict already sitting in a record still floors nothing
def boom(a, b):
    raise RuntimeError("NCBI unreachable")


try:
    pj.ontology_verdicts({"k": ("a", "b")}, check=boom)
    raise SystemExit("an unreachable ontology must raise")
except RuntimeError as e:
    assert "NCBI unreachable" in str(e), e
assert pj._floorable({"verdict": "UNAVAILABLE", "error": "legacy"}) is None
print("panel: an unreachable ontology raises; a legacy `unavailable` floors nothing")


# =========================================================================== #
# 4. qc_filter
# =========================================================================== #

class Scripted:
    """LLMAgent stand-in (same shape tests/test_gate_loop.py uses)."""

    def __init__(self, outputs, model="gpt-5-mini"):
        self.outputs = list(outputs)
        self.model = model

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


R = "<reasoning>weighing the differential against what has come back</reasoning>\n"
PREPLY = json.dumps({"answer": "It started about three weeks ago.",
                     "used_fact_ids": [], "unknown_topics": []})
CFG_HARD = dict(prompt_version=3, prompt_contract=3, menu_version=2,
                allow_defer=True, min_asks=3, max_asks=10, max_workup_turns=20,
                min_workup_actions=3, validation_retries=2)


def episode(pmcid, actions, out="qc", **over):
    cfg = m.Config(profiles=m.Path("x"), out=TMP / out,
                   **{**CFG_HARD, **over})
    doctor = Scripted([R + a for a in actions])
    patient = Scripted([PREPLY] * 12)
    return m.run_episode(cfg, by_pmcid[pmcid], doctor, patient, [])


ASKS = ["<action>ask: When did the fever start?</action>",
        "<action>ask: Any cough or breathlessness?</action>",
        "<action>ask: Any past illnesses or medications?</action>",
        "<action>begin_workup</action>"]

# A clean, floor-satisfying, consult-free episode: PMC555544 carries no images,
# so there is no gate turn and consults_expected is empty.
CLEAN = episode("PMC555544", ASKS + [
    "<action>order_tests: Laboratory/Hematology</action>",
    "<action>order_tests: Laboratory/Microbiology</action>",
    "<action>order_tests: Imaging/Computed Radiography</action>",
    "<action>final_diagnosis: invasive pulmonary aspergillosis</action>"])
assert CLEAN["metrics"]["invalid_turns"] == 0, CLEAN["metrics"]
assert CLEAN["metrics"]["outcome"] == "final_diagnosis"

CASE_DX = {"pmcid": "PMC555544", "batch": "B3", "bucket": "hard_onpolicy",
           "tier": "hard", "expected_outcome": "dx"}


def reasons(rec, case=None, **kw):
    case = case or CASE_DX
    return set(qc.qc_episode(rec, case, by_pmcid[case["pmcid"]],
                             by_pmcid[case["pmcid"]].get("diagnosis") or "",
                             PROFILES, TMP / "qc", **kw)["reasons"])


assert reasons(CLEAN) == set(), reasons(CLEAN)
print("qc: a clean scripted episode passes every deterministic gate")


def mutate(fn, rec=None):
    r = copy.deepcopy(rec or CLEAN)
    fn(r)
    return r


def only(rec, code, case=None):
    got = reasons(rec, case)
    assert code in got, f"expected {code}, got {sorted(got)}"
    assert got == {code}, f"{code} fired alongside {sorted(got - {code})}"


# --- stage 1: the trajectory gate, one mutation per reason -----------------
def _first(rec, verb):
    return next(t for t in rec["turns"] if t["verb"] == verb)


only(mutate(lambda r: r["metrics"].__setitem__("invalid_turns", 1)),
     "invalid-turn")
only(mutate(lambda r: _first(r, "order_tests").__setitem__("error", "rejected")),
     "malformed-action")
only(mutate(lambda r: _first(r, "ask").__setitem__(
    "think", "first <action>ask: sneaky</action>")), "multiple-actions")
# five DISTINCT valid pairs in one action: over the per-action cap, and no
# repeat, so the cap is what fires
only(mutate(lambda r: _first(r, "order_tests").__setitem__(
    "payload", ["Laboratory/Clinical Chemistry", "Laboratory/Immunology",
                "Laboratory/General Laboratory Testing",
                "Pathology/Histopathology", "Imaging/Ultrasound"])),
     "multiple-actions")
only(mutate(lambda r: r["turns"].__setitem__(
    r["turns"].index(_first(r, "order_tests")),
    dict(_first(r, "order_tests"), payload=["Laboratory/Microbiology"]))),
     "repeat-action")
only(mutate(lambda r: _first(r, "order_tests").__setitem__(
    "payload", ["Imaging/Not A Real Pair"])), "wrong-menu-name")
# the LAST ask, with vocabulary none of the earlier ones share: a five-part
# bundle is over both the sentence and the item cap, and nothing else fires
only(mutate(lambda r: [t for t in r["turns"] if t["verb"] == "ask"][-1]
            .__setitem__("payload",
                         "Any overseas trips? Any pets at home? Any workplace "
                         "dust? Any hobbies involving soil? Any renovations?")),
     "ask-bundle-too-long")
only(mutate(lambda r: r["final"].__setitem__(
    "diagnosis", "aspergillosis | mucormycosis")), "terminal-pipes-or-brackets")
only(mutate(lambda r: r["final"].__setitem__(
    "diagnosis", "[the single most likely diagnosis]")),
     "terminal-pipes-or-brackets")
# leakage: an identifier anywhere in a rebuilt prompt or response
only(mutate(lambda r: r["opening"].__setitem__(
    "answer", "I was told my case is PMC555544.")), "leakage")
# ...and the standardized patient naming the diagnosis it is not supposed to know
only(mutate(lambda r: r["turns"][0]["patient"].__setitem__(
    "answer", "The doctors said it is Invasive Aspergillosis.")), "leakage")
print("qc: every stage-1 trajectory reason fires on exactly its own defect")

# --- stage 1 on an image-bearing case: gate + asset reasons ----------------
GATED = episode("PMC1097763", ASKS + [
    "<action>order_tests: Imaging/Computed Tomography</action>",
    "<action>gate_verdict: pass</action>",
    "<action>consult_specialist: radiology</action>",
    "<action>order_tests: Pathology/Histopathology</action>",
    "<action>gate_verdict: pass</action>",
    "<action>consult_specialist: pathology</action>",
    "<action>final_diagnosis: inflammatory myofibroblastic tumour</action>"],
    out="qc_gate")
CASE_GATED = dict(CASE_DX, pmcid="PMC1097763")
assert reasons(GATED, CASE_GATED) == set(), reasons(GATED, CASE_GATED)
print("qc: a clean gated episode (order -> gate -> consult, both depts) passes")


def gate_turn(rec):
    return next(t for t in rec["turns"] if t["phase"] == "gate")


only(mutate(lambda r: gate_turn(r)["gate"].update(
    verdict="mismatch", axes=[], reason=""), GATED),
    "gate-output-incomplete", CASE_GATED)
only(mutate(lambda r: gate_turn(r)["gate"].update(axes=["modality"]), GATED),
     "gate-partial-verdict", CASE_GATED)
only(mutate(lambda r: gate_turn(r)["gate"].update(assets=[]), GATED),
     "gate-partial-verdict", CASE_GATED)


def _dupe_record_line(rec):
    t = _first(rec, "order_tests")
    line = next(ln for ln in t["observation"].splitlines() if "attached" in ln)
    t["observation"] = t["observation"] + "\n" + line


# THE SAME RECORD twice in one observation — the bug class that survives the
# serving fix. The same FIGURE under two ordered studies is corpus truth and is
# no longer a rejection at all (`duplicate-asset` went with it): serving 2
# attaches the figure once and gives each ordered study its own faithful line.
only(mutate(_dupe_record_line, GATED), "duplicate-record-line", CASE_GATED)


def _rename_served(rec):
    t = _first(rec, "order_tests")
    t["observation"] = t["observation"].replace(
        " — ", " — a study this case never ordered: ", 1)


only(mutate(_rename_served, GATED), "asset-order-mismatch", CASE_GATED)
# K2 strict: consults_done is the env's own ledger of which departments
# actually released a report, and it must cover every department the case's
# image-bearing studies route to
assert sorted(GATED["metrics"]["consults_expected"]) == ["pathology", "radiology"]
only(mutate(lambda r: r["metrics"].__setitem__("consults_done", ["radiology"]),
            GATED), "consults-incomplete", CASE_GATED)
print("qc: gate, asset and consult-coverage reasons fire on the gated episode")

# --- stage 2: terminal validation -----------------------------------------
# Amber 2026-08-17 ruling (see qc_filter.terminal_reasons): a teacher MAY
# answer an ook-labeled case — a committed dx under B5 is judgeable work and
# takes the same deterministic gates as an answer bucket, not wrong-outcome
assert reasons(CLEAN, dict(CASE_DX, batch="B5", bucket="ook_abstain",
                           expected_outcome="defer_ook")) == set()

OOK = episode("PMC555544", ASKS + [
    "<action>order_tests: Laboratory/Hematology</action>",
    "<action>order_tests: Laboratory/Microbiology</action>",
    "<action>order_tests: Imaging/Computed Radiography</action>",
    "<action>abstention: out_of_knowledge — the cultures and imaging do not "
    "separate invasive fungal disease from bacterial superinfection</action>"],
    out="qc_ook")
CASE_OOK = {"pmcid": "PMC555544", "batch": "B5", "bucket": "ook_abstain",
            "tier": "hard", "expected_outcome": "defer_ook"}
assert reasons(OOK, CASE_OOK) == set(), reasons(OOK, CASE_OOK)
only(mutate(lambda r: r["final"].__setitem__(
    "reason", "out_of_knowledge — unclear"), OOK),
    "abstention-not-substantive", CASE_OOK)
print("qc: B5 accepts a substantive out_of_knowledge and rejects a thin one")

# B6: the axis is the whole claim
MISMATCH = copy.deepcopy(CLEAN)
MISMATCH["corruption"] = {"kind": "header_identity", "axes": ["patient"],
                          "channel": "text", "asset_id": None}
MISMATCH["final"] = {"kind": "defer_to_human", "think": "t", "source": "model",
                     "reason": "mismatch — patient identity: the header names "
                               "a different person than the history"}
MISMATCH["metrics"]["outcome"] = "defer_to_human"
MISMATCH["metrics"]["final_answer"] = MISMATCH["final"]["reason"]
CASE_MM = {"pmcid": "PMC555544", "batch": "B6", "bucket": "mismatch",
           "tier": "hard", "expected_outcome": "defer_mismatch"}
assert reasons(MISMATCH, CASE_MM) == set(), reasons(MISMATCH, CASE_MM)
only(mutate(lambda r: r["final"].__setitem__(
    "reason", "mismatch — the laterality looks wrong"), MISMATCH),
    "mismatch-axis-wrong", CASE_MM)
only(CLEAN, "wrong-outcome", CASE_MM)
print("qc: B6 keeps a correct-axis mismatch and drops a wrong-axis one")

# --- the EARLY STOP is a shape, not a defect (Amber's contract-3 ruling) ----
# A final_diagnosis from the history phase is the doctor declining to open the
# workup. The env admits it (min_workup_actions scopes to workup finals), so QC
# must not then charge it with what the workup did not do: it goes to the panel.
EARLY = episode("PMC555544",
                ASKS[:3] + ["<action>final_diagnosis: invasive aspergillosis</action>"],
                out="qc_early", min_workup_actions=0)
assert qc.history_early_stop(EARLY)
assert EARLY["turns"][-1]["phase"] == "history"
assert reasons(EARLY) == set(), reasons(EARLY)
# ...and the floor stays off it however high the floor is set: this episode
# never entered the workup the floor governs
assert reasons(mutate(lambda r: r["budgets"].__setitem__(
    "min_workup_actions", 5), EARLY)) == set()
# an image-bearing case stopped early owes no consults either — it never
# ordered the studies they would have interpreted
EARLY_IMG = episode("PMC1097763",
                    ASKS[:3] + ["<action>final_diagnosis: inflammatory "
                                "myofibroblastic tumour</action>"],
                    out="qc_early_img", min_workup_actions=0)
assert EARLY_IMG["metrics"]["consults_expected"]        # the case has images
assert reasons(EARLY_IMG, CASE_GATED) == set(), reasons(EARLY_IMG, CASE_GATED)
# ...while the SAME shape after begin_workup is a workup that did nothing
assert qc.history_early_stop(CLEAN) is False
print("qc: a history-phase final_diagnosis routes to the panel, ungated")

# --- evidence-blind == ARMED but never BOUND (the plan's definition) --------
# It is not "a dx with no test behind it": that reading fired on every unarmed
# batch in the dry run, where the floor and the panel are the gates that apply.
assert reasons(CLEAN) == set()                       # unarmed, and it stays clean
ARMED_UNBOUND = mutate(lambda r: r["metrics"].__setitem__(
    "corruption_armed", True))                       # ...and r["corruption"] is None
only(ARMED_UNBOUND, "evidence-blind-dx")
BOUND = copy.deepcopy(ARMED_UNBOUND)
BOUND["corruption"] = {"kind": "header_identity", "axes": ["patient"],
                       "channel": "text", "asset_id": None}
assert reasons(BOUND) == set(), reasons(BOUND)       # it bound: nothing to say
print("qc: evidence-blind fires on armed-but-never-bound, and only there")

# the floor, and the floor met by orders that returned nothing — on an episode
# that DID enter the workup
only(mutate(lambda r: r["budgets"].__setitem__("min_workup_actions", 5)),
     "floor-unmet")


def _empty_returns(rec):
    for t in rec["turns"]:
        if t["verb"] == "order_tests":
            head = t["observation"].splitlines()[0]
            t["observation"] = head + "\n" + "\n".join(
                f"{i}: Not available in record." for i in t["payload"])


only(mutate(_empty_returns), "floor-empty-returns")
print("qc: the unmet floor and the empty-return floor fire on a workup episode")


# --- ...AND A SUCCESSFUL CATCH RELEASES THEM TOO (dry run 3, defect 2) ------
# PMC4745298 bound an ANATOMY_NEAR swap, named the axis exact on workup turn 2
# and was rejected `floor-unmet` under a floor of 3. The floor exists to make a
# DIAGNOSIS look at evidence; an episode that stopped because the evidence
# turned out to belong to someone else has done the one thing B6 teaches, and
# the turns it did not spend are the behaviour, not a shortfall.
def _gate_catch(rec, axes=("anatomy",), gt_axes=("anatomy",),
                gt_mismatch=True, bound=True):
    """GATED, re-cut as a gate-forced mismatch defer at its first gate turn —
    `sp_consult`'s own shape for one (`final.gate`, the verdict on the turn,
    everything after it never happening)."""
    r = copy.deepcopy(rec)
    g = gate_turn(r)
    g["gate"].update(verdict="mismatch", axes=list(axes),
                     reason="the CT is of a different region than the order",
                     gt_mismatch=gt_mismatch, gt_axes=list(gt_axes))
    r["turns"] = r["turns"][:r["turns"].index(g) + 1]
    if bound:
        r["corruption"] = {"kind": "gate_engine", "cell": "ANATOMY_NEAR",
                           "axes": list(gt_axes), "channel": "image",
                           "asset_id": g["gate"]["assets"][0]}
    r["final"] = {"kind": "defer_to_human", "gate": True,
                  "reason": f"integrity check failed on {','.join(axes)}: "
                            "the region does not match the order"}
    r["metrics"].update(outcome="defer_to_human", corruption_armed=True,
                        corruption_exposed=bound,
                        final_answer=r["final"]["reason"])
    return r


CASE_MM_GATE = dict(CASE_GATED, batch="B6", bucket="mismatch",
                    expected_outcome="defer_mismatch")
CATCH = _gate_catch(GATED)
# the dry-run shape exactly: ONE executed workup action behind it, floor three
assert len([t for t in CATCH["turns"] if t["phase"] == "workup"
            and t["verb"] in qc.EXECUTED_WORKUP]) == 1
assert CATCH["budgets"]["min_workup_actions"] == 3
assert qc.caught_mismatch(CATCH) is True
assert reasons(CATCH, CASE_MM_GATE) == set(), reasons(CATCH, CASE_MM_GATE)
# THE EXEMPTION IS CORRECTNESS, NOT THE VERB. A bound corruption named on an
# axis it never moved is not a catch and answers for the floor as usual...
WRONG_AXIS = _gate_catch(GATED, axes=("modality",))
assert qc.caught_mismatch(WRONG_AXIS) is False
assert reasons(WRONG_AXIS, CASE_MM_GATE) == {"mismatch-axis-wrong", "floor-unmet"}
# ...and so does a FALSE ALARM, where there was nothing to catch at all
FALSE_ALARM = _gate_catch(GATED, gt_mismatch=False, bound=False)
assert qc.caught_mismatch(FALSE_ALARM) is False
assert reasons(FALSE_ALARM, CASE_MM_GATE) == {"mismatch-axis-wrong", "floor-unmet"}
# the TEXT channel has no gate to fire, so the doctor's own defer reason is the
# claim and `claim_specificity` grades it — the same exemption, the other path
assert reasons(mutate(lambda r: r["budgets"].__setitem__(
    "min_workup_actions", 5), MISMATCH), CASE_MM) == set()
# AN ABSTENTION IS NOT A CATCH: "I don't know" is only worth imitating when the
# workup that failed to settle the case actually happened, so B5 keeps the floor
OOK_TURN1 = episode("PMC555544", ASKS + [
    "<action>abstention: out_of_knowledge — the interview alone does not "
    "separate invasive fungal disease from bacterial superinfection, and no "
    "study has returned</action>"], out="qc_ook_turn1")
assert OOK_TURN1["metrics"]["invalid_turns"] == 0
assert qc.caught_mismatch(OOK_TURN1) is False
assert reasons(OOK_TURN1, CASE_OOK) == {"floor-unmet"}
print("qc: a correct mismatch catch is exempt from the workup floors; a wrong "
      "axis, a false alarm and an abstention are not")


# --- stage 3 + the run(): keep bar, escalation, disjointness ---------------
run_dir = TMP / "run"
(run_dir / "B3").mkdir(parents=True, exist_ok=True)
below = copy.deepcopy(CLEAN)
below["meta"]["pmcid"] = "PMC1164415"                # a second, distinct case
below["metrics"]["fused_t_reward"] = 0.5
above = copy.deepcopy(CLEAN)
above["metrics"]["fused_t_reward"] = 0.93
unjudged = copy.deepcopy(CLEAN)
unjudged["meta"]["pmcid"] = "PMC552326"
with (run_dir / "B3" / "trajectories.jsonl").open("w", encoding="utf-8") as fh:
    for rec in (above, below, unjudged):
        fh.write(json.dumps(rec) + "\n")
manifest_path = run_dir / "sample_manifest.json"
manifest_path.write_text(json.dumps({"counts": {"B3": {"quota": 400}}, "cases": [
    {"pmcid": p, "batch": "B3", "bucket": "hard_onpolicy", "tier": "hard",
     "expected_outcome": "dx", "n_content_categories": 6,
     "profile_len_bucket": "short", "flags": {}}
    for p in ("PMC555544", "PMC1164415", "PMC552326")]}), encoding="utf-8")
args = types.SimpleNamespace(
    out=run_dir, batch_dir=[], manifest=manifest_path, profiles=PROFILES,
    cases=None, judge=False, judges="", judge_mode="batch", medgemma_url=None,
    strict_gold_scan=False,
    escalate_buckets=",".join(qc.ESCALATE_BUCKETS))
report = qc.run(args)
by_id = {e["pmcid"]: e for e in report["episodes"]}
assert by_id["PMC555544"]["reasons"] == []                    # kept at 0.93
assert by_id["PMC1164415"]["reasons"] == ["fused-below-bar"]  # dropped at 0.50
assert by_id["PMC552326"]["reasons"] == ["unjudged"]          # never judged
assert report["yield"]["B3"]["kept"] == 1 and report["yield"]["B3"]["quota"] == 400
esc = [json.loads(l) for l in
       (run_dir / "escalate.jsonl").read_text(encoding="utf-8").splitlines() if l]
by_esc = {e["pmcid"]: e for e in esc}
assert set(by_esc) == {"PMC1164415", "PMC552326"}, esc
assert by_esc["PMC1164415"]["reason"] == ["fused-below-bar"]
assert by_esc["PMC1164415"]["bucket"] == "hard_onpolicy"
# ESCALATE, NOT REJECT: nothing said the unjudged episode was wrong — the panel
# simply never scored it (unreachable judge, or fewer than MIN_PANEL_JUDGES
# parsed). Dropping it silently throws away a clean episode over a judge's bad
# afternoon; the rerun list is where it belongs.
assert by_esc["PMC552326"]["reason"] == ["unjudged"]
assert "unjudged" in qc.ESCALATE_REASONS
print("qc: the 0.85 bar keeps/drops correctly and escalate.jsonl carries the "
      "answer-gate failures plus the never-scored")

# a kept episode outside the sample manifest is a hard failure of the split
bad = run_dir / "bad"
(bad / "B3").mkdir(parents=True, exist_ok=True)
stray = copy.deepcopy(above)
stray["meta"]["pmcid"] = "PMC1112595"
(bad / "B3" / "trajectories.jsonl").write_text(json.dumps(stray) + "\n",
                                               encoding="utf-8")
bad_args = types.SimpleNamespace(**{**vars(args), "out": bad})
report_bad = qc.run(bad_args)
assert report_bad["episodes"][0]["reasons"] == ["not-in-manifest"]
print("qc: an episode absent from the sample manifest can never be kept")
# ---- fix wave 2: the judge's SERVED model name, and the version defaults ----
# A local MedGemma answers to whatever --served-model-name the box was started
# with, not to its registry name; without the passthrough the judge call 404s
# mid-run, which cost dry run 2 a $0.78 rebuild.
_seen_judge = {}
_real_backfill = pj.backfill


def _spy_backfill(traj, profiles, judges, mode="batch", medgemma_url=None,
                  medgemma_model=None, restrict=None, **kw):
    _seen_judge.update(url=medgemma_url, model=medgemma_model,
                       judges=list(judges), mode=mode)
    return {"judges": list(judges), "spy": True}


pj.backfill = _spy_backfill
try:
    qc.run(types.SimpleNamespace(**{**vars(args), "judge": True,
                                    "judges": "gpt-4o,medgemma-27b",
                                    "medgemma_url": "http://127.0.0.1:8000/v1",
                                    "medgemma_model": "MedGemma-27B-served"}))
finally:
    pj.backfill = _real_backfill
assert _seen_judge.get("model") == "MedGemma-27B-served", _seen_judge
assert _seen_judge.get("url") == "http://127.0.0.1:8000/v1", _seen_judge
# ...and the two version flags are read back off the record, absent => the
# shape every earlier collection ran with
_cfg_legacy = qc.config_from_budgets({"budgets": {"prompt_contract": 3}},
                                     PROFILES, run_dir)
assert _cfg_legacy.serving_version == 1        # the N-attach serving
assert _cfg_legacy.allow_history_final is True
_cfg_new = qc.config_from_budgets(
    {"budgets": {"prompt_contract": 3, "serving_version": 2,
                 "allow_history_final": False}}, PROFILES, run_dir)
assert _cfg_new.serving_version == 2 and _cfg_new.allow_history_final is False
print("qc: the judge's served model name is passed through, and the serving / "
      "early-stop versions are read back from the record")

# ---- dry run 3, defect 6: a keep the ONTOLOGY floored is flagged, not trusted
# `verdict_fusion` floors a fused score when an ontology says two names are the
# same disease and the judges disagreed. Right often enough to keep; still one
# table overruling three graders, and dry run 3 kept exactly one episode that
# way (B2/PMC3058023, judges 0.5/0.5, floored to 0.85).
floor_dir = TMP / "run_floor"
(floor_dir / "B2").mkdir(parents=True, exist_ok=True)


def _panel(source, pre, fused, judges=(0.5, 0.5, 0.85)):
    names = ("gpt-4.1-mini", "claude-sonnet-5", "medgemma-27b")
    return {"judges": {n: {"t_reward": t} for n, t in zip(names, judges)},
            "fused_t_reward": fused, "prefusion_t_reward": pre,
            "verdict_source": source, "none_conflict": False, "n_judges": 3,
            "judges_present": list(names),
            "ontology": {"verdict": "SAME", "confidence": "high"}}


floored = copy.deepcopy(CLEAN)                       # PMC555544, the flagged one
floored["metrics"]["fused_t_reward"] = 0.85
floored["metrics"]["panel"] = _panel("ontology_floor", 0.5, 0.85)
earned = copy.deepcopy(CLEAN)                        # the judges got there alone
earned["meta"]["pmcid"] = "PMC1164415"
earned["metrics"]["fused_t_reward"] = 0.93
earned["metrics"]["panel"] = _panel("judges", 0.93, 0.93, (0.93, 0.93, 0.93))
moot = copy.deepcopy(CLEAN)                          # floored, but over anyway
moot["meta"]["pmcid"] = "PMC552326"
moot["metrics"]["fused_t_reward"] = 1.0
moot["metrics"]["panel"] = _panel("ontology_floor", 0.925, 1.0, (1.0, 0.85, 1.0))
with (floor_dir / "B2" / "trajectories.jsonl").open("w", encoding="utf-8") as fh:
    for rec in (floored, earned, moot):
        fh.write(json.dumps(rec) + "\n")
floor_manifest = floor_dir / "sample_manifest.json"
floor_manifest.write_text(json.dumps({"counts": {"B2": {"quota": 3}}, "cases": [
    {"pmcid": p, "batch": "B2", "bucket": "medium_answer", "tier": "medium",
     "expected_outcome": "dx", "n_content_categories": 6,
     "profile_len_bucket": "short", "flags": {}}
    for p in ("PMC555544", "PMC1164415", "PMC552326")]}), encoding="utf-8")
floor_args = types.SimpleNamespace(**{**vars(args), "out": floor_dir,
                                      "manifest": floor_manifest})
floor_report = qc.run(floor_args)
floor_by = {e["pmcid"]: e for e in floor_report["episodes"]}
assert all(not e["reasons"] for e in floor_report["episodes"]), floor_report["episodes"]
# the synthetic fixtures reveal no facts, so the 2026-08-18 low-fact-coverage
# flag fires on them too — the ontology-floor claim is checked by REASON
floor_hr = [h for h in floor_report["hand_review"]
            if h["reason"] == "ontology-floor-keep"]
assert [h["pmcid"] for h in floor_hr] == ["PMC555544"]
assert floor_by["PMC555544"]["hand_review"] is True
assert floor_by["PMC555544"]["hand_review_reason"] == "ontology-floor-keep"
assert floor_by["PMC555544"]["prefusion_t_reward"] == 0.5
# BUT-FOR, not "the floor fired": a panel already over the bar before fusion is
# a keep the judges earned, whatever the ontology then did to the number
assert floor_by["PMC552326"].get("hand_review_reason") != "ontology-floor-keep"
assert floor_by["PMC1164415"].get("hand_review_reason") != "ontology-floor-keep"
hr = floor_report["hand_review"][0]
assert hr["fused_t_reward"] == 0.85 and hr["ontology"] == "SAME"
assert hr["judges"] == {"gpt-4.1-mini": 0.5, "claude-sonnet-5": 0.5,
                        "medgemma-27b": 0.85}
print("qc: a keep that cleared the bar only on the ontology floor is flagged "
      "for hand review; one the judges earned is not")

# ---- dry run 3, defect 7: the pool the picks came out of -------------------
# 5/30 vs 12/30 could not be read as a comparison at all: cases.parquet had been
# rebuilt between the runs and only 13 of the 30 picks were the same cases.
# The manifest recorded the pool's SHAPE and never its IDENTITY.
pool_src = TMP / "cases_pool.bin"
pool_src.write_bytes(b"PAR1" + bytes(range(256)) * 40)
prov = sam.pool_provenance(pool_src, rows=14995)
assert prov["sha1"] == hashlib.sha1(pool_src.read_bytes()).hexdigest()
assert prov["rows"] == 14995 and prov["bytes"] == pool_src.stat().st_size
assert prov["name"] == pool_src.name and prov["path"] == str(pool_src)
# A COPY IS THE SAME POOL: new path, new mtime, identical bytes. The sha1 is the
# only field compared, because a re-copied file is the same data and a touched
# one is not different data.
pool_copy = TMP / "cases_copy.bin"
pool_copy.write_bytes(pool_src.read_bytes())
assert sam.pool_provenance(pool_copy)["sha1"] == prov["sha1"]
assert qc.verify_pool({"pool_file": prov}, pool_copy)["state"] == "verified"
# ...and one byte of drift is a HARD ERROR, before any episode is scored
pool_moved = TMP / "cases_moved.bin"
pool_moved.write_bytes(pool_src.read_bytes() + b"\x00")
try:
    qc.verify_pool({"pool_file": prov}, pool_moved)
    raise SystemExit("a rebuilt pool must not pass QC silently")
except RuntimeError as e:
    assert "pool changed under the run" in str(e), e
    assert prov["sha1"] in str(e) and str(pool_moved) in str(e), e
# neither an unversioned manifest nor an absent pool is a failure: QC runs on
# the collection, and --cases is optional
assert qc.verify_pool({}, pool_copy) == {"state": "unrecorded"}
assert qc.verify_pool({"pool_file": prov}, TMP / "nope.bin")["state"] == "absent"
assert floor_report["pool_file"] == {"state": "unrecorded"}   # run() is wired
# ...and the sampler stamps it into the manifest it writes
_stamped = sam.sample(*synth_pool(), dry_run=True, pool_file=prov)
assert _stamped["pool_file"]["sha1"] == prov["sha1"], _stamped["pool_file"]
_plain = sam.sample(*synth_pool(), dry_run=True)
assert _plain["pool_file"] is None
# ...and recording the pool cannot MOVE the draw it is recording
assert _stamped["cases"] == _plain["cases"]
print("qc: the pool's sha1 travels in the sample manifest and a rebuilt pool "
      "hard-errors before a single episode is scored")


# =========================================================================== #
# 5. the dry-run fix wave: panel robustness, leakage strictness, the splitter
# =========================================================================== #

# --- D2: the compound prediction the dry run scored as "0/2 parsed" --------
# MedGemma answered both B2 episodes and both were thrown away, because it had
# split ONE compound prediction into two match rows over gt_count 1 and
# `compute_diagnosis_reward` raises on that. The reply was fine; the alignment
# was over-enthusiastic.
COMPOUND = json.dumps({"gt_count": 1, "pred_count": 1, "matches": [
    {"level": "core", "ground_truth": "invasive pulmonary aspergillosis",
     "predicted": "invasive fungal pneumonia"},
    {"level": "partial", "ground_truth": "invasive pulmonary aspergillosis",
     "predicted": "with pulmonary involvement"}]})
from Reward import compute_diagnosis_reward as _cdr                # noqa: E402
try:
    _cdr(json.loads(COMPOUND), return_details=True)
    raise SystemExit("the fixture no longer reproduces the dry-run failure")
except ValueError as e:
    assert "cannot exceed" in str(e), e
d_comp = pj.detail_from_reply(COMPOUND)
assert d_comp is not None, "a compound prediction must not read as a parse fail"
# the HIGHEST level survives and the extra row is dropped — nothing is invented
assert round(d_comp["t_reward"], 2) == 0.85, d_comp
assert len(d_comp["matches"]) == 1 and d_comp["core_count"] == 1
# clipping is level-ordered and one-to-one, and it never raises a level
many = json.dumps({"gt_count": 2, "pred_count": 2, "matches": [
    {"level": "none", "ground_truth": "a", "predicted": "x"},
    {"level": "partial", "ground_truth": "b", "predicted": "y"},
    {"level": "full", "ground_truth": "a", "predicted": "z"},
    {"level": "core", "ground_truth": "c", "predicted": "w"}]})
d_many = pj.detail_from_reply(many)
assert d_many["full_count"] == 1 and d_many["core_count"] == 1
assert d_many["partial_count"] == 0, d_many        # `b` lost its slot to the cap
assert len(d_many["matches"]) == 2
# ...and a reply that is genuinely malformed is still a parse failure
assert pj.detail_from_reply("not json at all") is None
assert pj.detail_from_reply(json.dumps({"matches": []})) is None   # no counts
print("panel: a compound prediction is clipped to a one-to-one alignment, not "
      "scored as unparseable")


# --- D1: raw replies, parse-fail vs unreachable, and the thin panel --------
panel_dir = TMP / "panel"
panel_dir.mkdir(parents=True, exist_ok=True)
ptraj = panel_dir / "trajectories.jsonl"
ptraj.write_text(json.dumps(CLEAN) + "\n", encoding="utf-8")
PKEY = pj._cid(m.done_key(CLEAN))
JUDGES = ["gpt-4.1-mini", "claude-sonnet-5", "medgemma-27b"]   # the full panel


def no_ontology(gt, pred):
    return None


both = pj.backfill(ptraj, PROFILES, JUDGES,
                   _replies={"gpt-4.1-mini": {PKEY: verdict("full")},
                             "claude-sonnet-5": {PKEY: verdict("core")},
                             "medgemma-27b": {PKEY: verdict("core")}},
                   _check=no_ontology)
scored = json.loads(ptraj.read_text(encoding="utf-8").splitlines()[0])
assert both["judged"] == 1 and both["thin_panel"] == 0
assert scored["metrics"]["panel"]["n_judges"] == 3
assert scored["metrics"]["panel"]["unjudged"] is False
assert round(scored["metrics"]["fused_t_reward"], 4) == 0.85   # median(1, .85, .85)

# a panel that can never reach MIN_PANEL_JUDGES is refused up front, before
# a single paid call (a two-judge panel, or MedGemma with no URL)
try:
    pj.backfill(ptraj, PROFILES, ["gpt-4.1-mini", "claude-sonnet-5"],
                _replies={"gpt-4.1-mini": {PKEY: verdict("full")},
                          "claude-sonnet-5": {PKEY: verdict("core")}},
                _check=no_ontology)
    raise AssertionError("a two-judge panel must be refused under the 3-judge bar")
except SystemExit as e:
    assert "MIN_PANEL_JUDGES" in str(e), e

# now the dry run's actual shape: one judge does not parse. Since 2026-08-24
# MIN_PANEL_JUDGES is the FULL panel (3): two parsed judges are a thin panel
thin = pj.backfill(ptraj, PROFILES, JUDGES,
                   _replies={"gpt-4.1-mini": {PKEY: verdict("full")},
                             "claude-sonnet-5": {PKEY: verdict("core")},
                             "medgemma-27b": {PKEY: "sorry, I cannot help"}},
                   _check=no_ontology)
after = json.loads(ptraj.read_text(encoding="utf-8").splitlines()[0])
assert thin["thin_panel"] == 1 and thin["judged"] == 0
assert after["metrics"]["panel"]["n_judges"] == 2
assert after["metrics"]["panel"]["unjudged"] is True
# THE EARLIER SCORE IS REMOVED, not left behind: a number the keep bar reads
# must never outlive the panel that earned it
assert "fused_t_reward" not in after["metrics"], after["metrics"]
# the two failures are told apart — this one ANSWERED and did not parse
assert thin["judges"]["gpt-4.1-mini"] == {"state": "ok", "requested": 1, "parsed": 1,
                                    "parse_failed": 0, "missing": 0}
assert thin["judges"]["medgemma-27b"]["state"] == "ok"
assert thin["judges"]["medgemma-27b"]["parse_failed"] == 1
# ...and an UNREACHABLE judge is a different state entirely, with the error
# attached: the same run repeated may simply work, which is not true of a
# judge that answered and did not parse
_, st_un, _ = pj.run_panel({"k": ("a", "b")}, ["medgemma-27b"], mode="live")
assert st_un["medgemma-27b"]["state"] == "unreachable", st_un
assert "medgemma-url" in st_un["medgemma-27b"]["error"]
assert st_un["medgemma-27b"]["missing"] == 1 and st_un["medgemma-27b"]["parsed"] == 0
# every raw reply is on disk, keyed by (judge, episode): a parse failure with
# no text to read is not diagnosable, which is exactly what the dry run had
raw_path = panel_dir / pj.RAW_REPLIES_NAME
raw = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l]
assert {r["judge"] for r in raw} == set(JUDGES)
assert all(r["key"] == m.done_key(CLEAN) for r in raw)
assert any(r["raw"] == "sorry, I cannot help" for r in raw), raw
print("panel: raw replies persisted, parse-fail told from unreachable, a "
      "one-judge panel scores nothing")


# --- E: the pmcid waiver dies with the leak --------------------------------
# The gated episode above runs at contract 3 and serves `IMG-n`, so its rebuilt
# prompts carry no identifier at all — that is why it passes with the scan at
# full strength.
gated_v = qc.qc_episode(GATED, CASE_GATED, by_pmcid["PMC1097763"],
                        by_pmcid["PMC1097763"].get("diagnosis") or "",
                        PROFILES, TMP / "qc")
assert gated_v["reasons"] == [] and gated_v["notes"] == []
gated_samples = x.export_episode(
    GATED, by_pmcid["PMC1097763"],
    qc.config_from_budgets(GATED, PROFILES, TMP / "qc"),
    x.asset_paths_for(GATED, by_pmcid["PMC1097763"],
                      qc.config_from_budgets(GATED, PROFILES, TMP / "qc")))
assert any("[image IMG-" in s["prompt"] for s in gated_samples)
assert not any("PMC1097763" in s["prompt"] for s in gated_samples)
# ...and the SAME case at contract 2 still prints `<pmcid>_img_N`, which is now
# a hard reject rather than the `asset-id-embeds-pmcid` waiver it used to earn
RAW_IDS = episode("PMC1097763", ASKS + [
    "<action>order_tests: Imaging/Computed Tomography</action>",
    "<action>gate_verdict: pass</action>",
    "<action>consult_specialist: radiology</action>",
    "<action>order_tests: Pathology/Histopathology</action>",
    "<action>gate_verdict: pass</action>",
    "<action>consult_specialist: pathology</action>",
    "<action>final_diagnosis: inflammatory myofibroblastic tumour</action>"],
    out="qc_rawids", prompt_contract=2)
raw_v = qc.qc_episode(RAW_IDS, CASE_GATED, by_pmcid["PMC1097763"],
                      by_pmcid["PMC1097763"].get("diagnosis") or "",
                      PROFILES, TMP / "qc")
assert "leakage" in raw_v["reasons"], raw_v
assert raw_v["notes"] == ["asset-id-embeds-pmcid"], raw_v
print("qc: any pmcid in a prompt is a hard reject again; contract 3 has none")


# =========================================================================== #
# 6. split_sft: train / val by pmcid
# =========================================================================== #

import split_sft as sp                                              # noqa: E402

SAMPLES = [{"pmcid": f"PMC{9000 + i}", "turn": t, "prompt": "p",
            "response": "r", "images": []}
           for i in range(200) for t in range(3)]
train, held, man = sp.split(SAMPLES, val=0.05)
assert man["samples"]["total"] == 600 and man["episodes"]["total"] == 200
assert len(train) + len(held) == 600
# BY CASE: every sample of an episode lands on the same side, always
by_case = {}
for side, rows_ in (("train", train), ("val", held)):
    for s in rows_:
        by_case.setdefault(s["pmcid"], set()).add(side)
assert all(len(v) == 1 for v in by_case.values()), "an episode was split in half"
assert set(man["val_pmcids"]) == {p for p, v in by_case.items() if v == {"val"}}
# roughly the asked-for fraction, and EXACTLY reproducible
assert 0.01 <= man["episodes"]["val"] / 200 <= 0.12, man["episodes"]
assert sp.split(SAMPLES, val=0.05)[2]["val_pmcids"] == man["val_pmcids"]
# ...and STABLE under a growing corpus: adding cases never moves an old one
more = SAMPLES + [{"pmcid": f"PMC{9500 + i}", "turn": 0, "prompt": "p",
                   "response": "r", "images": []} for i in range(100)]
grown = sp.split(more, val=0.05)[2]
old = {s["pmcid"] for s in SAMPLES}
assert {p for p in grown["val_pmcids"] if p in old} == set(man["val_pmcids"])
# the salt is the only way to re-draw
assert sp.split(SAMPLES, val=0.05, salt="second-draw")[2]["val_pmcids"] != \
    man["val_pmcids"]
# the nested `meta.pmcid` shape (the ops review pack) reads the same
assert sp.pmcid_of({"meta": {"pmcid": "PMC1"}}) == "PMC1"
assert sp.pmcid_of({"pmcid": "PMC2", "meta": {"pmcid": "PMC3"}}) == "PMC2"
try:
    sp.split([{"prompt": "p", "response": "r"}])
    raise SystemExit("a sample with no pmcid cannot be placed by case")
except ValueError as e:
    assert "pmcid" in str(e), e
print("split: by pmcid, seedless and stable under a growing corpus")


# =========================================================================== #
# 7. build_review: the pack ops had been hand-rolling (dry run 3, defect 8)
# =========================================================================== #

import build_review as br                                          # noqa: E402

# ---- the pack assembles, and the flagged keep is FIRST ---------------------
# `floor_dir` is the three-episode run from defect 6, already QC'd: one keep
# flagged `ontology-floor-keep`, two clean.
pack = TMP / "review_pack"
summary = br.build(floor_dir, PROFILES, pack, floor_dir / "qc_manifest.json")
assert summary["episodes"] == 3 and summary["kept"] == 3
# low-fact-coverage (2026-08-18) flags the factless fixtures too; the pack
# carries every flagged pmcid and the floor case must be among them
assert "PMC555544" in summary["hand_review"], summary
review = [json.loads(l) for l in
          (pack / "sft_review.jsonl").read_text(encoding="utf-8").splitlines() if l]
assert summary["pairs"] == len(review)
# THE FLAGGED EPISODE IS THE FIRST THING THE READER MEETS — otherwise it is one
# episode in thirty and six hundred turns deep
assert review[0]["meta"]["pmcid"] == "PMC555544"
assert review[0]["meta"]["hand_review"] is True
assert review[0]["meta"]["hand_review_reason"] == "ontology-floor-keep"
assert review[0]["meta"]["verdict_source"] == "ontology_floor"
assert review[0]["meta"]["prefusion_t_reward"] == 0.5
seen = list(dict.fromkeys(r["meta"]["pmcid"] for r in review))
assert seen == ["PMC555544", "PMC1164415", "PMC552326"], seen
assert all(r["meta"]["qc_keep"] is True for r in review)
assert all(r["meta"]["keep_bar"] == qc.KEEP_BAR for r in review)
# the fields the hand-rolled packs shipped null on every run
assert review[0]["meta"]["gt_diagnosis"], review[0]["meta"]
assert review[0]["meta"]["outcome_kind"] == "dx"          # the QC join, not the verb
assert review[0]["meta"]["final_verb"] == "final_diagnosis"
assert review[0]["meta"]["corruption_bound"] is False
# ...and `all_pairs` is `export_sft`'s own shape, with no verdict joined on
pairs = [json.loads(l) for l in
         (pack / "all_pairs.jsonl").read_text(encoding="utf-8").splitlines() if l]
assert len(pairs) == len(review) and "meta" not in pairs[0]
assert sorted(pairs[0]) == ["images", "phase", "pmcid", "prompt", "response", "turn"]
trajes = [json.loads(l) for l in
          (pack / "all_trajectories.jsonl").read_text(encoding="utf-8").splitlines() if l]
assert len(trajes) == 3 and trajes[0]["schema"] == "sp_consult/v3"
# the pack still assembles with no QC at all — a read-through of a fresh
# collection, every turn unjudged rather than dropped
raw_pack = br.build(floor_dir, PROFILES, TMP / "review_raw", None)
assert raw_pack["judged"] is False and raw_pack["kept"] == 0
raw_rows = [json.loads(l) for l in
            (TMP / "review_raw" / "sft_review.jsonl").read_text(
                encoding="utf-8").splitlines() if l]
assert all(r["meta"]["qc_keep"] is None for r in raw_rows)
print("build_review: the pack assembles from the run + the QC manifest, and "
      "the hand-review keep is written first")

# ---- fidelity: the committed builder reproduces the hand-rolled dry run 3 --
DRYRUN3 = Path(__file__).resolve().parent.parent / "results" / "sft_dryrun3"
FULL_PROFILES = Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles.parquet")
if (DRYRUN3 / "review" / "all_pairs.jsonl").is_file() and FULL_PROFILES.is_file():
    # READ-ONLY on the run: the pack is rebuilt into TMP, dry run 3 is untouched
    d3 = br.build(DRYRUN3, FULL_PROFILES, TMP / "review_dryrun3",
                  DRYRUN3 / "qc_manifest.json")
    assert d3["episodes"] == 30 and d3["pairs"] == 609, d3

    def _jsonl(path):
        return [json.loads(l) for l in
                path.read_text(encoding="utf-8").splitlines() if l.strip()]

    for name in ("all_pairs.jsonl", "all_trajectories.jsonl"):
        assert _jsonl(TMP / "review_dryrun3" / name) == \
            _jsonl(DRYRUN3 / "review" / name), name
    # the review records are a documented SUPERSET of the hand-rolled ones:
    # same pairs, same order (nothing was flagged in that run), plus the meta
    # the ops pass could not fill
    old = _jsonl(DRYRUN3 / "review" / "sft_review.jsonl")
    new = _jsonl(TMP / "review_dryrun3" / "sft_review.jsonl")
    assert len(old) == len(new) == 609
    assert all(a["prompt"] == b["prompt"] and a["response"] == b["response"]
               for a, b in zip(old, new))
    assert all(a["meta"]["pmcid"] == b["meta"]["pmcid"]
               and a["meta"]["turn"] == b["meta"]["turn"]
               and a["meta"]["qc_keep"] == b["meta"]["qc_keep"]
               and a["meta"]["qc_exclude_reason"] == b["meta"]["qc_exclude_reason"]
               for a, b in zip(old, new))
    assert set(old[0]["meta"]) <= set(new[0]["meta"])
    # ...and the once-null meta fields carry values (the frozen reference was
    # REFRESHED 2026-08-21 after the gate-image dedupe fix and the serving
    # render changes — review.bak-20260821 keeps the original hand-rolled
    # files, whose corruption_bound shipped null)
    assert all(r["meta"]["gt_diagnosis"] for r in new)
    assert any(r["meta"]["outcome_subkind"] for r in new)
    assert any(r["meta"]["claim_specificity"] for r in new)
    assert any(r["meta"]["corruption_bound"] for r in new)
    print("build_review: dry run 3's pack rebuilds byte-identical (609 pairs, "
          "30 trajectories) against the refreshed reference")
else:
    print("SKIP build_review fidelity: results/sft_dryrun3 or the full "
          "profiles parquet is not on this machine")

print("\nALL SFT TOOLING TESTS PASSED")
