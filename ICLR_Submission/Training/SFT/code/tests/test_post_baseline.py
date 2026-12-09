"""post_baseline grid tests (Amber 2026-08-17: post-treatment findings are
evidence, not leakage — serving them closes a real information loss: 43% of
profiles carry them). Style of test_panel_assets.py: module-level asserts over
the 30-row profile sample.

The contract under test:
  * flag OFF (default, and absent from every budgets dict written before the
    knob): parse is byte-identical — zero post-treatment records anywhere.
  * flag ON: every Post_Baseline_Findings entry whose section is one of the
    five known ones becomes an ordinary Record through the SAME classify/serve
    path as its baseline siblings — same bridge, same menu pairs, same
    specialist table — with an honest "(post-treatment)" tag on the served
    name (entry timepoint appended when present). Unknown sections stay
    unserved (fail open).
  * the corruption rng is untouched either way: armed / bind_k / channel of a
    seeded case must not move when the flag flips (the block runs before the
    rng exists).
"""
import json
import sys

sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m

PROFILES = m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl")
rows = m.load_profiles(PROFILES)

KNOWN = set(m.TEST_SECTIONS) | {"Physical_Examination_Findings"}
TAG = "(post-treatment"


def pb_entries(row):
    pb = row.get("Post_Baseline_Findings")
    if isinstance(pb, str):
        pb = json.loads(pb)
    return pb or []


cfg_off = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                   prompt_contract=3, menu_version=2)
cfg_on = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                  prompt_contract=3, menu_version=2, post_baseline=True)

# --- A: flag OFF serves nothing post-treatment, ever -------------------------
for row in rows:
    ep = m.parse_profile(row, cfg_off)
    assert not any(TAG in r.name for r in ep.records), row["pmcid"]

# --- B: flag ON serves exactly the known-section entries, tagged, routed -----
covered = 0
for row in rows:
    entries = pb_entries(row)
    ep_off = m.parse_profile(row, cfg_off)
    ep_on = m.parse_profile(row, cfg_on)
    tagged = [r for r in ep_on.records if TAG in r.name]
    want = [e for e in entries if str(e.get("section") or "") in KNOWN]
    assert len(tagged) == len(want), (row["pmcid"], len(tagged), len(want))
    # the baseline records are untouched, in order, ahead of the new ones
    assert [(r.l1, r.category, r.name) for r in ep_on.records[:len(ep_off.records)]] \
        == [(r.l1, r.category, r.name) for r in ep_off.records], row["pmcid"]
    for r in tagged:
        covered += 1
        if r.l1 == "Physical_Examination":
            continue                       # same classify_pe space as baseline
        # totality: every served test pair routes to a department
        assert (r.l1, r.category) in m.SPECIALIST_OF, (row["pmcid"], r.l1,
                                                       r.category)
assert covered > 0, "sample has no post_baseline entries to test"

# --- C: findings + timepoint surface on the record ---------------------------
row = next(r for r in rows if any(
    e.get("timepoint") for e in pb_entries(r)))
ep = m.parse_profile(row, cfg_on)
timed = [r for r in ep.records
         if TAG in r.name and "—" in r.name.split("(post-treatment", 1)[1]]
assert timed, "a timepoint-bearing entry must render it in the tag"
for r in ep.records:
    if TAG in r.name:
        src = next(e for e in pb_entries(row)
                   if (e.get("findings") or "") == r.findings)
        assert src, (row["pmcid"], r.name)

# --- D: information gain is real — a category the baseline grid lacked -------
gained = False
for row in rows:
    ep_off = m.parse_profile(row, cfg_off)
    ep_on = m.parse_profile(row, cfg_on)
    off_pairs = {(r.l1, r.category) for r in ep_off.records}
    on_pairs = {(r.l1, r.category) for r in ep_on.records}
    if on_pairs - off_pairs:
        gained = True
        break
assert gained, "flag ON should make at least one new category orderable somewhere"

# --- E: corruption rng invariance (armed / bind_k / channel identical) -------
cfg_coff = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                    prompt_contract=3, menu_version=2, corrupt_rate=1.0,
                    corrupt_seed="pbtest")
cfg_con = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                   prompt_contract=3, menu_version=2, corrupt_rate=1.0,
                   corrupt_seed="pbtest", post_baseline=True)
pool = [("PMCX", "imgX", "path")]  # arming predicate needs a non-empty pool
for row in rows:
    a = m.parse_profile(row, cfg_coff, swap_pool=pool)
    b = m.parse_profile(row, cfg_con, swap_pool=pool)
    assert (a.corruption_armed, a.corrupt_bind_k, a.corrupt_channel) == \
        (b.corruption_armed, b.corrupt_bind_k, b.corrupt_channel), row["pmcid"]

# --- F: provenance — the budgets literal records the knob --------------------
import inspect
src = inspect.getsource(m)
assert '"post_baseline": cfg.post_baseline' in src

print("post_baseline grid: all tests passed "
      f"({covered} post-treatment records across the sample)")
