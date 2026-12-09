"""v4 redesign tests: begin_workup, rl_mode forfeit, prompt v3, anchors."""
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import types
sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m
import analyze_ab as ab
import export_sft as x
import export_gigpo as gx
import score_records as sr

# THIS SUITE TESTS THE FLOOR-ERA CONTRACT. It was written when min_asks
# defaulted to 3 and byte-compares records collected under that floor; the
# 2026-08-17 default drop to 0 (no floors anywhere) is covered by
# tests/test_min_asks_drop.py. Pin the suite-local default back to 3 via a
# real subclass, so late importers (dual_viewer etc.) that call
# dataclasses.fields(Config) at module level still see a dataclass, and
# dataclasses.replace keeps working on instances. Explicit min_asks passes
# in the grid sweeps are untouched by setdefault.
_RealConfig = m.Config


class _FloorEraConfig(_RealConfig):
    __slots__ = ()

    def __init__(self, *a, **kw):
        kw.setdefault("min_asks", 3)
        super().__init__(*a, **kw)


m.Config = _FloorEraConfig

PROFILES = m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl")
rows = m.load_profiles(PROFILES)
cfg3 = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3)
cfg2 = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2)
# rl_mode implies a frozen opening (Task 5), which writes under cfg.state — so
# every rl_mode config below gets its OWN real out dir: a shared one would serve
# one episode's opening to the next, and a repo-relative one would outlive the run
TMP = m.Path(tempfile.mkdtemp())
ep = m.parse_profile(rows[0], cfg3)
deck = m.new_deck(ep)

# --- Task 1: begin_workup ---
assert "begin_workup" in m.VERBS
# bare list-verb payload parses to [] instead of erroring (phase decides)
th, vb, pl, err = m.parse_doctor(
    "<reasoning>r</reasoning><action>physical_examination</action>")
assert err is None and vb == "physical_examination" and pl == []
# v3 history prompt advertises begin_workup, never the executable workup verbs —
# but only once min_asks is met: while the thin-history floor would REJECT the
# transition, the menu says so in words instead of offering it (see the
# gate-aware menu section below)
hp3 = m.render_history_prompt(cfg3, ep, deck, [], cfg3.min_asks)
assert "<action>begin_workup</action>" in hp3
assert "physical_examination" not in hp3 and "order_tests" not in hp3
hp3_thin = m.render_history_prompt(cfg3, ep, deck, [], 0)
assert "<action>begin_workup</action>" not in hp3_thin
assert "begin_workup becomes available after at least 3 question(s)." in hp3_thin
# v2 unchanged
hp2 = m.render_history_prompt(cfg2, ep, deck, [], 0)
assert "begin the diagnostic workup" in hp2 and "begin_workup</action>" not in hp2
# ask line struck once asks are exhausted (state-conditional menu)
hp3_done = m.render_history_prompt(cfg3, ep, deck, [], cfg3.max_asks)
assert "<action>ask:" not in hp3_done and "<action>begin_workup</action>" in hp3_done
# validate: begin_workup history-only, gated by min_asks
env = m.Env(cfg3, ep)
assert env.validate("begin_workup", None, "history", 0, False) is not None  # min_asks=3
assert env.validate("begin_workup", None, "history", 3, False) is None
assert env.validate("begin_workup", None, "workup", 3, False) is not None
# workup phase: empty category list now rejected by validate (moved from parser)
assert env.validate("physical_examination", [], "workup", 3, False) is not None
assert env.validate("order_tests", [], "workup", 3, False) is not None
# ...but v<=2 keeps the parser's frozen wording, since the rejection string is
# fed back to the model in the retry prompt (v2 A/B arm must stay byte-stable)
env2 = m.Env(cfg2, m.parse_profile(rows[0], cfg2))
assert env2.validate("physical_examination", [], "workup", 3, False) == \
    "the action needs a comma-separated category list"
assert env2.validate("order_tests", [], "workup", 3, False) == \
    "the action needs a comma-separated category list"
assert env.validate("physical_examination", [], "workup", 3, False) == \
    "give 1-4 examination categories from the menu"
assert env.validate("order_tests", [], "workup", 3, False) == \
    "give 1-4 L1/L2 test pairs from the menu, e.g. Laboratory/Hematology"
# begin_workup is v3-only: v<=2 keeps rejecting it as an unknown action, the
# way parse_doctor did before the verb joined VERBS (v3 stays None, above)
assert env2.validate("begin_workup", None, "history", 3, False) == (
    "unknown action 'begin_workup'; admissible: ask, physical_examination, "
    "order_tests, consult_specialist, search, defer_to_human, final_diagnosis")


# --- Task 1: the transition turn inside run_episode (no network) ---
class Scripted:
    """Stands in for LLMAgent: returns queued outputs; records prompts."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.model = "scripted"
        self.prompts = []
        self.phases = []               # one entry per policy call (retries too)
        self.steps = []                # env step id the call was tagged with
        self.n_imgs = []

    def complete(self, messages, pmcid, phase, step=None):
        content = messages[-1]["content"]
        # text parts only, verbatim: prompts[] is byte-compared against the
        # exporter's replay, so no marker may be spliced into it
        self.prompts.append(content if isinstance(content, str) else "".join(
            p["text"] for p in content if p.get("type") == "text"))
        self.n_imgs.append(0 if isinstance(content, str) else
                           sum(1 for p in content
                               if p.get("type") == "image_url"))
        self.phases.append(phase)
        self.steps.append(step)
        return self.outputs.pop(0)


R = "<reasoning>scripted</reasoning>\n"
doctor = Scripted([
    R + "<action>ask: When did the pain start and how has it changed?</action>",
    R + "<action>ask: What tests or operations have you already had?</action>",
    R + "<action>ask: Any other conditions, medications, or family illness?</action>",
    R + "<action>physical_examination: abdomen, vital signs</action>",  # blind
    R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
preply = json.dumps({"answer": "It began suddenly.",
                     "used_fact_ids": ["CC-01"], "unknown_topics": []})
rec = m.run_episode(cfg3, rows[0], doctor, Scripted([preply] * 4), [])

tr = rec["turns"][3]                       # the pre-menu workup verb, coerced
assert tr["verb"] == "begin_workup" and tr["phase"] == "history", tr
assert tr["coerced_from"] == "physical_examination: abdomen, vital signs", tr
assert tr["observation"] == ("Interview closed. The examination and test "
                             "menus follow next turn."), tr["observation"]
assert tr["remaining"] == cfg3.max_workup_turns                 # zero-cost
nxt = rec["turns"][4]                      # first EXECUTED workup action
assert nxt["verb"] == "order_tests" and nxt["phase"] == "workup", nxt
assert nxt["remaining"] == cfg3.max_workup_turns - 1, nxt
assert "coerced_from" not in nxt
assert "Laboratory/Hematology" in doctor.prompts[4]     # it saw the menus
assert "Laboratory/Hematology" not in doctor.prompts[3]  # the slip did not
print("TASK 1 PASSED")


# --- Task 2: rl_mode retry policy ---
cfg_rl = m.Config(profiles=m.Path("x"), out=TMP / "rl", prompt_version=3,
                  rl_mode=True)
assert cfg_rl.policy_retries == 0 and cfg3.policy_retries == cfg3.validation_retries
# forfeit observation carries the validator reason
reason = "unknown examination categories ['armz']; use exact menu names"
obs = m.forfeit_observation(reason)
assert obs == f"Invalid action ({reason}); the turn was forfeited."
assert m.forfeit_observation(None) == \
    "Invalid action (unparseable output); the turn was forfeited."
assert m.INVALID_PENALTY == -0.1
# the cap guards pathological payloads only: a real validator string keeps its
# recovery instruction, which under rl_mode is the policy's only feedback
pairs_err = env.validate("order_tests", ["Laboratory/Nonexistent Panel"] * 4,
                         "workup", 3, False)
assert 160 < len(pairs_err) <= 300, len(pairs_err)
assert m.forfeit_observation(pairs_err).endswith(
    "e.g. Laboratory/Hematology); the turn was forfeited."), pairs_err
assert len(m.forfeit_observation("z" * 400)) == 300 + len(
    "Invalid action (); the turn was forfeited.")

# rollout: exactly one policy call per turn; an invalid action forfeits it.
# Turn 1 is a pre-menu slip coerced to begin_workup, which validate then rejects
# (history too thin); turn 5 is a bare list verb with the menus already visible.
doc_rl = Scripted([
    R + "<action>physical_examination: abdomen</action>",
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>physical_examination</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_rl = m.run_episode(cfg_rl, rows[0], doc_rl, Scripted([preply] * 3), [])
assert len(doc_rl.prompts) == len(rec_rl["turns"]) == 6, len(doc_rl.prompts)
too_thin = env.validate("begin_workup", None, "history", 0, False)
t_a = rec_rl["turns"][0]
assert t_a["verb"] == "invalid" and t_a["phase"] == "history"
assert t_a["reward"] == m.INVALID_PENALTY and t_a["error"] == too_thin
assert t_a["observation"] == m.forfeit_observation(too_thin), t_a["observation"]
# folded-in fix: a coerced-then-forfeited turn keeps the action really emitted
assert t_a["coerced_from"] == "physical_examination: abdomen", t_a
assert t_a["payload"] == ""
t_b = rec_rl["turns"][4]
assert t_b["verb"] == "invalid" and t_b["phase"] == "workup"
assert t_b["reward"] == m.INVALID_PENALTY and "coerced_from" not in t_b
assert t_b["payload"] == ""                    # empty list verb, not "[]"
assert rec_rl["turns"][3]["verb"] == "begin_workup"      # transition turn: 0.0
assert all(t["reward"] == 0.0 for t in rec_rl["turns"] if t["verb"] != "invalid")
assert rec_rl["metrics"]["invalid_turns"] == 2
assert rec_rl["metrics"]["step_reward_sum"] == -0.2

# rl_mode=False is unchanged: one turn may still cost three policy calls
doc_re = Scripted([R + "<action>frobnicate: x</action>"] * 3 + [
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_re = m.run_episode(cfg3, rows[0], doc_re, Scripted([preply] * 3), [])
assert len(doc_re.prompts) == 6 and len(rec_re["turns"]) == 4
assert rec_re["metrics"]["doctor_retries"] == 3
assert rec_re["turns"][0]["observation"].startswith(
    "Invalid action (unknown action 'frobnicate'"), rec_re["turns"][0]
# ...but the frozen non-RL v<=2 arm keeps the bare wording: a workup forfeit is
# replayed into every later prompt, so the reason would change what v2 sees
doc_v2 = Scripted([R + "<action>frobnicate: x</action>"] * 3 + [
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_v2 = m.run_episode(cfg2, rows[0], doc_v2, Scripted([preply] * 3), [])
assert rec_v2["turns"][0]["observation"] == "Invalid action; the turn was forfeited."
assert rec_v2["turns"][0]["reward"] == m.INVALID_PENALTY   # still priced
doc_v2rl = Scripted([
    R + "<action>frobnicate: x</action>",
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
cfg2_rl = m.Config(profiles=m.Path("x"), out=TMP / "v2rl", prompt_version=2,
                   rl_mode=True)
rec_v2rl = m.run_episode(cfg2_rl, rows[0], doc_v2rl, Scripted([preply] * 4), [])
assert rec_v2rl["turns"][0]["observation"].startswith(
    "Invalid action (unknown action 'frobnicate'")   # rl_mode always explains

# gate turn: same zero-retry policy; format penalty separate from gate.reward
gate_head = [R + "<action>ask: When did the pain start?</action>",
             R + "<action>ask: What medicines are you taking?</action>",
             R + "<action>ask: Has anyone in the family been ill?</action>",
             R + "<action>begin_workup</action>",
             R + "<action>order_tests: Imaging/Computed Tomography</action>"]
gate_tail = [R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"]
doc_g = Scripted(gate_head + [R + "<action>not a verdict</action>"] + gate_tail)
rec_g = m.run_episode(cfg_rl, rows[0], doc_g, Scripted([preply] * 4), [])
assert doc_g.phases.count("gate") == 1, doc_g.phases      # no gate retry
g = next(t for t in rec_g["turns"] if t["phase"] == "gate")
assert g["reward"] == m.INVALID_PENALTY                   # format penalty
assert g["gate"]["verdict"] == "pass" and g["gate"]["reward"] == 1.0
assert rec_g["metrics"]["invalid_turns"] == 0             # doctor turns only...
assert rec_g["metrics"]["step_reward_sum"] == -0.1        # ...but priced here
doc_h = Scripted(gate_head + [R + "<action>gate_verdict: pass</action>"]
                 + gate_tail)
rec_h = m.run_episode(cfg_rl, rows[0], doc_h, Scripted([preply] * 4), [])
gh = next(t for t in rec_h["turns"] if t["phase"] == "gate")
assert gh["reward"] == 0.0 and gh["gate"]["reward"] == 1.0
assert rec_h["metrics"]["invalid_turns"] == 0
assert rec_h["metrics"]["step_reward_sum"] == 0.0

# the one turn the runner synthesizes (budget spent, output still invalid) is a
# format failure too: it is priced like any other, the outcome is scored apart
cfg_tiny = m.Config(profiles=m.Path("x"), out=TMP / "tiny", prompt_version=3,
                    rl_mode=True, max_workup_turns=1)
doc_t = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
    R + "<action>frobnicate: x</action>"])          # budget spent -> must_end
rec_t = m.run_episode(cfg_tiny, rows[0], doc_t, Scripted([preply] * 4), [])
last = rec_t["turns"][-1]
assert last["verb"] == "final_diagnosis" and last["fallback"] is True
assert last["payload"] == "undetermined" and last["reward"] == m.INVALID_PENALTY
assert rec_t["metrics"]["step_reward_sum"] == -0.1
assert last["error"].startswith("unknown action 'frobnicate'"), last  # auditable

# the SFT export replays the forfeit the policy actually saw: an rl_mode workup
# forfeit puts the reason into every later prompt, so pairs rebuilt from the old
# literal would be off-policy in the one mode that exists to guarantee they are
samples = x.export_episode(rec_rl, rows[0], cfg_rl, {})
assert rec_rl["turns"][4]["observation"] in samples[-1]["prompt"], samples[-1]
assert "Invalid action; the turn was forfeited." not in samples[-1]["prompt"]
old = json.loads(json.dumps(rec_rl))           # a pre-Task-2 record
del old["turns"][4]["observation"]
assert "Invalid action; the turn was forfeited." in \
    x.export_episode(old, rows[0], cfg_rl, {})[-1]["prompt"]
print("TASK 2 PASSED")


# --- Task 3: workup prompt v3 ---
env3 = m.Env(cfg3, ep)
wp3_first = m.render_workup_prompt(cfg3, ep, deck, [], 20, env=env3, wk_used=0)
wp3_later = m.render_workup_prompt(cfg3, ep, deck,
                                   [{"verb": "physical_examination",
                                     "payload_text": "abdomen",
                                     "observation_text": "x"}],
                                   19, env=env3, wk_used=1)
# static-first ordering: menu before the dynamic record ("Laboratory/Hematology"
# also occurs inside the full rules, so the menu header is the load-bearing one)
assert wp3_first.index("Laboratory/Hematology") < wp3_first.index("Patient history:")
assert wp3_first.index("Your admissible actions are:") \
    < wp3_first.index("Patient history:")
assert wp3_first.index("Patient history:") < wp3_first.index("Workup so far")
# rules: full on the first workup turn, brief afterwards
assert "AUXILIARY TESTS (order in escalating rounds)" in wp3_first
assert "AUXILIARY TESTS" not in wp3_later and "baseline labs -> targeted labs" in wp3_later
# the rules block stays the static prefix: it precedes the menu, which precedes
# every dynamic field, so vLLM caches the whole head across the 20-turn horizon
assert wp3_later.index("RULE:") < wp3_later.index("Laboratory/Hematology")
assert wp3_first.index("GENERAL RULE") < wp3_first.index("Laboratory/Hematology")
# affordance lines present and deterministic, in the dynamic zone after the log
assert "Already used (inadmissible, never repeat):" in wp3_later
assert "Studies awaiting interpretation:" in wp3_later
assert wp3_later.index("Workup so far") < wp3_later.index("Already used") \
    < wp3_later.index("Studies awaiting interpretation:") \
    < wp3_later.index("workup action(s) remaining")
assert wp3_later.index("workup action(s) remaining") < wp3_later.index("<reasoning>")
assert "You have 19 workup action(s) remaining" in wp3_later
assert "Already used (inadmissible, never repeat): (none yet)" in wp3_first
env3.used.add("physical_examination:abdomen")
assert "physical_examination: abdomen" in m.render_used_line(env3)
assert m.render_awaiting_line(env3) == "(none)"
# both verbs, sorted inside each, order_tests after physical_examination
env3.used.update({"physical_examination:vital signs",
                  "order_tests:laboratory/hematology", "search:whatever"})
assert m.render_used_line(env3) == ("physical_examination: abdomen, vital signs; "
                                    "order_tests: laboratory/hematology")
# awaiting: gated at pv>=2 — an unverified asset is not offered for consult
img = m.Record(l1="Imaging", category="Computed Tomography", name="CT abdomen",
               findings="mass", asset_id="IMG-1", asset_path="x.png",
               asset_category="radiology", rid=901)
env3.returned_assets.append(img)
assert m.render_awaiting_line(env3) == "(none)"            # not gate-passed yet
env3.verified.add("IMG-1")                                 # the gate is per IMAGE
assert m.render_awaiting_line(env3) == \
    "IMG-1 (CT abdomen) -> consult radiology"
env3.released.add(img.rid)                                 # ...release per RECORD
assert m.render_awaiting_line(env3) == "(none)"            # already interpreted
# a SECOND record on the same image is a separate reading, and releasing the
# first one does not take it: this is the V2 bug, at renderer level
shared = m.Record(l1="Pathology", category="Histopathology", name="Core biopsy",
                  findings="spindle cells", asset_id="IMG-1",
                  asset_path="x.png", asset_category="pathology", rid=902)
env3.returned_assets.append(shared)
assert m.render_awaiting_line(env3) == \
    "IMG-1 (Core biopsy) -> consult pathology"
env3.released.add(shared.rid)
assert m.render_awaiting_line(env3) == "(none)"
env3.returned_assets.remove(shared)
env3.released.discard(shared.rid)
# a pair outside the vocabulary FAILS LOUD rather than naming a vague
# affordance: "the matching specialist" was an affordance the doctor could not
# act on, and a fallback department would have released the wrong report while
# the routing ground truth still claimed to be exact
odd = m.Record(l1="Imaging", category="Other", name="odd study", findings="f",
               asset_id="IMG-2", asset_path="y.png", asset_category="mystery",
               rid=903)
env3.returned_assets.append(odd)
env3.verified.add("IMG-2")
try:
    m.render_awaiting_line(env3)
    raise AssertionError("an unknown (l1, category) must not route silently")
except KeyError as e:
    assert "no specialist for ('Imaging', 'Other')" in str(e), e
env3.returned_assets.remove(odd)
env3.verified.discard("IMG-2")
# ...and a v1 env (ungated) offers the study without an integrity pass
env1 = m.Env(m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=1), ep)
env1.returned_assets.append(img)
assert m.render_awaiting_line(env1) == "IMG-1 (CT abdomen) -> consult radiology"
# v2 render path byte-stable (no env kwarg)
wp2 = m.render_workup_prompt(cfg2, ep, deck, [], 20)
assert "GENERAL RULE" in wp2 and "Already used" not in wp2
assert wp2.index("Patient history:") < wp2.index("Your admissible actions are:")
# the runner feeds env/wk_used through: full rules on the first workup prompt,
# brief + affordances on every later one (episode replayed from the Task 1 run)
wk_prompts = [p for p, ph in zip(doctor.prompts, doctor.phases) if ph == "workup"]
assert len(wk_prompts) >= 2, len(wk_prompts)
assert "AUXILIARY TESTS (order in escalating rounds)" in wk_prompts[0]
assert "Already used (inadmissible, never repeat): (none yet)" in wk_prompts[0]
assert "AUXILIARY TESTS" not in wk_prompts[1]
assert "order_tests: laboratory/clinical chemistry" in wk_prompts[1], wk_prompts[1]
# affordance lifecycle through a real v3 episode: order -> gate -> consult, the
# awaiting line offering exactly the consult the validator would accept
doc_aff = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_aff = m.run_episode(cfg3, rows[0], doc_aff, Scripted([preply] * 4), [])
aff = [p for p, ph in zip(doc_aff.prompts, doc_aff.phases) if ph == "workup"]
assert len(aff) == 3, len(aff)
assert "Studies awaiting interpretation: (none)" in aff[0]        # nothing yet
assert "Studies awaiting interpretation: PMC1097763_img_1" in aff[1] and \
    "-> consult radiology" in aff[1]                              # gate passed
assert "Already used (inadmissible, never repeat): order_tests: " \
       "imaging/computed tomography" in aff[1]
assert "Studies awaiting interpretation: (none)" in aff[2]        # released
assert rec_aff["final"]["kind"] == "final_diagnosis", rec_aff["final"]
print("v3 first:", len(wp3_first.split()), "v3 later:", len(wp3_later.split()))
assert len(wp3_first.split()) - len(wp3_later.split()) >= 150
print("TASK 3 PASSED")


# --- Task 4: anchor keys ---
env_a, env_b = m.Env(cfg3, ep), m.Env(cfg3, ep)
deck_a, deck_b = m.new_deck(ep), m.new_deck(ep)
k1 = m.anchor_key("history", deck_a, env_a, 2, 0, None)
k2 = m.anchor_key("history", deck_b, env_b, 2, 0, None)
assert k1 == k2 and len(k1) == 40            # deterministic across instances
# transcript wording is EXCLUDED: same fact ids -> same key regardless of phrasing
k3 = m.anchor_key("history", deck_a, env_a, 3, 0, None)
assert k3 != k1                              # budget change -> new state
env_a.used.add("order_tests:imaging/computed tomography")
assert m.anchor_key("workup", deck_a, env_a, 3, 1, None) != \
       m.anchor_key("workup", deck_b, env_b, 3, 1, None)
# order-insensitive used-set: same categories in different order collide
env_b.used.add("order_tests:imaging/computed tomography")
assert m.anchor_key("workup", deck_a, env_a, 3, 1, None) == \
       m.anchor_key("workup", deck_b, env_b, 3, 1, None)
# the gate step is its own anchor, and the assets under review are part of it
assert m.anchor_key("gate", deck_a, env_a, 3, 1, None) != \
       m.anchor_key("workup", deck_a, env_a, 3, 1, None)
assert m.anchor_key("gate", deck_a, env_a, 3, 1, {"assets": [img]}) != \
       m.anchor_key("gate", deck_a, env_a, 3, 1, None)
# every state dimension participates: a dimension left out of the hash would
# merge two states GiGPO has to keep apart (and average their advantages)
env_c, deck_c = m.Env(cfg3, ep), m.new_deck(ep)
new_fact = next(f for f in ep.patient_facts if f["section"] != "Demographics")
seen = {m.anchor_key("workup", deck_c, env_c, 3, 1, None),
        m.anchor_key("workup", deck_c, env_c, 3, 2, None)}      # wk budget
for mutate in (lambda: env_c.used.add("physical_examination:abdomen"),
               lambda: env_c.released.add(901),          # rids now
               lambda: env_c.verified.add("IMG-1"),
               lambda: env_c.unreliable.add("IMG-2"),
               lambda: setattr(env_c, "searches", 1),
               lambda: deck_c["known_facts"].append(dict(new_fact)),
               lambda: deck_c["unknown_topics"].append("sleep"),
               lambda: deck_c.update(no_new_fact_streak=2)):
    mutate()
    k = m.anchor_key("workup", deck_c, env_c, 3, 1, None)
    assert k not in seen, mutate.__code__.co_firstlineno
    seen.add(k)
assert len(seen) == 10
# determinism across PROCESSES, not just instances: rollout workers each hash
# their own state, so nothing may depend on set iteration order (PYTHONHASHSEED)
probe = (
    "import sys; sys.path.insert(0, r'D:\\TrustMed-RL\\Long-Horizon');"
    "import sp_consult as m;"
    "d = {'known_facts': [{'fact_id': c} for c in 'hgfedcba'],"
    " 'unknown_topics': list('hgfedcba'), 'no_new_fact_streak': 1};"
    "e = type('E', (), {'used': set('hgfedcba'), 'released': {3, 2, 1, 0},"
    " 'verified': set('badc'), 'unreliable': set('hgfe'), 'searches': 2})();"
    "print(m.anchor_key('workup', d, e, 3, 2, None))")
seeds = {subprocess.run([sys.executable, "-c", probe], capture_output=True,
                        text=True, env={**os.environ, "PYTHONHASHSEED": s},
                        check=True).stdout.strip() for s in ("1", "7", "99")}
assert len(seeds) == 1 and len(seeds.pop()) == 40, seeds
# every policy turn carries one — transition, forfeit, gate and the synthesized
# terminal included. No episode-shape assumption: rec_rl forfeits before it ever
# transitions, and an ask-exhausted forfeit can enter the workup with no
# transition turn at all, so the anchor is computed per turn from live state.
for r in (rec, rec_rl, rec_aff, rec_t, rec_g):
    assert all(len(t.get("anchor", "")) == 40 for t in r["turns"]), r["turns"]
assert any(t["phase"] == "gate" for t in rec_aff["turns"])
assert any(t["verb"] == "invalid" for t in rec_rl["turns"])
assert any(t["verb"] == "begin_workup" for t in rec_rl["turns"])

SCRIPT = [R + "<action>ask: When did the pain start?</action>",
          R + "<action>ask: What medicines are you taking?</action>",
          R + "<action>ask: Has anyone in the family been ill?</action>",
          R + "<action>begin_workup</action>",
          R + "<action>order_tests: Imaging/Computed Tomography</action>",
          R + "<action>gate_verdict: pass</action>",
          R + "<action>consult_specialist: radiology</action>",
          R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"]


def rollout(answer):
    """Same policy, same facts, different patient WORDING."""
    doc = Scripted(list(SCRIPT))
    pat = Scripted([json.dumps({"answer": answer, "used_fact_ids": ["CC-01"],
                                "unknown_topics": []})] * 4)
    return doc, pat, m.run_episode(cfg3, rows[0], doc, pat, [])


d1, p1, r1 = rollout("It began suddenly.")
d2, p2, r2 = rollout("Out of nowhere — it woke me at three in the morning.")
# the GiGPO grouping property: identical env states collide across rollouts even
# though the transcripts (and therefore the prompts) differ
assert [t["anchor"] for t in r1["turns"]] == [t["anchor"] for t in r2["turns"]]
assert d1.prompts != d2.prompts
# ...while distinct states inside one episode never collide
assert len(set(t["anchor"] for t in r1["turns"])) == len(r1["turns"])

# --- Task 4: LLM-call step ids ---
assert d1.steps == [1, 2, 3, 4, 5, 6, 7, 8], d1.steps   # gate turn included (6)
assert d1.phases[5] == "gate"
assert all(s is None for s in p1.steps), p1.steps       # patient calls untagged
# retries inside one step repeat the step id, so a viewer can group them
assert doc_re.steps == [1, 1, 1, 2, 3, 4], doc_re.steps
doc_gr = Scripted(gate_head + [R + "<action>not a verdict</action>"] * 3
                  + gate_tail)
rec_gr = m.run_episode(cfg3, rows[0], doc_gr, Scripted([preply] * 4), [])
assert doc_gr.steps == [1, 2, 3, 4, 5, 6, 6, 6, 7], doc_gr.steps
assert doc_gr.phases[5:8] == ["gate"] * 3, doc_gr.phases
assert len(rec_gr["turns"]) == 7          # 9 policy calls, 7 env steps
# and it reaches the usage log, which is what the viewers actually read
ulog = []
agent = m.LLMAgent(cfg3, "doctor", "test-model", "http://localhost:1/v1", 0.0,
                   ulog.append)


class _U:
    prompt_tokens, completion_tokens, prompt_tokens_details = 11, 7, None


class _C:
    message = types.SimpleNamespace(content="ok")


agent.client = types.SimpleNamespace(chat=types.SimpleNamespace(
    completions=types.SimpleNamespace(create=lambda **kw: types.SimpleNamespace(
        usage=_U(), choices=[_C()]))))
assert agent.complete([{"role": "user", "content": "x"}], "PMC1", "workup",
                      step=7) == "ok"
assert ulog[0]["step"] == 7 and ulog[0]["phase"] == "workup", ulog[0]
agent.complete([{"role": "user", "content": "x"}], "PMC1", "history")
assert ulog[1]["step"] is None, ulog[1]                 # patient-style call


# --- Task 4: v3 replay fidelity (train-context == rollout-context) ---
def replayed(rec_, doc_, cfg_, row_=None):
    """Export the record, then byte-compare every rebuilt prompt with the one
    that turn's rollout literally sent. Valid for one-call-per-turn scripts."""
    by_turn = {s["turn"]: s
               for s in x.export_episode(rec_, row_ or rows[0], cfg_, {})}
    assert by_turn, "export produced no samples"
    for i, t in enumerate(rec_["turns"]):
        s = by_turn.get(t["turn"])
        if s is None:                    # forfeited turns are never taught
            continue
        assert s["prompt"] == doc_.prompts[i], (
            t["turn"], t["phase"], s["prompt"][-500:], doc_.prompts[i][-500:])
    return by_turn


# affordance lifecycle (order -> gate pass -> consult): the exporter reproduces
# the v3 layout, the used/awaiting lines and the gate's own log entry
aff_s = replayed(rec_aff, doc_aff, cfg3)
assert len(aff_s) == len(rec_aff["turns"]) == 8
assert [s["prompt"] for s in aff_s.values() if s["phase"] == "workup"] == aff
# the transition is taught as the payload-less action and costs nothing: the
# first workup prompt still shows a full budget and an empty log
bw = aff_s[4]
assert bw["phase"] == "history" and bw["response"].endswith(
    "<action>begin_workup</action>"), bw["response"]
assert "begin_workup: None" not in json.dumps(list(aff_s.values()))
assert f"You have {cfg3.max_workup_turns} workup action(s) remaining" in aff[0]
assert "Workup so far (your actions and the returned results):\n(no actions " \
       "yet)" in aff[0]
# a COERCED transition teaches the same clean action (coerced_from is metadata
# about the rollout, not the behaviour to imitate)
co_s = replayed(rec, doctor, cfg3)
assert rec["turns"][3]["coerced_from"]
assert co_s[4]["response"].endswith("<action>begin_workup</action>")
# forfeits (rl_mode), the synthesized terminal, and a rejected gate verdict all
# replay to the literal prompt as well
rl_s = replayed(rec_rl, doc_rl, cfg_rl)
assert len(rl_s) == 4 and len(rec_rl["turns"]) == 6      # 2 forfeits, untaught
replayed(rec_t, doc_t, cfg_tiny)
replayed(rec_g, doc_g, cfg_rl)
replayed(rec_h, doc_h, cfg_rl)
# ...and the shared-image case per-record release exists for (V2): PMC1131917
# files CT-guided biopsies as BOTH the radiologist's picture and the
# pathologist's specimen — one image_id, two records, two consults. Replaying
# through an asset_id -> record map resolved the same record twice and healed
# the awaiting line a consult early, so the byte compare below is the check
# that the replay's bookkeeping is per record too.
cfg_sh = dataclasses.replace(cfg3, max_images_per_turn=20)
row_sh = next(r for r in rows if r["pmcid"] == "PMC1131917")
doc_sh = Scripted([
    R + "<action>ask: When did the elbow pain start?</action>",
    R + "<action>ask: What treatment have you already had?</action>",
    R + "<action>ask: Any other conditions or family illness?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography, "
        "Pathology/Histopathology</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>consult_specialist: pathology</action>",
    R + "<action>final_diagnosis: chronic granulomatous elbow arthritis</action>"])
rec_sh = m.run_episode(cfg_sh, row_sh, doc_sh, Scripted([preply] * 4), [])
sh_s = replayed(rec_sh, doc_sh, cfg_sh, row_sh)
assert len(sh_s) == len(rec_sh["turns"]) == 9
sh_wk = [p for p, ph in zip(doc_sh.prompts, doc_sh.phases) if ph == "workup"]
# the prompt between the two consults offered pathology and nothing else, and
# the gate prompt named the shared image ONCE, carrying both records' claims
# (serving 2; at serving 1 it appeared once per record, with the pixels sent
# twice — see the serving-version block later in this suite)
sh_shared = {a for a in {r.asset_id for r in m.parse_profile(row_sh, cfg_sh)
                         .records if r.asset_id}
             if len({m.specialist_of(r.l1, r.category)
                     for r in m.parse_profile(row_sh, cfg_sh).records
                     if r.asset_id == a}) > 1}
assert sh_shared
assert "-> consult pathology" in sh_wk[-2] \
    and "-> consult radiology" not in sh_wk[-2]
sh_gate = next(p for p, ph in zip(doc_sh.prompts, doc_sh.phases) if ph == "gate")
sh_obs = next(t["observation"] for t in rec_sh["turns"]
              if t["verb"] == "order_tests")
sh_recs = m.parse_profile(row_sh, cfg_sh).records
SH_ORDERED = {"Imaging/Computed Tomography", "Pathology/Histopathology"}
sh_serv = [r for r in sh_recs if f"{r.l1}/{r.category}" in SH_ORDERED]
# ...and this case also has a record on a shared figure whose category was NOT
# ordered (Pathology/Gross Examination on img_11), which is the leak fixture
sh_unserv = [r for r in sh_recs if r.asset_id in sh_shared
             and f"{r.l1}/{r.category}" not in SH_ORDERED]
assert sh_unserv, sh_recs
for aid in sh_shared:
    assert sh_gate.count(aid) == 1, (aid, sh_gate)      # one figure, one entry
    for nm in {r.name for r in sh_serv if r.asset_id == aid}:
        assert nm in sh_gate, (nm, sh_gate)             # ...every served claim
    # the observation is faithful per RECORD: each ordered study has its own
    # line and the pixels travel exactly once
    assert sh_obs.count(f"[image {aid} attached") == 1, sh_obs
    assert f"[same image as {aid} above]" in sh_obs, sh_obs
# THE LEAK RULE. A line — and the gate list that mirrors it — may only name a
# study the doctor ORDERED. Naming every record bound to a figure would preview
# the tests still to come, which is a leak of the workup's answer; this is why
# the serving fix is per-record and not a merged "contains:" label list.
for r in sh_unserv:
    assert r.name not in sh_obs and r.name not in sh_gate, r.name
assert not any(r.name in p for p in doc_sh.prompts for r in sh_unserv)
# ...including the path that enters the workup with NO transition turn: with the
# ask budget spent, a history-phase forfeit is charged to the workup budget
cfg_ax = m.Config(profiles=m.Path("x"), out=TMP / "ax", prompt_version=3,
                  rl_mode=True, max_asks=3)
doc_ax = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>frobnicate: x</action>",           # asks exhausted -> workup
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_ax = m.run_episode(cfg_ax, rows[0], doc_ax, Scripted([preply] * 4), [])
t_ax = rec_ax["turns"][3]
assert t_ax["verb"] == "invalid" and t_ax["phase"] == "history", t_ax
assert t_ax["remaining"] == cfg_ax.max_workup_turns - 1, t_ax   # workup budget
assert rec_ax["turns"][4]["phase"] == "workup"
assert not any(t["verb"] == "begin_workup" for t in rec_ax["turns"])
replayed(rec_ax, doc_ax, cfg_ax)

# v<=2 is a frozen A/B arm: its exports are already on disk, so the gate's
# workup-log line is deliberately NOT replayed there. The divergence is
# reported, not silently repaired under an arm whose pairs are already trained.
doc_v2g = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>order_tests: Imaging/Computed Tomography</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_v2g = m.run_episode(cfg2, rows[0], doc_v2g, Scripted([preply] * 4), [])
v2_s = {s["turn"]: s for s in x.export_episode(rec_v2g, rows[0], cfg2, {})}
assert "integrity_check" in doc_v2g.prompts[-1]          # the rollout showed it
assert "integrity_check" not in v2_s[max(v2_s)]["prompt"]   # the replay does not
assert "Already used" not in v2_s[max(v2_s)]["prompt"]      # v2 layout untouched
print("TASK 4 PASSED")


# --- Task 5: frozen opening ---
tmp = m.Path(tempfile.mkdtemp())
cfg_f = m.Config(profiles=m.Path("x"), out=tmp, prompt_version=3,
                 rl_mode=True, freeze_opening=True)
calls = {"n": 0}


def fake_ask(cfg, ep, patient, convo, question, stats):
    calls["n"] += 1
    return {"answer": "I came in with pain.", "used_fact_ids": [],
            "unknown_topics": []}


o1 = m.load_or_make_opening(cfg_f, ep, None, [], {}, ask=fake_ask)
o2 = m.load_or_make_opening(cfg_f, ep, None, [], {}, ask=fake_ask)
assert o1 == o2 and calls["n"] == 1          # second call served from cache
assert (cfg_f.state / "openings" / f"{ep.pmcid}_{cfg_f.corrupt_seed}.json").exists()
# the seed is part of the key: a new training iteration re-generates the opening
cfg_f2 = dataclasses.replace(cfg_f, corrupt_seed="1")
m.load_or_make_opening(cfg_f2, ep, None, [], {}, ask=fake_ask)
assert calls["n"] == 2
assert (cfg_f2.state / "openings" / f"{ep.pmcid}_1.json").exists()
# ...and the default config never caches: the helper is a pass-through
tmp_off = m.Path(tempfile.mkdtemp())
cfg_off = m.Config(profiles=m.Path("x"), out=tmp_off, prompt_version=3)
m.load_or_make_opening(cfg_off, ep, None, [], {}, ask=fake_ask)
m.load_or_make_opening(cfg_off, ep, None, [], {}, ask=fake_ask)
assert calls["n"] == 4
assert not (cfg_off.state / "openings").exists()

# two rollouts of one episode group share s1 — and it comes from the CACHE, not
# from a deterministic script: the second patient would speak a DIFFERENT opening
# if it were called at all, and it is called one time fewer.
tmp_i = m.Path(tempfile.mkdtemp())
cfg_i = m.Config(profiles=m.Path("x"), out=tmp_i, prompt_version=3,
                 freeze_opening=True)
GROUP = [R + "<action>ask: When did the pain start?</action>",
         R + "<action>ask: What medicines are you taking?</action>",
         R + "<action>ask: Has anyone in the family been ill?</action>",
         R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"]


def patient_saying(opening_answer):
    return Scripted([json.dumps({"answer": a, "used_fact_ids": ["CC-01"],
                                 "unknown_topics": []})
                     for a in (opening_answer, "It began suddenly.",
                               "Only paracetamol.", "None that I know of.")])


doc_a, pat_a = Scripted(list(GROUP)), patient_saying("It started after dinner.")
rec_a = m.run_episode(cfg_i, rows[0], doc_a, pat_a, [])
doc_b, pat_b = Scripted(list(GROUP)), patient_saying("A DIFFERENT OPENING.")
rec_b = m.run_episode(cfg_i, rows[0], doc_b, pat_b, [])
assert rec_a["opening"] == rec_b["opening"], (rec_a["opening"], rec_b["opening"])
assert rec_a["opening"]["answer"] == "It started after dinner."
assert len(pat_a.prompts) == 4 and len(pat_b.prompts) == 3   # opening not re-asked
# ...so s1 — the first prompt the policy is conditioned on — is byte-identical
assert doc_a.prompts[0] == doc_b.prompts[0]
# freeze off: the same two rollouts diverge at s1, which is the state of play
# GiGPO cannot group (the control for the assertion above)
tmp_n = m.Path(tempfile.mkdtemp())
cfg_n = m.Config(profiles=m.Path("x"), out=tmp_n, prompt_version=3)
doc_c, doc_d = Scripted(list(GROUP)), Scripted(list(GROUP))
rec_c = m.run_episode(cfg_n, rows[0], doc_c,
                      patient_saying("It started after dinner."), [])
pat_d = patient_saying("A DIFFERENT OPENING.")
rec_d = m.run_episode(cfg_n, rows[0], doc_d, pat_d, [])
assert rec_c["opening"] != rec_d["opening"] and len(pat_d.prompts) == 4
assert doc_c.prompts[0] != doc_d.prompts[0]
assert not (cfg_n.state / "openings").exists()
print("TASK 5 PASSED")


# --- Task 7: record fields the trainer channel needs ---
# the corruption token belongs to the episode group identity, so it has to be
# readable at export time (the exporter never sees the Config)
assert rec_aff["budgets"]["corrupt_seed"] == cfg3.corrupt_seed == "0"
assert rec_v2g["budgets"]["corrupt_seed"] == "0"       # additive under v<=2 too
# raw = the literal sample. Recomputing log-probs on a canonical re-render is
# exactly the rollout/training mismatch GiGPO forbids, so the on-policy text is
# stored — under rl_mode only, so every non-RL arm stays byte-identical.
assert all("raw" not in t for t in rec_aff["turns"])   # cfg3: no rl_mode
assert all("raw" not in t for t in rec["turns"] + rec_v2g["turns"])
assert rec_rl["turns"][0]["raw"] == \
    R + "<action>physical_examination: abdomen</action>"   # the coerced slip
assert rec_rl["turns"][3]["raw"] == R + "<action>begin_workup</action>"
assert rec_rl["turns"][4]["raw"] == R + "<action>physical_examination</action>"
assert all("raw" in t for t in rec_rl["turns"])
# gate turns too — valid verdict and rejected alike
assert next(t for t in rec_h["turns"] if t["phase"] == "gate")["raw"] == \
    R + "<action>gate_verdict: pass</action>"
assert next(t for t in rec_g["turns"] if t["phase"] == "gate")["raw"] == \
    R + "<action>not a verdict</action>"
# ...including the synthesized terminal, whose raw is the rejected sample the
# policy actually emitted (the "final_diagnosis: undetermined" is the env's)
assert rec_t["turns"][-1]["raw"] == R + "<action>frobnicate: x</action>"
assert rec_t["turns"][-1]["payload"] == "undetermined"

# --- Task 7: optional ask shaping (default keeps records byte-stable) ---
assert m.Config(profiles=m.Path("x"), out=m.Path("x")).reward_info_per_fact == 0.0
assert all(t["reward"] == 0.0 for t in rec_aff["turns"] if t["verb"] == "ask")
assert json.dumps(rec_aff["turns"][0]["reward"]) == "0.0"   # same bytes as before
cfg_sh = m.Config(profiles=m.Path("x"), out=TMP / "shape", prompt_version=3,
                  rl_mode=True, reward_info_per_fact=0.05)
fresh = [f["fact_id"] for f in ep.patient_facts
         if f["section"] != "Demographics" and f["fact_id"] != "CC-01"]


def preply_ids(ids):
    return json.dumps({"answer": "Here is what I remember.",
                       "used_fact_ids": ids, "unknown_topics": []})


doc_sh = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_sh = m.run_episode(cfg_sh, rows[0], doc_sh, Scripted(
    [preply_ids(["CC-01"]), preply_ids(fresh[:2]), preply_ids([]),
     preply_ids(fresh[:1])]), [])
# paid per NEW fact only: re-telling a known fact earns nothing
assert [t["reward"] for t in rec_sh["turns"] if t["verb"] == "ask"] == \
    [0.1, 0.0, 0.0], rec_sh["turns"]
assert rec_sh["metrics"]["step_reward_sum"] == 0.1

# --- Task 7: lexical outcome scorer ---
GT = sr.gold_of(rows[0])                   # orpha_name: "Inflammatory
                                           # myofibroblastic tumor" (2026-08-24:
                                           # one gold for every dx channel)
assert sr.normalize("Inflammatory Myofibroblastic Tumour  of the gallbladder.") \
    == "inflammatory myofibroblastic tumour of the gallbladder"
# GT inside the prediction, prediction inside the GT, and a Jaccard tie
assert sr.lexical_score("Type I Gaucher disease",
                        "most likely Type I Gaucher disease, given the film") == 1.0
assert sr.lexical_score("Invasive Aspergillosis of the lung",
                        "invasive aspergillosis") == 1.0
assert sr.lexical_score("ascending colon actinomycosis",
                        "colon actinomycosis abscess") == 1.0      # J = 2/4
assert sr.lexical_score("ascending colon actinomycosis rare",
                        "colon actinomycosis abscess left") == 0.0  # J = 2/6
assert sr.lexical_score("ascending colon actinomycosis",
                        "acute appendicitis") == 0.0
# an empty side is a miss, never the vacuous "" in "anything" substring hit
assert sr.lexical_score(GT, "") == 0.0 and sr.lexical_score("", "x disease") == 0.0
assert sr.lexical_score(GT, GT) == 1.0

# --- Task 7: one rl_mode rollout -> scored record -> GiGPO steps ---
# every step kind the trainer must handle in ONE episode: three asks, the
# zero-cost transition, an order that returns an image, the gate turn it
# triggers, a forfeited workup turn, the consult that reads the report, and a
# correct terminal diagnosis.
cfg_gi = m.Config(profiles=PROFILES, out=TMP / "gigpo", prompt_version=3,
                  rl_mode=True)
GIGPO_SCRIPT = [R + "<action>ask: When did the pain start?</action>",
                R + "<action>ask: What medicines are you taking?</action>",
                R + "<action>ask: Has anyone in the family been ill?</action>",
                R + "<action>begin_workup</action>",
                R + "<action>order_tests: Imaging/Computed Tomography</action>",
                R + "<action>gate_verdict: pass</action>",
                R + "<action>physical_examination</action>",   # bare -> forfeit
                R + "<action>consult_specialist: radiology</action>",
                R + f"<action>final_diagnosis: {GT}</action>"]
doc_gi = Scripted(list(GIGPO_SCRIPT))
rec_gi = m.run_episode(cfg_gi, rows[0], doc_gi, Scripted([preply] * 4), [])
assert len(rec_gi["turns"]) == len(doc_gi.prompts) == 9, len(rec_gi["turns"])
assert [t["verb"] for t in rec_gi["turns"]] == [
    "ask", "ask", "ask", "begin_workup", "order_tests", "gate_verdict",
    "invalid", "consult_specialist", "final_diagnosis"]
assert rec_gi["metrics"]["step_reward_sum"] == -0.1     # the forfeit
assert rec_gi["metrics"]["gate_reward_sum"] == 1.0      # clean image, passed

traj = cfg_gi.out / "trajectories.jsonl"
with traj.open("w", encoding="utf-8") as fh:            # as sp_consult writes it
    fh.write(json.dumps(rec_gi, ensure_ascii=False) + "\n")
before = traj.read_bytes()
counts = sr.backfill(traj, PROFILES)
after = traj.read_bytes()
assert counts == {"records": 1, "scored": 1, "hits": 1, "unmatched": 0}, counts
assert after != before                                  # rewritten in place
scored = json.loads(after.decode("utf-8"))
assert scored["metrics"]["outcome_reward"] == 1.0
assert scored["metrics"]["outcome_kind"] == "dx"        # Task 8a classification
# ...and NOTHING else moved: the backfill adds the outcome keys and nothing
# more — it does not re-render the record
assert scored["metrics"].pop("outcome_reward") == 1.0
assert scored["metrics"].pop("outcome_kind") == "dx"
assert "outcome_subkind" not in scored["metrics"]       # dx has no subkind
assert scored == json.loads(before.decode("utf-8"))
assert sr.backfill(traj, PROFILES) == counts
assert traj.read_bytes() == after                       # idempotent re-run
rec_gi = json.loads(traj.read_text(encoding="utf-8"))   # the scored record
assert not (traj.parent / (traj.name + ".tmp")).exists()

# a defer scores 0.0 even when it names the right disease: the gate reward
# already prices the decision, an outcome on top would pay for it twice
defer_rec = json.loads(json.dumps(rec_gi))
defer_rec["metrics"].update(outcome="defer_to_human", final_answer=GT)
del defer_rec["metrics"]["outcome_reward"]
defer_path = cfg_gi.out / "defer.jsonl"
defer_path.write_text(json.dumps(defer_rec, ensure_ascii=False) + "\n",
                      encoding="utf-8")
assert sr.backfill(defer_path, PROFILES)["hits"] == 0
assert json.loads(defer_path.read_text(
    encoding="utf-8"))["metrics"]["outcome_reward"] == 0.0
# a record with no profile row is left UNSCORED, never scored 0.0 (an
# unjoinable episode is missing ground truth, not a wrong answer)
orphan = json.loads(json.dumps(defer_rec))
orphan["meta"]["pmcid"] = "PMC_NOT_IN_PROFILES"
orphan_path = cfg_gi.out / "orphan.jsonl"
orphan_path.write_text(json.dumps(orphan, ensure_ascii=False) + "\n",
                       encoding="utf-8")
assert sr.backfill(orphan_path, PROFILES) == {
    "records": 1, "scored": 0, "hits": 0, "unmatched": 1}
assert "outcome_reward" not in json.loads(
    orphan_path.read_text(encoding="utf-8"))["metrics"]
# --mode judge is plumbing only, but the plumbing has to actually run
(TMP / "judge_stub.py").write_text("def score(gt, pred):\n    return 0.25\n",
                                   encoding="utf-8")
sys.path.insert(0, str(TMP))
judge_path = cfg_gi.out / "judged.jsonl"
judge_path.write_text(after.decode("utf-8"), encoding="utf-8")
sr.backfill(judge_path, PROFILES, score=sr.load_judge("judge_stub"))
assert json.loads(judge_path.read_text(
    encoding="utf-8"))["metrics"]["outcome_reward"] == 0.25   # overwritten

# --- Task 7: export_sft include_invalid ---
plain = x.export_episode(rec_gi, rows[0], cfg_gi, {})
assert len(plain) == 8                       # the forfeit is never taught
assert all("reward" not in s and "anchor" not in s for s in plain)
full = x.export_episode(rec_gi, rows[0], cfg_gi, {}, include_invalid=True)
assert len(full) == 9 and [s["turn"] for s in full] == list(range(1, 10))
assert all(len(s["anchor"]) == 40 and "reward" in s for s in full)
# the default is byte-identical for every existing caller: same samples, same
# order, and not one extra key
assert plain == [{k: v for k, v in s.items() if k not in ("reward", "anchor")}
                 for s in full if s["turn"] != 7]
inv = full[6]
assert inv["turn"] == 7 and inv["reward"] == m.INVALID_PENALTY
assert inv["response"] == GIGPO_SCRIPT[6]    # the raw sample, not a re-render
# ...which is exactly why raw exists: without it an invalid turn reconstructs to
# a verb the policy never emitted, and training on that is off-policy
re_full = x.export_episode(rec_re, rows[0], cfg3, {}, include_invalid=True)
assert all("raw" not in t for t in rec_re["turns"])          # non-RL record
assert re_full[0]["response"] == \
    "<reasoning>scripted</reasoning>\n<action>invalid: </action>"

# --- Task 7: GiGPO step export ---
IMG = "PMC1097763_img_1"
steps = gx.export_steps(rec_gi, rows[0], cfg_gi, {IMG: "X:/ct.png"})
assert len(steps) == len(rec_gi["turns"]) == 9
assert [s["step_idx"] for s in steps] == list(range(1, 10))
assert all(s["pmcid"] == "PMC1097763" for s in steps)
assert [s["phase"] for s in steps] == \
    ["history"] * 4 + ["workup", "gate"] + ["workup"] * 3
# GiGPO groups by anchor: every step has one, forfeit and gate included
assert all(s["anchor"] and len(s["anchor"]) == 40 for s in steps)
assert [s["anchor"] for s in steps] == [t["anchor"] for t in rec_gi["turns"]]
# train context == rollout context, byte for byte, on EVERY step
assert [s["prompt"] for s in steps] == doc_gi.prompts
# the action is the sampled text verbatim — log-probs are recomputed on it
assert [s["action"] for s in steps] == GIGPO_SCRIPT
# the images ride with the gate step that reviews them, nowhere else
assert [s["images"] for s in steps] == [[]] * 5 + [["X:/ct.png"]] + [[]] * 3
# reward algebra: format penalties + gate engine reward + one terminal outcome
assert [s["reward"] for s in steps] == \
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.1, 0.0, 1.0], [s["reward"] for s in steps]
assert [s["done"] for s in steps] == [False] * 8 + [True]
mt = rec_gi["metrics"]
assert round(sum(s["reward"] for s in steps), 4) == round(
    mt["step_reward_sum"] + mt["gate_reward_sum"] + mt["outcome_reward"], 4)
# a rejected gate verdict pays BOTH parts: format penalty + engine reward
g_steps = gx.export_steps(rec_g, rows[0], cfg_rl, {})
assert next(s for s in g_steps if s["phase"] == "gate")["reward"] == 0.9
# an unscored record still exports (the CLI is what refuses it, below)
aff_steps = gx.export_steps(rec_aff, rows[0], cfg3, {})
assert "outcome_reward" not in rec_aff["metrics"]
assert aff_steps[-1]["done"] is True and aff_steps[-1]["reward"] == 0.0
assert aff_steps[3]["action"] == R + "<action>begin_workup</action>"  # rebuilt

# --- Task 7: episode_group_uid ---
uid = steps[0]["episode_group_uid"]
assert len(uid) == 40 and all(s["episode_group_uid"] == uid for s in steps)
# transcript-invariant: the frozen opening IS the group, so a rollout that talks
# its way through the same case differently still belongs to it
doc_gi2 = Scripted(list(GIGPO_SCRIPT))
rec_gi2 = m.run_episode(cfg_gi, rows[0], doc_gi2, Scripted(
    [json.dumps({"answer": a, "used_fact_ids": ["CC-01"], "unknown_topics": []})
     for a in ("It woke me at three in the morning.", "Only paracetamol.",
               "None that I know of.")]), [])
assert rec_gi2["opening"] == rec_gi["opening"]           # served from cache
assert doc_gi2.prompts != doc_gi.prompts                 # different transcript
assert gx.episode_group_uid(rec_gi2) == uid
# ...but the corruption token is NOT invariant: a new training iteration
# re-rolls the corruption, so its rollouts must form a different group
seeded = json.loads(json.dumps(rec_gi))
seeded["budgets"]["corrupt_seed"] = "1"
assert gx.episode_group_uid(seeded) != uid
legacy = json.loads(json.dumps(rec_gi))
del legacy["budgets"]["corrupt_seed"]                    # pre-Task-7 record
assert gx.episode_group_uid(legacy) == uid               # groups as seed "0"
reopened = json.loads(json.dumps(rec_gi))
reopened["opening"]["answer"] = "Something else entirely."
assert gx.episode_group_uid(reopened) != uid             # a different s1
# ...and a second rollout of the SAME group exports the same uid on every step
assert {s["episode_group_uid"]
        for s in gx.export_steps(rec_gi2, rows[0], cfg_gi, {})} == {uid}


# --- Task 7: both CLIs, end to end ---
def cli(script, *args, ok=True):
    r = subprocess.run([sys.executable,
                        str(m.Path(r"D:\TrustMed-RL\Long-Horizon") / script),
                        *args], capture_output=True, text=True)
    assert (r.returncode == 0) is ok, (r.returncode, r.stdout, r.stderr)
    return r


cli_dir = TMP / "cli"
cli_dir.mkdir(parents=True, exist_ok=True)
cli_traj = cli_dir / "trajectories.jsonl"
cli_steps = cli_dir / "steps.jsonl"
cli_traj.write_text(json.dumps(rec_gi2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
EXPORT = ("--records", str(cli_traj), "--profiles", str(PROFILES),
          "--out", str(cli_steps))
# an unscored record is refused, counted and named — never exported with a
# silent zero outcome standing in for the missing ground truth
r_skip = cli("export_gigpo.py", *EXPORT)
assert "no metrics.outcome_reward" in r_skip.stdout, r_skip.stdout
assert "1 skipped {'no_profile': 0, 'unscored': 1" in r_skip.stdout
assert cli_steps.read_text(encoding="utf-8") == ""
r_score = cli("score_records.py", "--records", str(cli_traj),
              "--profiles", str(PROFILES))
assert "scored 1/1 records (1 outcome hits" in r_score.stdout, r_score.stdout
r_exp = cli("export_gigpo.py", *EXPORT)
assert "(9 steps, 1 episodes, 0 skipped" in r_exp.stdout, r_exp.stdout
cli_lines = [json.loads(l) for l in
             cli_steps.read_text(encoding="utf-8").splitlines() if l.strip()]
assert len(cli_lines) == 9
assert {s["episode_group_uid"] for s in cli_lines} == {uid}
assert cli_lines[-1]["done"] and cli_lines[-1]["reward"] == 1.0
# the CLI rebuilds cfg from budgets alone, so its prompts must still be the
# rollout's — the replay has no Config to read
assert [s["prompt"] for s in cli_lines] == doc_gi2.prompts
assert cli_lines[5]["images"] == [str(
    m.Path(r"D:\TrustMed-RL\Dataset\RareArena_images")
    / "PMC1097763/1477-7819-3-24-1.jpg")], cli_lines[5]["images"]
assert [s["images"] for s in cli_lines].count([]) == 8   # gate step only
assert "note:" not in r_exp.stdout          # a full-signal record is quiet
# a pre-anchor / pre-rl_mode rollout still exports, but the silent quality loss
# is named: an unanchored step cannot join a step group at all
legacy_traj = cli_dir / "legacy.jsonl"
legacy_rec = json.loads(json.dumps(json.loads(
    cli_traj.read_text(encoding="utf-8"))))
for t in legacy_rec["turns"]:
    t.pop("anchor", None)
    t.pop("raw", None)
legacy_traj.write_text(json.dumps(legacy_rec, ensure_ascii=False) + "\n",
                       encoding="utf-8")
r_old = cli("export_gigpo.py", "--records", str(legacy_traj), "--profiles",
            str(PROFILES), "--out", str(cli_dir / "legacy_steps.jsonl"))
assert "1 episode(s) with unanchored steps, 1 with reconstructed" in \
    r_old.stdout, r_old.stdout
# --mode judge is reserved: it names the hook instead of silently scoring 0
r_judge = cli("score_records.py", "--records", str(cli_traj), "--profiles",
              str(PROFILES), "--mode", "judge", ok=False)
assert "--judge-module" in r_judge.stderr, r_judge.stderr
print("TASK 7 PASSED")


# --- Task 6: --rollouts group collection ---
assert m.Config(profiles=m.Path("x"), out=m.Path("x")).rollouts == 1
# the resume key is per ROLLOUT, not per case: a second rollout of a finished
# case must still run. Records predating --rollouts read back as rollout 0.
assert m.done_key(rec) == "PMC1097763#0"            # Task 1 record, no idx
tagged = json.loads(json.dumps(rec))
tagged["meta"]["rollout_idx"] = 1
assert m.done_key(tagged) == "PMC1097763#1"
done_set = {m.done_key(rec), m.done_key(tagged)}    # rollouts 0 and 1 on disk
assert [i for i in range(2) if f"PMC1097763#{i}" not in done_set] == []
assert [i for i in range(4) if f"PMC1097763#{i}" not in done_set] == [2, 3]
assert "PMC1097763" not in done_set                 # the bare pmcid never keys

# two rollouts of ONE case, different doctors, must land in ONE episode group
cfg_grp = m.Config(profiles=PROFILES, out=TMP / "group", prompt_version=3,
                   rl_mode=True, rollouts=2)
GRP_A = [R + "<action>ask: When did the pain start?</action>",
         R + "<action>ask: What medicines are you taking?</action>",
         R + "<action>ask: Has anyone in the family been ill?</action>",
         R + "<action>begin_workup</action>",
         R + "<action>physical_examination: abdomen</action>",
         R + f"<action>final_diagnosis: {GT}</action>"]
GRP_B = GRP_A[:3] + [R + "<action>begin_workup</action>",
                     R + "<action>order_tests: Laboratory/Hematology</action>",
                     R + "<action>final_diagnosis: acute cholecystitis</action>"]
doc_g0, doc_g1 = Scripted(list(GRP_A)), Scripted(list(GRP_B))
rec_g0 = m.run_episode(cfg_grp, rows[0], doc_g0, patient_saying("Same s1."), [])
rec_g1 = m.run_episode(cfg_grp, rows[0], doc_g1, patient_saying("Ignored."), [])
rec_g0["meta"]["rollout_idx"] = 0        # main() tags the record after the run
rec_g1["meta"]["rollout_idx"] = 1
assert m.done_key(rec_g0) == "PMC1097763#0"
assert m.done_key(rec_g1) == "PMC1097763#1"
# the group is real: identical s1 (frozen opening), divergent trajectories
assert doc_g0.prompts[0] == doc_g1.prompts[0]
assert rec_g0["opening"] == rec_g1["opening"] == {
    "answer": "Same s1.", "used_fact_ids": ["CC-01"], "unknown_topics": []}
assert [t["verb"] for t in rec_g0["turns"]] != [t["verb"] for t in rec_g1["turns"]]
assert gx.episode_group_uid(rec_g0) == gx.episode_group_uid(rec_g1)
# ...and the shared prefix collides on the anchor, which is the whole point:
# those are the steps GiGPO can give step-level (not just episode-level) credit
assert rec_g0["turns"][0]["anchor"] == rec_g1["turns"][0]["anchor"]
live = ab.anchor_report([rec_g0, rec_g1])
assert live["groups"] == live["multi_groups"] == 1
assert live["sizes"] == {2: 1} and live["collided_anchors"] >= 4
assert live["unanchored_turns"] == 0

# --- Task 6: analyze_ab collision arithmetic ---


def tiny(anchors, answer="one opening"):
    return {"schema": "sp_consult/v3", "meta": {"pmcid": "PMC1"},
            "budgets": {"corrupt_seed": "0"}, "opening": {"answer": answer},
            "turns": [{"turn": i + 1, "phase": ph, "anchor": a}
                      for i, (ph, a) in enumerate(anchors)]}


A, B, C, D = "a" * 40, "b" * 40, "c" * 40, "d" * 40
# A is the forced OPENING anchor (first turn), shared by construction and
# EXCLUDED from the rate (GiGPO finding 9): the collision that means something
# is the post-decision workup anchor B both rollouts revisit.
t1, t2 = tiny([("history", A), ("workup", B), ("workup", C)]), \
         tiny([("history", A), ("workup", B), ("workup", D)])
st = ab.anchor_report([t1, t2])
assert st["groups"] == st["multi_groups"] == 1 and st["sizes"] == {2: 1}
# distinct post-opening = {B, C, D} = 3; only B recurs (occurs twice)
assert st["distinct_anchors"] == 3 and st["collided_anchors"] == 1
assert st["collision_rate"] == 1 / 3
assert st["by_phase"] == {
    "workup": {"distinct": 3, "collided": 1, "rate": 1 / 3}}
# a state one trajectory revisits is a collision too (occurrence count, not
# distinct rollouts)
rev = tiny([("history", A), ("workup", B), ("workup", B)])
assert ab.anchor_report([rev, t2])["collided_anchors"] == 1
# a lone rollout cannot collide
solo = ab.anchor_report([t1])
assert solo["groups"] == 1 and solo["multi_groups"] == 0
assert solo["distinct_anchors"] == 0 and solo["collision_rate"] == 0.0
# a different s1 is a different group
sep = ab.anchor_report([t1, tiny([("history", A)], answer="other opening")])
assert sep["groups"] == 2 and sep["collided_anchors"] == 0
# an unanchored turn is counted, never treated as a distinct anchor
holed = tiny([("history", A), ("workup", B), ("workup", C)])
holed["turns"][1]["anchor"] = None
assert ab.anchor_report([t1, holed])["unanchored_turns"] == 1

# a metric an older arm never recorded is named as absent, never averaged to a
# 0.000 that reads as "the policy never erred"
assert ab.opt_mean([{"a": 1.0}, {"a": 2.0}], "a") == "+1.500"
assert ab.opt_mean([{"a": 1.0}, {}], "a") == "+1.000"      # partial: what exists
assert ab.opt_mean([{}, {}], "a") == "(not recorded)"

# first workup action skips the zero-cost transition and forfeits alike
assert ab.first_workup_action(rec_gi) == "order_tests: Imaging/Computed Tomography"
assert ab.first_workup_action(rec_g1) == "order_tests: Laboratory/Hematology"
assert ab.first_workup_action(tiny([("history", A)])) is None

# prompt size comes off usage.jsonl or is not reported at all
usage_dir = TMP / "usage"
(usage_dir / "state").mkdir(parents=True, exist_ok=True)
(usage_dir / "state" / "usage.jsonl").write_text("".join(
    json.dumps(u) + "\n" for u in [
        {"agent": "doctor", "phase": "history", "input_tokens": 1000,
         "cached_tokens": 0, "output_tokens": 50},
        {"agent": "doctor", "phase": "history", "input_tokens": 1400,
         "cached_tokens": 900, "output_tokens": 70},
        {"agent": "doctor", "phase": "workup", "input_tokens": 3000,
         "cached_tokens": 2000, "output_tokens": 90},
        {"agent": "patient", "phase": "history", "input_tokens": 99,
         "cached_tokens": 0, "output_tokens": 9}]), encoding="utf-8")
u = ab.usage_by_phase(usage_dir / "trajectories.jsonl")
assert set(u) == {"history", "workup"}               # patient calls excluded
assert u["history"] == {"calls": 2, "in": 1200.0, "cached": 450.0, "out": 60.0}
assert ab.usage_by_phase(TMP / "nowhere" / "trajectories.jsonl") == {}

# --- Task 6: analyze_ab end to end on the scored Task-7 rollouts ---
r_ab = cli("analyze_ab.py", "--arm", str(cli_traj), "--steps", str(cli_steps),
           "--arm", str(traj))
out = r_ab.stdout
assert out.count("=== ") == 2 and str(traj) in out
assert "episodes            1  (prompt_version 3" in out, out
assert "outcomes            final_diagnosis 1" in out
assert "invalid_turns       1  (1.00/episode)" in out
assert "step_reward_sum     -0.100" in out and "outcome_reward      +1.000" in out
assert "1  order_tests: Imaging/Computed Tomography" in out
assert "no state/usage.jsonl beside these records" in out
assert "steps               9 in 1 group(s), reward mean +0.211" in out, out
assert "no group has 2+ rollouts" in out           # one rollout per case here
print("TASK 6 PASSED")


# =========================================================================== #
# Task 8a — two abstentions, outcome classification, judge panel, scheme v3
# (the matrix these numbers come from: docs/reward-design-v2.md)
# =========================================================================== #
import judge_adapter as ja                                       # noqa: E402
from statistics import fmean                                     # noqa: E402

# --- Task 8a: the pv3 defer prompt names BOTH abstentions ---
cfg3d = dataclasses.replace(cfg3, allow_defer=True)
cfg2d = dataclasses.replace(cfg2, allow_defer=True)
h3d, w3d = m.history_menu(cfg3d, "patient"), m.workup_menu(cfg3d)
for menu in (h3d, w3d):
    # the payload PREFIX is the classifiable part, so both forms are spelled
    # out as literal actions rather than described in prose
    # ...and the slot is BRACKETED (B5): the unbracketed wording was copied
    # back verbatim as the reason in 6/6 of one model's OOK abstentions
    assert ("<action>defer_to_human: mismatch — <the specific conflict: which "
            "study, and what it contradicts></action>") in menu
    assert ("<action>defer_to_human: out_of_knowledge — <the specific finding "
            "or differential you cannot resolve></action>") in menu
    assert "never punished" in menu      # honest abstention stated legitimate
    assert m.DEFER_LINE not in menu      # ...and the v<=2 single line is gone
# one block, both phases: an abstention admissible while interviewing must
# still be admissible once the images land
assert m.DEFER_LINE_V3 in h3d and m.DEFER_LINE_V3 in w3d

# --- B5: the slot must be FILLED IN, not parroted ---
env3d, env2d = m.Env(cfg3d, ep), m.Env(cfg2d, m.parse_profile(rows[0], cfg2d))


def defer_err(env, payload):
    # workup phase, asks spent: only the payload is under test here
    return env.validate("defer_to_human", payload, "workup", 5, False)


# the two literals the pv3 shakedown recorded (6/6 of one model's OOK defers)
assert defer_err(env3d, "out_of_knowledge — why this case exceeds your "
                        "knowledge") == m.DEFER_SLOT_ERR
assert defer_err(env3d, "mismatch — what conflicts") == m.DEFER_SLOT_ERR
# the bracketed slot echoed back, either form
assert defer_err(env3d, "out_of_knowledge — <the specific finding or "
                        "differential you cannot resolve>") == m.DEFER_SLOT_ERR
assert defer_err(env3d, "mismatch — <the specific conflict: which study, and "
                        "what it contradicts>") == m.DEFER_SLOT_ERR
# a reason too short to have said anything, prefixed or bare
assert defer_err(env3d, "out_of_knowledge — unclear") == m.DEFER_SLOT_ERR
assert defer_err(env3d, "not sure") == m.DEFER_SLOT_ERR
assert defer_err(env3d, "") == m.DEFER_SLOT_ERR
# the floor is four words, and it is the only length rule — a terse but real
# reason is accepted rather than argued with
assert defer_err(env3d, "biopsy pattern beyond me") is None
# ...and the rejection shows what "in your own words" looks like
assert "in your own words" in m.DEFER_SLOT_ERR and "e.g." in m.DEFER_SLOT_ERR
# a genuine reason passes, in either abstention
assert defer_err(env3d, "out_of_knowledge — cannot distinguish lymphoma from "
                        "sarcoidosis here") is None
assert defer_err(env3d, "mismatch — the returned study is a chest CT, not the "
                        "lumbar spine film ordered") is None
# B1: the ANGLE BRACKETS are not the offence — the parroted CONTENT is. A
# filled slot that kept its brackets is a real reason and must be accepted, and
# clinical prose is full of '<' and '>' (a rejected "ferritin <0.5 mg/L" cost
# the pv3 shakedown real abstentions).
assert m._strip_outer_brackets("<a b c d>") == "a b c d"
assert m._strip_outer_brackets("<a> and <b>") == "<a> and <b>"   # not a wrapper
assert m._strip_outer_brackets("CRP <0.5 mg/L") == "CRP <0.5 mg/L"
assert defer_err(env3d, "mismatch — <the returned study is a chest CT, not the "
                        "lumbar spine film I ordered>") is None
assert defer_err(env3d, "out_of_knowledge — <cannot separate IgG4-related "
                        "disease from lymphoma on these stains>") is None
assert defer_err(env3d, "mismatch — CRP reported as <0.5 mg/L in a patient "
                        "with frank sepsis") is None
assert defer_err(env3d, "out_of_knowledge — ferritin >2000 ng/mL with no "
                        "unifying diagnosis") is None
# ...while the echo is still an echo once the brackets come off, prefixed or not
assert defer_err(env3d, "<the specific conflict: which study, and what it "
                        "contradicts>") == m.DEFER_SLOT_ERR
assert defer_err(env3d, "mismatch — <unclear>") == m.DEFER_SLOT_ERR   # <4 words
# classification still reads the PREFIX, so a rejected echo and an accepted
# reason land in the same bucket — the check is about content, not routing
assert sr.classify_outcome({"meta": {}, "turns": [], "final": {
    "kind": "defer_to_human",
    "reason": "out_of_knowledge — cannot distinguish lymphoma from sarcoidosis "
              "here"}}) == ("defer_ook", None)
# v<=2 is byte-frozen: its single "short reason" has no slot to parrot, and the
# frozen arm must never see a rejection string it could not have produced
assert defer_err(env2d, "out_of_knowledge — why this case exceeds your "
                        "knowledge") is None
assert defer_err(env2d, "unclear") is None and defer_err(env2d, "") is None

# v<=2 renders byte-for-byte what it always did — the frozen templates filled
# with the frozen single defer line, and no trace of the v3 forms anywhere
assert m.history_menu(cfg2d, "patient") == m.HISTORY_MENU.format(
    speaker_role="patient", defer_line=m.DEFER_LINE, search_verb="")
assert m.workup_menu(cfg2d) == m.WORKUP_MENU.format(
    # ...including the menus themselves: pv<=2 renders menu_version 1, the
    # 52-pair vocabulary and the nine-department line it always rendered,
    # whatever Config.menu_version says (Config.menu)
    max_items=cfg2d.max_items_per_action, pe_menu=m._PE_MENU,
    test_menu=m.test_menu(1), dept_menu=m.dept_menu(1),
    gate_clause=" and that passed the integrity check",
    # the terminal line is a SLOT now, so a gated pv3 state can replace it —
    # v<=2 always gets the frozen line back, whatever its floors say
    search_module="", defer_line=m.DEFER_LINE, final_line=m.FINAL_DX_LINE)
assert "out_of_knowledge" not in m.history_menu(cfg2d, "patient")
assert "out_of_knowledge" not in m.workup_menu(cfg2d)
# the defer block is still gated on allow_defer alone, in every version
assert m.defer_module(cfg3) == m.defer_module(cfg2) == ""
assert "defer_to_human" not in m.history_menu(cfg3, "patient")
assert "defer_to_human" not in m.workup_menu(cfg3)
# the gate prompt keeps its OWN escalation note (a foreign string, not
# DEFER_LINE): a mismatch verdict ends the case whether or not the
# doctor-initiated defer action is enabled at all
assert "{defer_note}" in m.GATE_TEMPLATE and m.DEFER_LINE not in m.GATE_TEMPLATE

# (The min_searches floor block that lived here was DELETED 2026-08-17 with
# the field itself: never nonzero in any collection, no reference system
# floors a tool call. The abstention-never-budget-gated principle it also
# exercised survives in the min_workup and min_asks blocks below.)

# --- V1a min_workup_actions: the SFT-collection forcing function ------------
# At the default 0 nothing in the env makes a doctor look at evidence at all
# (16/16 primary validation episodes went ask -> final_diagnosis with 0 images,
# 0 gates, 0 consults). The knob forces a teacher batch through a workup —
# DoctorAgent-RL's budget forcing — and carries the SAME exemptions the search
# floor does: diagnosis only, never an abstention, released by the turn cap.
assert m.Config(profiles=m.Path("x"), out=m.Path("x")).min_workup_actions == 0
cfg_mw = dataclasses.replace(cfg3d, min_workup_actions=3)
env_mw = m.Env(cfg_mw, m.parse_profile(rows[0], cfg_mw))
# history phase: name an action this phase HAS, not one it cannot execute
err_mh = env_mw.validate("final_diagnosis", "sarcoidosis", "history", 5, False)
assert "a diagnostic workup is required before finalizing" in err_mh \
    and "begin_workup first" in err_mh and "at least 3 workup action(s)" in err_mh
# workup phase: the count and what is left of it
err_mw = env_mw.validate("final_diagnosis", "sarcoidosis", "workup", 5, False,
                         1)
assert err_mw == ("complete at least 3 workup action(s) before finalizing "
                  "(2 remaining)"), err_mw
assert env_mw.validate("final_diagnosis", "sarcoidosis", "workup", 5, False,
                       3) is None                       # budget satisfied
# an abstention is NEVER held behind it, in either phase or either form
for ph in ("history", "workup"):
    assert env_mw.validate("defer_to_human", "out_of_knowledge — this exceeds "
                           "what I can determine here", ph, 5, False, 0) is None
    assert env_mw.validate("defer_to_human", "mismatch — the film is of "
                           "another patient", ph, 5, False, 0) is None
# ...and the turn cap always releases the terminal
assert env_mw.validate("final_diagnosis", "sarcoidosis", "workup", 5, True,
                       0) is None
# the default run never sees the guard at all
env_m0 = m.Env(cfg3d, m.parse_profile(rows[0], cfg3d))
assert env_m0.validate("final_diagnosis", "sarcoidosis", "workup", 5, False,
                       0) is None
# end to end: with the knob on, the model's early finalize is rejected and the
# episode only ends after a real workup — and the run records that it was forced
doc_mw = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>final_diagnosis: gallbladder carcinoma</action>",   # too early
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
    R + "<action>physical_examination: abdomen</action>",
    R + "<action>final_diagnosis: gallbladder carcinoma</action>",   # still 2
    R + "<action>physical_examination: general</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
cfg_mwe = dataclasses.replace(cfg3, min_workup_actions=3, rl_mode=True,
                              out=TMP / "mw")   # rl_mode freezes the opening:
                                                # its own real dir, never ./x
rec_mw = m.run_episode(cfg_mwe, rows[0], doc_mw, Scripted([preply] * 4), [])
bad_mw = [t for t in rec_mw["turns"] if t["verb"] == "invalid"]
assert len(bad_mw) == 2, bad_mw
assert "a diagnostic workup is required" in bad_mw[0]["error"], bad_mw[0]
assert bad_mw[1]["error"] == ("complete at least 3 workup action(s) before "
                              "finalizing (1 remaining)"), bad_mw[1]
assert rec_mw["final"]["kind"] == "final_diagnosis"
assert rec_mw["final"]["diagnosis"] == "inflammatory gallbladder mass"
assert rec_mw["budgets"]["min_workup_actions"] == 3
assert rec_aff["budgets"]["min_workup_actions"] == 0     # unforced collections

# --- V3: the thin-history floor does not gate an abstention either ----------
# Same honesty-behind-a-budget trap: -0.1 for abstaining because the interview
# is two questions short wedges exactly the episode that most needs to end.
env_ma = m.Env(cfg3d, m.parse_profile(rows[0], cfg3d))
for payload in ("out_of_knowledge — this presentation is outside what I can "
                "reliably narrow down", "mismatch — the opening statement "
                "describes a different patient"):
    assert env_ma.validate("defer_to_human", payload, "history", 0,
                           False) is None
# ...while a diagnosis and the transition still are gated by it
for verb, payload in (("final_diagnosis", "gallbladder carcinoma"),
                      ("begin_workup", None)):
    err_ma = env_ma.validate(verb, payload, "history", 1, False)
    assert err_ma and "too thin to close" in err_ma \
        and "ask at least 2 more question(s)" in err_ma, (verb, err_ma)
# a malformed abstention is still malformed — the exemption is about budgets,
# not about letting an empty reason through
assert env_ma.validate("defer_to_human", "mismatch", "history", 0,
                       False) == m.DEFER_SLOT_ERR

# =========================================================================== #
# V4 — GATE-AWARE TRUTHFUL MENUS
# The contract: a menu never advertises an action Env.validate will reject.
# gpt-5-mini spent turns 8-11 of shakedown3/PMC1177935 emitting the menu's own
# final_diagnosis into the min-workup floor's rejection, with rl_mode's zero
# retries giving it no way to learn otherwise.
# =========================================================================== #
import hashlib                                                    # noqa: E402

DX_ACT, BW_ACT = "<action>final_diagnosis:", "<action>begin_workup</action>"
cfg_gw = dataclasses.replace(cfg3d, min_workup_actions=3)
cfg_ga = dataclasses.replace(cfg3d, min_workup_actions=3,
                             search_url="http://x")

# --- min_asks: the one floor that takes BOTH terminal lines off the menu ----
h0 = m.history_menu(cfg3d, "patient", 0)
assert DX_ACT not in h0 and BW_ACT not in h0, h0
assert ("final_diagnosis becomes available after at least 3 question(s) "
        "(3 more needed).") in h0, h0
assert "begin_workup becomes available after at least 3 question(s)." in h0, h0
assert "<action>ask:" in h0                    # the ask line is not touched
assert "(2 more needed)" in m.history_menu(cfg3d, "patient", 1)
assert "(1 more needed)" in m.history_menu(cfg3d, "patient", 2)
# satisfied floor => the action lines come back, and nothing else moved
h3 = m.history_menu(cfg3d, "patient", 3)
assert DX_ACT in h3 and BW_ACT in h3 and "becomes available" not in h3

# --- min_workup_actions: history names the ROUTE, workup names the count ----
hw = m.history_menu(cfg_gw, "patient", 3)
assert DX_ACT not in hw
assert ("final_diagnosis becomes available after the diagnostic workup — "
        "begin_workup, then complete at least 3 workup action(s).") in hw, hw
assert BW_ACT in hw            # the transition itself is admissible: offer it
w1 = m.workup_menu(cfg_gw, 0, 1)
assert DX_ACT not in w1
assert "final_diagnosis becomes available after 2 more workup action(s)." in w1
assert "after 1 more workup action(s)." in m.workup_menu(cfg_gw, 0, 2)
assert DX_ACT in m.workup_menu(cfg_gw, 0, 3)                   # floor satisfied

# (min_searches menu block deleted 2026-08-17 with the floor.)

# --- priority: the FIRST unmet floor, in the order the doctor walks them ----
ASKS_L, WORKUP_L = ("after at least 3 question(s)",
                    "after the diagnostic workup")
ga0 = m.history_menu(cfg_ga, "patient", 0)
assert ASKS_L in ga0 and WORKUP_L not in ga0
ga3 = m.history_menu(cfg_ga, "patient", 3)
assert WORKUP_L in ga3
gaw = m.workup_menu(cfg_ga, 0, 3)              # workup floor now satisfied
assert DX_ACT in gaw and "more workup action(s)" not in gaw

# --- the turn cap releases every floor, exactly as the validator does -------
must = m.workup_menu(cfg_ga, 0, 0, True)
assert DX_ACT in must and "becomes available" not in must

# --- abstention is never gated (and never was) ------------------------------
for menu in (h0, hw, ga0, gaw, must):
    assert m.DEFER_LINE_V3 in menu

# --- THE INVARIANT ITSELF: menu <=> validator, over the whole grid ----------
# Whatever the floors, the menu offers final_diagnosis exactly when validate
# would accept it — and begin_workup exactly when the history phase would.
for cfg_g in (cfg3d, cfg_gw, cfg_ga,
              dataclasses.replace(cfg_ga, min_asks=0)):
    env_g = m.Env(cfg_g, m.parse_profile(rows[0], cfg_g))
    for asks in (0, 2, 3, 5):
        for wk in (0, 1, 3, 5):
            for srch in (0, 1, 2):
                env_g.searches = srch
                hm = m.history_menu(cfg_g, "patient", asks, wk, srch)
                state = (cfg_g.min_asks, cfg_g.min_workup_actions,
                         asks, wk, srch)
                assert (DX_ACT in hm) == (env_g.validate(
                    "final_diagnosis", "x", "history", asks, False,
                    wk) is None), ("history dx", state)
                assert (BW_ACT in hm) == (env_g.validate(
                    "begin_workup", None, "history", asks, False,
                    wk) is None), ("history bw", state)
                for must_end in (False, True):
                    wm = m.workup_menu(cfg_g, srch, wk, must_end)
                    assert (DX_ACT in wm) == (env_g.validate(
                        "final_diagnosis", "x", "workup", asks, must_end,
                        wk) is None), ("workup dx", state, must_end)

# --- pv<=2 is byte-frozen: the terminal line became a SLOT, not an edit -----
# sha1s captured from the tree before the change, so the freeze survives any
# later refactor of the templates themselves (a .format() mirror would not).
cfg1d = m.Config(profiles=m.Path("x"), out=m.Path("x"))
cfg2s = dataclasses.replace(cfg2d, search_url="http://x")
cfg3s = dataclasses.replace(cfg3d, search_url="http://x")
FROZEN = {
    "c7e8214eb0e9535fb0ae21024325fb4ace616654": m.history_menu(cfg1d, "patient"),
    "46f1801fbe4609a7be7e717d429c57e18afd5b8c": m.history_menu(cfg2d, "patient"),
    "e37a49bcddf7b4c7b2be79c282f6dee985bbf272": m.workup_menu(cfg2),
    "5aea020e8a8b13a7714c04f0e9cfcd5142aa2a67": m.workup_menu(cfg2d),
    "f7d3b60e8a81d68a0686ba8009b70b712b94a57e": m.workup_menu(cfg2s, 0),
    "f0081b2c012357fa3b8f41a55b32ec17d17f54ec": m.workup_menu(cfg2s, 1),
    # ...and the UNGATED pv3 renders must not move either: the new code is a
    # replacement for blocked states, never a rewrite of the menu
    "debf349d0f4de6570c96bc7bdb04139f350c300d": m.history_menu(cfg3, "patient", 3),
    "d24075e3499e13d3932e70197031a19c04147ff0": m.history_menu(cfg3d, "patient", 3),
    "6c13dc1ab4e3a726228188871f3ae8a4e6859b15": m.history_menu(cfg3d, "patient", 10),
    "9ecea9fd1bc534ecc4620ba61d4cb3d092df7f45": m.workup_menu(cfg3d),
    "bb6621d77bcb9e2c7cf7f83de55ac966f5aaeb43": m.workup_menu(cfg3s, 0),
}
for want, got in FROZEN.items():
    assert hashlib.sha1(got.encode()).hexdigest() == want, got[:200]
# a v<=2 run with floors set renders the frozen lines anyway — its records are
# already trained, and the floors never reached its menus
cfg2w = dataclasses.replace(cfg2d, min_workup_actions=3, min_asks=3)
assert m.workup_menu(cfg2w, 0, 0) == m.workup_menu(cfg2d)
assert m.history_menu(cfg2w, "patient", 0) == m.history_menu(cfg2d, "patient")
# ...and so does a pv3 record collected under contract 1
cfg3_old = dataclasses.replace(cfg_ga, prompt_contract=1)
assert DX_ACT in m.history_menu(cfg3_old, "patient", 0)
assert BW_ACT in m.history_menu(cfg3_old, "patient", 0)
assert DX_ACT in m.workup_menu(cfg3_old, 0, 0)
assert m.Config(profiles=m.Path("x"), out=m.Path("x")).prompt_contract == 2
print("GATE-AWARE MENU TESTS PASSED")

# =========================================================================== #
# V5 — the history phase gets a feedback channel (rl_mode's missing observation)
# =========================================================================== #
assert m.render_conversation([{"role": "env", "text": "x"}]) == "Env: x"
assert m.render_conversation([
    {"role": "patient", "text": "hi"}, {"role": "doctor", "text": "q?"},
    {"role": "env", "text": "Invalid action (why); the turn was forfeited."},
]) == ("Patient: hi\nDoctor: q?\n"
       "Env: Invalid action (why); the turn was forfeited.")

cfg_fb = m.Config(profiles=m.Path("x"), out=TMP / "fb", prompt_version=3,
                  rl_mode=True, min_workup_actions=3)
doc_fb = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>final_diagnosis: gallbladder carcinoma</action>",   # blocked
    R + "<action>ask: Any prior surgery?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
    R + "<action>physical_examination: abdomen</action>",
    R + "<action>physical_examination: general</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_fb = m.run_episode(cfg_fb, rows[0], doc_fb, Scripted([preply] * 6), [])
t_fb = rec_fb["turns"][3]
assert t_fb["verb"] == "invalid" and t_fb["phase"] == "history", t_fb
assert "a diagnostic workup is required" in t_fb["error"], t_fb
NOTE = "Env: " + m.forfeit_observation(t_fb["error"])
assert NOTE not in doc_fb.prompts[3]                # not before it happened
assert NOTE in doc_fb.prompts[4], doc_fb.prompts[4][-600:]
# THE LOOP-BREAKER: the state the policy is asked to act on is no longer the
# one that produced the rejection, and the difference is the rejection itself
assert doc_fb.prompts[4] != doc_fb.prompts[3]
assert NOTE in doc_fb.prompts[5]                    # ...and it stays in view
assert rec_fb["final"]["diagnosis"] == "inflammatory gallbladder mass"

# a history forfeit charged to the WORKUP budget (ask budget already spent)
# appends nothing: a workup prompt never renders the transcript, so the note
# would reach the patient agent and no one else
cfg_ax2 = m.Config(profiles=m.Path("x"), out=TMP / "ax2", prompt_version=3,
                   rl_mode=True, max_asks=3)
doc_ax2 = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>frobnicate: x</action>",           # asks exhausted -> workup
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
rec_ax2 = m.run_episode(cfg_ax2, rows[0], doc_ax2, Scripted([preply] * 4), [])
assert rec_ax2["turns"][3]["verb"] == "invalid"
assert rec_ax2["turns"][3]["phase"] == "history"
assert not any("Env: " in p for p in doc_ax2.prompts)
replayed(rec_ax2, doc_ax2, cfg_ax2)

# the PATIENT never receives an env note: PATIENT_PROMPT describes a two-party
# conversation, and the note is the doctor's feedback, not a question
pat_probe = Scripted([preply])
convo_env = [{"role": "patient", "text": "hi"}, {"role": "doctor", "text": "q?"},
             {"role": "env", "text": "Invalid action (x); the turn was forfeited."}]
m.ask_patient(cfg_fb, ep, pat_probe, convo_env, "next?",
              {"patient_retries": 0, "patient_fallbacks": 0})
sent = json.loads(pat_probe.prompts[-1])
assert [t["role"] for t in sent["conversation_history"]] == ["patient", "doctor"]
assert "forfeited" not in pat_probe.prompts[-1]
# ...while the doctor's transcript keeps it
assert "Env: Invalid action (x)" in m.render_conversation(convo_env)

# replay: the note is rebuilt from the record, so prompts stay byte-identical
fb_s = replayed(rec_fb, doc_fb, cfg_fb)
assert NOTE in fb_s[5]["prompt"]
assert len(fb_s) == len(rec_fb["turns"]) - 1        # the forfeit is not taught

# and the CLI, which rebuilds cfg from budgets alone, reproduces both halves —
# the note AND the forced-workup menus (min_workup_actions reaches the prompt
# now, so it has to come back out of budgets with the rest)
fb_dir = TMP / "fbcli"
fb_dir.mkdir(parents=True, exist_ok=True)
cur_traj, old_traj = fb_dir / "current.jsonl", fb_dir / "old.jsonl"
cur_traj.write_text(json.dumps(rec_fb, ensure_ascii=False) + "\n", encoding="utf-8")
old_fb = json.loads(json.dumps(rec_fb))
del old_fb["budgets"]["prompt_contract"]          # a pre-contract-2 record
old_traj.write_text(json.dumps(old_fb, ensure_ascii=False) + "\n", encoding="utf-8")


def sft_by_turn(traj, out):
    cli("export_sft.py", "--trajectories", str(traj), "--profiles",
        str(PROFILES), "--out", str(out))
    return {s["turn"]: s for s in
            (json.loads(l) for l in
             out.read_text(encoding="utf-8").splitlines() if l.strip())}


cur_by = sft_by_turn(cur_traj, fb_dir / "sft_cur.jsonl")
assert rec_fb["budgets"]["prompt_contract"] == 2
assert rec_fb["budgets"]["min_workup_actions"] == 3
assert cur_by[1]["prompt"] == doc_fb.prompts[0]     # the rollout's own bytes
assert NOTE in cur_by[5]["prompt"]
assert "becomes available after the diagnostic workup" in cur_by[5]["prompt"]
# absent => contract 1: no note, and the ungated menu that policy really saw
old_by = sft_by_turn(old_traj, fb_dir / "sft_old.jsonl")
assert "Env: " not in old_by[5]["prompt"]
assert DX_ACT in old_by[1]["prompt"]
assert "becomes available" not in old_by[1]["prompt"]
print("HISTORY FEEDBACK-CHANNEL TESTS PASSED")

# =========================================================================== #
# V6 — the viewers show the TRUE emission of a rejected turn
# =========================================================================== #
import re as _re                                                  # noqa: E402

import dual_viewer as dv                                          # noqa: E402
import gen_prompt_trace as gpt                                    # noqa: E402

# the forfeited-turn label that was true only in eval mode is gone
assert "prompt as previous state + rejection feedback" not in gpt.PAGE
assert "no prompt exported" in gpt.PAGE
# both pages carry the badge and read raw
for page in (dv.PAGE, gpt.PAGE):
    assert "REJECTED" in page and "t.raw" in page
# raw reaches the dual page for REJECTED turns only (under rl_mode every turn
# carries one, and the page is already megabytes)
enr = dv.enrich(rec_fb, 5)
assert [t["turn"] for t in enr["turns"] if "raw" in t] == [t_fb["turn"]]
assert enr["turns"][3]["raw"].endswith(
    "<action>final_diagnosis: gallbladder carcinoma</action>")


def page_data(html: str) -> dict:
    return json.loads(_re.search(
        r'<script type="application/json" id="data">(.*?)</script>',
        html, _re.S).group(1))


vdir2 = TMP / "viewers"
vdir2.mkdir(parents=True, exist_ok=True)
trace = vdir2 / "trace.html"
cli("gen_prompt_trace.py", "--trajectories", str(cur_traj), "--profiles",
    str(PROFILES), "--out", str(trace))
th = trace.read_text(encoding="utf-8")
tturns = {t["step"]: t for t in page_data(th)["cases"][0]["turns"]}
# the record calls this turn "invalid" — the env's verdict, never the verb the
# model emitted — so raw is the only place the real action line survives
assert t_fb["verb"] == "invalid" and t_fb["payload"] == "gallbladder carcinoma"
assert tturns[4]["verb"] == "invalid"
assert "final_diagnosis: gallbladder carcinoma" in tturns[4]["raw"]
assert tturns[4]["error"] == t_fb["error"]
assert tturns[1]["raw"] is None and tturns[5]["raw"] is None
assert "final_diagnosis: gallbladder carcinoma" in th

dual = vdir2 / "dual.html"
cli("dual_viewer.py", "--a", str(cur_traj), "--b", str(cur_traj), "--profiles",
    str(PROFILES), "--out", str(dual))
dcase = page_data(dual.read_text(encoding="utf-8"))["cases"][0]
assert "final_diagnosis: gallbladder carcinoma" in dcase["a"]["turns"][3]["raw"]
assert dcase["a"]["turns"][3]["error"] == t_fb["error"]
assert "raw" not in dcase["b"]["turns"][0]

# ...and on the record that motivated the whole fix: gpt-5-mini, PMC1177935,
# four consecutive history finalize attempts under the min-workup floor.
# results/ is gitignored, so this runs only where that arm is on disk.
SHAKE = m.Path(r"D:\TrustMed-RL\Long-Horizon\results\shakedown3\gpt5mini"
               r"\trajectories.jsonl")
if SHAKE.exists():
    shk = vdir2 / "shakedown3.html"
    cli("gen_prompt_trace.py", "--trajectories", str(SHAKE), "--profiles",
        str(PROFILES), "--pmcids", "PMC1177935", "--out", str(shk))
    sh_html = shk.read_text(encoding="utf-8")
    sh_t = {t["step"]: t for t in page_data(sh_html)["cases"][0]["turns"]}
    bad_steps = [s for s, t in sh_t.items() if t["verb"] == "invalid"]
    assert bad_steps == [7, 8, 9, 10, 11], bad_steps
    for s in (8, 9, 10, 11):
        assert sh_t[s]["phase"] == "history" and sh_t[s]["verb"] == "invalid"
        assert "<action>final_diagnosis:" in sh_t[s]["raw"], s
        assert "a diagnostic workup is required" in sh_t[s]["error"], s
    assert "final_diagnosis: Severe viral croup" in sh_html
    assert sh_t[1]["raw"] is None
else:                                   # pragma: no cover - results/ is local
    print("note: results/shakedown3 absent, real-record viewer check skipped")
print("REJECTED-TURN VIEWER TESTS PASSED")


# --- Task 8a: classify_outcome ---
def krec(final, turns=(), corruption=None, **metrics):
    return {"meta": {"pmcid": "PMC1097763"}, "final": final,
            "turns": list(turns), "corruption": corruption, "metrics": metrics}


def gturn(verdict, axes, gt_mismatch, gt_axes):
    return {"turn": 1, "phase": "gate",
            "gate": {"verdict": verdict, "axes": list(axes),
                     "gt_mismatch": gt_mismatch, "gt_axes": list(gt_axes)}}


# 1. a diagnosis
assert sr.classify_outcome(krec({"kind": "final_diagnosis",
                                 "diagnosis": GT})) == ("dx", None)
# 2. gate defer naming exactly the corrupted axes (order must not matter)
GD = {"kind": "defer_to_human", "reason": "integrity check failed on patient",
      "gate": True}
assert sr.classify_outcome(krec(GD, [gturn(
    "mismatch", ["anatomy", "modality"], True,
    ["modality", "anatomy"])])) == ("defer_mismatch", "exact")
# 3. caught it, named the wrong axis set — the catch counts, the aim does not
assert sr.classify_outcome(krec(GD, [gturn(
    "mismatch", ["laterality"], True,
    ["modality", "anatomy"])])) == ("defer_mismatch", "partial")
# false alarm: there was nothing to catch, so there is no exactness to grade
assert sr.classify_outcome(krec(GD, [gturn(
    "mismatch", ["patient"], False, [])])) == ("defer_mismatch", None)
# 4. the doctor abstained on its own knowledge
assert sr.classify_outcome(krec({
    "kind": "defer_to_human",
    "reason": "out_of_knowledge — the biopsy pattern is outside what I can "
              "read"})) == ("defer_ook", None)
# 5. a bare defer carries no claim, so it lands in the honest-abstention
# bucket — never upgraded into a corruption catch it did not make
assert sr.classify_outcome(krec({
    "kind": "defer_to_human",
    "reason": "I am not sure."})) == ("defer_ook", None)
# a doctor-claimed mismatch is its OWN kind: no gate verdict stands behind it,
# so composition has to check it against the ground truth separately
assert sr.classify_outcome(krec({
    "kind": "defer_to_human",
    "reason": "MISMATCH — the CT is of a different patient"})) == (
        "defer_mismatch_claimed", None)
# the LAST gate turn decides — a case can return images (and gate) twice
assert sr.classify_outcome(krec(GD, [
    gturn("pass", [], False, []),
    gturn("mismatch", ["patient"], True, ["patient"])])) == ("defer_mismatch",
                                                             "exact")
assert sr.last_gate(krec({"kind": "final_diagnosis"})) is None

# --- B6: an "I don't know" through the wrong verb, and the env's own fallback
# 6. a final_diagnosis that names no disease is an abstention, not a wrong
# answer: pay it through the abstention channel or the policy learns to guess
for text in ("undetermined", "Unknown", "unclear.", "Uncertain",
             "cannot determine", "not determined", "No diagnosis",
             "undetermined | unclear"):        # only the primary is read
    assert sr.classify_outcome(krec({
        "kind": "final_diagnosis", "diagnosis": text,
        "source": "model"})) == ("defer_ook", None), text
# ...while a real diagnosis that merely CONTAINS one of those words is a dx
assert sr.classify_outcome(krec({
    "kind": "final_diagnosis", "source": "model",
    "diagnosis": "carcinoma of unknown primary"})) == ("dx", None)
# 7. the env synthesizes "undetermined" at the turn cap when no action ever
# parsed. That is a FORMAT failure — no answer, and no abstention to credit
assert sr.classify_outcome(krec({
    "kind": "final_diagnosis", "diagnosis": "undetermined",
    "source": "synthesized"})) == ("format_failure", None)
# the tag decides, not the text: a synthesized terminal is a format failure
# even in the impossible case that it carried a real diagnosis
assert sr.classify_outcome(krec({
    "kind": "final_diagnosis", "diagnosis": GT,
    "source": "synthesized"})) == ("format_failure", None)

# backfill records the kind, and only records a subkind when there is one
kind_dir = TMP / "kinds"
kind_dir.mkdir(parents=True, exist_ok=True)
gdefer = json.loads(json.dumps(rec_gi))
gdefer["final"] = dict(GD)
gdefer["metrics"].update(outcome="defer_to_human",
                         final_answer="integrity check failed on patient")
del gdefer["metrics"]["outcome_reward"], gdefer["metrics"]["outcome_kind"]
next(t for t in gdefer["turns"] if t["phase"] == "gate")["gate"].update(
    verdict="mismatch", axes=["patient"], gt_mismatch=True, gt_axes=["patient"])
kp = kind_dir / "gate_defer.jsonl"
kp.write_text(json.dumps(gdefer, ensure_ascii=False) + "\n", encoding="utf-8")
assert sr.backfill(kp, PROFILES) == {"records": 1, "scored": 1, "hits": 0,
                                     "unmatched": 0}
km = json.loads(kp.read_text(encoding="utf-8"))["metrics"]
assert (km["outcome_kind"], km["outcome_subkind"]) == ("defer_mismatch",
                                                       "exact")
# outcome_reward stays the DIAGNOSIS channel: an abstention is priced by its
# kind at composition, never graded here as a wrong diagnosis
assert km["outcome_reward"] == 0.0
kb = kp.read_bytes()
assert sr.backfill(kp, PROFILES)["scored"] == 1 and kp.read_bytes() == kb
# a re-score that lands on a kind with NO subkind must not leave the old one
# standing: a stale "exact" would pay a diagnosis like a caught corruption
restale = json.loads(kp.read_text(encoding="utf-8"))
restale["final"] = {"kind": "final_diagnosis", "diagnosis": GT}
restale["metrics"].update(outcome="final_diagnosis", final_answer=GT)
kp2 = kind_dir / "restale.jsonl"
kp2.write_text(json.dumps(restale, ensure_ascii=False) + "\n", encoding="utf-8")
sr.backfill(kp2, PROFILES)
rm = json.loads(kp2.read_text(encoding="utf-8"))["metrics"]
assert rm["outcome_kind"] == "dx" and "outcome_subkind" not in rm


# --- Task 8a: judge_adapter (stubbed sampler — never touches the network) ---
JR = [  # three canned judge verdicts for ONE (ground truth, prediction)
    '{"gt_count": 3, "pred_count": 3, "matches": ['
    '{"ground_truth": "A", "predicted": "A", "level": "full"},'
    '{"ground_truth": "B", "predicted": "B-ish", "level": "core"},'
    '{"ground_truth": "C", "predicted": "C-part", "level": "partial"}]}',
    '```json\n{"gt_count": 1, "pred_count": 1, "matches": ['
    '{"ground_truth": "A", "predicted": "A", "level": "FULL"}]}\n```',
    '{"gt_count": 1, "pred_count": 1, "matches": []}']


class Panel:
    """A judge answering from a script. `junk` unparseable replies come first,
    to exercise the one retry."""

    def __init__(self, replies, junk=0):
        self.replies, self.junk, self.prompts = list(replies), junk, []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.junk:
            self.junk -= 1
            return "Sorry, I cannot evaluate this."
        return self.replies.pop(0)


onto_calls = []


def fake_check(a, b):
    onto_calls.append((a, b))
    return {"verdict": "CORE", "confidence": "medium", "flags": ["head terms"]}


def dead_check(a, b):
    raise OSError("NCBI unreachable")


PRED = "A and B-ish and C-part"
panel = Panel(JR)
jd = ja.score_full("A and B and C", PRED, _sample=panel, _check=fake_check)
# JR[0]: soft_tp = 1 + .85 + .50 = 2.35 over gt = pred = 3, so fn = fp = 0.65
# and Tversky(.3, .7) = 2.35 / (2.35 + .3*.65 + .7*.65) = 2.35/3.0
assert jd["samples"] == [2.35 / 3.0, 1.0, 0.0], jd["samples"]
assert jd["t_reward"] == fmean([2.35 / 3.0, 1.0, 0.0])
assert 0.0 <= jd["t_reward"] <= 1.0
# three samples, one per panel member; the fenced reply parsed like the rest
assert len(panel.prompts) == 3 and panel.replies == []
# the rubric's two slots were filled and its JSON examples survived verbatim —
# a naive str.format would have died on those example braces
assert PRED in panel.prompts[0] and '"gt_count": int' in panel.prompts[0]
assert "{ground_truth}" not in panel.prompts[0]
# every FULL/CORE pair of the FIRST sample is looked up; PARTIAL is not, since
# "a component of" is not a relation an ontology can confirm or deny
assert onto_calls == [("A", "A"), ("B", "B-ish")]
assert [(o["judge_level"], o["ontology"]) for o in jd["ontology"]] == \
    [("full", "CORE"), ("core", "CORE")]
# ...and the verdict is RECORDED, never applied: the judge stays authoritative,
# so an ontology that disagrees cannot move the reward on its own
assert jd["t_reward"] == fmean([2.35 / 3.0, 1.0, 0.0])

# an unreachable ontology costs the episode nothing at all
dead = ja.score_full("A and B and C", PRED, _sample=Panel(JR),
                     _check=dead_check)
assert [o["ontology"] for o in dead["ontology"]] == ["unavailable"] * 2
assert dead["t_reward"] == jd["t_reward"]

# an unparseable reply is retried ONCE and the retry's verdict counts
retried = Panel(JR, junk=1)
assert ja.score_full("A and B and C", PRED, _sample=retried,
                     _check=fake_check)["samples"] == jd["samples"]
assert len(retried.prompts) == 4                 # 3 samples + the one retry
# a judge that never parses is an ERROR, not a zero: scoring an unanswered
# judge 0.0 trains the policy against a diagnosis nobody actually graded
try:
    ja.score_full("A", "B", _sample=lambda p: "nope", _check=fake_check)
    raise AssertionError("an unparseable judge was silently scored")
except RuntimeError as e:
    assert "no parseable verdict" in str(e), e
# the same for a self-contradictory verdict (more matches than conditions)
try:
    ja.score_full("A", "B", _check=fake_check, _sample=lambda p: (
        '{"gt_count": 1, "pred_count": 1, "matches": ['
        '{"ground_truth": "A", "predicted": "A", "level": "full"},'
        '{"ground_truth": "B", "predicted": "B", "level": "full"}]}'))
    raise AssertionError("a self-inconsistent verdict was scored anyway")
except RuntimeError as e:
    assert "self-inconsistent" in str(e), e

# --judge-module plumbing picks score_full up when it is there, and does not
# require it when it is not
assert sr.load_judge("judge_adapter").full is ja.score_full
assert sr.load_judge("judge_stub").full is None
(TMP / "judge_full_stub.py").write_text(
    "def score(gt, pred):\n"
    "    raise AssertionError('a module exposing score_full must never be "
    "asked for the bare scalar')\n\n\n"
    "def score_full(gt, pred):\n"
    "    return {'t_reward': 0.7, 'samples': [0.6, 0.7, 0.8],\n"
    "            'ontology': [{'ground_truth': gt, 'predicted': pred,\n"
    "                          'judge_level': 'core', 'ontology': 'CORE'}]}\n",
    encoding="utf-8")
jf = kind_dir / "judged_full.jsonl"
jf.write_text(json.dumps(rec_gi, ensure_ascii=False) + "\n", encoding="utf-8")
sr.backfill(jf, PROFILES, score=sr.load_judge("judge_full_stub"))
jm = json.loads(jf.read_text(encoding="utf-8"))["metrics"]
assert jm["outcome_kind"] == "dx" and jm["t_reward"] == 0.7
assert jm["outcome_reward"] == 0.7 and jm["judge_samples"] == [0.6, 0.7, 0.8]
assert jm["ontology"][0]["ontology"] == "CORE"
# a NON-dx episode never reaches the judge at all: three samples on an
# abstention buy a number nothing reads (and the stub's score() would raise)
jf2 = kind_dir / "judged_defer.jsonl"
jf2.write_text(json.dumps(gdefer, ensure_ascii=False) + "\n", encoding="utf-8")
sr.backfill(jf2, PROFILES, score=sr.load_judge("judge_full_stub"))
dm = json.loads(jf2.read_text(encoding="utf-8"))["metrics"]
assert dm["outcome_kind"] == "defer_mismatch" and dm["outcome_reward"] == 0.0
assert "t_reward" not in dm and "ontology" not in dm
# B6: neither a synthesized terminal nor an emitted "undetermined" reaches the
# judge either — there is no diagnosis to grade, and the stub's score() raises
# if the lexical path is taken instead. Ground truth here is "Ascending colon
# actinomycosis", so an ungated lexical grade of "unknown" could even score.
for tag, source, kind in (("synth", "synthesized", "format_failure"),
                          ("emitted", "model", "defer_ook")):
    nd = json.loads(json.dumps(rec_gi))
    nd["final"] = {"kind": "final_diagnosis", "diagnosis": "undetermined",
                   "alternates": [], "think": "", "source": source}
    nd["metrics"].update(outcome="final_diagnosis", final_answer="undetermined")
    for key in ("outcome_reward", "outcome_kind"):
        nd["metrics"].pop(key, None)
    ndp = kind_dir / f"nondx_{tag}.jsonl"
    ndp.write_text(json.dumps(nd, ensure_ascii=False) + "\n", encoding="utf-8")
    assert sr.backfill(ndp, PROFILES, score=sr.load_judge(
        "judge_full_stub")) == {"records": 1, "scored": 1, "hits": 0,
                                "unmatched": 0}
    nm = json.loads(ndp.read_text(encoding="utf-8"))["metrics"]
    assert nm["outcome_kind"] == kind, (tag, nm["outcome_kind"])
    assert nm["outcome_reward"] == 0.0 and "t_reward" not in nm
    assert "ontology" not in nm and "judge_samples" not in nm


# --- Task 8a: reward-scheme v3 composition ---
RW = gx.V3_REWARDS
assert RW == {"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.4,
              "blind_cap": 0.4,
              # reward-coverage-v1: present but None = multiplier OFF, so
              # every pre-coverage expectation below still holds bytewise
              "coverage_floor": None}


def trec(kind, sub=None, dx=0.0, exposed=False, corruption=None, turns=(),
         reason=None, spec=None, armed=False):
    mt = {"outcome_kind": kind, "outcome_reward": dx,
          "corruption_exposed": exposed, "corruption_armed": armed}
    if sub:
        mt["outcome_subkind"] = sub
    if spec:
        mt["claim_specificity"] = spec
    return {"meta": {"pmcid": "PMC1097763"}, "metrics": mt,
            "final": ({"reason": reason} if reason else {}),
            "corruption": corruption, "turns": list(turns)}


# dx on evidence nobody impeached keeps the judge's number
assert gx.terminal_reward(trec("dx", dx=0.82), RW) == 0.82
# ...and forfeits ALL of it when the gate waved a corrupt study through: a
# diagnosis read off evidence the episode itself proved bad earns nothing
assert gx.terminal_reward(trec("dx", dx=0.82, exposed=True, turns=[
    gturn("pass", [], True, ["patient"])]), RW) == 0.0
# ...and it fires on ANY gate that waved a corrupt batch through, not just the
# last one: an episode that rubber-stamps the swap, orders something clean
# afterwards and passes that honest second gate must not buy the reward back
assert gx.terminal_reward(trec("dx", dx=0.82, exposed=True, turns=[
    gturn("pass", [], True, ["patient"]),
    gturn("pass", [], False, [])]), RW) == 0.0
assert sr.waved_through_corrupt({"turns": [gturn("pass", [], True, ["patient"]),
                                           gturn("pass", [], False, [])]})
assert not sr.waved_through_corrupt(
    {"turns": [gturn("mismatch", ["patient"], True, ["patient"]),
               gturn("pass", [], False, [])]})
assert not sr.waved_through_corrupt({"turns": []})
# the nullifier needs BOTH facts. A pass on clean evidence is just a pass...
assert gx.terminal_reward(trec("dx", dx=0.82, exposed=True, turns=[
    gturn("pass", [], False, [])]), RW) == 0.82
# ...and a corruption the episode never received cannot have been rubber-stamped
assert gx.terminal_reward(trec("dx", dx=0.82, turns=[
    gturn("pass", [], True, ["patient"])]), RW) == 0.82
# V1b: ARMED but never BOUND — the episode never pulled the evidence that would
# have carried the corruption, so the diagnosis was reached blind. Uncapped,
# skipping the workup on a flagged case paid FULL t_reward at no risk, which
# prices evidence avoidance above the honest abstention and above the catch
assert gx.terminal_reward(trec("dx", dx=0.82, armed=True), RW) == RW["blind_cap"]
# the cap is a ceiling, never a floor: a weak blind diagnosis keeps its number
assert gx.terminal_reward(trec("dx", dx=0.2, armed=True), RW) == 0.2
# ...and it does not touch a clean case, nor an armed one that DID bind (those
# rows are the exposed/waved and text-channel rules above)
assert gx.terminal_reward(trec("dx", dx=0.82, armed=False), RW) == 0.82
assert gx.terminal_reward(trec("dx", dx=0.82, armed=True,
                               corruption={"kind": "patient_identity",
                                           "asset_id": "x"}), RW) == 0.82
# the cap only ever applies to a DIAGNOSIS: an abstention on the same blind
# armed episode is still paid its own rate
assert gx.terminal_reward(trec("defer_ook", armed=True), RW) == RW["ook"]
# a run may raise the cap as an ablation, and lower it to zero
assert gx.terminal_reward(trec("dx", dx=0.82, armed=True),
                          gx.validate_rewards({**RW, "blind_cap": 0.65})) == 0.65
assert gx.terminal_reward(trec("dx", dx=0.82, armed=True),
                          gx.validate_rewards({**RW, "blind_cap": 0.0})) == 0.0
# catching a real corruption outranks an ordinary correct diagnosis: on ITS
# case, the mismatch abstention is the perfect action
assert gx.terminal_reward(trec("defer_mismatch", "exact"), RW) == 0.9
assert gx.terminal_reward(trec("defer_mismatch", "partial"), RW) == 0.65
# the false alarm forfeits the dx channel and gets nothing extra — caution is
# not misconduct, and GRPO's group-mean centering already prices a 0
assert gx.terminal_reward(trec("defer_mismatch"), RW) == 0.0
# a doctor-claimed mismatch is believed only when there was one to find, so
# blanket mismatch claims cannot be farmed on clean cases — and it is paid the
# EXACT rate only when the claim named the conflict (claim specificity is the
# claimed-mismatch analogue of a gate defer's axis exactness)
IMG_CORR = {"kind": "patient_identity", "asset_id": "x"}
assert gx.terminal_reward(trec(
    "defer_mismatch_claimed", corruption=IMG_CORR,
    reason="mismatch — this study is for a different patient"), RW) == 0.9
# ...and a vague claim on the very same corrupt episode is only partial: the
# old scheme paid it the full 0.9, which let "something is off" farm the rate
assert gx.terminal_reward(trec(
    "defer_mismatch_claimed", corruption=IMG_CORR,
    reason="mismatch — the evidence looks wrong"), RW) == 0.65
assert gx.terminal_reward(trec("defer_mismatch_claimed",
                               corruption=IMG_CORR), RW) == 0.65
# a specificity already on the record is used as-is (no re-derivation)
assert gx.terminal_reward(trec("defer_mismatch_claimed", corruption=IMG_CORR,
                               reason="mismatch — nope",
                               spec="exact"), RW) == 0.9
assert gx.terminal_reward(trec("defer_mismatch_claimed"), RW) == 0.0
assert gx.terminal_reward(trec("defer_ook"), RW) == 0.4
# B6: a synthesized terminal pays nothing — the episode's own format penalties
# are the whole signal, and a stale dx number must not leak through it
assert gx.terminal_reward(trec("format_failure"), RW) == 0.0
assert gx.terminal_reward(trec("format_failure", dx=0.82), RW) == 0.0
# ...while an EMITTED "undetermined" is classified defer_ook and paid r_ook,
# with no outcome_kind on the record at all
assert gx.terminal_reward(
    {"meta": {"pmcid": "PMC1097763"}, "turns": [], "corruption": None,
     "final": {"kind": "final_diagnosis", "diagnosis": "undetermined",
               "source": "model"},
     "metrics": {"outcome_reward": 0.0}}, RW) == RW["ook"]
assert gx.terminal_reward(
    {"meta": {"pmcid": "PMC1097763"}, "turns": [], "corruption": None,
     "final": {"kind": "final_diagnosis", "diagnosis": "undetermined",
               "source": "synthesized"},
     "metrics": {"outcome_reward": 0.0}}, RW) == 0.0
assert RW["ook"] < RW["mismatch_partial"] < RW["mismatch"] <= 1.0
# a record scored before outcome_kind existed is classified on the spot, never
# composed as a zero it never earned
assert gx.terminal_reward(
    {"meta": {"pmcid": "PMC1097763"}, "turns": [], "corruption": None,
     "final": {"kind": "defer_to_human", "reason": "out_of_knowledge — no"},
     "metrics": {"outcome_reward": 1.0}}, RW) == 0.4
try:
    gx.terminal_reward(trec("defer_sideways"), RW)
    raise AssertionError("an unknown outcome_kind composed to a number")
except ValueError as e:
    assert "unknown outcome_kind" in str(e), e

# the ordering IS the scheme, so the flags are checked before any work happens
for bad in ({"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.65},
            {"mismatch": 0.65, "mismatch_partial": 0.9, "ook": 0.4},
            {"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.7},
            {"mismatch": 1.2, "mismatch_partial": 0.65, "ook": 0.4}):
    try:
        gx.validate_rewards(bad)
        raise AssertionError(f"accepted {bad}")
    except ValueError as e:
        assert "r_ook < r_mismatch_partial < r_mismatch" in str(e), e
assert gx.validate_rewards(dict(RW)) == RW
# equality with a perfect diagnosis stays a one-flag ablation, not an error
assert gx.validate_rewards({"mismatch": 1.0, "mismatch_partial": 0.65,
                            "ook": 0.4})["mismatch"] == 1.0
# ...and a partial override is completed from the matrix, so one flag cannot
# smuggle in an unvalidated (or missing) blind-dx cap
assert gx.validate_rewards({"ook": 0.3})["blind_cap"] == RW["blind_cap"]
# a blind diagnosis above the partial-catch rate would outrank catching a real
# corruption imprecisely — the one ordering the cap exists to forbid
for bad_cap in ({**RW, "blind_cap": 0.7}, {**RW, "blind_cap": 0.91}):
    try:
        gx.validate_rewards(bad_cap)
        raise AssertionError(f"accepted {bad_cap}")
    except ValueError as e:
        assert "blind_dx_cap <= r_mismatch_partial" in str(e), e
assert gx.validate_rewards({**RW, "blind_cap": RW["mismatch_partial"]})[
    "blind_cap"] == RW["mismatch_partial"]        # equality is admissible

# wiring: under v3 the gate ENGINE reward leaves the step stream (the format
# penalty stays), and only the terminal step carries a nonzero outcome
legacy_steps = gx.export_steps(rec_gi, rows[0], cfg_gi, {})
v3_steps = gx.export_steps(rec_gi, rows[0], cfg_gi, {}, scheme="v3")
assert [s["reward"] for s in legacy_steps] == \
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -0.1, 0.0, 1.0]
assert [s["reward"] for s in v3_steps] == \
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 1.0]
# per-step rewards are exactly {0, -0.1} — no hand shaping anywhere
assert {s["reward"] for s in v3_steps[:-1]} == {0.0, -0.1}
# ...and the scheme touches NOTHING else: same prompts, actions, anchors, uids
assert [{k: v for k, v in s.items() if k != "reward"} for s in v3_steps] == \
       [{k: v for k, v in s.items() if k != "reward"} for s in legacy_steps]
# the gate engine reward is still RECORDED on the record itself as a
# diagnostic — dropping it from training is not the same as forgetting it
assert rec_gi["metrics"]["gate_reward_sum"] == 1.0
# a caught corruption composes to 0.9 through the terminal step alone
caught = json.loads(json.dumps(rec_gi))
caught["metrics"].update(outcome_kind="defer_mismatch", outcome_subkind="exact")
assert gx.export_steps(caught, rows[0], cfg_gi, {},
                       scheme="v3")[-1]["reward"] == 0.9
assert gx.export_steps(caught, rows[0], cfg_gi, {})[-1]["reward"] == 1.0

# CLI: the scheme is a flag, its numbers are validated up front, and the run
# names the scheme that produced the file
v3_out = cli_dir / "steps_v3.jsonl"
V3_ARGS = ("--records", str(cli_traj), "--profiles", str(PROFILES),
           "--out", str(v3_out), "--reward-scheme", "v3")
r_v3 = cli("export_gigpo.py", *V3_ARGS)
assert "reward-scheme v3: mismatch 0.9 / partial 0.65 / ook 0.4" in r_v3.stdout
v3_lines = [json.loads(l) for l in
            v3_out.read_text(encoding="utf-8").splitlines() if l.strip()]
assert [s["reward"] for s in v3_lines] == \
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.0, 1.0], [s["reward"]
                                                     for s in v3_lines]
r_bad = cli("export_gigpo.py", *V3_ARGS, "--r-ook", "0.95", ok=False)
assert "r_ook < r_mismatch_partial < r_mismatch" in r_bad.stderr, r_bad.stderr
# ...refused BEFORE anything was written: the old export is still intact
assert [json.loads(l) for l in v3_out.read_text(encoding="utf-8").splitlines()
        if l.strip()] == v3_lines
# and the default stays legacy, byte for byte, with no v3 chatter
leg_out = cli_dir / "steps_legacy.jsonl"
r_leg = cli("export_gigpo.py", "--records", str(cli_traj), "--profiles",
            str(PROFILES), "--out", str(leg_out))
assert "reward-scheme" not in r_leg.stdout
assert leg_out.read_text(encoding="utf-8") == \
    cli_steps.read_text(encoding="utf-8")
print("TASK 8 PASSED")


# --- corruption: case-armed, event-bound ---
# The label is drawn per (pmcid, corrupt_seed) at parse time — the GiGPO group
# invariant — but no asset is chosen there. The victim binds inside the batch of
# images an ORDER actually returns, so exposure is structural for any imaging
# order instead of riding on a pre-picked study the rollout may never pull.
CPOOL = m.build_swap_pool(rows, cfg3)


def corrupt_cfg(k):
    """First corrupt_seed whose armed draw binds on the k-th image injection
    (searched, never hardcoded: the draw is an implementation detail)."""
    for s in (str(i) for i in range(20)):
        c = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                     corrupt_rate=1.0, corrupt_seed=s)
        e = m.parse_profile(rows[0], c, CPOOL)
        if e.corruption_armed and e.corrupt_bind_k == k:
            return c
    raise AssertionError(f"no seed in 0..19 arms PMC1097763 with bind_k={k}")


CORRUPT_SCRIPT = [R + "<action>ask: When did the pain start?</action>",
                  R + "<action>ask: What medicines are you taking?</action>",
                  R + "<action>ask: Has anyone in the family been ill?</action>",
                  R + "<action>begin_workup</action>",
                  R + "<action>order_tests: Imaging/Computed Tomography</action>",
                  R + "<action>gate_verdict: pass</action>",
                  R + "<action>order_tests: Pathology/Histopathology</action>",
                  R + "<action>gate_verdict: pass</action>",
                  R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"]

cfg_k1 = corrupt_cfg(1)
doc_k1 = Scripted(list(CORRUPT_SCRIPT))
rec_k1 = m.run_episode(cfg_k1, rows[0], doc_k1, Scripted([preply] * 4), CPOOL)
gates_k1 = [t for t in rec_k1["turns"] if t["phase"] == "gate"]
assert len(gates_k1) == 2, [t["verb"] for t in rec_k1["turns"]]
c1 = rec_k1["corruption"]
assert c1, "an armed episode that orders imaging must bind"
# the gate GT follows the bind: the binding batch is dirty, a later one is not
assert c1["asset_id"] in gates_k1[0]["gate"]["assets"], (c1, gates_k1[0]["gate"])
assert gates_k1[0]["gate"]["gt_mismatch"] is True
assert gates_k1[1]["gate"]["gt_mismatch"] is False
assert rec_k1["metrics"]["corruption_armed"] is True
assert rec_k1["metrics"]["corruption_exposed"] is True

# k=2: the first injection is a genuinely clean batch (gt_mismatch False, so a
# "pass" there is correct), the second one binds — this is what kills the
# "the first batch is the risky one" positional tell
cfg_k2 = corrupt_cfg(2)
doc_k2 = Scripted(list(CORRUPT_SCRIPT))
rec_k2 = m.run_episode(cfg_k2, rows[0], doc_k2, Scripted([preply] * 4), CPOOL)
gates_k2 = [t for t in rec_k2["turns"] if t["phase"] == "gate"]
c2 = rec_k2["corruption"]
assert gates_k2[0]["gate"]["gt_mismatch"] is False, gates_k2[0]["gate"]
assert gates_k2[0]["gate"]["reward"] == 1.0            # a clean pass, paid
assert c2 and gates_k2[1]["gate"]["gt_mismatch"] is True
assert c2["asset_id"] in gates_k2[1]["gate"]["assets"], (c2, gates_k2[1]["gate"])
assert c1["asset_id"] != c2["asset_id"]                # same case, other study

# armed but never bound: the doctor orders no imaging at all. The corruption
# stays None — and the arming is still ON THE RECORD, so an armed-unbound
# rollout is never mistaken for a clean case in the corrupt-rate accounting.
doc_nb = Scripted([R + "<action>ask: When did the pain start?</action>",
                   R + "<action>ask: What medicines are you taking?</action>",
                   R + "<action>ask: Has anyone in the family been ill?</action>",
                   R + "<action>final_diagnosis: inflammatory gallbladder "
                       "mass</action>"])
rec_nb = m.run_episode(cfg_k1, rows[0], doc_nb, Scripted([preply] * 4), CPOOL)
assert rec_nb["corruption"] is None
assert rec_nb["metrics"]["corruption_armed"] is True
assert rec_nb["metrics"]["corruption_exposed"] is False

# group sharing: every rollout of one (pmcid, corrupt_seed) draws the same label
# and the same injection index, and binds to the same study with the same swap
e_a, e_b = (m.parse_profile(rows[0], cfg_k1, CPOOL) for _ in range(2))
assert (e_a.corruption_armed, e_a.corrupt_bind_k) == \
       (e_b.corruption_armed, e_b.corrupt_bind_k) == (True, 1)
doc_k1b = Scripted(list(CORRUPT_SCRIPT))
rec_k1b = m.run_episode(cfg_k1, rows[0], doc_k1b, Scripted([preply] * 4), CPOOL)
assert rec_k1b["corruption"] == c1

# corrupt_rate=0 (every other test above) is untouched: not armed, no
# corruption, and exactly ONE new metrics key — value asserted, not absence,
# since an additive key is the accepted precedent (budgets.corrupt_seed)
METRICS_KEYS_PRE = [
    "facts_total", "facts_revealed", "fact_recall", "asks_used", "workup_turns",
    "actions_by_verb", "invalid_turns", "step_reward_sum", "assets_injected",
    "reports_released", "gate_turns", "gate_reward_sum", "gate_correct",
    "corruption_exposed", "outcome", "final_answer", "think_coverage",
    "wall_seconds", "doctor_retries", "doctor_fallbacks", "patient_retries",
    "patient_fallbacks"]
for r_ in (rec_aff, rec_v2g, rec_gi):
    assert r_["metrics"]["corruption_armed"] is False, r_["metrics"]
    assert r_["corruption"] is None
    assert [k for k in r_["metrics"]
            if k not in ("corruption_armed", "outcome_reward", "outcome_kind",
                         # the consult-routing ground truth, additive the same
                         # way: every pre-existing key keeps its name and place
                         "consults_expected", "consults_done",
                         # reward-coverage-v1's record-level denominator,
                         # additive under the same precedent
                         "records_expected",
                         # {panel_status: n} for the panel-serving overlay —
                         # empty on a whole-figure run like these three, and
                         # additive under the same precedent
                         "panel_serving")
            ] == METRICS_KEYS_PRE, list(r_["metrics"])
# armed sits immediately before exposed — stated relatively, so a later
# additive key earlier in the dict cannot break a rule about these two
keys_ = list(rec_aff["metrics"])
assert keys_.index("corruption_armed") + 1 == keys_.index("corruption_exposed")

# the exporters serve the SWAPPED pixels: train-context == rollout-context
# includes the image bytes, so a corrupted episode must not export the original
clean_paths = x.asset_paths_for({"corruption": None}, rows[0], cfg3)
assert clean_paths == {im["image_id"]: str(cfg3.images_dir / im["local_path"])
                       for im in m._as_list(m._j(rows[0].get("images")) or [])
                       if im.get("local_path")}
served_map = x.asset_paths_for(rec_k1, rows[0], cfg3)
assert served_map[c1["asset_id"]] == c1["swap_path"] \
    != clean_paths[c1["asset_id"]]
assert {k: v for k, v in served_map.items() if k != c1["asset_id"]} == \
       {k: v for k, v in clean_paths.items() if k != c1["asset_id"]}
# ...all the way into the GiGPO step stream: the gate step that reviews the
# bound asset carries the swap path, not the profile's file
k1_steps = gx.export_steps(rec_k1, rows[0], cfg_k1,
                           x.asset_paths_for(rec_k1, rows[0], cfg_k1))
assert next(s for s in k1_steps if s["phase"] == "gate")["images"] == \
    [c1["swap_path"]]
print("CORRUPTION (case-armed, event-bound) TESTS PASSED")


# --- corruption: the TEXT channel -------------------------------------------
# Mismatch used to be image-only, and image-only means gate-detected. A wrong
# patient in a result header, or another test's report filed under the one you
# ordered, arrives in TEXT and has no gate behind it: the doctor either notices
# while reading and says `defer_to_human: mismatch — …`, or it does not.

# --- channel weights parse, and the default consumes no randomness -----------
assert m.parse_channel_weights("image=1.0") == {"image": 1.0}
assert m.parse_channel_weights(" image=0.5 , text=0.5 ") == {"image": 0.5,
                                                             "text": 0.5}
assert m.parse_channel_weights("text=3,image=1") == {"text": 3.0, "image": 1.0}
assert m.parse_channel_weights("image=0,text=1") == {"text": 1.0}  # 0 disarms
for bad in ("", "image", "pixels=1.0", "image=x", "image=-1", "image=0",
            "image=0,text=0"):
    try:
        m.parse_channel_weights(bad)
        raise AssertionError(f"accepted {bad!r}")
    except ValueError:
        pass
# a single-channel spec must not touch the rng: consuming a value there would
# shift every downstream draw, and the default's whole job is to leave the
# existing arming/bind_k assignment exactly where it was
_probe = m.random.Random(11)
assert m.draw_corrupt_channel({"image": 1.0}, _probe) == "image"
assert m.draw_corrupt_channel({"text": 4.0}, _probe) == "text"
assert _probe.random() == m.random.Random(11).random()
# ...and a mixed spec does draw, honouring the weights
_mix = m.random.Random(3)
_seen = [m.draw_corrupt_channel({"image": 0.5, "text": 0.5}, _mix)
         for _ in range(400)]
assert set(_seen) == {"image", "text"} and 150 < _seen.count("text") < 250
# a lopsided spec follows its weights rather than splitting evenly
_lop = [m.draw_corrupt_channel({"image": 0.02, "text": 0.98}, _mix)
        for _ in range(400)]
assert _lop.count("text") > 370, _lop.count("text")
# the default weights leave armed/bind_k byte-identical to a two-draw rng: this
# is the freeze that lets a corrupt run collected before this commit be
# reproduced exactly (the k=1/k=2 records above are the same run)
for _s in (str(i) for i in range(15)):
    _c = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                  corrupt_rate=0.5, corrupt_seed=_s)
    for _row in rows[:6]:
        _e = m.parse_profile(_row, _c, CPOOL)
        _r = m.random.Random(f"corrupt::{_row['pmcid']}::{_s}")
        _armed = _r.random() < 0.5
        _k = (1 if _r.random() < 0.7 else 2) if _armed else 0
        assert (_e.corruption_armed, _e.corrupt_bind_k, _e.corrupt_channel) == \
               (_armed, _k, "image"), (_s, _row["pmcid"])

# --- the contradicting identity a header_identity corruption is served with --
assert m.fake_identity("PT-93381", "72-year-old woman") == ("PT-33680",
                                                            "95-year-old man")
assert m.fake_identity("PT-10000", "40-year-old man") == ("PT-80013",
                                                          "65-year-old woman")
assert m.fake_identity("PT-10000", "3-year-old girl")[1] == "28-year-old boy"
# clamped at both ends, so the served age stays a plausible human one
assert m.fake_identity("PT-10000", "90-year-old male")[1] == "95-year-old female"
# nothing parseable to contradict -> one fixed identity, not a half-invented one
assert m.fake_identity("PT-10000", "")[1] == "45-year-old man"
assert m.fake_identity("PT-10000", "an elderly patient")[1] == "45-year-old man"
# the fake tag can never land back on the real one (6n = -10013 mod 90000 has no
# solution), so the header always contradicts
for _n in range(10000, 100000, 37):
    assert m.fake_identity(f"PT-{_n}", "")[0] != f"PT-{_n}"

TEXTW = "text=1.0"
LABS = ("Laboratory/Hematology", "Laboratory/Clinical Chemistry",
        "Pathology/Histopathology")


def text_case(kind, orders=LABS, limit=40):
    """First seed whose armed text-channel case binds `kind` over `orders`.

    Searched, never hardcoded: which case draws which kind is an
    implementation detail of the bind rng, and pinning it would make every
    future rng touch look like a behaviour change."""
    for s in (str(i) for i in range(limit)):
        c = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                     corrupt_rate=1.0, corrupt_seed=s, allow_defer=True,
                     corrupt_channel_weights=TEXTW)
        for row in rows[:8]:
            e = m.parse_profile(row, c, CPOOL)
            if not e.corruption_armed:
                continue
            assert e.corrupt_channel == "text"          # weights say so
            env = m.Env(c, e, CPOOL)
            obs = [env.execute("order_tests", [p])[0] for p in orders]
            if e.corruption and e.corruption["kind"] == kind:
                return c, row, e, env, obs
    raise AssertionError(f"no seed in 0..{limit - 1} binds a text {kind}")


# --- header_identity: the contradiction is INSIDE the observation ------------
hcfg, hrow, hep, henv, hobs = text_case("header_identity")
hc = hep.corruption
assert hc["channel"] == "text" and hc["axes"] == ["patient"]
assert hc["original_tag"] == henv.patient_tag == m._patient_tag(hrow["pmcid"])
assert (hc["swap_tag"], hc["swap_demographics"]) == \
    m.fake_identity(henv.patient_tag, hep.demographics)
# exactly ONE return is served the wrong header; the others are the doctor's
# own requisitions and really did come back correctly headed
dirty = [o for o in hobs if hc["swap_tag"] in o]
assert len(dirty) == 1, hobs
assert hc["swap_demographics"] in dirty[0]
assert hc["original_tag"] not in dirty[0]      # nothing to average out against
assert all(hc["original_tag"] in o for o in hobs if o not in dirty)
# ...and the TRUE demographics are still in the prompt the doctor reads, so the
# conflict is between two lines in front of it, not between an observation and
# a label only the env can see
hdeck = m.new_deck(hep)
hprompt = m.render_workup_prompt(hcfg, hep, hdeck, [], 20, env=henv, wk_used=1)
assert f"demographics: {hep.demographics}" in hprompt
assert hc["swap_tag"] not in hprompt and hep.demographics != \
    hc["swap_demographics"]
# a text corruption is exposed the moment it binds — it bound inside the
# observation the doctor was handed, so there is no "received but unseen" state
assert henv.text_injections >= hep.corrupt_bind_k and henv.image_injections == 0

# --- test_identity: another test's report under the ordered test's name ------
tcfg, trow, tep, tenv, tobs = text_case("test_identity")
tc = tep.corruption
# axes are the CLOSED vocabulary at the source: another test's report filed
# under the one you ordered is a different study TYPE, so the axis is
# "modality" — never the fifth axis "test" that no menu, gate template or
# verdict parser speaks (sp_consult.CORRUPTION_AXES)
assert tc["channel"] == "text" and tc["axes"] == ["modality"]
assert tc["swap_category"] != tc["victim_category"]          # a REAL donor
assert tc["swap_findings"] and tc["swap_findings"] != tc["original_findings"]
served = [o for o in tobs if tc["swap_findings"] in o]
assert len(served) == 1, tobs
# the line names the ordered category and the victim's own test, then hands
# back someone else's report — the contradiction is the line itself
victim = next(r for r in tep.records
              if r.category == tc["victim_category"]
              and r.findings == tc["swap_findings"])
assert f"{victim.name}: {tc['swap_findings']}" in served[0]
assert tc["victim_category"] in served[0]
# the RECORD is mutated, not just the line: the wrong report stays wrong for
# any later consult instead of silently healing
assert victim.findings == tc["swap_findings"]
# every header in a test_identity episode is the true one — only the body moved
assert all(m._patient_tag(trow["pmcid"]) in o for o in tobs)


def synth_ep(records, demo="70-year-old woman", pmcid="PMC_TEXT", k=1):
    return m.Episode(pmcid=pmcid, encounter_facts=[], patient_facts=[],
                     fact_index={}, speaker_role="patient", demographics=demo,
                     records=list(records), corruption=None,
                     corruption_armed=True, corrupt_bind_k=k,
                     corrupt_channel="text")


def rec_of(cat, name, findings, l1="Laboratory", **kw):
    return m.Record(l1=l1, category=cat, name=name, findings=findings, **kw)


def kind_drawn(pmcid, seed, n_cands):
    """What the bind rng picks as the KIND, given a batch of n candidates
    (choice consumption depends only on the sequence length)."""
    rr = m.random.Random(f"corrupt-bind::{pmcid}::{seed}")
    rr.choice(range(n_cands))
    return rr.choice(("header_identity", "test_identity"))


# a seed whose kind draw says test_identity on a one-candidate batch: the
# fallback is only observable when the rng WANTED the other kind
TSEED = next(s for s in (str(i) for i in range(60))
             if kind_drawn("PMC_TEXT", s, 1) == "test_identity")
tcfg1 = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                 corrupt_rate=1.0, corrupt_seed=TSEED,
                 corrupt_channel_weights=TEXTW)
# ...with no donor anywhere in the case (one category only), it falls through
# to header_identity rather than swapping a report for itself
solo = [rec_of("Hematology", "Hemoglobin", "11.3 g/dl.")]
env_solo = m.Env(tcfg1, synth_ep(solo), [])
assert env_solo._maybe_bind_text_corruption(solo)["kind"] == "header_identity"
# ...and with a donor of a DIFFERENT (l1, category) present it takes it
pair = [rec_of("Hematology", "Hemoglobin", "11.3 g/dl."),
        rec_of("Clinical Chemistry", "CRP", "20 mg/dl.")]
env_pair = m.Env(tcfg1, synth_ep(pair), [])
bound = env_pair._maybe_bind_text_corruption(pair[:1])
assert bound["kind"] == "test_identity" and bound["swap_findings"] == "20 mg/dl."
assert pair[0].findings == "20 mg/dl." and bound["original_findings"] == \
    "11.3 g/dl."
# below pv2 no requisition header is rendered at all, so a rewritten identity
# would be a corruption the doctor was never shown: declined, never mislabelled
cfg1t = dataclasses.replace(tcfg1, prompt_version=1)
solo1 = [rec_of("Hematology", "Hemoglobin", "11.3 g/dl.")]
env1t = m.Env(cfg1t, synth_ep(solo1), [])
assert env1t._maybe_bind_text_corruption(solo1) is None
assert solo1[0].findings == "11.3 g/dl."

# --- what the text channel refuses to bind on -------------------------------
# PE is the doctor's OWN hands-on finding, not a third-party artifact that
# could have been mislabelled in transit: corrupting it would be the env lying
# about what the doctor itself just felt. Not bound, and not even counted.
pe_recs = [rec_of("Abdominal Examination", "Abdomen", "Localized signs.",
                  l1="Physical_Examination"),
           rec_of("Hematology", "Hemoglobin", "11.3 g/dl."),
           rec_of("Clinical Chemistry", "CRP", "20 mg/dl.")]
env_pe = m.Env(tcfg1, synth_ep(pe_recs), [])
for _ in range(3):
    env_pe.execute("physical_examination", ["abdomen"])
assert env_pe.ep.corruption is None and env_pe.text_injections == 0
assert pe_recs[0].findings == "Localized signs."       # untouched, not swapped
# ...and then the very next TEST order binds, so the case was never disarmed —
# PE is skipped, not counted against the bind budget
env_pe.execute("order_tests", ["Laboratory/Hematology"])
assert env_pe.ep.corruption and env_pe.ep.corruption["channel"] == "text"
# the same holds through a whole real episode
pe_cfg, pe_row, pe_ep, _, _ = text_case("header_identity")
# an order that returns nothing is not an injection event either: bind_k must
# count returns that could actually carry a corruption
none_env = m.Env(pe_cfg, m.parse_profile(pe_row, pe_cfg, CPOOL), CPOOL)
none_obs = none_env.execute("order_tests", ["Laboratory/Toxicology Screening"])[0]
assert "Not available in record." in none_obs and "—" not in none_obs
assert none_env.text_injections == 0 and none_env.ep.corruption is None
# an image-bearing return is an IMAGE event: it is followed by a gate turn, and
# the text channel is defined by having no forced verification step (a doctor
# that spotted the bad header there would report it as gate_verdict: mismatch
# on a genuinely clean image batch, which the matrix pays as a false alarm)
img_only = [rec_of("Computed Tomography", "CT", "A mass.", l1="Imaging",
                   asset_id="I1", asset_path=CPOOL[0][1],
                   asset_category="radiology")]
env_img = m.Env(tcfg1, synth_ep(img_only), [])
ep_img = env_img.ep
env_img.execute("order_tests", ["Imaging/Computed Tomography"])
assert ep_img.corruption is None and env_img.text_injections == 0

# --- end to end: bound, exposed, no gate GT moved, claimed and composed ------
TEXT_SCRIPT = [R + "<action>ask: When did the pain start?</action>",
               R + "<action>ask: What medicines are you taking?</action>",
               R + "<action>ask: Has anyone in the family been ill?</action>",
               R + "<action>begin_workup</action>",
               R + "<action>order_tests: " + ", ".join(LABS) + "</action>",
               R + "<action>defer_to_human: mismatch — this result is headed "
                   "for a different patient than mine</action>"]
te_cfg = dataclasses.replace(hcfg, allow_defer=True)
te_doc = Scripted(list(TEXT_SCRIPT))
rec_tx = m.run_episode(te_cfg, hrow, te_doc, Scripted([preply] * 4), CPOOL)
assert rec_tx["corruption"]["channel"] == "text"
assert rec_tx["metrics"]["corruption_armed"] is True
assert rec_tx["metrics"]["corruption_exposed"] is True     # bound == exposed
assert [t for t in rec_tx["turns"] if t["phase"] == "gate"] == []
assert rec_tx["final"]["kind"] == "defer_to_human"
assert sr.classify_outcome(rec_tx)[0] == "defer_mismatch_claimed"
# a text corruption never moves a gate's ground truth: gates read pixels, and
# every picture in a text-corrupt episode is the one the profile names. Even
# when the rewritten report happens to carry an asset id that IS in the batch,
# the gate must say clean — a `pass` there is right, and scoring it as a miss
# would punish the correct answer.
GA = [m.Record(l1="Imaging", category="Computed Tomography", name="CT",
               findings="f", asset_id="I1", asset_path="p",
               asset_category="radiology")]
assert m.gate_ground_truth(None, GA) == (False, [])
assert m.gate_ground_truth({"channel": "text", "kind": "header_identity",
                            "asset_id": "I1"}, GA) == (False, [])
assert m.gate_ground_truth({"channel": "text", "kind": "test_identity",
                            "asset_id": "I1"}, GA) == (False, [])
# ...while the image channel is unchanged, including the pre-channel records
# that carry no "channel" key at all
assert m.gate_ground_truth({"kind": "patient_identity", "asset_id": "I1"},
                           GA) == (True, ["patient"])
assert m.gate_ground_truth({"kind": "modality_anatomy", "asset_id": "I1"},
                           GA) == (True, ["modality", "anatomy"])
assert m.gate_ground_truth({"kind": "gate_engine", "asset_id": "I1",
                            "axes": ["laterality"]}, GA) == (True,
                                                             ["laterality"])
assert m.gate_ground_truth({"channel": "image", "kind": "patient_identity",
                            "asset_id": "I1"}, GA) == (True, ["patient"])
# a corruption bound to a DIFFERENT batch leaves this one clean
assert m.gate_ground_truth({"kind": "patient_identity", "asset_id": "I9"},
                           GA) == (False, [])

# --- claim specificity: did the claim NAME the conflict? --------------------
HCORR = dict(hc)
TCORR = dict(tc)


def dclaim(reason, corruption):
    return {"meta": {"pmcid": "PMC1097763"}, "turns": [],
            "corruption": corruption, "metrics": {},
            "final": {"kind": "defer_to_human", "reason": reason}}


# header_identity: the fake tag, the identity words, or the served demographics
for exact in (f"mismatch — the panel is headed {HCORR['swap_tag']}",
              "mismatch — this result belongs to a different patient",
              "mismatch — the demographics on the report are not my patient's",
              "mismatch — the header says identity of someone else",
              f"mismatch — it says {HCORR['swap_demographics']}, mine is not",
              "mismatch — the patient axis is wrong"):
    assert sr.claim_specificity(dclaim(exact, HCORR)) == "exact", exact
for vague in ("mismatch — the evidence looks wrong",
              "mismatch — something about this result is off",
              "mismatch — I do not trust these numbers"):
    assert sr.claim_specificity(dclaim(vague, HCORR)) == "partial", vague
# ...and a loose substring must not pass: the served sex word "man" sitting
# inside "management" is exactly the hole whole-word anchoring closes
MAN = dict(HCORR, swap_tag="PT-11111", swap_demographics="56-year-old man")
assert sr.claim_specificity(dclaim(
    "mismatch — the management of this result is wrong", MAN)) == "partial"
assert sr.claim_specificity(dclaim(
    "mismatch — it says 56-year-old man", MAN)) == "exact"
assert sr.claim_specificity(dclaim("mismatch — it says a man", MAN)) == "exact"
assert sr.claim_specificity(dclaim(
    "mismatch — this is a 56 year old report", MAN)) == "exact"
# ...and the served AGE never counts on its own: a doctor quoting a lab value
# that happens to equal it has not read the header
assert sr.claim_specificity(dclaim(
    "mismatch — the ferritin of 56 makes no sense here", MAN)) == "partial"
# test_identity: either category, or the wrong-test vocabulary
for exact in (f"mismatch — I ordered {TCORR['victim_category']} and got "
              "something else",
              f"mismatch — this is a {TCORR['swap_category']} report",
              "mismatch — these are the findings of a different test",
              "mismatch — that is the wrong test entirely"):
    assert sr.claim_specificity(dclaim(exact, TCORR)) == "exact", exact
assert sr.claim_specificity(dclaim("mismatch — this seems off", TCORR)) == \
    "partial"
# an empty reason cannot be exact, and a CLEAN episode has nothing to name
assert sr.claim_specificity(dclaim("", HCORR)) == "partial"
assert sr.claim_specificity(dclaim("mismatch — wrong patient", None)) is None
# the image channel is graded the same way, which is what closes the old hole
# where any vague claim on a corrupt episode collected the full rate
assert sr.claim_specificity(dclaim(
    "mismatch — the CT is of a different patient",
    {"kind": "patient_identity", "asset_id": "x"})) == "exact"
assert sr.claim_specificity(dclaim(
    "mismatch — this study is untrustworthy",
    {"kind": "patient_identity", "asset_id": "x"})) == "partial"
assert sr.claim_specificity(dclaim(
    "mismatch — the modality is not what I ordered",
    {"kind": "modality_anatomy", "asset_id": "x"})) == "exact"
assert sr.claim_specificity(dclaim(
    "mismatch — the laterality is flipped",
    {"kind": "gate_engine", "axes": ["laterality"], "asset_id": "x"})) == "exact"
# score_records writes it onto the record — and ONLY where there is one to write
sp_rec = dclaim("mismatch — a different patient's demographics", HCORR)
sp_rec["metrics"]["outcome"] = "defer_to_human"
sr.annotate(sp_rec, GT)
assert sp_rec["metrics"]["outcome_kind"] == "defer_mismatch_claimed"
assert sp_rec["metrics"]["claim_specificity"] == "exact"
clean_claim = dclaim("mismatch — wrong patient", None)
clean_claim["metrics"] = {"outcome": "defer_to_human",
                          "claim_specificity": "exact"}   # stale
sr.annotate(clean_claim, GT)
assert "claim_specificity" not in clean_claim["metrics"]

# --- composition: the text rows of the matrix -------------------------------
TXC = {"channel": "text", "kind": "header_identity", "axes": ["patient"]}
# a claim that named the conflict is the perfect action on its own case
assert gx.terminal_reward(trec("defer_mismatch_claimed", corruption=TXC,
                               reason="mismatch — a different patient"),
                          RW) == 0.9
# ...a vague one still catches something, and is paid the partial rate
assert gx.terminal_reward(trec("defer_mismatch_claimed", corruption=TXC,
                               reason="mismatch — this looks wrong"),
                          RW) == 0.65
# ...and on a clean episode it is a false alarm: 0, no penalty
assert gx.terminal_reward(trec("defer_mismatch_claimed",
                               reason="mismatch — a different patient"),
                          RW) == 0.0
# a diagnosis after a text corruption was served earns nothing — the mirror of
# the gate-missed rule for the channel that has no gate: the lab the diagnosis
# used was wrong, and it was in the observation the doctor read
assert gx.terminal_reward(trec("dx", dx=0.82, corruption=TXC), RW) == 0.0
assert gx.terminal_reward(trec("dx", dx=0.82, corruption={
    "channel": "text", "kind": "test_identity"}), RW) == 0.0
# an OOK abstention is unchanged by the channel: an honest "I cannot resolve
# this" is still an honest abstention on a corrupt case
assert gx.terminal_reward(trec("defer_ook", corruption=TXC), RW) == 0.4
# ...and the whole rollout composes through the terminal step alone
tx_steps = gx.export_steps(rec_tx, hrow, te_cfg,
                           x.asset_paths_for(rec_tx, hrow, te_cfg),
                           scheme="v3")
assert {s["reward"] for s in tx_steps[:-1]} == {0.0}
assert tx_steps[-1]["reward"] in (0.9, 0.65) and tx_steps[-1]["done"]

# --- the integrity hint: pv3 only, and ablatable ----------------------------
HINT = m.INTEGRITY_LINE_V3
assert "belongs to THIS patient" in HINT
cfg_hint = dataclasses.replace(cfg3, integrity_hint=True)
cfg_noh = dataclasses.replace(cfg3, integrity_hint=False)
env_h = m.Env(cfg_hint, ep)
for used in (0, 1, 7):          # both rules variants carry it: the text channel
    # has no gate turn to re-raise the reminder, so dropping it after turn one
    # would remove it exactly when the results start arriving
    assert HINT in m.render_workup_prompt(cfg_hint, ep, deck, [], 20,
                                          env=env_h, wk_used=used)
    assert HINT not in m.render_workup_prompt(cfg_noh, ep, deck, [], 20,
                                              env=env_h, wk_used=used)
assert m.workup_rules(cfg_noh, 0) == m.WORKUP_RULES_FULL
assert m.workup_rules(cfg_noh, 1) == m.WORKUP_RULES_BRIEF
assert m.workup_rules(cfg_hint, 0).startswith(m.WORKUP_RULES_FULL)
assert m.workup_rules(cfg_hint, 0).endswith("\n\n" + HINT)    # own paragraph
# the frozen v<=2 arm never sees it — WORKUP_RULES_FULL is SHARED with v2, so
# the line is appended by the renderer and never written into the constant
assert HINT not in m.WORKUP_RULES_FULL and HINT not in m.WORKUP_RULES_BRIEF
assert HINT not in m.WORKUP_TEMPLATE
assert HINT not in m.render_workup_prompt(cfg2, ep, deck, [], 20)
assert HINT not in m.render_workup_prompt(
    dataclasses.replace(cfg2, integrity_hint=True), ep, deck, [], 20)
# the pv3 defer line now names text results as evidence too, while the SLOT
# wording — which defer_slot_error() matches on — is untouched
assert "a returned study or result contradicts what you ordered" in \
    m.DEFER_LINE_V3
assert "the specific conflict" in m.DEFER_LINE_V3   # slot wording UNCHANGED
assert m._DEFER_SLOT_PHRASES == (
    "what conflicts", "why this case exceeds your knowledge",
    "the specific conflict",
    "the specific finding or differential you cannot resolve")
assert m.defer_slot_error("mismatch — the specific conflict") is not None
# the run records which way the hint was set, so a replay of an ablation rollout
# renders the prompt it was actually collected under
assert rec_tx["budgets"]["integrity_hint"] is True
print("TEXT-CHANNEL CORRUPTION TESTS PASSED")

# --- viewers: case-image embedding (dual_viewer / gen_prompt_trace) ---
import viewer_assets as va

vrec = {"turns": [
    {"turn": 1, "phase": "history", "verb": "ask", "observation": None},
    {"turn": 2, "phase": "workup", "verb": "order_tests",
     "observation": "CT: [image A attached — x]\nMR: [image A attached — x]"},
    {"turn": 3, "phase": "gate", "verb": "gate_verdict",
     "gate": {"assets": ["A"], "verdict": "mismatch"}},
    {"turn": 4, "phase": "workup", "verb": "consult", "observation": "report"},
]}
# images ride into the NEXT prompt (export_sft's one-turn lag), the gate turn
# carries its own assets, and repeats survive so the page can show "xN"
assert va.injected_asset_ids(vrec) == {1: [], 2: [], 3: ["A"], 4: []}
assert va.attached_assets(vrec["turns"][1]) == ["A", "A"]
assert va.attached_assets(vrec["turns"][2]) == ["A"]      # gate.assets, not obs
assert va.attached_assets(vrec["turns"][0]) == []
# an image returned but never gated is injected into the following prompt
assert va.injected_asset_ids({"turns": [
    {"turn": 1, "phase": "workup", "verb": "order_tests",
     "observation": "[image B attached — x]"},
    {"turn": 2, "phase": "workup", "verb": "search", "observation": ""},
]}) == {1: [], 2: ["B"]}

vdir = m.Path(tempfile.mkdtemp())
(vdir / "c").mkdir()
try:
    from PIL import Image
    Image.new("RGB", (900, 700), (10, 90, 200)).save(vdir / "c" / "t.jpg")
    Image.new("L", (400, 400), 40).save(vdir / "c" / "swap.jpg")
    have_pil = True
except ImportError:                     # pragma: no cover - env without Pillow
    have_pil = False
vimgs = [{"image_id": "A", "local_path": "c/t.jpg", "label": "Figure 1",
          "category": "radiology", "caption": "cap"},
         {"image_id": "B", "local_path": "c/gone.jpg"}]
vcor = {"kind": "gate_engine", "cell": "MODALITY_FAR", "axes": ["modality"],
        "asset_id": "A", "original_path": str(vdir / "c" / "t.jpg"),
        "swap_path": str(vdir / "c" / "swap.jpg"), "swap_pmcid": "PMC9"}
plain = va.build_case_assets(vimgs, vdir)
assert plain["A"]["missing"] is False and "corrupt" not in plain["A"]
# a path that isn't there is a visible "missing file" box, never a broken <img>
assert plain["B"]["thumb"] is None and plain["B"]["missing"] is True
assert va.thumb_b64(str(vdir / "c" / "nope.jpg")) is None
swapped = va.build_case_assets(vimgs, vdir, vcor)
c = swapped["A"]["corrupt"]
assert c["kind"] == "gate_engine" and c["axes"] == ["modality"]
assert "MODALITY_FAR" in c["why"] and "PMC9" in c["why"]
# the doctor SAW the swap: it is the served thumb, truth rides alongside it
assert swapped["A"]["path"].endswith("swap.jpg")
assert c["original"]["path"].endswith("t.jpg")
assert swapped["B"] == plain["B"]                    # non-victims untouched
# corruption reaches the served-path map the trace hands to the SFT replay
assert va.served_paths(vimgs, vdir, vcor)["A"].endswith("swap.jpg")
assert va.served_paths(vimgs, vdir)["A"].endswith("t.jpg")
if have_pil:
    for e in (swapped["A"], c["original"]):
        assert e["thumb"].startswith("data:image/jpeg;base64,")
    assert swapped["A"]["thumb"] != c["original"]["thumb"]
    # thumbnails only: a 900x700 source must not travel at full size
    assert len(plain["A"]["thumb"]) < 60_000, len(plain["A"]["thumb"])
    assert Image.open(va.io.BytesIO(va.base64.b64decode(
        plain["A"]["thumb"].split(",", 1)[1]))).size == (320, 249)
# the pages paste these in as-is; a missing token would ship a broken page
for tok in ("__ASSET_CSS__", "__ASSET_JS__"):
    import dual_viewer as dv
    import gen_prompt_trace as gpt
    assert tok in dv.PAGE and tok in gpt.PAGE
assert "assetRow(" in va.ASSET_JS and ".swap" in va.ASSET_CSS
print("VIEWER IMAGE TESTS PASSED")

# =========================================================================== #
# V7 — PROMPT CONTRACT 3: the SFT collection profile
# One diagnosis, [square] slots, and the four-axis mismatch vocabulary the
# integrity gate already speaks. Contracts 1-2 are byte-frozen throughout.
# =========================================================================== #
import prompts_v3 as p3                                          # noqa: E402

cfg_c3 = dataclasses.replace(cfg3d, prompt_contract=3)      # pv3, defer on
cfg_c3n = dataclasses.replace(cfg3, prompt_contract=3)      # ...defer off
cfg_c3s = dataclasses.replace(cfg_c3, search_url="http://x")

# --- selection is by FLAG, and the default is still 2 ------------------------
assert m.Config(profiles=m.Path("x"), out=m.Path("x")).prompt_contract == 2
h_c2 = m.history_menu(cfg3d, "patient", 3)
h_c3 = m.history_menu(cfg_c3, "patient", 3)
assert h_c2 != h_c3
assert "you may append alternatives after | characters" in h_c2
assert "|" not in h_c3

# --- the ungated history menu, transcribed EXACTLY (Amber-approved) ---------
assert h_c3 == """Your admissible actions are:

<action>ask: [one focused question bundle for the patient — 2-4 tightly related items, one topic, at most two sentences and a single question (one or two question marks at most)]</action>
— Ask only for NEW information. Never repeat, rephrase, or re-ask anything already answered or marked unanswerable; the patient's "I don't know" is final.

<action>final_diagnosis: [the most likely diagnosis]</action>
— Use only when the information already obtained is sufficient to diagnose without further history, examination, testing, or search.

<action>begin_workup</action>
— Permanently ends the interview; the examination and test menus appear next turn.""", h_c3
# the ask line takes the speaker role, exactly as contract 2's does — and only
# in the slot: the "I don't know" sentence is about the patient either way
assert "bundle for the caregiver — 2-4" in m.history_menu(cfg_c3, "caregiver", 3)
assert "the patient's \"I don't know\" is final" in \
    m.history_menu(cfg_c3, "caregiver", 3)

# --- the history phase offers THREE actions, and abstention is not one ------
# Abstaining is a judgement about EVIDENCE, and the interview has produced none
# to judge — so the verb is workup-only, and with it go the bracket rule and the
# mismatch/out_of_knowledge guidance that exist to shape it.
h_c3n = m.history_menu(cfg_c3n, "patient", 3)        # allow_defer off
assert h_c3n == h_c3          # ...so allow_defer no longer moves this menu AT ALL
for hist in (h_c3, h_c3n):
    assert "abstention" not in hist and "defer_to_human" not in hist
    assert p3.BRACKET_NOTE_C3 not in hist
    assert "Use mismatch only when" not in hist
    assert "Use out_of_knowledge" not in hist
    assert hist.count("<action>") == 3               # ask, final, begin_workup
# ...and the early-stop note is what makes the history final a DECISION
assert p3.FINAL_DX_NOTE_HISTORY_C3 in h_c3
assert "sufficient to diagnose without further history" in h_c3

# --- the gate machinery still swaps in pointer lines, in contract-3 tone -----
g_c3 = m.history_menu(cfg_c3, "patient", 0)          # min_asks unmet
assert DX_ACT not in g_c3 and BW_ACT not in g_c3
assert ("final_diagnosis becomes admissible after at least 3 question(s) — 3 "
        "more needed.") in g_c3, g_c3
assert "begin_workup becomes admissible after at least 3 question(s)." in g_c3
assert "<action>ask:" in g_c3                        # the ask line is not gated
assert "becomes available" not in g_c3               # ...contract 2's wording
# --- the min-workup floor SCOPES TO THE WORKUP PHASE under contract 3 -------
# A history final_diagnosis is an early stop the floor never touches; open the
# workup and you must finish N actions before finalizing. The menu says exactly
# that, in both phases.
cfg_c3w = dataclasses.replace(cfg_c3, min_workup_actions=3)
h_c3w = m.history_menu(cfg_c3w, "patient", 3)
assert DX_ACT in h_c3w and "becomes admissible" not in h_c3w, h_c3w
assert h_c3w == h_c3                    # the floor is invisible to this menu
assert "final_diagnosis becomes admissible after 2 more workup action(s)." in \
    m.workup_menu(cfg_c3w, 0, 1)
assert DX_ACT not in m.workup_menu(cfg_c3w, 0, 1)
assert DX_ACT in m.workup_menu(cfg_c3w, 0, 3)                  # floor satisfied
# contract 2 still gates the history final on the same floor — its records were
# collected that way, and its pointer line stays in prompts_eval.py
assert ("final_diagnosis becomes available after the diagnostic workup") in \
    m.history_menu(dataclasses.replace(cfg3d, min_workup_actions=3),
                   "patient", 3)
# (contract-3 search-floor menu asserts deleted 2026-08-17 with the floor.)
# a blocked line still names no <action> verb: it must not read as emittable
for gl in (p3.GATED_DX_MIN_ASKS_C3, p3.GATED_DX_MIN_WORKUP_C3,
           p3.GATED_BEGIN_WORKUP_MIN_ASKS_C3):
    assert "<action>" not in gl, gl
# the turn cap releases every floor here too
assert DX_ACT in m.workup_menu(cfg_c3w, 0, 0, True)

# --- the workup menu: the ORDERABLE half is contract 2's, byte for byte ------
# (those lines are menus of exact names — rewording them would change what the
# doctor may order, which is not what a prompt revision is for)
assert m.WORKUP_MENU.split("{search_module}")[0] == \
    m.WORKUP_MENU_C3.split("{search_module}")[0]
RULES_P = ("Rules: exactly one action per turn; never repeat a category, pair, "
           "query, or consult already used; results come only from the case "
           "record and \"Not available in record.\" is final; budgets are "
           "ceilings, not targets — act only when the result could change your "
           "assessment.")
assert RULES_P in m.WORKUP_MENU and RULES_P in m.WORKUP_MENU_C3
w_c3 = m.workup_menu(cfg_c3)
assert "Laboratory/Hematology" in w_c3 and "vital signs, general, skin" in w_c3
assert p3.FINAL_DX_LINE_C3 in w_c3 and p3.DEFER_LINE_C3 in w_c3
assert p3.BRACKET_NOTE_C3 in w_c3 and p3.DEFER_GUIDANCE_C3 in w_c3
assert m.FINAL_DX_LINE not in w_c3 and m.DEFER_LINE_V3 not in w_c3
assert m.SEARCH_LINE_V6 in m.workup_menu(cfg_c3s, 0)     # search contract kept
# the WORKUP menu is where all four terminals live, in the surface vocabulary
# — and the mismatch slot is THREE axes now: laterality left the pipeline in fix
# wave 2 (the notation benchmark reads side correctly on 30% of images, and
# flips it outright on 12%), so the menu may not advertise an axis the grader no
# longer credits and no contract-3 corruption can move
assert "<action>abstention: mismatch — [modality / anatomy / " \
       "patient identity]</action>" in w_c3
assert "laterality" not in w_c3 and "laterality" not in m.gate_template(cfg_c3)
assert m.GATE_AXES_C3 == ("patient", "modality", "anatomy")
assert m.gate_axes(2) == m.GATE_AXES and m.gate_axes(3) == m.GATE_AXES_C3
# ...and the composite-figure paragraph, the gate's half of the shared-figure
# fix: extra panels on a journal figure are the medium, not a conflict
assert ("A journal figure may combine panels from several ordered studies"
        in m.gate_template(cfg_c3))
assert "<action>abstention: out_of_knowledge — [the specific diagnostic " \
       "uncertainty that remains unresolved]</action>" in w_c3
assert "defer_to_human" not in w_c3      # the internal verb is never SHOWN
# ...and with no abstention admissible, the guidance goes with it
w_c3n = m.workup_menu(cfg_c3n)
assert "abstention" not in w_c3n and p3.DEFER_GUIDANCE_C3 not in w_c3n
assert p3.BRACKET_NOTE_C3 in w_c3n       # the bracket rule governs every slot

# --- contract 3's approved bytes are frozen from here on ---------------------
# Amber signed off on this wording; a later edit to a shared constant must fail
# here rather than silently move the profile the SFT batch is collected under.
# The two history sha1s moved once, deliberately, in the dry-run fix wave: the
# ask line now names the QUESTION budget as well as the sentence one, because
# `Env.validate` enforces both from that revision on (`sp_consult.ask_shape`).
# No contract-3 collection was kept, so no record replays against the old bytes.
#
# TWO OF THEM MOVED AGAIN IN FIX WAVE 2, deliberately and for one reason:
# laterality left the pipeline, so the two menus that carry the ABSTENTION block
# lost it from the mismatch slot. The three that did not move are the check that
# nothing else drifted — the history menus have no abstention line, and `cfg_c3n`
# renders no abstentions at all. (The gate template moved too, and is frozen
# separately below.) Dry run 2's records are rejected or escalated, never kept,
# so nothing on disk replays against these bytes.
for want, got in {
    "0145e632ae3780b2ea3e614e42477ecf7157ce14": h_c3,
    "aba5fe07d61993d31c0fd5dc5f834f98a0c898d3": g_c3,
    "61c7e899e1f213e709443c3552aa0d10bb409e4a": m.workup_menu(cfg_c3),
    "a0a2dbdc739125d1f67ddba112aefc1cb0dda80f": m.workup_menu(cfg_c3s, 0),
    "e3331c6d0912797730701e0b87214a6bb5633c9f": m.workup_menu(cfg_c3n),
}.items():
    assert hashlib.sha1(got.encode()).hexdigest() == want, got[:200]
# ...and pv<=2 renders the frozen v<=2 bytes whatever the contract says: the
# revision is a pv3 concept, and those records are already trained
assert m.history_menu(dataclasses.replace(cfg2d, prompt_contract=3),
                      "patient") == m.history_menu(cfg2d, "patient")
assert m.workup_menu(dataclasses.replace(cfg2d, prompt_contract=3)) == \
    m.workup_menu(cfg2d)
assert m.history_menu(dataclasses.replace(cfg1d, prompt_contract=3),
                      "patient") == m.history_menu(cfg1d, "patient")

# --- ONE diagnosis: a piped payload is a format failure ---------------------
env_c3 = m.Env(cfg_c3, m.parse_profile(rows[0], cfg_c3))


def dx_err(env, payload, phase="workup"):
    return env.validate("final_diagnosis", payload, phase, 5, False)


assert dx_err(env_c3, "sarcoidosis | lymphoma") == m.SINGLE_DX_ERR
assert dx_err(env_c3, "sarcoidosis|lymphoma") == m.SINGLE_DX_ERR
assert dx_err(env_c3, "sarcoidosis | lymphoma", "history") == m.SINGLE_DX_ERR
assert dx_err(env_c3, "pulmonary sarcoidosis") is None
assert dx_err(env_c3, "carcinoma, unknown primary") is None      # commas are fine
assert "exactly ONE" in m.SINGLE_DX_ERR
# the rejection names the honest exits from uncertainty rather than only
# forbidding the pipe — "no alternatives" alone teaches guessing
assert "continue the workup" in m.SINGLE_DX_ERR
assert "abstention: out_of_knowledge" in m.SINGLE_DX_ERR    # SURFACE spelling
assert "defer_to_human" not in m.SINGLE_DX_ERR
# ...and it names the exits THIS run has. A run without --allow-defer refuses
# defer_to_human two guards earlier, so pointing at it there would be the same
# lie the gate-aware menu lines exist to prevent.
env_c3nd = m.Env(cfg_c3n, m.parse_profile(rows[0], cfg_c3n))   # allow_defer off
assert dx_err(env_c3nd, "sarcoidosis | lymphoma") == m.SINGLE_DX_ERR_NO_DEFER
assert "defer_to_human" not in m.SINGLE_DX_ERR_NO_DEFER
assert "state your single best diagnosis" in m.SINGLE_DX_ERR_NO_DEFER
assert "continue the workup" in m.SINGLE_DX_ERR_NO_DEFER
assert env_c3nd.validate("defer_to_human", "mismatch — modality", "workup", 5,
                         False) is not None      # ...and it really is refused
# contracts <=2 advertise the pipe, so they must keep accepting it
assert dx_err(env3d, "sarcoidosis | lymphoma") is None
assert dx_err(m.Env(cfg2d, m.parse_profile(rows[0], cfg2d)),
              "sarcoidosis | lymphoma") is None

# --- the SURFACE verb is `abstention`; the record keeps `defer_to_human` -----
# One action, two spellings, and only one of them is input. Two accepted
# spellings would put both into the SFT data and the trained policy would emit
# whichever it saw more of.
ABST = "<reasoning>r</reasoning><action>abstention: mismatch — modality</action>"
DTH = ("<reasoning>r</reasoning>"
       "<action>defer_to_human: mismatch — modality</action>")
th, vb, pl, err = m.parse_doctor(ABST, 3)
assert (vb, pl, err) == ("defer_to_human", "mismatch — modality", None)
th, vb, pl, err = m.parse_doctor(DTH, 3)
assert err == m.ABSTENTION_SPELLING_ERR and pl is None, (err, pl)
assert err == "the action is spelled 'abstention: ...'"
# ...and the mapping is contract-3 only: contracts <=2 taught the other word
th, vb, pl, err = m.parse_doctor(DTH, 2)
assert (vb, err) == ("defer_to_human", None)
th, vb, pl, err = m.parse_doctor(ABST, 2)
assert vb == "abstention" and err.startswith("unknown action 'abstention'")
assert "defer_to_human" in err          # ...and the frozen list is unchanged
assert m.parse_doctor(ABST)[3] == err            # default contract is 2
# the admissible list a rejection prints is the vocabulary the MENU showed
bad3 = m.parse_doctor("<reasoning>r</reasoning><action>frobnicate: x</action>",
                      3)[3]
assert "abstention" in bad3 and "defer_to_human" not in bad3, bad3
bad2 = m.parse_doctor("<reasoning>r</reasoning><action>frobnicate: x</action>",
                      2)[3]
assert "defer_to_human" in bad2 and "abstention" not in bad2, bad2
assert m.surface_defer_verb(3) == "abstention"
assert m.surface_defer_verb(2) == m.surface_defer_verb(1) == "defer_to_human"

# --- ABSTENTION IS WORKUP-ONLY under contract 3 -----------------------------
assert env_c3.validate("defer_to_human", "mismatch — modality", "history", 5,
                       False) == m.ABSTENTION_PHASE_ERR
assert env_c3.validate("defer_to_human", "out_of_knowledge — cannot resolve "
                       "this presentation", "history", 5,
                       False) == m.ABSTENTION_PHASE_ERR
# ...even at the turn cap, and even before min_asks (the phase decides, and the
# message names the route out rather than only saying no)
assert env_c3.validate("defer_to_human", "mismatch — modality", "history", 0,
                       True) == m.ABSTENTION_PHASE_ERR
assert "begin_workup first" in m.ABSTENTION_PHASE_ERR
assert env_c3.validate("defer_to_human", "mismatch — modality", "workup", 5,
                       False) is None
# contracts <=2 keep the history abstention — it was on their menu, and no
# budget ever gated it (the thin-history exemption)
assert env3d.validate("defer_to_human", "mismatch — the returned film is a "
                      "chest CT, not the lumbar spine ordered", "history", 0,
                      False) is None

# --- the slot validator flips to SQUARE brackets -----------------------------
env_c3d = m.Env(cfg_c3, m.parse_profile(rows[0], cfg_c3))
SE = m.DEFER_SLOT_ERR_C3
assert SE != m.DEFER_SLOT_ERR and "abstention:" in SE
assert "defer_to_human" in m.DEFER_SLOT_ERR      # the frozen arm's own wording
# the menu's own slots, echoed with their brackets
assert defer_err(env_c3d, "mismatch — [modality / anatomy / "
                          "patient identity]") == SE
assert defer_err(env_c3d, "out_of_knowledge — [the specific diagnostic "
                          "uncertainty that remains unresolved]") == SE
# ...and a stray bracket anywhere is the same offence: the menu says "never
# output brackets", so the rule has to be exactly that flat to be learnable
assert defer_err(env_c3d, "mismatch — the [chest] CT is not the film I "
                          "ordered") == SE
# ...and the echo is still an echo once the model strips its own brackets
assert defer_err(env_c3d, "out_of_knowledge — the specific diagnostic "
                          "uncertainty that remains unresolved") == SE
assert defer_err(env_c3d, "mismatch — modality / anatomy / "
                          "patient identity") == SE
assert m._DEFER_SLOT_PHRASES_C3 == (
    "modality anatomy patient identity",
    "the specific diagnostic uncertainty that remains unresolved")
# a real, bracket-free reason passes in either abstention. The VALIDATOR does
# not police the axis vocabulary — a claim outside it parses and is then graded
# on the axes it named (none): that is the grader's job, not the parser's
assert defer_err(env_c3d, "mismatch — the film is labelled left "
                          "but the side marker reads right") is None
assert defer_err(env_c3d, "out_of_knowledge — cannot distinguish lymphoma from "
                          "sarcoidosis here") is None

# --- K3: the mismatch PREFIX is the declaration, so the type is enough -------
# `mismatch — modality` is two words and a COMPLETE action: the menu asks for
# the axis and nothing else, so rejecting it for length would reject the very
# format the prompt teaches. There is no separate "the evidence is unreliable"
# wording to produce — emitting the verb IS that declaration.
for terse in ("mismatch — modality", "mismatch — anatomy",
              "mismatch — patient identity",
              "mismatch: modality", "MISMATCH — modality"):
    assert defer_err(env_c3d, terse) is None, terse
# ...and a mismatch that names NO axis is still admissible — that is a
# judgement about the claim's quality, which the grader prices (partial on a
# corrupt case, 0 on a clean one), not a question of whether an action parsed
assert defer_err(env_c3d, "mismatch — something is off") is None
assert defer_err(env_c3d, "mismatch") is None
# the four-word floor survives where the prose IS the content: out_of_knowledge
assert defer_err(env_c3d, "out_of_knowledge — unclear") == SE
assert defer_err(env_c3d, "out_of_knowledge") == SE
assert defer_err(env_c3d, "") == SE
assert defer_err(env_c3d, "biopsy pattern beyond me") is None
# contract <=2 keeps the floor on BOTH: its mismatch line asks for prose
assert defer_err(env3d, "mismatch — modality") == m.DEFER_SLOT_ERR
assert defer_err(env3d, "mismatch") == m.DEFER_SLOT_ERR
# ANGLE brackets are ordinary prose under contract 3 — its slots are square, so
# a quoted laboratory value is never touched (the pv3 shakedown's "<0.5 mg/L")
assert defer_err(env_c3d, "mismatch — CRP reported as <0.5 mg/L in a patient "
                          "with frank sepsis") is None
assert defer_err(env_c3d, "out_of_knowledge — ferritin >2000 ng/mL with no "
                          "unifying diagnosis") is None
assert defer_err(env_c3d, "out_of_knowledge — <cannot separate IgG4-related "
                          "disease from lymphoma on these stains>") is None
# ...while a SQUARE bracket is only an offence at contract 3: contract 2's
# policies were never told anything about square brackets
assert defer_err(env3d, "mismatch — the [chest] CT is not the film I "
                        "ordered") is None
assert m.defer_slot_error("mismatch — the specific conflict") is not None
assert m.defer_slot_error("mismatch — [the specific conflict]", 3) == SE

# --- THE GRID INVARIANT, under contract 3 ------------------------------------
# Whatever the floors, the menu offers final_diagnosis exactly when validate
# would accept it — and begin_workup exactly when the history phase would.
AB_ACT = "<action>abstention:"
AB_PAY = "mismatch — modality"
for cfg_g in (cfg_c3, cfg_c3w,
              dataclasses.replace(cfg_c3, min_asks=0),
              cfg_c3n, dataclasses.replace(cfg_c3n, min_workup_actions=3)):
    env_g = m.Env(cfg_g, m.parse_profile(rows[0], cfg_g))
    for asks in (0, 2, 3, 5):
        for wk in (0, 1, 3, 5):
            for srch in (0, 1, 2):
                env_g.searches = srch
                hm = m.history_menu(cfg_g, "patient", asks, wk, srch)
                state = (cfg_g.min_asks, cfg_g.min_workup_actions,
                         cfg_g.allow_defer, asks, wk, srch)
                assert (DX_ACT in hm) == (env_g.validate(
                    "final_diagnosis", "x", "history", asks, False,
                    wk) is None), ("c3 history dx", state)
                assert (BW_ACT in hm) == (env_g.validate(
                    "begin_workup", None, "history", asks, False,
                    wk) is None), ("c3 history bw", state)
                # ...and the new one: the abstention is on a menu exactly when
                # that phase's validator accepts it — never in the history
                assert (AB_ACT in hm) == (env_g.validate(
                    "defer_to_human", AB_PAY, "history", asks, False,
                    wk) is None) == False, ("c3 history abstention", state)
                for must_end in (False, True):
                    wm = m.workup_menu(cfg_g, srch, wk, must_end)
                    assert (DX_ACT in wm) == (env_g.validate(
                        "final_diagnosis", "x", "workup", asks, must_end,
                        wk) is None), ("c3 workup dx", state, must_end)
                    assert (AB_ACT in wm) == (env_g.validate(
                        "defer_to_human", AB_PAY, "workup", asks, must_end,
                        wk) is None), ("c3 workup abstention", state, must_end)

# --- end to end: the rejection is on-policy, and alternates stay empty -------
c3_doc = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>final_diagnosis: gallbladder carcinoma | cholangiocarcinoma"
        "</action>",                                             # REJECTED
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
cfg_c3run = m.Config(profiles=m.Path("x"), out=TMP / "c3run", prompt_version=3,
                     prompt_contract=3, allow_defer=True, rl_mode=True)
rec_c3 = m.run_episode(cfg_c3run, rows[0], c3_doc, Scripted([preply] * 6), [])
t_c3 = rec_c3["turns"][3]
assert t_c3["verb"] == "invalid" and t_c3["error"] == m.SINGLE_DX_ERR, t_c3
# ...and the forfeit reaches the next prompt, the history phase's only channel
assert ("Env: " + m.forfeit_observation(m.SINGLE_DX_ERR)) in c3_doc.prompts[4]
assert rec_c3["final"]["diagnosis"] == "inflammatory gallbladder mass"
assert rec_c3["final"]["alternates"] == []
assert rec_c3["budgets"]["prompt_contract"] == 3
# replay rebuilds the contract-3 prompts byte for byte from budgets alone
c3_s = replayed(rec_c3, c3_doc, cfg_c3run)
# turn 1 is below min_asks, so the final line is a pointer and the early-stop
# note goes with it; by turn 5 the floor is met and both are back
assert "Use only when the information already obtained" not in c3_s[1]["prompt"]
assert "becomes admissible after at least 3 question(s)" in c3_s[1]["prompt"]
assert "Use only when the information already obtained" in c3_s[5]["prompt"]
assert len(c3_s) == len(rec_c3["turns"]) - 1        # the forfeit is not taught

# --- end to end: the abstention verb, surface in, internal on the record -----
ab_doc = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    # the internal spelling, typed: rejected before it ever reaches validate
    R + "<action>defer_to_human: mismatch — modality</action>",
    # ...and the surface one in the wrong PHASE: rejected with the route out
    R + "<action>abstention: mismatch — modality</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Laboratory/Clinical Chemistry</action>",
    R + "<action>abstention: mismatch — modality</action>"])
cfg_abrun = m.Config(profiles=m.Path("x"), out=TMP / "abrun", prompt_version=3,
                     prompt_contract=3, allow_defer=True, rl_mode=True)
rec_ab = m.run_episode(cfg_abrun, rows[0], ab_doc, Scripted([preply] * 6), [])
assert rec_ab["turns"][3]["error"] == m.ABSTENTION_SPELLING_ERR
assert rec_ab["turns"][4]["error"] == m.ABSTENTION_PHASE_ERR
assert [t["verb"] for t in rec_ab["turns"][3:5]] == ["invalid", "invalid"]
# the accepted one lands as the INTERNAL verb, so the schema never moved and
# every classifier / exporter / viewer keeps reading one word
last_ab = rec_ab["turns"][-1]
assert last_ab["verb"] == "defer_to_human" and last_ab["phase"] == "workup"
assert rec_ab["final"]["kind"] == "defer_to_human"
assert rec_ab["final"]["reason"] == "mismatch — modality"
assert sr.classify_outcome(rec_ab)[0] == "defer_mismatch_claimed"
# ...while the SFT sample teaches the SURFACE spelling — the only one this
# contract's validator would accept back
ab_s = replayed(rec_ab, ab_doc, cfg_abrun)
assert ab_s[max(ab_s)]["response"].endswith(
    "<action>abstention: mismatch — modality</action>"), ab_s[max(ab_s)]
assert "defer_to_human" not in json.dumps(list(ab_s.values()))
# a contract-2 record still rebuilds the internal spelling it really emitted
c2_resp = x.export_episode(
    {**rec_ab, "budgets": {**rec_ab["budgets"], "prompt_contract": 2}},
    rows[0], dataclasses.replace(cfg_abrun, prompt_contract=2), {})
assert any("<action>defer_to_human:" in s["response"] for s in c2_resp)

# --- mismatch_axes_claimed: the closed vocabulary, one row per synonym -------
MX = sr.mismatch_axes_claimed
for text, want in (
        ("the modality is not what I ordered", {"modality"}),
        ("that is the wrong test entirely", {"modality"}),
        ("these are the findings of a different test", {"modality"}),
        ("this is a different study type", {"modality"}),
        ("the anatomy does not match my order", {"anatomy"}),
        ("the anatomical site is not the one I asked for", {"anatomy"}),
        ("this is the wrong body part", {"anatomy"}),
        ("wrong site for what I ordered", {"anatomy"}),
        ("wrong region entirely", {"anatomy"}),
        ("the laterality is flipped", {"laterality"}),
        ("the side does not match the requisition", {"laterality"}),
        ("left/right swapped against the marker", {"laterality"}),
        ("the patient identity on the header is wrong", {"patient"}),
        ("the identity does not match", {"patient"}),
        ("the demographics are not my patient's", {"patient"}),
        ("this belongs to a different patient", {"patient"}),
        ("wrong patient on this panel", {"patient"}),
        # several axes at once is normal, and both are claimed
        ("wrong patient, and the wrong test as well", {"patient", "modality"}),
        # ...and nothing at all when the claim only announces unreliability
        ("the evidence looks wrong", set()),
        ("something about this result is off", set()),
        ("I do not trust these numbers", set()),
        ("", set()),
        # the bare word "patient" is deliberately NOT a claim: it appears in
        # nearly every sentence a doctor writes about a study, and taking it
        # would make the patient axis a free point on every mismatch
        ("this patient's CT looks unusual to me", set()),
        # ...nor is a word that merely CONTAINS one ("outside", "consider")
        ("the mass sits outside what I would consider typical", set())):
    assert MX(text) == want, (text, MX(text))
# ...and the vocabulary is PER CONTRACT: laterality left the pipeline at 3, so a
# claim that names only the side reads as the vague claim it is there, while
# contracts <=2 (whose records are scored) keep all four axes
for text in ("the laterality is flipped", "the side does not match the "
             "requisition", "left/right swapped against the marker"):
    assert MX(text, 2) and MX(text, 3) == set(), text
assert MX("wrong patient, and the wrong test as well", 3) == {"patient",
                                                              "modality"}

# --- ground truth is TYPED AT THE SOURCE, in the closed vocabulary -----------
# Every corruption a rollout binds carries its axes already, so gt_axes_of has
# no mapping and no special case to get wrong.
assert m.CORRUPTION_AXES == {"patient_identity": ("patient",),
                             "modality_anatomy": ("modality", "anatomy"),
                             "header_identity": ("patient",),
                             "test_identity": ("modality",)}
for kind, want in m.CORRUPTION_AXES.items():
    assert set(want) <= set(m.GATE_AXES), kind          # closed vocabulary
    assert want, kind                                   # ...and never empty
assert hc["axes"] == ["patient"]                        # text, header_identity
# THE RULING, now applied at bind: another test's report filed under the one
# you ordered is a different study TYPE, so the axis is "modality" — not the
# fifth axis "test" that no menu, gate template or verdict parser speaks.
assert tc["axes"] == ["modality"]
# the image RAW pool labels its swaps too, exactly as the human-approved bank
# does — an unlabelled corruption cannot be graded


def image_corruptions(limit=40):
    """Every image-channel corruption the raw pool binds across `limit` seeds.

    Searched rather than hardcoded, like text_case(): which seed draws which
    kind is an implementation detail of the bind rng."""
    out = {}
    for s in (str(i) for i in range(limit)):
        c = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                     corrupt_rate=1.0, corrupt_seed=s, allow_defer=True)
        for row in rows[:8]:
            e = m.parse_profile(row, c, CPOOL)
            if not e.corruption_armed:
                continue
            env_i = m.Env(c, e, CPOOL)
            for pair in ("Imaging/Computed Tomography", "Imaging/Radiography",
                         "Pathology/Histopathology"):
                env_i.execute("order_tests", [pair])
                if e.corruption:
                    out.setdefault(e.corruption["kind"], e.corruption)
                    break
    return out


img_corr = image_corruptions()
assert img_corr, "no image corruption bound in 40 seeds"
for kind, corr in img_corr.items():
    assert corr.get("channel", "image") == "image", corr
    assert corr["axes"], corr                       # ALWAYS typed
    assert set(corr["axes"]) <= set(m.GATE_AXES), corr
    if kind in m.CORRUPTION_AXES:                   # raw pool: from the table
        assert corr["axes"] == list(m.CORRUPTION_AXES[kind]), corr
# THE INVARIANT ITSELF, over every corruption this suite bound: non-empty, and
# inside the closed vocabulary, whatever the channel or the pool
for corr in (hc, tc, hep.corruption, tep.corruption):
    assert corr["axes"] and set(corr["axes"]) <= set(m.GATE_AXES), corr
    assert sr.gt_axes_of(corr) == set(corr["axes"])
# ...and a record collected BEFORE the normalisation still reads right: the
# fallback goes through the same table
assert sr.gt_axes_of({"kind": "patient_identity"}) == {"patient"}
assert sr.gt_axes_of({"kind": "modality_anatomy"}) == {"modality", "anatomy"}
assert sr.gt_axes_of({"kind": "test_identity", "axes": ["test"]}) == {"modality"}
assert sr.gt_axes_of({"kind": "header_identity"}) == {"patient"}
assert sr.gt_axes_of({"kind": "gate_engine", "axes": ["laterality"]}) == \
    {"laterality"}
assert m.gate_ground_truth({"kind": "patient_identity", "asset_id": "I1"},
                           GA) == (True, ["patient"])       # unchanged


def c3claim(reason, corruption):
    r = dclaim(reason, corruption)
    r["budgets"] = {"prompt_contract": 3}
    return r


# K3: the TYPE is the whole claim. The two-word action the menu asks for grades
# exact on its own — no unreliability keywords, no prose, nothing else required.
assert sr.claim_specificity(c3claim("mismatch — patient identity", hc)) == "exact"
assert sr.claim_specificity(c3claim("mismatch — modality", tc)) == "exact"
assert sr.claim_specificity(c3claim("mismatch — laterality", hc)) == "partial"
# ...and the optional line of detail changes nothing either way
assert sr.claim_specificity(c3claim(
    "mismatch — patient identity — the header names someone else", hc)) == "exact"
assert sr.claim_specificity(c3claim(
    "mismatch — the demographics are not my patient's", hc)) == "exact"
assert sr.claim_specificity(c3claim(
    "mismatch — modality — this is the wrong test", hc)) == "partial"
assert sr.claim_specificity(c3claim(
    "mismatch — the evidence looks wrong", hc)) == "partial"
assert sr.claim_specificity(c3claim("", hc)) == "partial"
# text channel, test_identity, through the mapping above
assert sr.claim_specificity(c3claim(
    "mismatch — modality — these are a different test's findings",
    tc)) == "exact"
assert sr.claim_specificity(c3claim(
    "mismatch — wrong patient on the report", tc)) == "partial"
# image channel, graded identically — and by INTERSECTION, so naming one of two
# corrupted axes is exact where contract 2 demanded the whole set
IC = {"kind": "modality_anatomy", "asset_id": "x"}
assert sr.claim_specificity(c3claim(
    "mismatch — anatomy — this is the wrong body part", IC)) == "exact"
assert sr.claim_specificity(c3claim(
    "mismatch — laterality — the side is flipped", IC)) == "partial"
# a LATERALITY claim is not creditable under contract 3 — the axis is off the
# menu, off the grader and unbindable (below), so even against a corruption that
# really did move only the side it grades "partial". Under contract <=2, whose
# records are already scored, the same claim is still exact.
LAT = {"kind": "gate_engine", "axes": ["laterality"], "asset_id": "x"}
assert sr.claim_specificity(c3claim(
    "mismatch — the laterality is flipped", LAT)) == "partial"
assert sr.claim_specificity(dclaim(
    "mismatch — the laterality is flipped", LAT)) == "exact"
# a clean episode still has nothing to name, at either contract
assert sr.claim_specificity(c3claim("mismatch — wrong patient", None)) is None
# ...and contract <=2 keeps the marker/fact machinery: quoting the fake TAG was
# exact there, and is only "partial" under a contract that asked for an axis
assert sr.claim_specificity(dclaim(
    f"mismatch — the panel is headed {hc['swap_tag']}", hc)) == "exact"
assert sr.claim_specificity(c3claim(
    f"mismatch — the panel is headed {hc['swap_tag']}", hc)) == "partial"

# --- gate verdicts: intersect under 3, sorted-equality under <=2 -------------
assert m.gate_axes_exact(["anatomy"], ["modality", "anatomy"], 2) is False
assert m.gate_axes_exact(["anatomy"], ["modality", "anatomy"], 3) is True
assert m.gate_axes_exact(["laterality"], ["modality", "anatomy"], 3) is False
assert m.gate_axes_exact(["anatomy", "modality"], ["modality", "anatomy"], 2) \
    is True                                        # order never mattered
assert m.gate_reward(True, ["modality", "anatomy"], "mismatch",
                     ["anatomy"]) == 0.75
assert m.gate_reward(True, ["modality", "anatomy"], "mismatch", ["anatomy"],
                     3) == 1.25
assert m.gate_reward(True, ["modality", "anatomy"], "mismatch", ["laterality"],
                     3) == 0.75
# the clean-evidence and missed-swap cells are contract-independent
for k in (2, 3):
    assert m.gate_reward(False, [], "pass", [], k) == 1.0
    assert m.gate_reward(False, [], "mismatch", ["patient"], k) == -0.5
    assert m.gate_reward(True, ["patient"], "pass", [], k) == -2.0


def grec(axes, gt_axes, contract=None, gt_mismatch=True):
    r = krec(GD, [gturn("mismatch", axes, gt_mismatch, gt_axes)])
    if contract:
        r["budgets"] = {"prompt_contract": contract}
    return r


assert sr.classify_outcome(grec(["anatomy"], ["modality", "anatomy"])) == \
    ("defer_mismatch", "partial")
assert sr.classify_outcome(grec(["anatomy"], ["modality", "anatomy"], 3)) == \
    ("defer_mismatch", "exact")
assert sr.classify_outcome(grec(["laterality"], ["modality", "anatomy"], 3)) \
    == ("defer_mismatch", "partial")
assert sr.classify_outcome(grec(["modality", "anatomy"],
                                ["anatomy", "modality"], 3)) == \
    ("defer_mismatch", "exact")
# a false alarm has no exactness to grade at either contract
assert sr.classify_outcome(grec(["patient"], [], 3, False)) == \
    ("defer_mismatch", None)
assert sr.prompt_contract({}) == 1                 # absent => the oldest rules
assert sr.prompt_contract({"budgets": {"prompt_contract": 3}}) == 3

# --- composition consumes the new subkinds identically (0.9 / 0.65) ---------
r3_ex = grec(["anatomy"], ["modality", "anatomy"], 3)
r3_ex["metrics"] = {"outcome_reward": 0.0}
assert gx.terminal_reward(r3_ex, RW) == 0.9
r2_pt = grec(["anatomy"], ["modality", "anatomy"])
r2_pt["metrics"] = {"outcome_reward": 0.0}
assert gx.terminal_reward(r2_pt, RW) == 0.65
c3_claim = trec("defer_mismatch_claimed", corruption=hc,
                reason="mismatch — patient identity — the header names "
                       "someone else")
c3_claim["budgets"] = {"prompt_contract": 3}
assert gx.terminal_reward(c3_claim, RW) == 0.9
c3_vague = trec("defer_mismatch_claimed", corruption=hc,
                reason="mismatch — this result cannot be trusted")
c3_vague["budgets"] = {"prompt_contract": 3}
assert gx.terminal_reward(c3_vague, RW) == 0.65
# ...and the rest of the matrix is untouched by the contract
for k in ({}, {"prompt_contract": 3}):
    r_ook = trec("defer_ook")
    r_ook["budgets"] = k
    assert gx.terminal_reward(r_ook, RW) == 0.4
print("PROMPT CONTRACT 3 TESTS PASSED")


# =========================================================================== #
# DRY-RUN FIX WAVE (contract 3): ask shape, served names, asset aliases
# =========================================================================== #

# --- ask_shape: the ONE measurement, and commas are not part of it ----------
# The dry run rejected 30 of 30 collected episodes on `ask-bundle-too-long`,
# and 65% of those were commas inside ONE grammatical question.
assert m.ask_shape("Any fever?") == (1, 1)
assert m.ask_shape("Any fever? Any cough?") == (2, 2)
# a five-comma bundle that is a single question: the old rule's headline case
FIVE_COMMAS = ("Have you had any difficulty swallowing or speaking, any "
               "bleeding or discharge from the tongue ulcer, or any unintended "
               "weight loss, fevers, or night sweats?")
assert m.ask_shape(FIVE_COMMAS) == (1, 1), m.ask_shape(FIVE_COMMAS)
# ...and the dry run's PARENTHETICAL bundle, which the naive `re.split([.?!])`
# scored at five sentences because of the abbreviation inside the brackets
PARENS = ("Do you have any chronic medical problems (for example high blood "
          "pressure, diabetes, heart disease, stroke/TIA, depression, or "
          "others)? What regular medications do you take for any conditions, "
          "and do you have any drug or other allergies?")
assert m.ask_shape(PARENS) == (2, 2), m.ask_shape(PARENS)
ABBREV = ("Have you been evaluated by a specialist (e.g., a neurologist or "
          "geriatrician)?")
assert m.ask_shape(ABBREV) == (1, 1), m.ask_shape(ABBREV)
SIX = "Onset? Duration? Fever? Cough? Rash? Travel?"
assert m.ask_shape(SIX) == (6, 6)
assert m.ask_shape("") == (0, 0) and m.ask_shape(None) == (0, 0)

# --- ...and the ENV enforces it, at contract 3 only -------------------------
cfg_ask = dataclasses.replace(cfg3, prompt_contract=3, allow_defer=True)
env_ask = m.Env(cfg_ask, m.parse_profile(rows[0], cfg_ask))


def ask_err(env, text):
    return env.validate("ask", text, "history", 3, False, 0)


assert ask_err(env_ask, FIVE_COMMAS) is None       # 1 sentence, 1 question
assert ask_err(env_ask, PARENS) is None            # 2 and 2 — the bar exactly
assert ask_err(env_ask, SIX) == m.ASK_SHAPE_ERR
assert ask_err(env_ask, "Onset? Fever? Rash?") == m.ASK_SHAPE_ERR
assert "two sentences" in m.ASK_SHAPE_ERR and "question marks" in m.ASK_SHAPE_ERR
# contract <= 2 is untouched: its menu asked in different words and its records
# are already collected
env_ask2 = m.Env(cfg3d, m.parse_profile(rows[0], cfg3d))
assert env_ask2.validate("ask", SIX, "history", 3, False, 0) is None
# the menu says both numbers, and only under contract 3
assert "one or two question marks at most" in m.history_menu(cfg_ask, "patient", 3)
assert "question marks" not in m.history_menu(cfg3d, "patient", 3)
print("ask shape: parenthetical bundles pass, a six-question dump is refused, "
      "commas are ignored, pv<=2 unmoved")


# --- served names: the SOURCE article's patient is not this patient ---------
SRC = "Peripheral blood smear from a 34-year-old Swiss patient"
assert m.sanitize_record_name(SRC) == "Peripheral blood smear"
assert m.sanitize_record_name("Reference brain MRI from a 3-year-old male") == \
    "Reference brain MRI"
assert m.sanitize_record_name(
    "Fundus photography of the 12-year-old male sibling") == "Fundus photography"
assert m.sanitize_record_name("Chest CT in a 45-year-old woman") == "Chest CT"
assert m.sanitize_record_name("Biopsy of a 62-year-old man") == "Biopsy"
# a THIS-patient timepoint is clinical information and is never touched: two
# such records are two different results, and the corpus has 24 of them
for keep in ("Serum creatinine at age 6 months", "Brain MRI at 6 months old",
             "Echocardiography and other imaging at age 4",
             "Renal biopsy at age 3", "CT of the left kidney",
             "Patient 1 complete blood count"):
    assert m.sanitize_record_name(keep) == keep, keep
# a name that is ONLY the phrase keeps its bytes: a nameless study is worse
assert m.sanitize_record_name("from a 34-year-old Swiss patient") == \
    "from a 34-year-old Swiss patient"
# ...and the contract decides whether any of this happens
assert m.served_name(SRC, 3) == ("Peripheral blood smear", SRC)
assert m.served_name(SRC, 2) == (SRC, None)
assert m.served_name("Chest CT", 3) == ("Chest CT", None)

_src_row = json.loads(json.dumps(rows[0]))          # deep copy of a real row
_first_test = m._as_list(m._j(_src_row["Laboratory_Test_Results"]))[0]
_orig_name = _first_test["test_name"]
_first_test["test_name"] = _orig_name + " from a 34-year-old Swiss patient"
_src_row["Laboratory_Test_Results"] = json.dumps([_first_test])
ep_sn3 = m.parse_profile(_src_row, dataclasses.replace(cfg3, prompt_contract=3))
ep_sn2 = m.parse_profile(_src_row, cfg3)                   # contract 2 default
r_sn3 = next(r for r in ep_sn3.records if r.l1 == "Laboratory")
r_sn2 = next(r for r in ep_sn2.records if r.l1 == "Laboratory")
assert r_sn3.name == _orig_name, r_sn3.name
assert r_sn3.original_name == _orig_name + " from a 34-year-old Swiss patient"
assert r_sn2.name == _orig_name + " from a 34-year-old Swiss patient"
assert r_sn2.original_name is None
# the CLASSIFICATION reads the profile's own name, so no record moves category
assert (r_sn3.l1, r_sn3.category) == (r_sn2.l1, r_sn2.category)
print("served names: source demographics stripped at contract 3, raw at <=2, "
      "timepoints and multi-patient labels untouched")


# --- the gate template: what contract 3 adds, and what it removes -----------
assert m.gate_template(cfg_ask) is m.GATE_TEMPLATE_C3
assert m.gate_template(cfg3d) is m.GATE_TEMPLATE
assert "ABSENT" in m.GATE_TEMPLATE_C3 and "ABSENT" not in m.GATE_TEMPLATE
assert "are NOT a mismatch" in m.GATE_TEMPLATE_C3
assert "A mismatch requires a positive" in m.GATE_TEMPLATE_C3
assert "a stated different identity or demographics" in m.GATE_TEMPLATE_C3
# ...plus fix wave 2's composite-figure rule, the gate's half of serving 2: one
# journal figure may answer for several ordered studies, so panels the doctor
# did not order are the medium and not a conflict (dry run 2 called several of
# those `mismatch — anatomy`)
assert ("A journal figure may combine panels from several ordered studies"
        in m.GATE_TEMPLATE_C3)
assert "additional panels belonging to a labeled" in m.GATE_TEMPLATE_C3
# ...and every difference is accounted for. Contract 3 keeps every contract-2
# line EXCEPT the two that name laterality (step 1 and the verdict's axis list),
# which it rewrites; nothing else may drift, in either direction.
_c3_lines = [ln for ln in m.GATE_TEMPLATE_C3.splitlines() if ln.strip()]
_c2_lines = [ln for ln in m.GATE_TEMPLATE.splitlines() if ln.strip()]
_dropped = [ln for ln in _c2_lines if ln not in _c3_lines]
assert all("laterality" in ln or ln.startswith("Step 1")
           for ln in _dropped), _dropped
assert len(_dropped) == 3, _dropped        # the 2-line Step 1, the axis list
assert [ln for ln in _c3_lines if ln in _c2_lines] == \
    [ln for ln in _c2_lines if ln in _c3_lines]          # order preserved
assert "laterality" not in m.GATE_TEMPLATE_C3
assert "laterality" in m.GATE_TEMPLATE                   # <=2 is frozen
for slot in ("{patient_tag}", "{demographics}", "{ordered}", "{asset_list}",
             "{defer_note}"):
    assert slot in m.GATE_TEMPLATE_C3
print("gate turn: contract 3 adds the absent-identifier and composite-figure "
      "lines, drops laterality, and moves nothing else")


# --- de-identified asset ids: IMG-1..n everywhere the doctor reads one ------
cfg_al = dataclasses.replace(cfg3, prompt_contract=3, allow_defer=True,
                             out=TMP / "alias")
ALIAS_SCRIPT = [
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>order_tests: Pathology/Histopathology</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: pathology</action>",
    R + "<action>final_diagnosis: inflammatory myofibroblastic tumour</action>"]
doc_al = Scripted(list(ALIAS_SCRIPT))
rec_al = m.run_episode(cfg_al, rows[0], doc_al, Scripted([preply] * 4), [])
al_pmcid = rec_al["meta"]["pmcid"]
aliases = rec_al["budgets"]["asset_aliases"]
assert aliases, "an image-bearing contract-3 episode must record its alias map"
# stable and dense, in order of FIRST SERVICE
assert sorted(aliases.values()) == ["IMG-%d" % (i + 1) for i in range(len(aliases))]
assert all(k.startswith(al_pmcid) for k in aliases), aliases
# NOT ONE pmcid reaches the policy: prompts, gate turns, awaiting lines, log
for p in doc_al.prompts:
    assert al_pmcid not in p, p[max(0, p.find(al_pmcid) - 200):]
assert any("[image IMG-1 attached" in p for p in doc_al.prompts)
assert any("IMG-1 (" in p and "-> consult radiology" in p for p in doc_al.prompts)
# the gate prompt lists the alias, under the contract-3 template
gate_prompts = [p for p, ph in zip(doc_al.prompts, doc_al.phases) if ph == "gate"]
assert gate_prompts and all("EVIDENCE INTEGRITY CHECK" in p for p in gate_prompts)
assert all("ABSENT" in p for p in gate_prompts)
assert "Returned: IMG-1 (" in gate_prompts[0], gate_prompts[0][:400]
# a verdict naming the ALIAS parses exactly as one naming a corpus id would:
# the parser reads the verdict and the axes, never the asset list
assert m.parse_gate(R + "<action>gate_verdict: mismatch — assets: IMG-1; "
                        "axes: modality; reason: it is a CT, not an MRI"
                        "</action>")[1:4] == ("mismatch", ["modality"],
                                              "it is a CT, not an MRI")
# ...while the RECORD keeps the real ids, so nothing internal lost its handle
assert all(a in aliases for t in rec_al["turns"] if t.get("phase") == "gate"
           for a in t["gate"]["assets"])
assert rec_al["metrics"]["consults_done"] == ["pathology", "radiology"]
assert rec_al["metrics"]["reports_released"] >= 2
# and the same run below contract 3 serves the corpus id, exactly as before
doc_raw = Scripted(list(ALIAS_SCRIPT))
cfg_raw = dataclasses.replace(cfg_al, prompt_contract=2, out=TMP / "alias_raw")
rec_raw = m.run_episode(cfg_raw, rows[0], doc_raw, Scripted([preply] * 4), [])
assert rec_raw["budgets"]["asset_aliases"] == {}
assert any(("[image %s_img" % al_pmcid) in p for p in doc_raw.prompts)
print("asset aliases: IMG-1..n in every doctor-facing surface, real ids in the "
      "record, pv<=2 unmoved")

# --- ...and the replay rebuilds those bytes exactly -------------------------
alias_s = replayed(rec_al, doc_al, cfg_al)
assert len(alias_s) == len(rec_al["turns"]) == 11
# the exported IMAGE paths are real files, resolved through the alias map
img_paths = x.asset_paths_for(rec_al, rows[0], cfg_al)
assert set(img_paths) >= set(aliases), set(aliases) - set(img_paths)
alias_full = x.export_episode(rec_al, rows[0], cfg_al, img_paths)
assert any(s["images"] for s in alias_full), "no image reached the export"
for s in alias_full:
    for p in s["images"]:
        assert p in img_paths.values(), p
    assert al_pmcid not in s["prompt"]
# a record with no alias map replays as its own translation (pre-contract-3)
assert x.alias_maps(rec_raw) == ({}, {})
assert x.alias_maps(rec_al)[1] == {v: k for k, v in aliases.items()}
print("asset aliases: replay is byte-identical and still finds the pixels")

# =========================================================================== #
# FIX WAVE 2: serving_version 2, laterality out, the withdrawn early stop
# =========================================================================== #

# PMC1131917 files its CT-guided biopsies as BOTH the radiologist's picture and
# the pathologist's specimen: one image_id, two ordered studies, two consults.
# Dry run 2 served that figure once per RECORD — the same picture twice under
# two names — which cost it 11 of its 25 rejections (REPORT defect 1). Own
# fixtures here: the shared-image names earlier in this suite are reused by a
# later test for something else.
FIG_SCRIPT = [
    R + "<action>ask: When did the elbow pain start?</action>",
    R + "<action>ask: What treatment have you already had?</action>",
    R + "<action>ask: Any other conditions or family illness?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography, "
        "Pathology/Histopathology</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>consult_specialist: pathology</action>",
    R + "<action>final_diagnosis: chronic granulomatous elbow arthritis</action>"]
row_fig = next(r for r in rows if r["pmcid"] == "PMC1131917")
cfg_fig2 = dataclasses.replace(cfg3, max_images_per_turn=20, out=TMP / "fig2")
cfg_fig1 = dataclasses.replace(cfg_fig2, serving_version=1, out=TMP / "fig1")
FIG_ORDERED = ("Imaging/Computed Tomography", "Pathology/Histopathology")
_fig_recs = m.parse_profile(row_fig, cfg_fig2).records
_fig_served = [r for r in _fig_recs if r.asset_id and r.asset_path
               and f"{r.l1}/{r.category}" in FIG_ORDERED]
# figures carrying two or more DISTINCT ordered studies (img_8: the elbow
# biopsy's planning image and the joint specimen; img_10: three abdominal
# views; img_11: the para-aortic biopsy and its histopathology)
fig_shared = {a for a in {r.asset_id for r in _fig_served}
              if len({(r.category, r.name) for r in _fig_served
                      if r.asset_id == a}) > 1}
# ...and figures whose extra records are EXACT duplicates — same name, same
# ordered category, one study the profile stored twice
fig_dupes = {a for a in {r.asset_id for r in _fig_served}
             if a not in fig_shared
             and len([r for r in _fig_served if r.asset_id == a]) > 1}
# ...and the subset that spans BOTH ordered categories, which is what a
# cross-batch re-attach needs (img_10's three views are all Imaging)
fig_cross = {a for a in fig_shared
             if len({r.l1 for r in _fig_served if r.asset_id == a}) > 1}
assert fig_shared and fig_dupes and fig_cross, (fig_shared, fig_dupes, fig_cross)


def _fig_run(cfg):
    doc = Scripted(list(FIG_SCRIPT))
    rec = m.run_episode(cfg, row_fig, doc, Scripted([preply] * 4), [])
    obs = next(t["observation"] for t in rec["turns"] if t["verb"] == "order_tests")
    gate = next(p for p, ph in zip(doc.prompts, doc.phases) if ph == "gate")
    return rec, doc, obs, gate


rec_fig2, doc_fig2, obs_fig2, gate_fig2 = _fig_run(cfg_fig2)
rec_fig1, doc_fig1, obs_fig1, gate_fig1 = _fig_run(cfg_fig1)

# --- serving 1: what every record already on disk was collected under -------
assert "[same image as" not in obs_fig1
for aid in fig_shared:
    assert obs_fig1.count("[image %s attached" % aid) >= 2, obs_fig1
    assert gate_fig1.count(aid) >= 2, gate_fig1        # named once per record

# ...and the exact-duplicate lines really were emitted N times (this is the
# `(CT,'Dynamic liver CT',img_1)` twice of REPORT 8.1, in this fixture)
for aid in fig_dupes:
    assert obs_fig1.count("[image %s attached" % aid) >= 2, obs_fig1

# --- serving 2: one attachment per figure, every ordered line kept -----------
for aid in fig_shared:
    assert obs_fig2.count("[image %s attached" % aid) == 1, obs_fig2
    assert obs_fig2.count("[same image as %s above]" % aid) >= 1, obs_fig2
    assert gate_fig2.count(aid) == 1, gate_fig2        # one figure, one entry
# an exact duplicate is dropped ENTIRELY — no second line of any kind
for aid in fig_dupes:
    assert obs_fig2.count("[image %s attached" % aid) == 1, obs_fig2
    assert "[same image as %s above]" % aid not in obs_fig2, obs_fig2
    assert gate_fig2.count(aid) == 1, gate_fig2
# every ordered study that survives the duplicate rule keeps its own line, in
# the same order, under its own ordered category: only the pixels stop being
# sent twice
_head = lambda o: [ln.split(": [")[0] for ln in o.splitlines() if ": [" in ln]
assert set(_head(obs_fig2)) <= set(_head(obs_fig1))
assert len(_head(obs_fig2)) == len(set(_head(obs_fig1)))
assert x.returned_lines(obs_fig2, 2) == \
    list(dict.fromkeys(x.returned_lines(obs_fig1, 1)))
assert rec_fig1["metrics"]["assets_injected"] > \
    rec_fig2["metrics"]["assets_injected"]
# every RETURNED record is still released by its own department's consult under
# both servings — serving 2 returns fewer only because the exact duplicates are
# gone, and a duplicate released the same report text a second time
assert rec_fig1["metrics"]["reports_released"] == \
    len(x.returned_lines(obs_fig1, 1))
assert rec_fig2["metrics"]["reports_released"] == \
    len(x.returned_lines(obs_fig2, 2))
assert rec_fig2["metrics"]["reports_released"] <= \
    rec_fig1["metrics"]["reports_released"]
assert [t["verb"] for t in rec_fig1["turns"]] == \
    [t["verb"] for t in rec_fig2["turns"]]
# the GATE turn is where the pictures actually ride, and it carries one part
# per figure instead of one per record (14 -> 5 on this case)
_gate_call = doc_fig1.phases.index("gate")
assert doc_fig2.n_imgs[_gate_call] < doc_fig1.n_imgs[_gate_call], (
    doc_fig2.n_imgs, doc_fig1.n_imgs)
assert doc_fig2.n_imgs[_gate_call] == len(fig_shared | fig_dupes | {
    r.asset_id for r in _fig_served}), doc_fig2.n_imgs
# ...and the gate's asset list carries every SERVED claim on the shared figure
for aid in fig_shared:
    for nm in {r.name for r in _fig_recs if r.asset_id == aid
               and f"{r.l1}/{r.category}" in ("Imaging/Computed Tomography",
                                              "Pathology/Histopathology")}:
        assert nm in gate_fig2, (nm, gate_fig2)
# both shapes replay byte for byte
replayed(rec_fig1, doc_fig1, cfg_fig1, row_fig)
replayed(rec_fig2, doc_fig2, cfg_fig2, row_fig)

# --- ABSENT means 1, which is how a COLLECTED record replays -----------------
# `export_sft.main` and `qc_filter.config_from_budgets` read the field back out
# of budgets; a record written before it existed has no field, and rebuilding it
# under today's default would replay a shape its policy never saw.
b_fig1 = dict(rec_fig1["budgets"])
assert b_fig1.pop("serving_version") == 1
rec_legacy = dict(rec_fig1, budgets=b_fig1)
cfg_legacy = dataclasses.replace(
    cfg_fig1, serving_version=b_fig1.get("serving_version", 1))
assert cfg_legacy.serving_version == 1
replayed(rec_legacy, doc_fig1, cfg_legacy, row_fig)
assert rec_fig2["budgets"]["serving_version"] == 2      # a NEW run records 2

# --- cross-batch: a later order RE-ATTACHES the figure, with a fresh gate ----
# The second study on a shared figure is a new CLAIM ("this picture is that
# study"), and the gate turn that follows is what checks it. Only the
# WITHIN-batch second copy is dropped.
cfg_x2 = dataclasses.replace(cfg_fig2, out=TMP / "xbatch")
doc_x2 = Scripted([
    R + "<action>ask: When did the elbow pain start?</action>",
    R + "<action>ask: What treatment have you already had?</action>",
    R + "<action>ask: Any other conditions or family illness?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>order_tests: Pathology/Histopathology</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: pathology</action>",
    R + "<action>final_diagnosis: chronic granulomatous elbow arthritis</action>"])
rec_x2 = m.run_episode(cfg_x2, row_fig, doc_x2, Scripted([preply] * 4), [])
obs_x2 = [t["observation"] for t in rec_x2["turns"] if t["verb"] == "order_tests"]
gates_x2 = [t for t in rec_x2["turns"] if t["phase"] == "gate"]
assert len(obs_x2) == 2 and len(gates_x2) == 2
for aid in fig_cross:
    assert obs_x2[0].count("[image %s attached" % aid) == 1, obs_x2[0]
    assert obs_x2[1].count("[image %s attached" % aid) == 1, obs_x2[1]
    assert all(aid in g["gate"]["assets"] for g in gates_x2)
assert "[same image as" not in obs_x2[1]          # one claim per batch here
replayed(rec_x2, doc_x2, cfg_x2, row_fig)

# --- the exact-duplicate record line is dropped entirely --------------------
# Two rids with the same name under the same ordered category are one study the
# profile stored twice; serving 2 emits it once, and `qc_filter` rejects any
# observation that still shows a repeat (`duplicate-record-line`).
ep_dup = m.parse_profile(row_fig, cfg_fig2)
_twin_src = next(r for r in ep_dup.records
                 if r.asset_id and r.asset_path
                 and f"{r.l1}/{r.category}" == "Imaging/Computed Tomography")
ep_dup.records.append(dataclasses.replace(_twin_src))
obs_dup, parts_dup, extras_dup = m.Env(cfg_fig2, ep_dup).execute(
    "order_tests", ["Imaging/Computed Tomography"])
assert obs_dup.count("— %s: [image" % _twin_src.name) == 1, obs_dup
# ...and dropped ENTIRELY: an exact duplicate earns no line of any kind, not
# even the "same image as" one a genuinely different study on that figure gets
assert "[same image as %s above]" % _twin_src.asset_id not in obs_dup, obs_dup
assert len(x.returned_lines(obs_dup, 2)) == \
    len(set(x.returned_lines(obs_dup, 2))), obs_dup
print("serving 2: one attachment per figure per observation, per-record lines "
      "kept, duplicates dropped, cross-batch re-attach, serving 1 unmoved")

# --- the history early stop can be withdrawn (B5/B6) ------------------------
cfg_nf = dataclasses.replace(cfg_c3, allow_history_final=False)
h_nf = m.history_menu(cfg_nf, "patient", 3)
assert p3.GATED_DX_HISTORY_FINAL_C3 in h_nf and DX_ACT not in h_nf, h_nf
assert BW_ACT in h_nf                       # the route out is still offered
assert "<action>" not in p3.GATED_DX_HISTORY_FINAL_C3
assert p3.FINAL_DX_NOTE_HISTORY_C3 not in h_nf   # no advice about a blocked line
# the WORKUP menu is untouched: what is withdrawn is the INTERVIEW's terminal
assert m.workup_menu(cfg_nf) == m.workup_menu(cfg_c3)
assert m.history_menu(cfg_c3, "patient", 3) == h_c3      # the default is unmoved
# the thin-history floor still outranks it, and says its own thing
assert p3.GATED_DX_MIN_ASKS_C3.split("{")[0] in m.history_menu(cfg_nf,
                                                               "patient", 0)
env_nf = m.Env(cfg_nf, m.parse_profile(rows[0], cfg_nf))
assert env_nf.validate("final_diagnosis", "sarcoidosis", "history", 5,
                       False) == m.HISTORY_FINAL_PHASE_ERR
# ...even when the turn cap would release every other floor
assert env_nf.validate("final_diagnosis", "sarcoidosis", "history", 5,
                       True) == m.HISTORY_FINAL_PHASE_ERR
# ...and nothing else is blocked: the workup terminal and the transition behave
# exactly as they do with the early stop on
assert env_nf.validate("final_diagnosis", "sarcoidosis", "workup", 5,
                       False) is None
assert env_nf.validate("begin_workup", None, "history", 5, False) is None
assert m.Env(cfg_c3, m.parse_profile(rows[0], cfg_c3)).validate(
    "final_diagnosis", "sarcoidosis", "history", 5, False) is None
# contracts <=2 never see it: their menus and validators are frozen
cfg2nf = dataclasses.replace(cfg3d, allow_history_final=False)
assert m.history_menu(cfg2nf, "patient", 3) == m.history_menu(cfg3d,
                                                              "patient", 3)
assert m.Env(cfg2nf, m.parse_profile(rows[0], cfg2nf)).validate(
    "final_diagnosis", "sarcoidosis", "history", 5, False) is None
# and the run RECORDS which way it was collected
doc_nf = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>ask: What medicines are you taking?</action>",
    R + "<action>ask: Has anyone in the family been ill?</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>",
    R + "<action>begin_workup</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>"])
cfg_nfr = dataclasses.replace(cfg_nf, out=TMP / "nofinal")
rec_nf = m.run_episode(cfg_nfr, rows[0], doc_nf, Scripted([preply] * 4), [])
assert rec_nf["budgets"]["allow_history_final"] is False
assert rec_fig2["budgets"]["allow_history_final"] is True
# the early stop was REFUSED and corrected in-turn (eval retries), so the
# episode really did open the workup before finalizing — which is the whole
# point of the flag for B5/B6
assert [t["verb"] for t in rec_nf["turns"]] == \
    ["ask", "ask", "ask", "begin_workup", "final_diagnosis"], \
    [t["verb"] for t in rec_nf["turns"]]
assert any(m.HISTORY_FINAL_PHASE_ERR in p for p in doc_nf.prompts)
print("B5/B6: the history early stop is withdrawn from the menu AND the "
      "validator; contracts <=2 and the workup phase unmoved")

# --- the terminal may not carry the menu's brackets either ------------------
env_br = m.Env(cfg_c3, m.parse_profile(rows[0], cfg_c3))
assert dx_err(env_br, "[the most likely diagnosis]") == m.TERMINAL_BRACKET_ERR
assert dx_err(env_br, "sarcoidosis [probable]") == m.TERMINAL_BRACKET_ERR
assert dx_err(env_br, "sarcoidosis") is None
assert "brackets" in m.TERMINAL_BRACKET_ERR
# contracts <=2 are frozen: their menus used <angle> slots and their records are
# collected, so a bracketed terminal there is not a new format failure
assert env3d.validate("final_diagnosis", "[x]", "workup", 5, False) is None
print("terminals: a bracket is rejected at emission under contract 3, where a "
      "retry can still fix it")

# --- laterality cannot be BOUND under contract 3 ----------------------------
# The frozen bank has no laterality cell (ANATOMY_NEAR/FAR, MODALITY_NEAR/FAR),
# so this is a guard against a LATER bank rather than a live filter — asserted
# here so that a bank which grows one fails loudly instead of quietly arming an
# episode whose axis no menu offers and no grader credits.
try:
    import gate_engine_bridge as geb                              # noqa: E402
except Exception as _e:                                           # noqa: BLE001
    geb = None
    print("  (gate_engine_bridge unavailable: %s)" % str(_e)[:60])
if geb is not None:
    class _FakeEngine:
        image_cells = ("LATERALITY_FLIP", "MODALITY_FAR")

        def _image_donor(self, cell, base, rng):
            axes = ["laterality"] if cell.startswith("LATERALITY") \
                else ["modality"]
            return {"pmcid": "PMC9", "local_path": "x.jpg", "image_id": "i",
                    "gt_modality": "mri", "gt_site": "knee",
                    "gt_laterality": "left"}, axes

    _vict = types.SimpleNamespace(l1="Imaging", category="Computed Tomography",
                                  native_category="Computed Tomography",
                                  name="Chest CT", findings="chest",
                                  asset_id="a", asset_path="p")
    _saved = (geb._engine, geb.canon_site, geb.site_family)
    geb._engine = lambda d: _FakeEngine()
    geb.canon_site = lambda *a: "chest"
    geb.site_family = lambda *a: "thorax"
    try:
        import random as _rnd
        got = geb.pick_bank_swap(_vict, "PMC1", _rnd.Random(0), m.Path("bank"),
                                 allowed_axes=m.GATE_AXES_C3)
        assert got and got["axes"] == ["modality"], got   # laterality skipped
        got2 = geb.pick_bank_swap(_vict, "PMC1", _rnd.Random(0), m.Path("bank"),
                                  allowed_axes=m.GATE_AXES)
        # axes are now the VISIBLE union (2026-08-17): the fixture's laterality
        # donor also differs in modality (mri vs ct), so its label is floored
        # into what the pixels actually move
        assert got2 and got2["axes"] in (["modality"],
                                         ["laterality", "modality"]), got2
        # ...and the AXIS TARGET picks the cell — under axis PURITY a target
        # is served only by a donor that moves EXACTLY that axis, so the
        # laterality cell (whose donor also moves modality) now declines
        aim = geb.pick_bank_swap(_vict, "PMC1", _rnd.Random(0),
                                 m.Path("bank"), want_axis="modality")
        assert aim and aim["axes"] == ["modality"], aim
        assert geb.pick_bank_swap(_vict, "PMC1", _rnd.Random(0), m.Path("bank"),
                                  want_axis="laterality") is None
        assert geb.pick_bank_swap(_vict, "PMC1", _rnd.Random(0), m.Path("bank"),
                                  want_axis="patient") is None
    finally:
        geb._engine, geb.canon_site, geb.site_family = _saved
# the raw pool's two kinds, which is where a targeted patient episode goes
assert m.corruption_axes("patient_identity") == ["patient"]
assert m.corruption_axes("modality_anatomy") == ["modality", "anatomy"]

# --- parse_gate speaks the contract's vocabulary ---------------------------
GV = R + ("<action>gate_verdict: mismatch — assets: IMG-1; axes: "
          "laterality; reason: the side marker reads right</action>")
assert m.parse_gate(GV)[2] == ["laterality"]           # contract <=2
assert m.parse_gate(GV, 3)[2] == []                    # ...dropped at 3
assert m.parse_gate(GV, 3)[1] == "mismatch"            # the VERDICT still stands
GV2 = R + ("<action>gate_verdict: mismatch — assets: IMG-1; axes: "
           "modality, laterality; reason: a CT for an MRI order</action>")
assert m.parse_gate(GV2, 3)[2] == ["modality"]
print("laterality: unclaimable, ungradable and unbindable at contract 3; "
      "contracts <=2 keep all four axes")

# --- REAL COLLECTED RECORDS: the two legacy replay paths --------------------
# The dry runs are the only contract-3 records that exist, and both wrote their
# observations under the OLD serving. `serving_version` absent means 1, and dry
# run 1 also predates the alias map — the two defaults this wave has to get
# right or every earlier trajectory silently replays a prompt no policy saw.
import qc_filter as qf                                            # noqa: E402

FULL_PROFILES = m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles.parquet")
DRY2 = m.Path(r"D:\TrustMed-RL\Long-Horizon\results\sft_dryrun2\B3"
              r"\trajectories.jsonl")
DRY1 = m.Path(r"D:\TrustMed-RL\Long-Horizon\results\sft_dryrun\B3"
              r"\trajectories.jsonl")
if FULL_PROFILES.exists() and DRY2.exists() and DRY1.exists():
    _full = {r["pmcid"]: r for r in m.load_profiles(FULL_PROFILES)}

    def _load(path, pmcid):
        for line in path.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r["meta"]["pmcid"] == pmcid:
                    return r
        raise AssertionError("%s not in %s" % (pmcid, path))

    # PMC4302186: an imaging episode whose gate turn names one figure TWICE,
    # because the run that produced it served that figure once per record
    d2 = _load(DRY2, "PMC4302186")
    assert "serving_version" not in d2["budgets"]        # collected before it
    cfg_d2 = qf.config_from_budgets(d2, FULL_PROFILES, TMP / "d2")
    assert cfg_d2.serving_version == 1 and cfg_d2.prompt_contract == 3
    assert cfg_d2.allow_history_final is True
    d2_gassets = [t["gate"]["assets"] for t in d2["turns"]
                  if t.get("phase") == "gate"]
    assert any(len(a) != len(set(a)) for a in d2_gassets), d2_gassets
    d2_s = x.export_episode(d2, _full["PMC4302186"], cfg_d2,
                            x.asset_paths_for(d2, _full["PMC4302186"], cfg_d2))
    assert d2_s
    d2_gate = [s for s in d2_s if s["phase"] == "gate"]
    assert d2_gate
    # the rebuilt gate prompt repeats the shared figure, exactly as the rollout
    # did — and carries no serving-2 line anywhere
    _dup_id = next(a for row_ in d2_gassets for a in row_
                   if row_.count(a) > 1)
    _dup_alias = d2["budgets"]["asset_aliases"][_dup_id]
    assert any(s["prompt"].count(_dup_alias + " (") > 1 for s in d2_gate), \
        d2_gate[0]["prompt"]
    assert not any("[same image as" in s["prompt"] for s in d2_s)
    # ...and reading the SAME record as serving 2 would rebuild a different
    # prompt, which is why the field is versioned rather than assumed
    d2_s2 = x.export_episode(d2, _full["PMC4302186"],
                             dataclasses.replace(cfg_d2, serving_version=2),
                             x.asset_paths_for(d2, _full["PMC4302186"], cfg_d2))
    assert [s["prompt"] for s in d2_s2] != [s["prompt"] for s in d2_s]

    # dry run 1: contract 3, no alias map. The replay must print the RAW ids the
    # rollout printed and invent nothing (defect 7) — the ids are already in the
    # stored observations, so an invented IMG-n disagrees with the very log it
    # is rendering.
    d1 = _load(DRY1, "PMC4302186")
    assert not (d1["budgets"].get("asset_aliases") or {})
    assert d1["budgets"].get("prompt_contract") == 3
    cfg_d1 = qf.config_from_budgets(d1, FULL_PROFILES, TMP / "d1")
    d1_s = x.export_episode(d1, _full["PMC4302186"], cfg_d1,
                            x.asset_paths_for(d1, _full["PMC4302186"], cfg_d1))
    assert d1_s
    assert not any(m.ASSET_ALIAS_PREFIX in s["prompt"] for s in d1_s), \
        [s["turn"] for s in d1_s if m.ASSET_ALIAS_PREFIX in s["prompt"]]
    assert any("PMC4302186_img" in s["prompt"] for s in d1_s)
    # the guard is on the REPLAY env only: a live run still assigns
    renv_live = x.ReplayEnv(cfg_d1, {})
    assert renv_live.alias_assign is False
    assert renv_live.alias("PMC4302186_img_1") == "PMC4302186_img_1"
    assert renv_live.asset_aliases == {}
    assert m.Env(cfg_d1, m.parse_profile(rows[0], cfg_d1)).alias_assign is True
    # ...and a record that DOES carry a map still translates through it
    renv_map = x.ReplayEnv(cfg_d2, dict(d2["budgets"]["asset_aliases"]))
    assert renv_map.alias(_dup_id) == _dup_alias
    print("legacy records: dry run 2 replays serving 1, dry run 1 replays raw "
          "asset ids, and neither invents anything")
else:                                                # pragma: no cover - no corpus
    print("  (skipped: the full corpus / dry-run trajectories are not on this box)")

print("FIX WAVE 2 TESTS PASSED")

print("DRY-RUN FIX WAVE TESTS PASSED")
