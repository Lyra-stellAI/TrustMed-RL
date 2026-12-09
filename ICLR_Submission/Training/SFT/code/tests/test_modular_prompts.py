"""Conditional prompt-module gating tests (state-deterministic for GIGPO)."""
import sys
sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m

rows = m.load_profiles(m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl"))
cfg = m.Config(profiles=m.Path("x"), out=m.Path("x"))
cfg_s = m.Config(profiles=m.Path("x"), out=m.Path("x"), search_url="http://x")
ep = m.parse_profile(rows[0], cfg)
deck = m.new_deck(ep)

hp = m.render_history_prompt(cfg, ep, deck, [], 0)
assert "Laboratory/Hematology" not in hp, "test menus must not appear in history"
assert "vital signs, general, skin" not in hp
assert "begin the diagnostic workup" in hp

wp0 = m.render_workup_prompt(cfg, ep, deck, [], 20)
assert "INTEGRITY" not in wp0 and "<action>search" not in wp0
assert "Laboratory/Hematology" in wp0            # menus live here

wpi = m.render_workup_prompt(cfg_s, ep, deck, [], 19, searches_done=0, images_pending=2)
assert "INTEGRITY CHECK" in wpi and "received 2 image(s)" in wpi
assert "concept groups joined by AND" in wpi     # full protocol before first search

wp1 = m.render_workup_prompt(cfg_s, ep, deck, [], 18, searches_done=1, images_pending=0)
assert "concept groups joined by AND" not in wp1 and "2 search(es) left" in wp1
assert "INTEGRITY" not in wp1

wp3 = m.render_workup_prompt(cfg_s, ep, deck, [], 17, searches_done=3, images_pending=0)
assert "<action>search" not in wp3               # budget exhausted

print("history words:", len(hp.split()), "| workup base:", len(wp0.split()),
      "| +integrity+search:", len(wpi.split()), "| post-first-search:", len(wp1.split()))

# --- v6 search contract: pv3 asks questions, v<=2 writes boolean queries -----
# The pv3 policy writes ONE natural clinical question and the server rewrites
# it per backend; v<=2 is the frozen boolean-query A/B arm and must not move.
BOOLEAN = "a PubMed boolean query"
cfg2s = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2,
                 search_url="http://x")
# floor-era pin: this file's thin-history prompt asserts were written against
# min_asks=3 (default dropped to 0 on 2026-08-17; mechanism retained)
cfg3s = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                 min_asks=3, search_url="http://x")
ep3 = m.parse_profile(rows[0], cfg3s)
env3 = m.Env(cfg3s, ep3)

w3 = m.render_workup_prompt(cfg3s, ep3, deck, [], 20, searches_done=0, env=env3)
assert "one fundamental clinical question, in plain English" in w3
assert "Write no database syntax" in w3
assert "never repeat or rephrase a question you already asked" in w3
assert "name NO disease" in w3 and "one distinct candidate diagnosis each" in w3
assert "at most 3 searches per case" in w3
assert BOOLEAN not in w3 and "concept groups joined by AND" not in w3

# the turn-2+ reminder switches contract with it (no boolean line mid-episode)
w3b = m.render_workup_prompt(cfg3s, ep3, deck, [], 19, searches_done=1, env=env3)
assert BOOLEAN not in w3b and "2 search(es) left" in w3b
assert "one fundamental clinical question" in w3b
w3x = m.render_workup_prompt(cfg3s, ep3, deck, [], 18, searches_done=3, env=env3)
assert "<action>search" not in w3x                      # budget still a ceiling

# v<=2 keeps the frozen boolean text, first turn and after
ep2 = m.parse_profile(rows[0], cfg2s)
w2 = m.render_workup_prompt(cfg2s, ep2, deck, [], 20, searches_done=0)
assert BOOLEAN in w2 and "concept groups joined by AND" in w2
assert "plain English" not in w2
assert BOOLEAN in m.render_workup_prompt(cfg2s, ep2, deck, [], 19, searches_done=1)
assert m.search_module(cfg2s, 0) == m.SEARCH_LINE
assert m.search_module(cfg3s, 0) == m.SEARCH_LINE_V6

# --- one module per PROFILE, and prompts_v3 is the shim over all three ------
# prompts_eval.py  contract 1-2 (byte-frozen) + the shared scaffolding
# prompts_sft.py   contract 3 — the SFT collection profile (*_C3)
# prompts_rl.py    the RL rollout profile — today a 1:1 re-export of the SFT
#                  one, because the student must roll out on the prompts it was
#                  tuned on; a future divergence lives there and bumps the
#                  contract number rather than editing shared text
import prompts_v3 as p
import prompts_eval as pe
import prompts_rl as prl
import prompts_sft as ps

C3_NAMES = tuple(n for n in vars(ps) if n.endswith("_C3")) + (
    "SINGLE_DX_ERR", "SINGLE_DX_ERR_NO_DEFER")
assert len(C3_NAMES) >= 15, C3_NAMES
for name in C3_NAMES:
    # THE DISTRIBUTION-MATCH INVARIANT: rl IS sft, object for object. The day
    # this fails, RL diverged — which is allowed, but only with a new
    # prompt_contract and a renderer branch, never as a quiet edit.
    assert getattr(prl, name) is getattr(ps, name), name
    # ...and the shim serves the DEFINITION site, so that divergence cannot
    # swap the text under SFT collection by accident
    assert getattr(p, name) is getattr(ps, name), name
    assert not hasattr(pe, name), name          # never in the frozen profile
for name in ("HISTORY_MENU_V3", "DEFER_LINE_V3", "FINAL_DX_LINE",
             "GATE_TEMPLATE", "PATIENT_PROMPT", "WORKUP_RULES_FULL"):
    assert getattr(p, name) is getattr(pe, name), name
    assert not hasattr(ps, name), name          # sft owns *_C3 and nothing else
# the shim is a shim and the RL profile is a re-export: neither may DEFINE any
# text of its own, or "which file do I edit" has three answers again. Checked
# on the SOURCE — their namespaces are full of re-exported strings by design.
import ast                                                        # noqa: E402

for mod in (p, prl):
    tree = ast.parse(m.Path(mod.__file__).read_text(encoding="utf-8"))
    assert not [n for n in tree.body if isinstance(n, (ast.Assign,
                                                       ast.AnnAssign))], \
        f"{mod.__name__} defines a constant; prompts belong in a profile module"

for name in ("HISTORY_TEMPLATE", "HISTORY_ASK_LINE", "HISTORY_MENU_V3",
             "DEFER_LINE_V3", "_DEFER_SLOT_PHRASES", "DEFER_PREFIXES",
             "DEFER_SLOT_ERR", "WORKUP_RULES_FULL", "WORKUP_RULES_BRIEF",
             "WORKUP_TEMPLATE_V3", "WORKUP_MENU", "GATE_TEMPLATE",
             "INTEGRITY_MODULE", "INTEGRITY_LINE_V3", "SEARCH_BRIEF",
             "SEARCH_LINE_V6", "SEARCH_BRIEF_V6", "PATIENT_PROMPT",
             # prompt contract 3 (the SFT collection profile) — same rule:
             # the text lives there, the renderer lives here
             "HISTORY_ASK_LINE_C3", "HISTORY_MENU_C3", "FINAL_DX_LINE_C3",
             "FINAL_DX_NOTE_HISTORY_C3",
             "BEGIN_WORKUP_LINE_C3", "DEFER_LINE_C3", "_DEFER_SLOT_PHRASES_C3",
             "BRACKET_NOTE_C3", "DEFER_GUIDANCE_C3", "WORKUP_MENU_C3",
             "GATED_DX_MIN_ASKS_C3", "GATED_BEGIN_WORKUP_MIN_ASKS_C3",
             "GATED_DX_MIN_WORKUP_C3",
             "SINGLE_DX_ERR", "SINGLE_DX_ERR_NO_DEFER", "DEFER_SLOT_ERR_C3",
             "ABSTENTION_PHASE_ERR", "ABSTENTION_SPELLING_ERR"):
    # imported, never re-declared: an edit in the profile module must be THE
    # edit — sp_consult keeps resolving these through the shim
    assert getattr(m, name) is getattr(p, name), name
for name in ("HISTORY_MENU", "DEFER_LINE", "WORKUP_TEMPLATE", "SEARCH_LINE",
             "MISMATCH_DEFER", "MISMATCH_NOTE"):
    # the frozen v<=2 A/B baseline stays in sp_consult.py, out of edit range
    assert hasattr(m, name) and not hasattr(p, name), name
assert m.WORKUP_RULES_FULL in m.WORKUP_TEMPLATE     # v<=2 still embeds the rules
# ...which is why the pv3-only integrity line is appended by the RENDERER: had
# it been concatenated into WORKUP_RULES_FULL it would have moved v<=2 too
assert m.INTEGRITY_LINE_V3 not in m.WORKUP_TEMPLATE
assert m.INTEGRITY_LINE_V3 in m.render_workup_prompt(cfg3s, ep3, deck, [], 20,
                                                     searches_done=0, env=env3)
assert m.INTEGRITY_LINE_V3 not in w2

# --- gate-aware menus: the module that is conditional on the FLOORS ---------
# A menu never advertises an action Env.validate will reject, so a blocked
# terminal is replaced by a plain sentence naming the way out. pv<=2 never sees
# it: the sha1s below are the frozen arm's menus as they stood before the
# change, and they are asserted here — where prompt-module gating lives —
# rather than as a .format() mirror that any later template edit would silently
# rewrite along with the thing it is meant to freeze.
import hashlib                                                     # noqa: E402

cfg2p = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2)
cfg2d = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2,
                 allow_defer=True)
cfg2ds = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2,
                  allow_defer=True, search_url="http://x")
for want, got in {
    "c7e8214eb0e9535fb0ae21024325fb4ace616654": m.history_menu(cfg, "patient"),
    "46f1801fbe4609a7be7e717d429c57e18afd5b8c": m.history_menu(cfg2d, "patient"),
    "e37a49bcddf7b4c7b2be79c282f6dee985bbf272": m.workup_menu(cfg2p),
    "5aea020e8a8b13a7714c04f0e9cfcd5142aa2a67": m.workup_menu(cfg2d),
    "f7d3b60e8a81d68a0686ba8009b70b712b94a57e": m.workup_menu(cfg2ds, 0),
    "f0081b2c012357fa3b8f41a55b32ec17d17f54ec": m.workup_menu(cfg2ds, 1),
}.items():
    assert hashlib.sha1(got.encode()).hexdigest() == want, got[:200]

# pv3, the thin-history floor: the two terminal lines are sentences until the
# floor is met, then they are actions again — and nothing else in the menu moves
gated = m.render_history_prompt(cfg3s, ep3, deck, [], 0)
open_ = m.render_history_prompt(cfg3s, ep3, deck, [], cfg3s.min_asks)
assert "<action>final_diagnosis:" not in gated and "<action>begin_workup" not in gated
assert "final_diagnosis becomes available after at least 3 question(s)" in gated
assert "begin_workup becomes available after at least 3 question(s)." in gated
assert "<action>final_diagnosis:" in open_ and "<action>begin_workup" in open_
assert "becomes available" not in open_
assert "<action>ask:" in gated                  # the ask line is not gated
assert m.DEFER_LINE_V3 not in gated             # (allow_defer off in cfg3s)

# --- contract 3: the same gating machinery, a different set of lines ---------
# The state machine is the contract; the wording is the revision. Selection is
# by cfg.prompt_contract and by nothing else, so a pv3 run at the default
# revision must render exactly what it rendered before this feature existed.
import dataclasses                                                 # noqa: E402

cfg_c3 = dataclasses.replace(cfg3s, prompt_contract=3)
g3 = m.render_history_prompt(cfg_c3, ep3, deck, [], 0)
o3 = m.render_history_prompt(cfg_c3, ep3, deck, [], cfg_c3.min_asks)
assert "<action>final_diagnosis:" not in g3 and "<action>begin_workup" not in g3
assert "final_diagnosis becomes admissible after at least 3 question(s)" in g3
assert "begin_workup becomes admissible after at least 3 question(s)." in g3
assert "<action>final_diagnosis:" in o3 and "<action>begin_workup" in o3
assert "becomes admissible" not in o3
assert "<action>ask:" in g3                     # the ask line is not gated here
# the early-stop note rides with the ACTION, never with a gated pointer
assert p.FINAL_DX_NOTE_HISTORY_C3 in o3 and p.FINAL_DX_NOTE_HISTORY_C3 not in g3
# the bracket rule and the abstention guidance travel with the abstentions, so
# they are WORKUP-only under contract 3 — the history phase has no evidence to
# judge and no abstention to offer
for hist in (g3, o3):
    assert p.BRACKET_NOTE_C3 not in hist and "abstention" not in hist
assert p.BRACKET_NOTE_C3 not in gated           # ...and on no earlier menu
# the workup menu keeps the ORDERABLE half byte-identical: only the terminal,
# the abstentions and the trailer are contract-3 text
w3c = m.render_workup_prompt(cfg_c3, ep3, deck, [], 20, searches_done=0,
                             env=m.Env(cfg_c3, ep3))
assert "Laboratory/Hematology" in w3c and "one fundamental clinical question" in w3c
assert p.FINAL_DX_LINE_C3 in w3c and m.FINAL_DX_LINE not in w3c
assert p.BRACKET_NOTE_C3 in w3c                 # ...here, with the slots
assert m.INTEGRITY_LINE_V3 in w3c               # the pv3 hint is unaffected
# the early-stop note is history-only: "without further examination" is not a
# thing to say to a doctor already in the workup
assert p.FINAL_DX_NOTE_HISTORY_C3 not in w3c

print("MODULAR PROMPT TESTS PASSED")
