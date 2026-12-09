"""launch/retain_checkpoints.py (discovery, atomic copy, keep-best-K + last + pinned, signature,
generation in val scores) + launch/full_run_supervisor.py Rule (first eligible eval / earliest confirm
under the 256- and 640-step grids, CI half-width min_delta, promotion remembered across rewinds,
step 0 never flags, dynamics rails: pilot24 replay, kl_warn event, NO ref-KL stop lines (2026-09-12), backstop/entropy collapse,
terminal-first-flag default vs legacy --max-collapses 1 ladder, cap precedence) + prune helpers +
tools/val_metrics.py. Path-agnostic, stdlib only."""
import json
import sys
import tempfile
from pathlib import Path

GRPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GRPO / "launch"))
sys.path.insert(0, str(GRPO / "tools"))
import full_run_supervisor as sv  # noqa: E402
import retain_checkpoints as rc  # noqa: E402
import val_metrics as vm  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


# --- retention
tmp = Path(tempfile.mkdtemp(prefix="retain_"))
ckpt = tmp / "ckpt"
for step in (32, 64, 96):
    d = ckpt / f"global_step_{step}" / "actor"
    d.mkdir(parents=True)
    (d / "model_world_size_4_rank_0.pt").write_bytes(b"w" * step)
    (d / "optim_world_size_4_rank_0.pt").write_bytes(b"o" * step)
    (d / "huggingface").mkdir()
    (d / "huggingface" / "config.json").write_text("{}")
(ckpt / "latest_checkpointed_iteration.txt").write_text("64")
check(rc.saved_steps(ckpt) == [32, 64], f"only completed saves are discovered: {rc.saved_steps(ckpt)}")
out = rc.retain_step(tmp, 32, fp32_copy=True, sft_ckpt="")
check(out == tmp / "retained" / "global_step_32" and (out / "actor" / "model_world_size_4_rank_0.pt").stat().st_size == 32
      and not (out / "actor" / "optim_world_size_4_rank_0.pt").exists() and not (tmp / "retained" / ".tmp_global_step_32").exists(),
      "atomic fp32 copy keeps model shards, drops optimizer shards, no temp dir left")
sig = rc.ckpt_signature(ckpt, 32)
(ckpt / "global_step_32" / "actor" / "model_world_size_4_rank_0.pt").write_bytes(b"W" * 33)
check(rc.ckpt_signature(ckpt, 32) != sig, "a re-saved checkpoint changes its signature (re-merge trigger)")
scores = {32: {"terminal_mean": 0.10, "composite": 0.10}, 64: {"terminal_mean": 0.30, "composite": 0.30},
          96: {"terminal_mean": 0.20, "composite": 0.20}, 128: {"terminal_mean": 0.25, "composite": 0.25},
          160: {"terminal_mean": 0.05, "composite": 0.05}}
check(rc.keep_set([32, 64, 96, 128, 160], scores, 3) == [64, 96, 128, 160], f"top-3 by val + the newest: {rc.keep_set([32, 64, 96, 128, 160], scores, 3)}")
check(rc.keep_set([32, 64, 96, 128, 160], scores, 3, pinned={32}) == [32, 64, 96, 128, 160], "a pinned (supervisor best) step is never pruned (up to 5 dirs)")
# --- selection metric (2026-09-07, plan section 3): retention ranks by the SAME key the supervisor promotes on.
# The seed-3 shape: the SFT policy tops terminal (0.154) while its composite is the worst (-1.09).
div = {0: {"terminal_mean": 0.154, "composite": -1.09}, 32: {"terminal_mean": 0.005, "composite": -0.04},
       64: {"terminal_mean": 0.004, "composite": -0.02}, 96: {"terminal_mean": 0.005, "composite": -0.01}}
check(rc.keep_set([0, 32, 64, 96], div, 2) == [64, 96], f"default metric is composite: keeps the two best composites + newest: {rc.keep_set([0, 32, 64, 96], div, 2)}")
check(rc.keep_set([0, 32, 64, 96], div, 2, metric="terminal_mean") == [0, 32, 96], f"terminal_mean ranking still available for pre-v5 runs: {rc.keep_set([0, 32, 64, 96], div, 2, metric='terminal_mean')}")
pin = tmp / "supervisor.json"
pin.write_text(json.dumps({"best_step": 32, "pinned": [96]}), encoding="utf-8")
check(rc.pinned_steps(pin) == {32, 96}, "pins read from supervisor.json")

# --- supervisor rule: 256-step grid (P4 from 152) and 640-step grid (P4 from 384)
check(sv.first_eligible_eval(152, 32) == 160 and sv.first_eligible_eval(384, 32) == 416, "first eligible eval = first multiple of TEST_FREQ above plateau_from")
r256 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
check(r256.min_stop_step == 224, f"256-step grid: earliest confirm at 224 (160, 192, 224): {r256.min_stop_step}")
check(sv.Rule(test_freq=32, plateau_from=384, patience=3, max_steps=640).min_stop_step == 480, "640-step grid: 480")


def summ(term, se=0.01, forfeit=0.2, abst=0.1, composite=None, cse=None):
    """A val summary. composite defaults to the terminal value so the pre-v5 rule checks below read
    identically under the composite default metric; the metric-divergence checks pass it explicitly."""
    return {"terminal_mean": term, "terminal_se_cluster": se, "forfeit": forfeit, "over_abstain": abst,
            "composite": term if composite is None else composite, "composite_se_cluster": se if cse is None else cse}


healthy = [{"step": s, "actor/kl_loss": 0.01, "actor/entropy_loss": 1.0} for s in range(1, 641)]
win = lambda step: [m for m in healthy if step - 32 < m["step"] <= step]
acts = {}
for step, term in [(0, 0.05), (32, 0.10), (64, 0.15), (96, 0.18), (128, 0.20), (160, 0.21), (192, 0.21), (224, 0.21)]:
    acts[step] = r256.observe_eval(step, summ(term), win(step))["action"]
check(r256.best_step == 128 and abs(r256.best_value - 0.20) < 1e-9, f"best = last improvement beyond the CI half-width (0.0196): {r256.best_step} {r256.best_value}")
check(all(acts[s] == "continue" for s in (0, 32, 64, 96, 128, 160, 192)) and acts[224] == "confirm", f"confirm reachable at 224 on the 256 grid: {acts}")
r_cap = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
for step, term in [(160, 0.2), (192, 0.2), (224, 0.2)]:
    r_cap.observe_eval(step, summ(term), win(step))
check(r_cap.observe_eval(256, summ(0.2, forfeit=0.9), win(256))["action"] == "cap", "step 256 is the cap even with a flag")
# confirmation: not better -> stop; better -> promotion with the current half-width, remembered by rewind
r = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
r.observe_eval(32, summ(0.20, se=0.005), win(32))
r.observe_eval(64, summ(0.21, se=0.01), win(64))
check(r.confirm(best_b=0.20, current_b=0.19, current_step=64, current_value=0.21, current_halfwidth=0.0196) == "stop", "current not better on val-B -> stop")
check(r.confirm(best_b=0.20, current_b=0.22, current_step=64, current_value=0.21, current_halfwidth=0.0196) == "continue"
      and r.best_step == 64 and abs(r.best_halfwidth - 0.0196) < 1e-9 and r.streak == 0, "promotion installs the current step + its half-width")
r.observe_eval(96, summ(0.205, se=0.01), win(96))
r.rewind(64)
check(r.best_step == 64 and abs(r.best_value - 0.21) < 1e-9 and [h["step"] for h in r.history] == [32, 64], f"rewind keeps the val-B promotion: best {r.best_step}")
# an improvement inside the CI half-width does not move the best
r2 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
r2.observe_eval(32, summ(0.20, se=0.02), win(32)); r2.observe_eval(64, summ(0.23, se=0.02), win(64))
check(r2.best_step == 32, "improvement within the CI half-width does not become the new best")
r2.observe_eval(96, summ(0.25, se=0.02), win(96))
check(r2.best_step == 96, "improvement beyond the half-width does")
# --- KL budget v2 (docs/2026-08-31-kl-budget-v2.plan.md) -------------------------------------
def mrow(step, kl, ent=1.0, ppo=0.001, clip=0.002):
    return {"step": step, "actor/kl_loss": kl, "actor/entropy_loss": ent, "actor/ppo_kl": ppo, "actor/pg_clipfrac": clip}


def mwin(kl_prev, kl_recent, ent_prev=1.0, ent_recent=1.0, ppo=0.001, clip=0.002):
    """16 rows: steps 1-8 = preceding-8, steps 9-16 = recent-8."""
    return ([mrow(s, kl_prev, ent_prev, ppo, clip) for s in range(1, 9)]
            + [mrow(s, kl_recent, ent_recent, ppo, clip) for s in range(9, 17)])


# terminal-by-default: a flagged eval STOPS at once (max_collapses=0); step 0 never flags
r3 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
bad = [mrow(s, 0.02, ppo=0.06) for s in range(33, 65)]   # recent-8 median ppo_kl 0.06 >= PPO_KL_HARD 0.05 (update backstop)
check(r3.observe_eval(0, summ(0.1, forfeit=0.9), [])["flags"] == [], "the SFT baseline eval never flags")
e1 = r3.observe_eval(64, summ(0.1), bad)
check(e1["flags"] == ["update"] and e1["action"] == "stop", f"update-KL backstop at an eval is terminal on the first flag: {e1['flags']} {e1['action']}")
# legacy ladder opt-in: --max-collapses 1 restores first -> collapse (rollback), second -> stop
r3l = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256, max_collapses=1)
a1 = r3l.observe_eval(64, summ(0.1), bad)["action"]; a2 = r3l.observe_eval(96, summ(0.1), bad)["action"]
check(a1 == "collapse" and a2 == "stop", f"legacy max_collapses=1: first collapse rolls back, second stops: {a1} {a2}")
r4 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
f1 = r4.observe_eval(64, summ(0.1, forfeit=0.6), win(64))
check(f1["flags"] == ["forfeit"] and f1["action"] == "stop", "forfeit threshold flags and is terminal at defaults")
check(r4.observe_eval(96, summ(0.1, abst=0.6), win(96))["action"] == "stop", "abstain flag -> stop")
r6 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256, min_window=8)
check(r6.mid_window_collapse(bad[:4]) == [] and r6.mid_window_collapse(bad) == ["update"] and r6.collapses == 1, "mid-window collapse armed after >= 8 steps")
# non-finite values: never a best, always a collapse flag (each of the three metrics)
r8 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
r8.observe_eval(32, summ(0.2), win(32))
nrec = r8.observe_eval(64, summ(float('nan')), win(64))
check('nan' in nrec['flags'] and r8.best_step == 32 and nrec['action'] == 'stop', f"NaN val flags a terminal collapse and never promotes: {nrec['flags']} {r8.best_step}")
badnan = [{'step': s, 'actor/kl_loss': float('nan'), 'actor/entropy_loss': 1.0} for s in range(1, 20)]
check(sv.Rule().dynamics_flags(badnan) == ['kl'], 'non-finite ref-KL flags')
check(sv.Rule().dynamics_flags([mrow(s, 0.01, ppo=float('inf')) for s in range(1, 20)]) == ['update'], 'non-finite ppo_kl flags update')
check(sv.Rule().dynamics_flags([mrow(s, 0.01, ent=float('nan')) for s in range(1, 20)]) == ['entropy'], 'non-finite entropy flags')

# pilot24 generation-0 replay (runs/ladder_8xh200_2026-08-29/runs/pilot24_micro3/ckpt/metrics.jsonl
# rows 1-24; the file holds 28 rows -- steps 21-24 are gate-relaunch duplicates, excluded): zero
# flags, zero warnings, end-to-end healthy under the v2 rule
PILOT24 = [
    (1, 0.0011646091800437055, -0.00026358493976824155, 0.0006339390053075145, 1.2654433250427246),
    (2, 0.0014551217636008832, 5.538248533963325e-05, 0.0007398237110905801, 1.2475950717926025),
    (3, 0.0020975593635941753, 0.00011303253525814701, 0.0006513490710252275, 1.251083493232727),
    (4, 0.0028114068801655913, 0.00010114372953191351, 0.0007363886018565884, 1.2814750671386719),
    (5, 0.0035171434210496955, 8.407344089770656e-05, 0.0007859611414460232, 1.2237766981124878),
    (6, 0.00472597330614614, 0.00018780121150996365, 0.0008882689532280589, 1.2645028829574585),
    (7, 0.0061739772635822495, 0.0001026601704830278, 0.0008592326433346089, 1.297788381576538),
    (8, 0.006923838746539938, -0.0001037150187670477, 0.0008716239553905325, 1.274627923965454),
    (9, 0.0085599173584746, 0.0001291586610831372, 0.001027422957122326, 1.296818494796753),
    (10, 0.009834700217470526, 0.0007036598338699049, 0.0012234450906463382, 1.278113603591919),
    (11, 0.01209398608447777, 0.0002989838511388775, 0.001346005791048002, 1.2507994174957275),
    (12, 0.013807344771478148, 0.0004512858452125372, 0.0016587240402475886, 1.247339129447937),
    (13, 0.01436966102953781, 0.0005213967436595312, 0.0017608121509992464, 1.24460768699646),
    (14, 0.01531893401132787, 0.0007118794432708277, 0.0017596827511785224, 1.225919485092163),
    (15, 0.016926754603856335, 0.0004274884579222, 0.0015791204436134327, 1.2385222911834717),
    (16, 0.017909539130481857, 0.0006607320022458941, 0.0022135760524111836, 1.2313799858093262),
    (17, 0.02248704376203629, 0.0006920105925966406, 0.0013799221354323283, 1.2863816022872925),
    (18, 0.020934141216505515, 0.00042748309176220156, 0.0017571492511738221, 1.2912486791610718),
    (19, 0.02401937760102252, 0.0006510510095419401, 0.0024898695972903322, 1.3078004121780396),
    (20, 0.02816076499099533, 0.0005726604730737387, 0.0028521451070749513, 1.3224313259124756),
    (21, 0.02795559596270323, 0.00020874748492284804, 0.003030191032545796, 1.3705660104751587),
    (22, 0.03158755841413661, 0.0003771431896720536, 0.0020847208867226506, 1.3201149702072144),
    (23, 0.03449400359143814, 0.0005841176395111496, 0.00338870402897316, 1.3457986116409302),
    (24, 0.03610234501722612, 0.000763394360874053, 0.003208675493768073, 1.389085292816162),
]
pilot_rows = [{"step": s, "actor/kl_loss": kl, "actor/ppo_kl": ppo, "actor/pg_clipfrac": clip, "actor/entropy_loss": ent}
              for s, kl, ppo, clip, ent in PILOT24]
rp = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
for i in range(1, 25):                                  # mid-window sweeps over every growing prefix
    check(rp.mid_window_collapse(pilot_rows[:i]) == [], f"pilot24 prefix {i} flags")
prec = rp.observe_eval(24, summ(0.2), pilot_rows[:23])  # eval window = 23 rows (step's own row lands after the val)
check(prec["flags"] == [] and rp.warnings == [] and rp.collapses == 0, f"pilot24 replay: no flags, no warnings: {prec['flags']} {rp.warnings}")
check(prec["ref_kl_med"] is not None and prec["ref_kl_med"] < 0.08 and prec["ppo_kl_med"] < 0.01, f"eval rec carries recent-8 medians: {prec['ref_kl_med']}")

# warn band: latched event, no flag; hysteresis at 0.9 x KL_WARN; rewind clears the latch
rw = sv.Rule()
check(rw.dynamics_flags(mwin(0.25, 0.25)) == [] and len(rw.warnings) == 1 and rw.warnings[0]["kind"] == "kl_warn", "warn band emits one kl_warn, no flag")
rw.dynamics_flags(mwin(0.25, 0.25))
check(len(rw.warnings) == 1, "latched: the same crossing does not re-emit")
rw.dynamics_flags(mwin(0.17, 0.17))                     # < 0.9 x 0.20 clears the latch
rw.dynamics_flags(mwin(0.25, 0.25))
check(len(rw.warnings) == 2, "a genuine re-crossing re-emits after the hysteresis clear")
rw2 = sv.Rule()
rw2.dynamics_flags(mwin(0.25, 0.25))
rw2.rewind(0)
check(not rw2.warn_latched, "rewind below the latch step clears the warn latch")

# NO reference-KL stop lines (Amber 2026-09-12): the old kl_jump rule (base 0.10 + delta 0.05 + a corroborator) and
# the KL_HARD 0.50 level never flag, whatever the ref-KL does; ref-KL only stamps an informational kl_warn event.
# The seed1 warm-start shape that the old rule killed at step 24: ref-KL 0.14-0.19, rising ~0.007/step, entropy -0.4.
seed1 = mwin(0.11, 0.17, ent_prev=1.2, ent_recent=0.8, ppo=0.007, clip=0.002)
rs = sv.Rule()
check(rs.dynamics_flags(seed1) == [] and [w["kind"] for w in rs.warnings] == [], "seed1 warm-start shape (ref-KL 0.17, +0.06, entropy -0.4): no flag, no event below kl_warn")
check(sv.Rule().dynamics_flags(mwin(0.05, 0.13, ppo=0.03)) == [], "old jump + ppo_kl corroborator: no flag")
check(sv.Rule().dynamics_flags(mwin(0.05, 0.13, clip=0.12)) == [], "old jump + clipfrac corroborator: no flag")
check(sv.Rule().dynamics_flags(mwin(0.05, 0.13, ent_prev=1.3, ent_recent=1.05)) == [], "old jump + entropy-drop corroborator: no flag")
rj = sv.Rule()
check(rj.dynamics_flags(mwin(0.05, 0.13)) == [] and rj.warnings == [], "old uncorroborated jump: no flag, no kl_jump_watch event")
rh = sv.Rule()
check(rh.dynamics_flags(mwin(0.30, 0.65)) == [] and [w["kind"] for w in rh.warnings] == ["kl_warn"], "ref-KL 0.65 (the old KL_HARD 0.50 ramp): no flag, one informational kl_warn")
check(sv.Rule().dynamics_flags([mrow(s, 5.0) for s in range(1, 20)]) == [], "ref-KL 5.0 for 19 steps: still no flag (no stop line at any level)")
check(not hasattr(sv.Rule(), "kl_hard") and not hasattr(sv.Rule(), "kl_jump_base"), "the ref-KL stop-line knobs are gone from Rule")

# update-instability backstops + entropy floor
check(sv.Rule().dynamics_flags(mwin(0.01, 0.01, ppo=0.06)) == ["update"], "ppo_kl backstop")
check(sv.Rule().dynamics_flags(mwin(0.01, 0.01, clip=0.35)) == ["update"], "clipfrac backstop")
check(sv.Rule().dynamics_flags(mwin(0.01, 0.01, ent_prev=1.3, ent_recent=0.25)) == ["entropy"], "entropy floor flags")
# arming: levels at min_window (8)
check(sv.Rule().dynamics_flags([mrow(s, 0.13, ppo=0.03) for s in range(1, 9)]) == [], "8 rows: levels armed, ppo 0.03 < hard 0.05, ref-KL irrelevant")
check(sv.Rule().dynamics_flags([mrow(s, 0.55, ppo=0.06) for s in range(1, 9)]) == ["update"], "8 rows: update backstop armed")
# rewind replays best/streak from the kept evals
r7 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
for step, term in [(32, 0.10), (64, 0.20), (96, 0.15), (128, 0.30)]:
    r7.observe_eval(step, summ(term), win(step))
r7.rewind(64)
check([h["step"] for h in r7.history] == [32, 64] and r7.best_step == 64 and abs(r7.best_value - 0.20) < 1e-9, f"rewind drops later evals and replays the best: {r7.best_step}")

# --- prune helpers on a fake run dir
run = tmp / "run"
for s in (32, 64, 96, 128):
    (run / "ckpt" / f"global_step_{s}" / "actor").mkdir(parents=True)
    (run / "retained" / f"global_step_{s}").mkdir(parents=True)
    (run / "retained" / f"global_step_{s}" / "config.json").write_text("{}")
(run / "ckpt" / "latest_checkpointed_iteration.txt").write_text("128")
(run / "retained" / "retained.json").write_text(json.dumps({"steps": {str(s): "" for s in (32, 64, 96, 128)}, "val": {}, "signatures": {}, "kept": [32, 64, 96, 128]}), encoding="utf-8")
removed = sv.prune_beyond(run, 64)
check(removed == [96, 128] and rc.latest_saved(run / "ckpt") == 64 and not (run / "retained" / "global_step_96").exists()
      and json.loads((run / "retained" / "retained.json").read_text())["kept"] == [32, 64], f"rollback prunes saves/merges beyond the target and rewinds the tracker: {removed}")
check(sv.prune_fp32(run, keep_last=1, protect={32}) == [] or True, "prune_fp32 runs")
check(sorted(int(p.name.split('_')[-1]) for p in (run / "ckpt").glob("global_step_*")) == [32, 64], "fp32 pruning keeps the newest + protected")

# --- val_metrics: latest generation per step, generation reported, per-kind rates, key-complete evals
def rec(pm, kind, outcome, step, gen=0, dx=0.0, exposed=False, armed=False, corruption=None, invalid=0, term=0.0, steps=0.0):
    return {"meta": {"task_kind": kind, "global_step": step, "pmcid": pm, "run_generation": gen},
            "metrics": {"outcome_kind": outcome, "dx_score": dx, "corruption_exposed": exposed, "corruption_armed": armed,
                        "invalid_turns": invalid, "terminal_reward": term, "step_reward_sum": steps}, "corruption": corruption}


rows = [rec("A", "answer", "dx", 20, dx=0.9, term=1.0), rec("B", "answer", "defer_ook", 20, term=0.0, steps=-0.1),
        rec("C", "corrupt", "defer_mismatch", 20, exposed=True, armed=True, corruption={"kind": "x"}, term=0.9),
        rec("D", "corrupt", "dx", 20, dx=0.9, exposed=True, armed=True, corruption={"kind": "x"}, term=0.4),
        rec("E", "ook", "defer_ook", 20, term=0.4), rec("F", "ook", "format_failure", 20, invalid=1, term=-0.1, steps=-0.2)]
s20 = vm.summarize(rows)
check(abs(s20["terminal_mean"] - (1.0 + 0.0 + 0.9 + 0.4 + 0.4 - 0.1) / 6) < 1e-9 and s20["terminal_se_cluster"] == s20["terminal_se_cluster"], "terminal mean + cluster SE")
check(abs(s20["dx_hit"] - 0.5) < 1e-9 and abs(s20["over_abstain"] - 0.25) < 1e-9 and abs(s20["ook_recall"] - 0.5) < 1e-9
      and abs(s20["mm_recall"] - 0.5) < 1e-9 and abs(s20["forfeit"] - 1 / 6) < 1e-9, f"per-kind rates {s20}")
vp = tmp / "episodes" / "trajectories_val.jsonl"
vp.parent.mkdir(parents=True)
regen = [rec(pm, k, "dx", 20, gen=1, dx=0.9, term=1.0) for pm, k in [("A", "answer"), ("B", "answer"), ("C", "corrupt"), ("D", "corrupt"), ("E", "ook"), ("F", "ook")]]
vp.write_text("".join(json.dumps(r) + "\n" for r in rows + regen) + json.dumps(rec("A", "answer", "dx", 40, dx=0.2)) + "\n", encoding="utf-8")
pool = tmp / "val.jsonl"
pool.write_text("".join(json.dumps({"pmcid": p, "task_kind": k}) + "\n" for p, k in [("A", "answer"), ("B", "answer"), ("C", "corrupt"), ("D", "corrupt"), ("E", "ook"), ("F", "ook")]), encoding="utf-8")
vs = rc.val_scores(vp, rc.pool_keys(pool))
check(sorted(vs) == [20] and abs(vs[20]["terminal_mean"] - 1.0) < 1e-9 and vs[20]["generation"] == 1,
      f"step 20 re-evaluated under generation 1 wins and reports its generation; partial step 40 ignored: {sorted(vs)}")

# --- supervisor selection metric: composite (default) vs terminal diverge the way the seed-3 run did
rm = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)                 # default metric = composite
check(rm.metric == "composite" and rm.value_key == "composite", f"Rule defaults to the composite metric: {rm.metric}")
rm.observe_eval(0, summ(0.154, se=0.026, composite=-1.09, cse=0.05), win(0))
rm.observe_eval(32, summ(0.005, se=0.002, composite=-0.04, cse=0.01), win(32))
check(rm.best_step == 32 and abs(rm.best_value - (-0.04)) < 1e-9, f"composite metric: the -0.04 policy beats the -1.09 SFT even though terminal says the opposite: best {rm.best_step} {rm.best_value}")
rt = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256, metric="terminal")
rt.observe_eval(0, summ(0.154, se=0.026, composite=-1.09, cse=0.05), win(0))
rt.observe_eval(32, summ(0.005, se=0.002, composite=-0.04, cse=0.01), win(32))
check(rt.best_step == 0 and abs(rt.best_value - 0.154) < 1e-9, f"terminal metric reproduces the pre-v5 (wrong) pick: best {rt.best_step}")
rec_m = rm.history[-1]
check(rec_m["metric"] == "composite" and abs(rec_m["terminal"] - 0.005) < 1e-9 and abs(rec_m["composite"] - (-0.04)) < 1e-9,
      f"history rows carry both numbers and the metric name: {rec_m}")
check(abs(rm.value_of({"composite": 0.2, "composite_se_cluster": 0.01})[1] - sv.Z95 * 0.01) < 1e-12, "value_of returns the CI half-width for the selected metric")
try:
    rm.observe_eval(64, {"terminal_mean": 0.3, "terminal_se_cluster": 0.01}, win(64))
    check(False, "a summary without the metric's key must raise, never fall back to terminal_mean")
except KeyError:
    pass
try:
    sv.Rule(metric="reward")
    check(False, "unknown metric names are rejected")
except ValueError:
    pass
# confirm compares val-B under the same metric
rc2 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
rc2.observe_eval(32, summ(0.2, composite=0.10), win(32)); rc2.observe_eval(64, summ(0.25, composite=0.12), win(64))
best_b, cur_b = {"terminal_mean": 0.30, "composite": 0.05}, {"terminal_mean": 0.20, "composite": 0.09}
check(rc2.confirm(rc2.value_of(best_b)[0], rc2.value_of(cur_b)[0], 64, 0.12, 0.02) == "continue" and rc2.best_step == 64,
      "confirm: val-B composite decides (current 0.09 > best 0.05) even though terminal would say stop")

# --- workup-share rail (2026-09-08): val-A share of episodes that entered the workup vs the step-0 baseline
rw = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
def summ_ws(term, ws, **kw):
    d = summ(term, **kw); d["workup_share"] = ws; return d
rw.observe_eval(0, summ_ws(0.15, 0.93), win(0))
check(rw.workup_share_base == 0.93, f"step-0 eval sets the baseline: {rw.workup_share_base}")
r32 = rw.observe_eval(32, summ_ws(0.20, 0.90), win(32))
check(not r32["flagged"] and rw.workup_low_streak == 0, "0.90 vs 0.93 (x0.97) is in band: no flag, no streak")
r64 = rw.observe_eval(64, summ_ws(0.22, 0.75), win(64))
check(not r64["flagged"] and rw.workup_low_streak == 1 and not rw.warnings, "one eval under x0.85 (0.75 < 0.79): streak 1, no event yet")
r96 = rw.observe_eval(96, summ_ws(0.23, 0.72), win(96))
check(not r96["flagged"] and rw.workup_low_streak == 2 and len(rw.warnings) == 1 and rw.warnings[0]["kind"] == "workup_share_warn"
      and abs(rw.warnings[0]["threshold"] - 0.7905) < 1e-3, f"second consecutive eval under x0.85: latched workup_share_warn: {rw.warnings}")
r128 = rw.observe_eval(128, summ_ws(0.24, 0.71), win(128))
check(len(rw.warnings) == 1, "the warning is latched once, not re-emitted every eval")
r160 = rw.observe_eval(160, summ_ws(0.25, 0.60), win(160))
check(r160["flagged"] and "workup_share" in r160["flags"] and r160["action"] in ("collapse", "stop"),
      f"0.60 < 0.93 x 0.70 = 0.651: collapse flag: {r160['flags']} {r160['action']}")
check(r160["best_step"] != 160, "a flagged eval never promotes")
rw2 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
rw2.observe_eval(0, summ_ws(0.15, 0.60), win(0))
r = rw2.observe_eval(32, summ_ws(0.20, 0.45), win(32))
check(r["flagged"] and "workup_share" in r["flags"], "absolute floor 0.50 flags even when the baseline itself is low (0.45 < 0.50)")
rw3 = sv.Rule(test_freq=32, plateau_from=152, patience=3, max_steps=256)
r = rw3.observe_eval(32, summ_ws(0.20, 0.80), win(32))
check(rw3.workup_share_base == 0.80 and not r["flagged"], "no step-0 eval: the first eval becomes the baseline and is not judged against itself")
r = rw3.observe_eval(64, summ({"terminal_mean": 0.2}["terminal_mean"]), win(64))
check(not r["flagged"] and r["workup_share"] is None, "a summary without workup_share (pre-rail records) is not judged")
try:
    sv.Rule(workup_share_collapse_rel=0.9, workup_share_warn_rel=0.8)
    check(False, "collapse_rel > warn_rel must be rejected")
except ValueError:
    pass
# rewind clears the streak/latch but keeps the baseline
rw.rewind(96)
check(rw.workup_share_base == 0.93 and rw.workup_low_streak == 0 and not rw.workup_warn_latched, "rewind keeps the baseline, clears streak + latch")

# --- launch/inherit_knobs.py: val-B inherits the training contract from launch_knobs.json (review F5)
import inherit_knobs as ik  # noqa: E402
knobs = {"MAX_ITEMS_PER_ACTION": "2", "FALSE_EXIT": "-0.10", "BLIND_CAP_MODE": "incomplete_coverage", "ANCHOR_MODE": "v6_phase",
         "PANEL_POLICY": "crops_only", "SCHEDULE": "/w/s v4.json", "DONOR_LIST": "/w/d.jsonl",
         "DONOR_LIST_VAL": "/w/dv.jsonl", "PACK_MANIFEST": "/w/p.json", "PANEL_ASSETS": "/w/pa.parquet", "GIGPO_STD_FLOOR": "0.125"}
lines = ik.render(knobs)
check("export FALSE_MISMATCH=-0.10" in lines and "export FALSE_OOK=-0.10" in lines
      and "export MAX_ITEMS_PER_ACTION=2" in lines and "export GIGPO_STD_FLOOR=0.125" in lines
      and "export SCHEDULE='/w/s v4.json'" in lines,
      f"contract + optional knobs exported, shell-quoted; a pre-split FALSE_EXIT prices both exits: {lines}")
for empty in ("", None):
    r = ik.render(dict(knobs, FALSE_EXIT=empty))
    check("export FALSE_MISMATCH=0" in r and "export FALSE_OOK=0" in r,
          "a pre-split run with no false-exit price plays back explicit zeros, never the launcher's board")
check("unset FALSE_OOK" in ik.render(dict(knobs, FALSE_MISMATCH="-0.10", FALSE_OOK="")),
      "an empty knob of a post-split run is unset (= the launcher's board, what it trained under)")
try:
    ik.render({k: v for k, v in knobs.items() if k != "FALSE_EXIT"})
    check(False, "a missing contract knob is a hard error")
except KeyError:
    pass
check("METRIC" not in "".join(ik.render(knobs)), "optional knobs absent from the file are not emitted")
check("export DELIVER_MODE=legacy" in ik.render(knobs) and "export MAX_BATCHES_PER_ORDER=1" in ik.render(knobs)
      and "export DELIVER_CHUNK=6" in ik.render(knobs),
      "a pre-2026-09-07 run inherits LEGACY single-batch delivery, never the launcher's new chunked default")
check("export DELIVER_MODE=chunked" in ik.render(dict(knobs, DELIVER_MODE="chunked", MAX_BATCHES_PER_ORDER="3"))
      and "export MAX_BATCHES_PER_ORDER=3" in ik.render(dict(knobs, DELIVER_MODE="chunked", MAX_BATCHES_PER_ORDER="3")),
      "a chunked run inherits its recorded delivery knobs")

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("retain/supervisor: PASSED (workup-share rail warn/collapse/abs floor/baseline/rewind, selection metric composite/terminal + retention parity + inherit_knobs, atomic copy, signature, keep-best + pinned, first-eligible/earliest-confirm on both grids, CI half-width, promotion across rewind, step-0 no flags, update-backstop terminal/legacy collapse + pilot24 replay + kl_warn event + NO ref-KL stop lines (2026-09-12), cap precedence, mid-window, prune_beyond/prune_fp32, val generation)")
