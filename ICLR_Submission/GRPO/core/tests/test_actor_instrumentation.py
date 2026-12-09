"""Instrumentation Amber asked for on 2026-09-11, in three parts:

  I1  the DIFFICULTY of a case rides the plan -> env_kwargs -> the slim record, beside the coverage
      that was already there, so "what the policy gets right" is readable per band without joining a
      pool file that is edited in place between runs (it was: d5091df rewrote it, 0fced14 renamed it).
  I2  `actor_metrics.success_clip_metrics`: positive-side PPO clipping restricted to the tokens of
      CORRECT-DIAGNOSIS trajectories. The global `pg_clipfrac` mixes both clip sides and every
      outcome; correct diagnoses were 507 of 3339 answer episodes in first32 v6b.
  I3  `actor_metrics.clip_metrics` + `ParamDeltaProbe`: the pre-clip gradient norm, the scale global
      clipping actually applied, and the real parameter delta -- not advantage_mean and a `grad_norm`
      whose side of the clip is not self-evident.

Plus the fork patches that carry I2/I3 (P24a-f, P25) and the env edit that sets `dx_correct`:
asserted as anchors here, applied and syntax-gated by patch_fork_extra.py against a real clone.

Path-agnostic: `python tests/test_actor_instrumentation.py`
"""
import json
import os
import sys
import tempfile
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration" / "env_package" / "sp_consult"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch                                                 # noqa: E402

import actor_metrics as am                                   # noqa: E402

FAILED: list[str] = []
TMP = Path(tempfile.mkdtemp())


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


# ---------------------------------------------------------------- I2
# four rows x four tokens. rows 0 and 2 ended in a correct diagnosis.
# ratio is built from (log_prob - old_log_prob) so the clip side is exact, not approximate.
old = torch.zeros(4, 4)
lp = torch.log(torch.tensor([
    [1.50, 1.00, 0.50, 1.00],     # row 0 (dx correct): tok0 over the ceiling, tok2 under the floor
    [1.50, 1.50, 1.00, 1.00],     # row 1 (wrong): two over the ceiling
    [1.05, 1.30, 1.00, 1.00],     # row 2 (dx correct): tok1 over the ceiling
    [0.50, 1.00, 1.00, 1.00],     # row 3 (wrong): under the floor
]))
adv = torch.tensor([
    [+1.0, +1.0, -1.0, 0.0],
    [+1.0, +1.0, +1.0, 0.0],
    [+1.0, +1.0, -1.0, 0.0],
    [-1.0, +1.0, +1.0, 0.0],
])
mask = torch.ones(4, 4)
mask[:, 3] = 0                                  # the padded column is never counted
dx = torch.tensor([1.0, 0.0, 1.0, 0.0])
HI, LO = 0.2, 0.2                               # clip at ratio > 1.2 and ratio < 0.8

m = am.success_clip_metrics(old, lp, adv, mask, clip_high=HI, clip_low=LO, row_select=dx)

# positive tokens: r0 t0,t1 | r1 t0,t1,t2 | r2 t0,t1 | r3 t1,t2  = 9
check("I2 positive-token count", m["actor/tok_pos"] == 9, m["actor/tok_pos"])
# positive AND clipped high: r0 t0 (1.5) | r1 t0,t1 (1.5) | r2 t1 (1.3) = 4
check("I2 positive clipped count", m["actor/tok_clip_pos"] == 4, m["actor/tok_clip_pos"])
check("I2 global positive clipfrac", abs(m["actor/clipfrac_pos"] - 4 / 9) < 1e-6, m["actor/clipfrac_pos"])
# restricted to the correct-diagnosis rows: positive = r0 t0,t1 + r2 t0,t1 = 4, clipped = r0 t0, r2 t1 = 2
check("I2 dx positive-token count", m["actor/tok_pos_dx"] == 4, m["actor/tok_pos_dx"])
check("I2 dx clipped count", m["actor/tok_clip_pos_dx"] == 2, m["actor/tok_clip_pos_dx"])
check("I2 dx positive clipfrac", abs(m["actor/clipfrac_pos_dx"] - 0.5) < 1e-6, m["actor/clipfrac_pos_dx"])
# the headline: the dx rows are MORE saturated than the batch average, which is the whole point of
# measuring them apart -- a global number would have said 44%
check("I2 dx clipping differs from the global number",
      m["actor/clipfrac_pos_dx"] != m["actor/clipfrac_pos"])
# negative side: r0 t2 (adv<0, ratio 0.5 < 0.8) and r3 t0 = 2 of 3 negative tokens
check("I2 negative clipfrac", abs(m["actor/clipfrac_neg"] - 2 / 3) < 1e-6, m["actor/clipfrac_neg"])
check("I2 token totals exclude the mask", m["actor/tok_total"] == 12, m["actor/tok_total"])
check("I2 dx token share", abs(m["actor/dx_token_share"] - 0.5) < 1e-6, m["actor/dx_token_share"])
check("I2 mean ratio over dx positive tokens",
      abs(m["actor/ratio_mean_dx_pos"] - (1.5 + 1.0 + 1.05 + 1.30) / 4) < 1e-5,
      m["actor/ratio_mean_dx_pos"])

# counts must let a step-level fraction be rebuilt by summing, never by averaging fractions
a = am.success_clip_metrics(old[:2], lp[:2], adv[:2], mask[:2], HI, LO, dx[:2])
b = am.success_clip_metrics(old[2:], lp[2:], adv[2:], mask[2:], HI, LO, dx[2:])
tot = ((a["actor/tok_clip_pos_dx"] + b["actor/tok_clip_pos_dx"])
       / (a["actor/tok_pos_dx"] + b["actor/tok_pos_dx"]))
check("I2 counts recombine across micro-batches", abs(tot - m["actor/clipfrac_pos_dx"]) < 1e-9,
      f"{tot} vs {m['actor/clipfrac_pos_dx']}")
check("I2 a micro-batch with no dx rows reports zero denominator",
      am.success_clip_metrics(old[1:2], lp[1:2], adv[1:2], mask[1:2], HI, LO,
                              torch.zeros(1))["actor/tok_pos_dx"] == 0)
check("I2 without row_select only the global keys are emitted",
      "actor/clipfrac_pos_dx" not in am.success_clip_metrics(old, lp, adv, mask, HI, LO))
check("I2 nothing was mutated", torch.equal(mask[:, 3], torch.zeros(4)) and float(adv[0, 0]) == 1.0)

# ---------------------------------------------------------------- I3 clipping
c = am.clip_metrics(torch.tensor(2.0), 1.0)
check("I3 pre-clip norm kept", c["actor/grad_norm_preclip"] == 2.0, c)
check("I3 applied scale", c["actor/grad_clip_scale"] == 0.5, c)
check("I3 post-clip norm", c["actor/grad_norm_postclip"] == 1.0, c)
check("I3 clipped flag", c["actor/grad_clipped"] == 1.0, c)
c = am.clip_metrics(0.4, 1.0)
check("I3 an unclipped step scales by 1", c["actor/grad_clip_scale"] == 1.0 and c["actor/grad_clipped"] == 0.0, c)
check("I3 post-clip == pre-clip when unclipped", c["actor/grad_norm_postclip"] == 0.4, c)
check("I3 a zero gradient does not divide by zero", am.clip_metrics(0.0, 1.0)["actor/grad_clip_scale"] == 1.0)

# ---------------------------------------------------------------- I3 parameter delta
torch.manual_seed(0)
p1 = torch.nn.Parameter(torch.ones(100))
p2 = torch.nn.Parameter(torch.ones(50) * 2)
probe = am.ParamDeltaProbe([p1, p2], max_elems=1 << 20)
probe.snapshot()
with torch.no_grad():                 # an update of exactly 0.1 on 4 elements -> ||d|| = 0.2
    p1[0] += 0.1
    p1[1] -= 0.1
    p2[0] += 0.1
    p2[1] += 0.1
d = probe.delta()
check("I3 update norm is the real parameter delta", abs(d["actor/update_norm"] - 0.2) < 1e-5, d)
check("I3 param norm", abs(d["actor/param_norm"] - float(torch.cat([p1.detach(), p2.detach()]).norm())) < 1e-3, d)
check("I3 update ratio", abs(d["actor/update_ratio"] - d["actor/update_norm"] / d["actor/param_norm"]) < 1e-9)
check("I3 probe covers every sampled element", d["actor/update_probe_elems"] == 150, d)
probe.snapshot()
check("I3 a step that changes nothing reports 0", probe.delta()["actor/update_norm"] == 0.0)
small = am.ParamDeltaProbe([p1, p2], max_elems=60)
check("I3 the sample is bounded by max_elems", small.n_elems == 60, small.n_elems)
probe2 = am.ParamDeltaProbe([p1, p2], max_elems=1 << 20)
check("I3 delta() before snapshot() is empty, never wrong", probe2.delta() == {})

# ---------------------------------------------------------------- I1 difficulty plumbing
cur = (LH / "curriculum.py").read_text(encoding="utf-8")
check("I1 the pool's difficulty enters the curriculum task",
      '"difficulty": str(row.get("difficulty") or "")' in cur)
check("I1 and rides the plan row's env_kwargs",
      'kw["difficulty"] = t.get("difficulty", "")' in cur)
envs = (LH / "verl_integration/env_package/sp_consult/envs.py").read_text(encoding="utf-8")
check("I1 the env stamps it on every record of the episode",
      '"difficulty": str(kw.get("difficulty") or "")' in envs)
check("I2 the env sets dx_correct on the terminal turn only",
      'dx_correct=bool(_dx_ok)' in envs and 'str(_mt.get("outcome") or "") == "final_diagnosis"' in envs)
check("I2 dx_correct is NOT `won` (a caught mismatch and a correct abstention also win)",
      'out_info.update(won=bool(info["won"]),\n                                dx_correct=bool(_dx_ok),' in envs)

# the fork patches that carry I2/I3 into the trainer
px = (LH / "verl_integration/patch_fork_extra.py").read_text(encoding="utf-8")
for name, needle in (
        ("P24a rollout collects dx_correct", "batch.non_tensor_batch['dx_correct'] = np.array("),
        ("P24b trainer broadcasts it over traj_uid", "_won = set(_dxt[np.asarray(_dxc, dtype=bool)].tolist())"),
        ("P24c dp_actor imports actor_metrics", "from agent_system.environments.env_package.sp_consult import actor_metrics as _sp_am"),
        ("P24d dx_correct reaches the micro-batch", 'select_keys.append("dx_correct")'),
        ("P24e the policy loop measures it", "_sp_am.success_clip_metrics("),
        ("P24f the metrics are merged", "data.update(_sp_extra)"),
        ("P25 the optimizer step is accounted", "_sp_am.clip_metrics(grad_norm, self.config.grad_clip)"),
        ("P25 the parameter delta is measured", "self._sp_probe.snapshot()"),
        ("P25 a skipped non-finite step is recorded", "actor/step_skipped_nonfinite")):
    check(name, needle in px)
check("P24/P25 registered in EDITS",
      all(f'Edit("{n}' in px for n in ("P24a", "P24b", "P24c", "P24d", "P24e", "P24f/P25", "P25")))
check("the instrumentation can never stop a run (every call site guarded)",
      px.count("except Exception as _e:") >= 4 and "_sp_am = None" in px)

print("\nFAILED:", FAILED if FAILED else "none")
sys.exit(1 if FAILED else 0)
