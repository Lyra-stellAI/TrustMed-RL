"""Live per-step monitor for a GiGPO / GRPO run: behaviour + credit assignment, one block per
training step, printed as each step closes (its advantage ledger has landed), then polling.

    python launch/live_monitor.py --run-dir /workspace/runs/<tag> [--fork /workspace/verl-agent]
                                  [--interval 30] [--once] [--last 5]

Per step (train split):
  behaviour   episodes, asks/ep, workup turns/ep, gate turns/ep, forfeits/ep, forfeit rows, share of
              episodes that entered the workup, outcome mix, abstention rate on ook tasks (correct) and
              on non-ook tasks (false exit), mismatch catch rate on corrupt tasks and false-mismatch
              rate on clean tasks, terminal mean, record return (composite basis), trainer return,
              coverage, later delivery batches
  credit      from the fork's own ledgers (ckpt/advantages.jsonl + gigpo_groups.jsonl, P10/P10b/P10c):
              A (= A^E + A^S) on legal vs forfeit rows, A^E and A^S split by legal/forfeit (GiGPO), |A|;
              and, when --fork points at the patched fork, a replay of the step's trajectories through
              the fork's estimator to split A^E / A^S by PHASE: history asks, begin_workup (entering the
              workup) vs a history final (skipping it) at the shared start anchor, workup legal rows,
              gate rows, forfeit rows, the terminal row
  trainer     KL, entropy, clipfrac, valid_action_ratio, step time (ckpt/metrics.jsonl)

Every closed step is also appended to <run-dir>/monitor_steps.jsonl (one JSON object per step) so
rails and the supervisor can read the same numbers. Reads files incrementally (byte offsets), so it
is cheap to leave running next to a full256 run. GRPO runs show A^E only (no step advantage).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
sys.path.insert(0, str(HERE.parent / "core"))


# ---------------------------------------------------------------- incremental readers
class Tail:
    """Incremental JSONL reader: remembers the byte offset, yields new complete lines."""

    def __init__(self, path: Path):
        self.path, self.pos, self.buf = path, 0, b""

    def new_lines(self):
        if not self.path.exists():
            return
        with self.path.open("rb") as f:
            f.seek(self.pos)
            chunk = f.read()
            self.pos = f.tell()
        data = self.buf + chunk
        parts = data.split(b"\n")
        self.buf = parts[-1]                      # a partial last line waits for the next poll
        for raw in parts[:-1]:
            raw = raw.strip()
            if raw:
                try:
                    yield json.loads(raw.decode("utf-8"))
                except Exception:                  # noqa: BLE001  (a torn line: skip, it will not recur)
                    continue


def mean(v):
    v = [x for x in v if x is not None and x == x]
    return st.fmean(v) if v else float("nan")


def share(num, den):
    return (num / den) if den else float("nan")


def f3(x, w=6):
    return f"{x:{w}.3f}" if isinstance(x, (int, float)) and x == x else " " * (w - 1) + "-"


def pct(x, w=4):
    return f"{100 * x:{w}.0f}%" if isinstance(x, (int, float)) and x == x else " " * w + "-"


# ---------------------------------------------------------------- per-step aggregation
class StepAgg:
    def __init__(self):
        self.recs: list[dict] = []          # trajectories (train split) of this step
        self.ledger: list[dict] = []        # advantages.jsonl rows
        self.groups: dict | None = None     # gigpo_groups.jsonl line
        self.metrics: dict | None = None    # ckpt/metrics.jsonl row
        self.closed = False


def _cap_exhausted(r: dict) -> bool:
    """The episode spent its whole workup budget: legacy records show it only as workup_turns
    reaching the recorded cap (a valid terminal on the cap prompt is still cap exhaustion);
    conclude records also carry conclude_turns; a synthesized terminal counts in every mode."""
    m = r.get("metrics") or {}
    cap = (r.get("budgets") or {}).get("max_workup_turns")
    if cap and int(m.get("workup_turns") or 0) >= int(cap):
        return True
    return (m.get("conclude_turns") or 0) > 0 or m.get("outcome_kind") == "format_failure"


def behaviour(recs: list[dict], pen_local: bool = True) -> dict:
    n = len(recs)
    if not n:
        return {}
    by_kind = defaultdict(list)
    for r in recs:
        by_kind[(r.get("meta") or {}).get("task_kind")].append(r)
    mt = [r["metrics"] for r in recs]

    def coverage(m):
        if (m.get("reward_matrix") or {}).get("coverage_mode") == "key_evidence":
            return (m.get("key_evidence") or {}).get("coverage")
        n = m.get("records_expected") or 0
        # an image study returned written with the order is evidence read as well (a run without
        # the integrity check: export_gigpo.image_report_coverage); a gated record has no such count
        read = (m.get("reports_released") or 0) + (m.get("image_findings_inline") or 0)
        return min(1.0, read / n) if n else 1.0

    turns = [r.get("turns") or [] for r in recs]
    asks = [sum(1 for t in ts if t.get("verb") == "ask") for ts in turns]
    forf = [sum(1 for t in ts if float(t.get("reward") or 0.0) < 0) for ts in turns]
    # plan section E (2026-09-10): finals that named no disease, refused at emission (invalid rows whose
    # error carries the validator's prefix). Read off FULL trajectory records, as everything above.
    # every row that carries the tag: silent retries, silent forfeits, the conclude_retry forfeit and the
    # synthesized terminal after a rejected hedge (verb final_diagnosis, reward invalid_penalty)
    no_dx = [sum(1 for t in ts if str(t.get("error") or "").startswith("no diagnosis named")) for ts in turns]
    # ... and the episodes that ENDED synthesized after such a rejection at the conclude turn (the
    # plan's acceptance gate): the policy hedged at the cap and never named a disease
    no_dx_synth = sum(1 for r, ts in zip(recs, turns)
                      if (r.get("final") or {}).get("source") == "synthesized"
                      and any(t.get("phase") == "conclude"
                              and str(t.get("error") or "").startswith("no diagnosis named") for t in ts))
    out = {
        "episodes": n,
        "asks_per_ep": mean(asks),
        "workup_per_ep": mean(m.get("workup_turns", 0) for m in mt),
        "gates_per_ep": mean(m.get("gate_turns", 0) for m in mt),
        "forfeits_per_ep": mean(forf),
        "forfeit_rows": sum(forf),
        "no_dx_forfeits_per_ep": mean(no_dx),
        "no_dx_synth_share": share(no_dx_synth, n),
        "workup_share": share(sum(1 for m in mt if (m.get("workup_turns") or 0) > 0), n),
        "outcomes": dict(sorted(((k, sum(1 for m in mt if m.get("outcome_kind") == k))
                                 for k in {m.get("outcome_kind") for m in mt}), key=lambda kv: -kv[1])),
        # budget forcing telemetry (2026-09-09): episodes that exhausted the workup budget, how
        # many of those still ended with a synthesized terminal (format_failure), and the
        # conclude-phase forfeits (conclude_retry second chances taken)
        "cap_exhausted_share": share(sum(1 for r in recs if _cap_exhausted(r)), n),
        "cap_unconcluded_share": share(sum(1 for m in mt if m.get("outcome_kind") == "format_failure"), n),
        "conclude_forfeits_per_ep": mean(float(m.get("conclude_forfeits") or 0) for m in mt),
        "terminal_mean": mean(float(m.get("terminal_reward") or 0.0) for m in mt),
        "record_return": mean(float(m.get("terminal_reward") or 0.0) + float(m.get("step_reward_sum") or 0.0) for m in mt),
        "coverage": mean(coverage(m) for m in mt),
        "later_batches_eps": sum(1 for m in mt if (m.get("delivery_batches") or 0) > 0),
        # dx-classified finals whose text hedges (the seed-3 failure mode); format_failure's synthesized
        # "undetermined" is excluded by requiring outcome_kind == dx
        "hedge_like": sum(1 for r in recs if r["metrics"].get("outcome_kind") == "dx"
                          and any(w in str((r.get("final") or {}).get("diagnosis", "")).lower()
                                  for w in ("insufficient", "cannot", "unable", "undetermined", "unclear", "not possible"))),
    }
    out["trainer_return"] = out["terminal_mean"] if pen_local else out["record_return"]
    ook = by_kind.get("ook", []); non = [r for k, v in by_kind.items() if k != "ook" for r in v]
    corrupt = by_kind.get("corrupt", []); clean = [r for k, v in by_kind.items() if k != "corrupt" for r in v]
    kind = lambda r: r["metrics"].get("outcome_kind")
    out["ook_abstain_rate"] = share(sum(1 for r in ook if kind(r) == "defer_ook"), len(ook))
    out["ook_dx_rate"] = share(sum(1 for r in ook if kind(r) == "dx"), len(ook))
    out["nonook_abstain_rate"] = share(sum(1 for r in non if kind(r) == "defer_ook"), len(non))
    out["mismatch_catch_rate"] = share(sum(1 for r in corrupt if kind(r) in ("defer_mismatch", "defer_mismatch_claimed")), len(corrupt))
    out["false_mismatch_rate"] = share(sum(1 for r in clean if kind(r) in ("defer_mismatch", "defer_mismatch_claimed")), len(clean))
    out["dx_rate"] = share(sum(1 for m in mt if m.get("outcome_kind") == "dx"), n)
    out["dx_hit_rate"] = share(sum(1 for m in mt if m.get("outcome_kind") == "dx" and float(m.get("outcome_reward") or 0) >= 0.85), n)
    # 2026-09-11 (Amber): WHICH cases the policy gets right -- the difficulty band and the evidence it
    # had read. A rising hit rate means nothing on its own: over first32 v6b the curriculum drifted
    # from 83% to 70% hard, and standardising on difficulty AND coverage left less than half the gain.
    def _hit(r):
        m = r.get("metrics") or {}
        return m.get("outcome_kind") == "dx" and float(m.get("outcome_reward") or 0) >= 0.85

    hits = [r for r in recs if _hit(r)]
    bands = [str(((r.get("meta") or {}).get("difficulty") or "?")) for r in recs]
    out["n_by_difficulty"] = dict(sorted((b, bands.count(b)) for b in set(bands)))
    hb = [str(((r.get("meta") or {}).get("difficulty") or "?")) for r in hits]
    out["hits_by_difficulty"] = dict(sorted((b, hb.count(b)) for b in set(hb)))
    out["hit_rate_by_difficulty"] = {b: share(hb.count(b), bands.count(b)) for b in sorted(set(bands))}
    out["hit_coverage"] = mean(coverage(r["metrics"]) for r in hits) if hits else None
    out["miss_coverage"] = mean(coverage(r["metrics"]) for r in recs if not _hit(r)) if len(hits) < len(recs) else None
    out["n_ook"], out["n_corrupt"], out["n_answer"] = len(ook), len(corrupt), len(by_kind.get("answer", []))
    return out


def ledger_credit(rows: list[dict], groups: dict | None) -> dict:
    rs = [r for r in rows if not r.get("pad_dup")]
    if not rs:
        return {}
    leg = [r for r in rs if r.get("valid", True)]
    forf = [r for r in rs if r.get("valid", True) is False]
    out = {"ledger_rows": len(rs), "ledger_forfeit_rows": len(forf), "pad_dup_rows": len(rows) - len(rs),
           "A_legal": mean(r["adv_mean"] for r in leg), "A_forfeit": mean(r["adv_mean"] for r in forf),
           "A_abs": mean(abs(r["adv_mean"]) for r in rs),
           "trainer_return_rows": mean(r.get("reward_sum") for r in leg)}
    if groups:
        # gigpo_groups.jsonl: per-row ae/as in batch order; P10c `row` joins them to the ledger's valid flag
        ae, as_, rowix = [], [], []
        for g in groups.get("groups", {}).values():
            ae += g.get("ae", []); as_ += g.get("as", []); rowix += g.get("row", [])
        valid_by_row = {r["row"]: r.get("valid", True) for r in rows if "row" in r}
        pad_by_row = {r["row"]: bool(r.get("pad_dup")) for r in rows if "row" in r}
        if rowix and len(rowix) == len(ae):
            keep = [i for i, rx in enumerate(rowix) if not pad_by_row.get(rx, False)]
            L = [i for i in keep if valid_by_row.get(rowix[i], True)]
            F = [i for i in keep if valid_by_row.get(rowix[i], True) is False]
            out.update({"AE_legal": mean(ae[i] for i in L), "AE_forfeit": mean(ae[i] for i in F),
                        "AS_legal": mean(as_[i] for i in L), "AS_forfeit": mean(as_[i] for i in F),
                        "AS_nonzero_share": share(sum(1 for i in keep if abs(as_[i]) > 1e-9), len(keep))})
        else:
            out.update({"AE_all": mean(ae), "AS_all": mean(as_)})
        sg = groups.get("step_groups") or {}
        out["anchor_groups_distinct"] = sg.get("distinct"); out["anchor_groups_collided"] = sg.get("collided")
    return out


def phase_credit(recs: list[dict], algo: str, fork, gamma: float, coef: float, pen_local: bool) -> dict:
    """Replay the step through the fork's estimator (tools/replay_pen_local.py) to label rows by phase."""
    if fork is None or not recs:
        return {}
    import replay_pen_local as rp
    ns, grpo_fn, apply_pen = fork
    b, rows, _ = rp.build(recs, local=pen_local, coef=coef)
    ae, as_, a, G, _ = rp.estimate(b, rows, algo, ns, grpo_fn, apply_pen, pen_local, coef, gamma)
    idx = lambda pred: [i for i, r in enumerate(rows) if pred(r)]
    hist = idx(lambda r: r["phase"] == "history" and r["verb"] == "ask")
    bw = idx(lambda r: r["verb"] == "begin_workup")
    skip = idx(lambda r: r["phase"] == "history" and r["verb"] in ("final_diagnosis", "defer_to_human"))
    wk = idx(lambda r: r["phase"] == "workup" and r["valid"] and r["verb"] not in ("final_diagnosis", "defer_to_human"))
    gate = idx(lambda r: r["phase"] == "gate" and r["valid"])
    forf = idx(lambda r: not r["valid"])
    term = idx(lambda r: r["last"] and r["valid"])
    m = lambda v, ix: mean(v[i] for i in ix)
    return {"ph_AE_history": m(ae, hist), "ph_AS_history": m(as_, hist),
            "ph_AE_begin_workup": m(ae, bw), "ph_AS_begin_workup": m(as_, bw), "n_begin_workup": len(bw),
            "ph_AE_skip": m(ae, skip), "ph_AS_skip": m(as_, skip), "n_skip": len(skip),
            "ph_AE_workup": m(ae, wk), "ph_AS_workup": m(as_, wk),
            "ph_AE_gate": m(ae, gate), "ph_AS_gate": m(as_, gate),
            "ph_AE_forfeit": m(ae, forf), "ph_AS_forfeit": m(as_, forf),
            "ph_AE_terminal": m(ae, term), "ph_AS_terminal": m(as_, term),
            "ph_A_workup": m(a, wk), "ph_A_forfeit": m(a, forf), "ph_A_history": m(a, hist)}


def trainer_metrics(m: dict | None) -> dict:
    if not m:
        return {}
    pick = {"kl": "actor/kl_loss", "entropy": "actor/entropy_loss", "clipfrac": "actor/pg_clipfrac",
            "valid_action_ratio": "episode/valid_action_ratio", "grad_norm": "actor/grad_norm",
            "step_seconds": "timing_s/step", "resp_len": "response_length/mean", "adv_max": "critic/advantages/max",
            "adv_min": "critic/advantages/min", "score_mean": "critic/score/mean"}
    return {k: m.get(v) for k, v in pick.items() if v in m}


# ---------------------------------------------------------------- rendering
def render(step: int, d: dict, algo: str) -> str:
    b, c, p, t = d["behaviour"], d["credit"], d.get("phase") or {}, d.get("trainer") or {}
    oc = ", ".join(f"{k} {v}" for k, v in (b.get("outcomes") or {}).items())
    lines = [
        f"step {step:>3} | eps {b.get('episodes', 0):>3} | asks/ep {f3(b.get('asks_per_ep'), 5)} wk/ep {f3(b.get('workup_per_ep'), 5)} gates/ep {f3(b.get('gates_per_ep'), 5)} "
        f"forfeits/ep {f3(b.get('forfeits_per_ep'), 5)} (rows {b.get('forfeit_rows', 0):>3}) | entered workup {pct(b.get('workup_share'))} | later batches {b.get('later_batches_eps', 0)}",
        f"         | outcomes: {oc} | dx {pct(b.get('dx_rate'))} hit {pct(b.get('dx_hit_rate'))} hedge-like {b.get('hedge_like', 0)}",
        f"         | ook tasks n={b.get('n_ook', 0)}: abstain {pct(b.get('ook_abstain_rate'))} dx {pct(b.get('ook_dx_rate'))} | non-ook abstain (false exit) {pct(b.get('nonook_abstain_rate'))} "
        f"| corrupt n={b.get('n_corrupt', 0)}: mismatch catch {pct(b.get('mismatch_catch_rate'))} | clean false-mismatch {pct(b.get('false_mismatch_rate'))}",
        f"         | terminal {f3(b.get('terminal_mean'))} record return {f3(b.get('record_return'))} trainer return {f3(b.get('trainer_return'))} coverage {f3(b.get('coverage'))}",
        f"         | correct by difficulty: "
        + (", ".join(f"{k} {(b.get('hits_by_difficulty') or {}).get(k, 0)}/{v} ({pct((b.get('hit_rate_by_difficulty') or {}).get(k))})"
                     for k, v in (b.get('n_by_difficulty') or {}).items()) or "-")
        + f" | coverage when correct {f3(b.get('hit_coverage'))} vs wrong {f3(b.get('miss_coverage'))}",
    ]
    if c:
        if algo == "gigpo" and "AE_legal" in c:
            lines.append(f"  credit | ledger rows {c['ledger_rows']:>4} (forfeit {c['ledger_forfeit_rows']:>3}, pad {c.get('pad_dup_rows', 0):>2}) | A legal {f3(c['A_legal'])} forfeit {f3(c['A_forfeit'])} |A| {f3(c['A_abs'])} "
                         f"| A^E legal {f3(c['AE_legal'])} forfeit {f3(c['AE_forfeit'])} | A^S legal {f3(c['AS_legal'])} forfeit {f3(c['AS_forfeit'])} nonzero {pct(c.get('AS_nonzero_share'))} "
                         f"| anchors {c.get('anchor_groups_distinct')} (collided {c.get('anchor_groups_collided')})")
        else:
            lines.append(f"  credit | ledger rows {c['ledger_rows']:>4} (forfeit {c['ledger_forfeit_rows']:>3}, pad {c.get('pad_dup_rows', 0):>2}) | A legal {f3(c['A_legal'])} forfeit {f3(c['A_forfeit'])} |A| {f3(c['A_abs'])}"
                         + (f" | A^E all {f3(c['AE_all'])} A^S all {f3(c['AS_all'])}" if "AE_all" in c else "") + ("  (GRPO: A = A^E)" if algo == "grpo" else ""))
    if p:
        if algo == "gigpo":
            lines.append(f"  phase  | A^E: hist {f3(p['ph_AE_history'])} begin_wk {f3(p['ph_AE_begin_workup'])} skip {f3(p['ph_AE_skip'])} workup {f3(p['ph_AE_workup'])} gate {f3(p['ph_AE_gate'])} forfeit {f3(p['ph_AE_forfeit'])} final {f3(p['ph_AE_terminal'])}")
            lines.append(f"         | A^S: hist {f3(p['ph_AS_history'])} begin_wk {f3(p['ph_AS_begin_workup'])} (n={p['n_begin_workup']}) skip {f3(p['ph_AS_skip'])} (n={p['n_skip']}) workup {f3(p['ph_AS_workup'])} gate {f3(p['ph_AS_gate'])} forfeit {f3(p['ph_AS_forfeit'])} final {f3(p['ph_AS_terminal'])}")
        else:
            lines.append(f"  phase  | A^E: hist {f3(p['ph_AE_history'])} begin_wk {f3(p['ph_AE_begin_workup'])} (n={p['n_begin_workup']}) skip {f3(p['ph_AE_skip'])} (n={p['n_skip']}) workup {f3(p['ph_AE_workup'])} gate {f3(p['ph_AE_gate'])} forfeit {f3(p['ph_AE_forfeit'])}")
    if t:
        lines.append(f"  trainer| KL {f3(t.get('kl'), 6)} entropy {f3(t.get('entropy'), 5)} clipfrac {f3(t.get('clipfrac'), 5)} valid_action_ratio {f3(t.get('valid_action_ratio'), 5)} "
                     f"grad {f3(t.get('grad_norm'), 5)} adv max/min {f3(t.get('adv_max'), 5)}/{f3(t.get('adv_min'), 5)} | {f3(t.get('step_seconds'), 6)}s")
    return "\n".join(lines)


# ---------------------------------------------------------------- main loop
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--fork", type=Path, default=None, help="patched verl-agent clone for the phase split (default: /workspace/verl-agent if present)")
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--once", action="store_true", help="print every closed step and exit")
    ap.add_argument("--last", type=int, default=0, help="on start, print only the last N closed steps")
    ap.add_argument("--no-phase", action="store_true", help="skip the estimator replay (ledger + behaviour only)")
    a = ap.parse_args()
    R = a.run_dir
    knobs = json.loads((R / "launch_knobs.json").read_text(encoding="utf-8")) if (R / "launch_knobs.json").exists() else {}
    algo = (knobs.get("ALGO") or "gigpo").lower()
    gamma = float(knobs.get("GAMMA") or 0.99)
    coef = -float(knobs.get("FORFEIT_PENALTY") or -0.1)
    pen_local = str(knobs.get("PEN_LOCAL") or "0") == "1"
    os.environ.setdefault("GIGPO_STD_FLOOR", str(knobs.get("GIGPO_STD_FLOOR") or "0"))
    per_step = int(knobs.get("BATCH_TASKS") or 0) * int(knobs.get("GROUP_N") or 0)
    fork = None
    if not a.no_phase:
        cand = a.fork or (Path("/workspace/verl-agent") if Path("/workspace/verl-agent/gigpo/core_gigpo.py").exists() else None)
        if cand and (cand / "gigpo/core_gigpo.py").exists():
            try:
                import replay_pen_local as rp
                fork = rp.load_fork(cand)
            except Exception as e:                                   # noqa: BLE001
                print(f"[monitor] phase split disabled: cannot load estimator from {cand}: {e}", file=sys.stderr)
    print(f"[monitor] {R} | algo {algo} | PEN_LOCAL {int(pen_local)} coef {coef} gamma {gamma} std floor {os.environ['GIGPO_STD_FLOOR']} "
          f"| episodes/step {per_step or '?'} | phase split {'ON' if fork else 'OFF'} | interval {a.interval}s", flush=True)
    # live run layout: episodes/trajectories.jsonl + ckpt/{advantages,metrics}.jsonl; a pulled HF data/ dir
    # keeps trajectories.jsonl at its root and has no ledger (steps then close on the episode count)
    traj = R / "episodes" / "trajectories.jsonl"
    if not traj.exists() and (R / "trajectories.jsonl").exists():
        traj = R / "trajectories.jsonl"
    tails = {"traj": Tail(traj), "adv": Tail(R / "ckpt" / "advantages.jsonl"),
             "groups": Tail(R / "gigpo_groups.jsonl"), "metrics": Tail(R / "ckpt" / "metrics.jsonl")}
    steps: dict[int, StepAgg] = defaultdict(StepAgg)
    groups_seen = 0
    printed: set[int] = set()
    out_path = R / "monitor_steps.jsonl"
    if out_path.exists():
        # idempotent across restarts: steps already written are not re-printed / re-appended
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                printed.add(int(json.loads(line)["step"]))
            except Exception:                                        # noqa: BLE001
                continue
        if printed:
            print(f"[monitor] {len(printed)} steps already in {out_path.name} (up to step {max(printed)}); printing new steps only", flush=True)
    first = True
    while True:
        for rec in tails["traj"].new_lines():
            s = (rec.get("meta") or {}).get("global_step")
            if s is not None and rec.get("schema", "").startswith("sp_consult"):
                # records stamp the 0-based collection step; the trainer's ledgers/metrics use the
                # 1-based training step (the first batch's advantage is "step 1") -- align to the trainer
                steps[int(s) + 1].recs.append(rec)
        for row in tails["adv"].new_lines():
            steps[int(row["step"])].ledger.append(row)
        for g in tails["groups"].new_lines():
            groups_seen += 1                     # one line per training step, in order (step k = k-th line)
            steps[groups_seen].groups = g
        for m in tails["metrics"].new_lines():
            s = m.get("training/global_step") or m.get("step")
            if s is not None:
                steps[int(s)].metrics = m
        # a step closes when its advantage ledger has landed (advantages are computed after every rollout of
        # the step); without a ledger, when the episode count reaches the launch's batch size
        closable = [s for s, agg in steps.items() if not agg.closed and s not in printed
                    and (agg.ledger or (per_step and len(agg.recs) >= per_step))]
        closable.sort()
        if first and a.last and len(closable) > a.last:
            for s in closable[:-a.last]:
                steps[s].closed = True; printed.add(s)
            closable = closable[-a.last:]
        for s in closable:
            agg = steps[s]
            # the ledger for step s is written at advantage time; its trajectories may still be flushing a
            # few lines behind -- wait one poll unless the count already matches
            if per_step and len(agg.recs) < per_step and agg.ledger and not agg.metrics:
                continue
            d = {"step": s, "behaviour": behaviour(agg.recs, pen_local), "credit": ledger_credit(agg.ledger, agg.groups),
                 "trainer": trainer_metrics(agg.metrics)}
            if fork and agg.recs:
                try:
                    d["phase"] = phase_credit(agg.recs, algo, fork, gamma, coef, pen_local)
                except Exception as e:                               # noqa: BLE001
                    d["phase"] = {}; d["phase_error"] = str(e)
            print(render(s, d, algo), flush=True)
            print("-" * 160, flush=True)
            with out_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(d, default=float) + "\n")
            agg.closed = True; printed.add(s)
            agg.recs.clear(); agg.ledger.clear(); agg.groups = None     # free memory: the step is written out
        first = False
        if a.once:
            break
        time.sleep(a.interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
