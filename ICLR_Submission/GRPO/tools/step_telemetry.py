"""Per-trainer-step telemetry for the paper plots — one row per step, from a run dir.

    python tools/step_telemetry.py --run-dir <run> [--out <run>/step_telemetry.jsonl]

Sources (all already persisted by every launch):
  episodes/trajectories.jsonl   full training episodes: per-turn anchors, phases, rewards
  episodes/trajectories_val.jsonl  the val episodes (global_step-stamped)
  slim_records.jsonl            per-episode outcome/terminal/task_kind
  ckpt/advantages.jsonl         per-trajectory actor-effective advantage + return (pad-flagged)
  lineage.json                  which generation's episodes fed the final model at each step

Emits per step (JSONL + a flat CSV next to it):
  reward distribution   terminal_reward n/mean/p10/p25/p50/p75/p90 + outcome_kind shares
  return distribution   trajectory return (advantages.jsonl reward_sum, pad rows excluded)
                        and reconstructed discounted G at t=0, same percentiles
  advantage             adv_mean sd / |A|>4 share / absmax (pad rows excluded)
  per phase             turns, collision% (anchor shared by >=2 rollouts of the episode
                        group), contrastive% (>=2 rollouts, >=2 distinct actions, Var(G)>0),
                        mean |G - group mean| inside contrastive groups
  anchor groups         size histogram (1..9, 10+), singleton%, P(|G|>1), mean/median/p90/p99,
                        informative% (spans >=2 trajectories), mean unique trajs per anchor
                        (the GiGPO-paper group-dynamics table)
  tool efficiency       per-episode means: asks, orders, physical exams, searches, consults,
                        gate checks, defers, invalid turns, total turns; dx-hits per tool
                        call; dx-hit rate with vs without search (paper: tool-use efficiency)
Val rows carry step=<val step>, split="val".

The gigpo_groups.jsonl sidecar (fork Patch 10, per-batch adv stats) complements this online;
this tool is the offline ground truth and works even when that sidecar is absent (the
canary20 v4rew+v6 run). Definitions match docs/reports/2026-08-31-canary20-v4rew-v6anchor-
analysis.md (+ its consolidation): final-lineage filtering, trained stream = what the trainer
discounted (gate verdict reward excluded by v3+ design). 2026-09-08: gamma and the forfeit
charging path (PEN_LOCAL) are read from the run's launch_knobs.json / the record's budgets
via gigpo_sim.trainer_returns, so a P15-lite run is analysed under its own contract (row-local
forfeit, terminal-only stream) and a pre-v5 run under its (penalty inside the stream).
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

GAMMA = 0.99            # overridden from launch_knobs.json (GAMMA) when the run recorded it
KNOBS: dict = {}        # launch_knobs.json of the run under analysis (PEN_LOCAL, GAMMA, ...)
PCTS = (10, 25, 50, 75, 90)
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core" / "tools"))
from gigpo_sim import trainer_returns as _trainer_returns   # noqa: E402


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * q / 100
    f, c = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def dist(xs):
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": statistics.mean(xs),
            **{f"p{q}": pct(xs, q) for q in PCTS}}


def gen_for_step(lineage, step):
    g = 0
    for e in sorted(lineage, key=lambda e: (int(e["from_step"]), int(e["generation"]))):
        if int(e["from_step"]) <= step:   # a relaunch from N re-rolls step N itself (plan_store semantics)
            g = int(e["generation"])
    return g


def stream(rec):
    """The RECORD stream (turn.reward + terminal on the last row): what composite sums.
    Under P15-lite this is NOT the trainer's stream -- use returns(rec) for that."""
    rs = [float(t.get("reward") or 0.0) for t in rec["turns"]]
    if rs:
        rs[-1] += float((rec.get("metrics") or {}).get("terminal_reward") or 0.0)
    return rs


def returns(rec):
    """Per-row discounted return as the trainer's A^S saw it (contract-aware, see header)."""
    return _trainer_returns(rec, gamma=GAMMA, knobs=KNOBS)


TOOL_VERBS = ("ask", "order_tests", "physical_examination", "search",
              "consult_specialist", "gate_verdict", "defer_to_human", "invalid")


def group_dynamics(members):
    """anchor-group sizes + trajectory spans for one episode group (all phases)."""
    amap = defaultdict(list)
    for mi, rec in enumerate(members):
        for t in rec["turns"]:
            amap[t["anchor"]].append(mi)
    return [(len(v), len(set(v))) for v in amap.values()]   # (members, unique trajs)


def ae_as_values(members):
    """Reconstructed A^E (per trajectory) and A^S (per turn), mean_std_norm, no floor —
    the trained math (Figure C: report the two estimators separately)."""
    Rs = [sum(stream(m)) for m in members]
    mu = statistics.mean(Rs)
    sd = statistics.pstdev(Rs)
    ae = [((x - mu) / sd if sd > 1e-12 else 0.0) for x in Rs]
    amap = defaultdict(list)
    for mi, m in enumerate(members):
        Gs = returns(m)
        for k, t in enumerate(m["turns"]):
            amap[t["anchor"]].append((mi, k, Gs[k]))
    a_s = []
    for hits in amap.values():
        gv = [h[2] for h in hits]
        if len(hits) < 2:
            a_s.extend([0.0] * len(hits))
            continue
        mu_s, sd_s = statistics.mean(gv), statistics.pstdev(gv)
        a_s.extend([((v - mu_s) / sd_s if sd_s > 1e-12 else 0.0) for v in gv])
    return ae, a_s


def estat(xs):
    if not xs:
        return {"n": 0}
    nz = [x for x in xs if abs(x) > 1e-9]
    return {"n": len(xs), "sd": statistics.pstdev(xs),
            "nonzero_frac": len(nz) / len(xs),
            "gt2_share": sum(1 for x in xs if abs(x) > 2) / len(xs),
            "absmax": max(abs(x) for x in xs)}


def phase_credit(members):
    """collision / contrastive / |G-mu| per phase for one episode group."""
    out = defaultdict(lambda: {"turns": 0, "coll": 0, "contr": 0, "dG": []})
    amap = defaultdict(list)
    for mi, rec in enumerate(members):
        Gs = returns(rec)
        for k, t in enumerate(rec["turns"]):
            ph = t.get("phase") or "?"
            out[ph]["turns"] += 1
            amap[(ph, t["anchor"])].append((mi, Gs[k], (t.get("verb"), str(t.get("payload"))[:200])))
    for (ph, _a), hits in amap.items():
        if len({h[0] for h in hits}) < 2:
            continue
        out[ph]["coll"] += len(hits)
        gv = [h[1] for h in hits]
        if len({h[2] for h in hits}) >= 2 and statistics.pvariance(gv) > 1e-12:
            out[ph]["contr"] += len(hits)
            mu = statistics.mean(gv)
            out[ph]["dG"].extend(abs(v - mu) for v in gv)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    R = a.run_dir
    out_path = a.out or (R / "step_telemetry.jsonl")
    # the run's own contract knobs: gamma and the forfeit charging path (review G9)
    global GAMMA, KNOBS
    if (R / "launch_knobs.json").exists():
        KNOBS = json.loads((R / "launch_knobs.json").read_text(encoding="utf-8"))
        if KNOBS.get("GAMMA") not in (None, ""):
            GAMMA = float(KNOBS["GAMMA"])

    lineage = [{"from_step": 0, "generation": 0}]
    if (R / "lineage.json").exists():
        lineage = json.loads((R / "lineage.json").read_text(encoding="utf-8"))["lineage"]

    slim = [json.loads(l) for l in open(R / "slim_records.jsonl", encoding="utf-8")]
    adv = [json.loads(l) for l in open(R / "ckpt" / "advantages.jsonl", encoding="utf-8")] \
        if (R / "ckpt" / "advantages.jsonl").exists() else []

    def final_lineage(rows, step_key, gen_key):
        return [r for r in rows
                if (r.get(gen_key) or 0) == gen_for_step(lineage, int(r.get(step_key) or 0))]

    slim_f = final_lineage([r for r in slim if r.get("global_step") is not None], "global_step", "run_generation")

    recs = [json.loads(l) for l in open(R / "episodes" / "trajectories.jsonl", encoding="utf-8")]
    recs_f = [r for r in recs
              if (r["meta"].get("run_generation") or 0)
              == gen_for_step(lineage, int(r["meta"].get("global_step") or 0))]

    steps = sorted({int(r["meta"]["global_step"]) for r in recs_f})
    rows_out = []
    for s in steps:
        srecs = [r for r in recs_f if int(r["meta"]["global_step"]) == s]
        sslim = [r for r in slim_f if r["global_step"] == s]
        groups = defaultdict(list)
        for rec in srecs:
            b = rec.get("budgets") or {}
            groups[(rec["meta"]["pmcid"], rec["meta"].get("task_kind"),
                    str(b.get("corrupt_seed", "0")), rec["meta"].get("attempt", 0))].append(rec)
        ph_tot = defaultdict(lambda: {"turns": 0, "coll": 0, "contr": 0, "dG": []})
        for members in groups.values():
            for ph, st in phase_credit(members).items():
                for k in ("turns", "coll", "contr"):
                    ph_tot[ph][k] += st[k]
                ph_tot[ph]["dG"].extend(st["dG"])
        ae_all, as_all = [], []
        for members in groups.values():
            if len(members) < 2:
                continue
            ae, a_s = ae_as_values(members)
            ae_all.extend(ae)
            as_all.extend(a_s)
        gsizes, gtrajs = [], []
        for members in groups.values():
            if len(members) < 2:
                continue
            for size, utraj in group_dynamics(members):
                gsizes.append(size)
                gtrajs.append(utraj)
        hist = Counter(min(sz, 10) for sz in gsizes)          # 10 = "10+"
        n_g = len(gsizes) or 1
        # tool usage per episode
        tool = {v: 0 for v in TOOL_VERBS}
        for rec in srecs:
            for t in rec["turns"]:
                v = t.get("verb")
                if v in tool:
                    tool[v] += 1
        n_ep = len(srecs) or 1
        dx_hits = sum(1 for r in sslim if r["outcome_kind"] == "dx" and (r.get("dx_score") or 0) >= 0.85)
        tool_calls = sum(tool[v] for v in ("ask", "order_tests", "physical_examination",
                                           "search", "consult_specialist"))
        with_s = [r for r in sslim if (r.get("searches") or 0) > 0]
        no_s = [r for r in sslim if not (r.get("searches") or 0)]

        def hitrate(rows):
            dx = [r for r in rows if r["outcome_kind"] == "dx"]
            return (sum(1 for r in dx if (r.get("dx_score") or 0) >= 0.85) / len(dx)) if dx else None
        sadv = [x for x in adv if int(x.get("step") or -1) == s and not x.get("pad_dup")]
        am = [x["adv_mean"] for x in sadv]
        row = {
            "step": s, "split": "train", "episodes": len(srecs), "groups": len(groups),
            "terminal": dist([float(r.get("terminal_reward") or 0) for r in sslim]),
            "outcomes": dict(Counter(r["outcome_kind"] for r in sslim)),
            "return_traj": dist([x["reward_sum"] for x in sadv]),
            "return_G0": dist([returns(r)[0] for r in srecs if r["turns"]]),
            "adv": {**dist(am),
                    "sd": statistics.pstdev(am) if len(am) > 1 else None,
                    "absmax": max((abs(x) for x in am), default=None),
                    "gt4_share": (sum(1 for x in am if abs(x) > 4) / len(am)) if am else None},
            "ae": estat(ae_all), "as": estat(as_all),
            "anchor_groups": {
                "n": len(gsizes), "singleton_pct": 100 * hist.get(1, 0) / n_g,
                "gt1_pct": 100 * (n_g - hist.get(1, 0)) / n_g,
                "informative_pct": 100 * sum(1 for u in gtrajs if u >= 2) / n_g,
                "size_hist": {str(k): hist.get(k, 0) for k in list(range(1, 10)) + [10]},
                "size_mean": statistics.mean(gsizes) if gsizes else None,
                "size_p50": pct(gsizes, 50), "size_p90": pct(gsizes, 90), "size_p99": pct(gsizes, 99),
                "uniq_traj_mean": statistics.mean(gtrajs) if gtrajs else None},
            "tools": {**{v: tool[v] / n_ep for v in TOOL_VERBS},
                      "turns_per_ep": sum(len(r["turns"]) for r in srecs) / n_ep,
                      "dx_hits_per_tool_call": (dx_hits / tool_calls) if tool_calls else None,
                      "hit_rate_with_search": hitrate(with_s),
                      "hit_rate_no_search": hitrate(no_s),
                      "search_eps_pct": 100 * len(with_s) / max(len(sslim), 1)},
            "phases": {ph: {"turns": st["turns"],
                            "collision_pct": 100 * st["coll"] / st["turns"] if st["turns"] else 0,
                            "contrastive_pct": 100 * st["contr"] / st["turns"] if st["turns"] else 0,
                            "mean_abs_dG": statistics.mean(st["dG"]) if st["dG"] else None}
                       for ph, st in sorted(ph_tot.items())},
        }
        rows_out.append(row)

    vals = [json.loads(l) for l in open(R / "episodes" / "trajectories_val.jsonl", encoding="utf-8")] \
        if (R / "episodes" / "trajectories_val.jsonl").exists() else []
    for s in sorted({int(v["meta"].get("global_step") or 0) for v in vals}):
        vs = [v for v in vals if int(v["meta"].get("global_step") or 0) == s]
        ms = [v.get("metrics") or {} for v in vs]
        rows_out.append({
            "step": s, "split": "val", "episodes": len(vs),
            "terminal": dist([float(m.get("terminal_reward") or 0) for m in ms]),
            "outcomes": dict(Counter(m.get("outcome_kind") for m in ms)),
        })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows_out:
            f.write(json.dumps(r) + "\n")
    csv_path = out_path.with_suffix(".csv")
    flat_keys = ["step", "split", "episodes", "terminal.n", "terminal.mean", "terminal.p10",
                 "terminal.p50", "terminal.p90", "return_traj.mean", "return_traj.p50",
                 "adv.sd", "adv.gt4_share",
                 "phases.history.collision_pct", "phases.history.contrastive_pct",
                 "phases.workup.collision_pct", "phases.workup.contrastive_pct",
                 "phases.gate.collision_pct", "phases.gate.contrastive_pct",
                 "ae.sd", "ae.gt2_share", "as.sd", "as.nonzero_frac", "as.gt2_share",
                 "anchor_groups.singleton_pct", "anchor_groups.gt1_pct",
                 "anchor_groups.informative_pct", "anchor_groups.size_mean",
                 "anchor_groups.size_p90", "tools.search", "tools.ask",
                 "tools.order_tests", "tools.turns_per_ep", "tools.dx_hits_per_tool_call"]

    def dig(d, dotted):
        cur = d
        for part in dotted.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                return ""
        return cur
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(flat_keys)
        for r in rows_out:
            w.writerow([dig(r, k) for k in flat_keys])
    print(f"wrote {out_path} ({len(rows_out)} rows) + {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
