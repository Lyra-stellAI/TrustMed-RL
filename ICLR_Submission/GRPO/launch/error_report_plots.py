"""Error-analysis figures + tables for the 8B GiGPO runs (fp32 vs bf16).

    python error_report_plots.py --fp32 runs/gigpo8b_20step_fp32_seed1 --bf16 runs/gigpo8b_20step_seed1 \
        --out docs/reports/2026-08-28-gigpo-8b-error-analysis

Writes plots/*.png and tables.json (every number the report quotes) under --out.
Chart rules (dataviz skill): one axis per panel, fixed categorical hue order, thin marks,
direct labels where they matter, recessive grid, legend whenever >= 2 series.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---- palette (validated with the dataviz validator, light surface) ---------------
C_FP32, C_BF16 = "#1D6FB8", "#C2571F"              # the two runs (validated pair, fixed order: fp32 first)
C_INK, C_INK2, C_GRID = "#1E2430", "#5B6472", "#E3E6EB"
# stack order validated (dataviz validator, light surface): blue, orange, purple, green, red;
# "dx wrong" = the dx hue with a hatch (texture = secondary encoding), "format failure" hatched too.
OUTCOME_ORDER = ["dx correct", "dx wrong", "abstain (answerable)", "mismatch defer", "abstain (ook task)", "format failure"]
OUTCOME_C = {"dx correct": "#1D6FB8", "dx wrong": "#1D6FB8", "abstain (answerable)": "#D9741A",
             "mismatch defer": "#7B4FC2", "abstain (ook task)": "#2F9E5B", "format failure": "#C0392B"}
OUTCOME_HATCH = {"dx wrong": "///", "format failure": "xx"}
plt.rcParams.update({"hatch.linewidth": 0.5, "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": C_GRID, "axes.labelcolor": C_INK2,
                     "xtick.color": C_INK2, "ytick.color": C_INK2, "axes.grid": True, "grid.color": C_GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 130})


def jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.is_file() else []


def outcome_label(r: dict) -> str:
    ok = str(r.get("outcome_kind", ""))
    if ok == "dx":
        return "dx correct" if float(r.get("dx_score", 0) or 0) >= 0.85 else "dx wrong"
    if ok.startswith("defer_ook"):
        return "abstain (ook task)" if r.get("task_kind") == "ook" else "abstain (answerable)"
    if ok == "format_failure":
        return "format failure"
    if ok.startswith("defer_mismatch"):
        return "mismatch defer"
    return "other"


def load_run(run: Path, per: int = 72) -> dict:
    d = {"name": run.name, "metrics": jsonl(run / "ckpt" / "metrics.jsonl"), "slim": jsonl(run / "slim_records.jsonl"),
         "gig": jsonl(run / "gigpo_groups.jsonl"), "adv": jsonl(run / "ckpt" / "advantages.jsonl")}
    d["steps"] = [d["slim"][i:i + per] for i in range(0, len(d["slim"]) // per * per, per)]
    traj_path = run / "episodes" / "trajectories.jsonl"
    d["traj"] = jsonl(traj_path) if traj_path.is_file() else []
    return d


def per_step_tables(d: dict) -> dict:
    rows = []
    for i, ch in enumerate(d["steps"], start=1):
        labs = collections.Counter(outcome_label(r) for r in ch)
        by = collections.defaultdict(list)
        for r in ch:
            by[outcome_label(r)].append(float(r.get("reward", 0)))
        pos = sum(max(float(r.get("reward", 0)), 0) for r in ch)
        ab_pos = sum(max(float(r.get("reward", 0)), 0) for r in ch if outcome_label(r).startswith("abstain"))
        dx = [r for r in ch if r.get("outcome_kind") == "dx"]
        corrupt = [r for r in ch if r.get("task_kind") == "corrupt"]
        rows.append({
            "step": i, "reward": st.mean(float(r.get("reward", 0)) for r in ch),
            "shares": {k: labs.get(k, 0) / len(ch) for k in OUTCOME_ORDER},
            "reward_by_outcome": {k: (sum(by[k]) / len(ch)) for k in OUTCOME_ORDER},   # contribution to the step mean
            "abstain_rate": sum(labs.get(k, 0) for k in ("abstain (ook task)", "abstain (answerable)")) / len(ch),
            "abstain_pos_share": (ab_pos / pos) if pos else 0.0,
            "dx_attempts": len(dx), "dx_hit": (sum(1 for r in dx if float(r.get("dx_score", 0) or 0) >= 0.85) / len(dx)) if dx else 0.0,
            "dx_score": st.mean(float(r.get("dx_score", 0) or 0) for r in dx) if dx else 0.0,
            "forfeit_eps": sum(1 for r in ch if int(r.get("invalid_turns", 0) or 0) > 0) / len(ch),
            "invalid_turns_per_ep": st.mean(int(r.get("invalid_turns", 0) or 0) for r in ch),
            "turns": st.mean(int(r.get("turns", 0) or 0) for r in ch),
            "searches": st.mean(float(r.get("searches", 0) or 0) for r in ch),
            "mismatch_recall": (sum(1 for r in corrupt if str(r.get("outcome_kind", "")).startswith("defer_mismatch")) / len(corrupt)) if corrupt else float("nan"),
            "false_mismatch": sum(1 for r in ch if r.get("task_kind") != "corrupt" and str(r.get("outcome_kind", "")).startswith("defer_mismatch")) / max(1, len(ch) - len(corrupt)),
            "flagged": sum(1 for r in ch if r.get("flagged")),
        })
    return {"per_step": rows}


def forfeit_taxonomy(d: dict) -> dict:
    """Invalid turns from the trajectories: by env phase and by error/verb pattern."""
    by_phase = collections.Counter(); by_err = collections.Counter(); examples = collections.defaultdict(list)
    per_step_phase = collections.defaultdict(lambda: collections.Counter())
    n_turns = 0
    for rec in d["traj"]:
        step = int((rec.get("meta") or {}).get("global_step") or 0) + 1
        for t in rec.get("turns", []):
            n_turns += 1
            if float(t.get("reward", 0) or 0) >= 0 and t.get("verb") != "invalid":
                continue
            ph = t.get("phase") or "?"
            err = str(t.get("error") or t.get("fallback") or "")[:70]
            raw = str(t.get("raw") or "")
            # coarse category
            cat = "off-menu workup verb in history" if ("workup" in err.lower() and ph == "history") else \
                  "no <action> / malformed" if ("action" in err.lower() and ("missing" in err.lower() or "no " in err.lower() or "parse" in err.lower())) else \
                  "repeat / re-ask" if ("repeat" in err.lower() or "already" in err.lower() or "re-ask" in err.lower()) else \
                  "unknown menu item" if ("unknown" in err.lower() or "not on" in err.lower() or "menu" in err.lower()) else \
                  "budget / phase rule" if ("budget" in err.lower() or "max" in err.lower() or "phase" in err.lower() or "min" in err.lower()) else \
                  "bracket / slot format" if ("bracket" in err.lower() or "slot" in err.lower() or "format" in err.lower()) else \
                  ("other: " + err[:40] if err else "other (no error text)")
            by_phase[ph] += 1; by_err[cat] += 1; per_step_phase[step][ph] += 1
            if len(examples[cat]) < 2:
                examples[cat].append({"phase": ph, "error": err, "raw": raw[:160].replace("\n", " ")})
    return {"turns_total": n_turns, "invalid_by_phase": dict(by_phase), "invalid_by_category": by_err.most_common(),
            "per_step_phase": {k: dict(v) for k, v in sorted(per_step_phase.items())}, "examples": dict(examples)}


def case_table(d: dict) -> list[dict]:
    """Per pmcid: visits, dx attempts, hit rate, abstain rate, forfeit rate."""
    by = collections.defaultdict(list)
    for r in d["slim"]:
        by[(r.get("pmcid"), r.get("task_kind"))].append(r)
    out = []
    for (pm, tk), rs in by.items():
        dx = [r for r in rs if r.get("outcome_kind") == "dx"]
        out.append({"pmcid": pm, "task_kind": tk, "episodes": len(rs), "dx_attempts": len(dx),
                    "dx_hit": (sum(1 for r in dx if float(r.get("dx_score", 0) or 0) >= 0.85) / len(dx)) if dx else 0.0,
                    "abstain": sum(1 for r in rs if str(r.get("outcome_kind", "")).startswith("defer_ook")) / len(rs),
                    "forfeit_eps": sum(1 for r in rs if int(r.get("invalid_turns", 0) or 0) > 0) / len(rs),
                    "reward": st.mean(float(r.get("reward", 0)) for r in rs)})
    return sorted(out, key=lambda x: (-x["episodes"], x["pmcid"]))


def search_effect(d: dict) -> dict:
    dx = [r for r in d["slim"] if r.get("outcome_kind") == "dx"]
    with_s = [r for r in dx if float(r.get("searches", 0) or 0) > 0]
    without = [r for r in dx if float(r.get("searches", 0) or 0) == 0]
    hit = lambda rs: (sum(1 for r in rs if float(r.get("dx_score", 0) or 0) >= 0.85) / len(rs)) if rs else float("nan")
    return {"dx_with_search": len(with_s), "hit_with_search": hit(with_s), "dx_without_search": len(without), "hit_without_search": hit(without)}


def as_stats(d: dict) -> dict:
    vals = []
    for g in d["gig"]:
        for grp in g["groups"].values():
            vals += grp.get("as", [])
    nz = [abs(v) for v in vals if abs(v) > 1e-9]
    return {"rows": len(vals), "nonzero": len(nz), "nonzero_share": len(nz) / max(len(vals), 1),
            "abs_mean_nonzero": st.mean(nz) if nz else 0, "abs_p90_nonzero": sorted(nz)[int(0.9 * len(nz))] if nz else 0,
            "hist": collections.Counter(min(int(v // 0.5), 8) for v in nz)}


def plot_dynamics(runs, out):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    keys = [("critic/score/mean", "score (mean episode reward)"), ("actor/kl_loss", "KL to the SFT reference"),
            ("actor/entropy_loss", "entropy"), ("actor/pg_loss", "pg loss"), ("actor/grad_norm", "grad norm"), ("response_length/mean", "response length (tokens)")]
    for ax, (k, title) in zip(axes.flat, keys):
        for d, c, lab in ((runs["fp32"], C_FP32, "fp32 masters (08-28)"), (runs["bf16"], C_BF16, "bf16 masters (08-27)")):
            xs = [m["step"] for m in d["metrics"]]; ys = [m.get(k, float("nan")) for m in d["metrics"]]
            ax.plot(xs, ys, color=c, lw=2, marker="o", ms=3.5, label=lab)
            ax.annotate(f"{ys[-1]:.3g}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0), color=C_INK2, fontsize=8, va="center")
        ax.set_title(title, color=C_INK, fontsize=10.5, loc="left")
        ax.set_xlabel("optimisation step"); ax.set_xticks(range(0, 21, 4))
    axes[0][0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Training dynamics — GiGPO 8B, 20 steps, identical config except master-weight precision", color=C_INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(out / "01_training_dynamics.png"); plt.close(fig)


def plot_precision(out):
    bins = ["<2.5e-4", "2.5e-4–1e-3", "1e-3–4e-3", "4e-3–1.6e-2", "1.6e-2–6.4e-2", ">6.4e-2"]
    bf16_14 = [71.4, 17.7, 0.0, 0.0, 0.0, 0.0]         # measured 2026-08-28 (merged step-14 vs base, bf16 view)
    fp32_4_bf16view = [80.5, 63.7, 30.1, 0.78, 0.0, 0.0]
    fp32_4_exact = [93.7, 93.3, 92.3, 91.7, 92.8, 96.3]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = range(len(bins)); w = 0.27
    ax.bar([i - w for i in x], bf16_14, w, color=C_BF16, label="bf16 masters, after 14 steps (merged, bf16 view)")
    ax.bar([i for i in x], fp32_4_bf16view, w, color="#9DBBD3", label="fp32 masters, after 4 steps (merged → bf16 view)")
    ax.bar([i + w for i in x], fp32_4_exact, w, color=C_FP32, label="fp32 masters, after 4 steps (exact fp32 shards)")
    for i, v in enumerate(fp32_4_exact):
        ax.annotate(f"{v:.0f}%", (i + w, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=C_INK2)
    for i, v in enumerate(bf16_14):
        ax.annotate(f"{v:.0f}%", (i - w, v), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8, color=C_INK2)
    ax.set_xticks(list(x)); ax.set_xticklabels(bins); ax.set_ylabel("% of elements changed vs the SFT base"); ax.set_xlabel("|w| bin of the base weight")
    ax.set_title("Which weights moved: bf16 masters freeze everything above |w| ≈ 1e-3; fp32 masters move ~92 % in 4 steps", color=C_INK, fontsize=10.5, loc="left")
    ax.legend(fontsize=8.5, loc="upper right"); fig.tight_layout(); fig.savefig(out / "02_weight_change_by_magnitude.png"); plt.close(fig)


def plot_outcomes(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "fp32", "fp32 run"), (axes[1], "bf16", "bf16 run")):
        rows = runs[key]["tables"]["per_step"]; xs = [r["step"] for r in rows]
        bottom = [0.0] * len(rows)
        for lab in OUTCOME_ORDER:
            ys = [100 * r["shares"][lab] for r in rows]
            ax.bar(xs, ys, bottom=bottom, color=OUTCOME_C[lab], width=0.8, label=lab, edgecolor="white", linewidth=0.6, hatch=OUTCOME_HATCH.get(lab, ""))
            bottom = [b + y for b, y in zip(bottom, ys)]
        ax.set_title(f"Episode outcomes per step — {title}", color=C_INK, fontsize=10.5, loc="left"); ax.set_xlabel("optimisation step"); ax.set_xticks(range(0, 21, 4))
    axes[0].set_ylabel("% of the step's 72 episodes"); axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(out / "03_outcome_shares.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)
    for ax, key, title in ((axes[0], "fp32", "fp32 run"), (axes[1], "bf16", "bf16 run")):
        rows = runs[key]["tables"]["per_step"]; xs = [r["step"] for r in rows]
        pos_b = [0.0] * len(rows); neg_b = [0.0] * len(rows)
        for lab in OUTCOME_ORDER:
            ys = [r["reward_by_outcome"][lab] for r in rows]
            pos = [max(y, 0) for y in ys]; neg = [min(y, 0) for y in ys]
            ax.bar(xs, pos, bottom=pos_b, color=OUTCOME_C[lab], width=0.8, label=lab, edgecolor="white", linewidth=0.6, hatch=OUTCOME_HATCH.get(lab, ""))
            ax.bar(xs, neg, bottom=neg_b, color=OUTCOME_C[lab], width=0.8, edgecolor="white", linewidth=0.6, hatch=OUTCOME_HATCH.get(lab, ""))
            pos_b = [b + y for b, y in zip(pos_b, pos)]; neg_b = [b + y for b, y in zip(neg_b, neg)]
        ax.plot(xs, [r["reward"] for r in rows], color=C_INK, lw=1.8, marker="o", ms=3, label="step mean reward")
        ax.axhline(0, color=C_INK2, lw=0.8)
        ax.set_title(f"Where the step reward comes from — {title}", color=C_INK, fontsize=10.5, loc="left"); ax.set_xlabel("optimisation step"); ax.set_xticks(range(0, 21, 4))
    axes[0].set_ylabel("contribution to the step mean reward"); axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout(); fig.savefig(out / "04_reward_decomposition.png"); plt.close(fig)


def plot_abstention(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    for d, c, lab in ((runs["fp32"], C_FP32, "fp32"), (runs["bf16"], C_BF16, "bf16")):
        rows = d["tables"]["per_step"]; xs = [r["step"] for r in rows]
        axes[0].plot(xs, [100 * r["abstain_rate"] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=f"{lab}: abstention rate")
        axes[1].plot(xs, [100 * r["abstain_pos_share"] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=f"{lab}: share of positive reward from abstention")
    axes[0].axhline(15.6, color=C_INK2, lw=1, ls="--"); axes[0].annotate("ook-task share in the pool (15.6 %)", (0.5, 16.2), fontsize=8, color=C_INK2)
    axes[0].set_title("Abstention rate per step (all task kinds)", color=C_INK, fontsize=10.5, loc="left"); axes[0].set_ylabel("% of episodes"); axes[0].set_xlabel("optimisation step")
    axes[1].set_title("How much of the positive reward is abstention", color=C_INK, fontsize=10.5, loc="left"); axes[1].set_ylabel("% of positive reward"); axes[1].set_xlabel("optimisation step")
    for ax in axes: ax.set_xticks(range(0, 21, 4)); ax.legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "05_abstention_trap.png"); plt.close(fig)

    # terminal reward of over-abstention episodes (the gate was blind)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    vals = collections.Counter(round(float(r.get("terminal_reward", 0) or 0), 3) for r in runs["fp32"]["slim"]
                               if r.get("task_kind") != "ook" and str(r.get("outcome_kind", "")).startswith("defer_ook"))
    ks = sorted(vals); ax.bar([str(k) for k in ks], [vals[k] for k in ks], color=OUTCOME_C["abstain (answerable)"], width=0.6)
    for i, k in enumerate(ks): ax.annotate(str(vals[k]), (i, vals[k]), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8.5, color=C_INK2)
    ax.set_title("Terminal reward paid on abstentions of ANSWERABLE/corrupt cases (fp32 run, should be 0.0)", color=C_INK, fontsize=10, loc="left")
    ax.set_xlabel("terminal_reward (= the r_ook ramp value of the step)"); ax.set_ylabel("episodes")
    fig.tight_layout(); fig.savefig(out / "06_ook_gate_bug_evidence.png"); plt.close(fig)


def plot_dx_and_forfeits(runs, out):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for d, c, lab in ((runs["fp32"], C_FP32, "fp32"), (runs["bf16"], C_BF16, "bf16")):
        rows = d["tables"]["per_step"]; xs = [r["step"] for r in rows]
        axes[0].plot(xs, [100 * r["dx_hit"] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=lab)
        axes[1].plot(xs, [100 * r["forfeit_eps"] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=lab)
        axes[2].plot(xs, [100 * r["shares"]["format failure"] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=lab)
    axes[0].set_title("Diagnosis hit rate (dx_score ≥ 0.85) among dx attempts", color=C_INK, fontsize=10, loc="left"); axes[0].set_ylabel("%")
    axes[1].set_title("Episodes with ≥ 1 forfeited turn", color=C_INK, fontsize=10, loc="left"); axes[1].axhline(50, color=C_INK2, lw=1, ls="--"); axes[1].annotate("reward_health rail 50 %", (0.5, 51), fontsize=8, color=C_INK2); axes[1].set_ylabel("%")
    axes[2].set_title("Format-failure episodes", color=C_INK, fontsize=10, loc="left"); axes[2].set_ylabel("%")
    for ax in axes: ax.set_xlabel("optimisation step"); ax.set_xticks(range(0, 21, 4)); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "07_dx_forfeit_format.png"); plt.close(fig)


def plot_forfeit_taxonomy(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    for ax, key in ((axes[0], "fp32"), (axes[1], "bf16")):
        tax = runs[key]["forfeits"]; steps = sorted(int(k) for k in tax["per_step_phase"])
        for ph, c in (("history", "#2F9E5B"), ("workup", C_FP32 if key == "fp32" else C_BF16), ("gate", "#7B4FC2")):
            ax.plot(steps, [tax["per_step_phase"][k].get(ph, 0) / 72 for k in map(str, steps)] if isinstance(next(iter(tax["per_step_phase"])), str) else
                    [tax["per_step_phase"][k].get(ph, 0) / 72 for k in steps], color=c, lw=2, marker="o", ms=3.5, label=f"{ph}")
        ax.set_title(f"Forfeited (invalid) turns per episode by env phase — {key}", color=C_INK, fontsize=10, loc="left"); ax.set_xlabel("optimisation step"); ax.set_ylabel("invalid turns / episode")
        ax.set_xticks(range(0, 21, 4)); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(out / "08_forfeits_by_phase.png"); plt.close(fig)


def plot_collisions_and_as(runs, out, collision_turn_rows):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    for key, c in (("fp32", C_FP32), ("bf16", C_BF16)):
        rows = collision_turn_rows[key]
        axes[0].plot([r[0] for r in rows], [r[1] for r in rows], color=c, lw=2, marker="o", ms=3.5, label=f"{key}: turns with a sibling")
    axes[0].axvspan(1.5, 6.5, color="#2F9E5B", alpha=0.08); axes[0].annotate("history", (2, 5), color="#2F9E5B", fontsize=9)
    axes[0].axvspan(6.5, 13.5, color="#1D6FB8", alpha=0.06); axes[0].annotate("history→workup", (7, 5), color="#1D6FB8", fontsize=9)
    axes[0].annotate("later workup + gate: singleton states", (14.5, 5), color=C_INK2, fontsize=9)
    axes[0].set_title("GiGPO step-group collisions by turn index (turn 1 = shared opener, excluded)", color=C_INK, fontsize=10, loc="left")
    axes[0].set_xlabel("turn index within the episode"); axes[0].set_ylabel("% of turns with ≥ 1 sibling"); axes[0].legend(fontsize=8.5)
    s = runs["fp32"]["as_stats"]; h = s["hist"]; ks = sorted(h)
    axes[1].bar([f"{0.5*k:.1f}–{0.5*(k+1):.1f}" if k < 8 else "≥4.0" for k in ks], [h[k] for k in ks], color=C_FP32, width=0.7)
    axes[1].set_title(f"|A^S| on rows where it is non-zero (fp32 run; {s['nonzero_share']*100:.0f} % of rows)", color=C_INK, fontsize=10, loc="left")
    axes[1].set_xlabel("|step advantage|"); axes[1].set_ylabel("rows"); axes[1].tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig(out / "09_collisions_and_step_advantage.png"); plt.close(fig)


def plot_time(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), sharey=True)
    for ax, key in ((axes[0], "fp32"), (axes[1], "bf16")):
        m = runs[key]["metrics"]; xs = [r["step"] for r in m]
        parts = [("timing_s/gen", "rollout (env + vLLM)", "#9DBBD3"), ("timing_s/old_log_prob", "old log-prob", "#C9C2DE"), ("timing_s/ref", "ref log-prob", "#7B4FC2"), ("timing_s/update_actor", "actor update", C_FP32 if key == "fp32" else C_BF16)]
        bottom = [0.0] * len(m)
        for k, lab, c in parts:
            ys = [r.get(k, 0) for r in m]; ax.bar(xs, ys, bottom=bottom, color=c, width=0.8, label=lab, edgecolor="white", linewidth=0.6); bottom = [b + y for b, y in zip(bottom, ys)]
        ax.set_title(f"Seconds per optimisation step — {key} ({'4×H200' if key == 'fp32' else '4×H200'}, PPO_MICRO=1)", color=C_INK, fontsize=10, loc="left"); ax.set_xlabel("optimisation step"); ax.set_xticks(range(0, 21, 4))
    axes[0].set_ylabel("seconds"); axes[1].legend(fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(out / "10_step_time.png"); plt.close(fig)


def collision_turn_table(run: Path, gamma=0.99):
    recs = jsonl(run / "episodes" / "trajectories.jsonl")
    groups = collections.defaultdict(list)
    for r in recs:
        m = r.get("meta", {}) or {}; groups[(m.get("global_step"), m.get("pmcid"), m.get("task_kind"))].append(r)
    T = collections.defaultdict(lambda: [0, 0])
    for key, rs in groups.items():
        if len(rs) < 2: continue
        by_anchor = collections.defaultdict(lambda: dict(rollouts=set(), idx=[]))
        for ri, r in enumerate(rs):
            for k, t in enumerate(r.get("turns", [])):
                if k == 0: continue
                a = by_anchor[t.get("anchor")]; a["rollouts"].add(ri); a["idx"].append(k + 1); T[k + 1][0] += 1
        for a in by_anchor.values():
            if len(a["rollouts"]) >= 2:
                for ti in a["idx"]: T[ti][1] += 1
    return [(ti, 100 * v[1] / v[0]) for ti, v in sorted(T.items()) if v[0] >= 20]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", type=Path, required=True); ap.add_argument("--bf16", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    try: sys.stdout.reconfigure(encoding="utf-8")
    except Exception: pass
    out = a.out / "plots"; out.mkdir(parents=True, exist_ok=True)
    runs = {"fp32": load_run(a.fp32), "bf16": load_run(a.bf16)}
    tables = {}
    for key, d in runs.items():
        d["tables"] = per_step_tables(d); d["forfeits"] = forfeit_taxonomy(d); d["cases"] = case_table(d); d["search"] = search_effect(d); d["as_stats"] = as_stats(d)
        tables[key] = {"per_step": d["tables"]["per_step"], "forfeits": {k: v for k, v in d["forfeits"].items() if k != "per_step_phase"},
                       "forfeits_per_step_phase": d["forfeits"]["per_step_phase"], "cases": d["cases"], "search": d["search"],
                       "as_stats": {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in d["as_stats"].items()},
                       "pad_rows": sum(1 for r in d["adv"] if r.get("pad_dup")), "adv_rows": len(d["adv"])}
    coll = {key: collision_turn_table(p) for key, p in (("fp32", a.fp32), ("bf16", a.bf16))}
    tables["collision_by_turn"] = coll
    plot_dynamics(runs, out); plot_precision(out); plot_outcomes(runs, out); plot_abstention(runs, out)
    plot_dx_and_forfeits(runs, out); plot_forfeit_taxonomy(runs, out); plot_collisions_and_as(runs, out, coll); plot_time(runs, out)
    (a.out / "tables.json").write_text(json.dumps(tables, indent=1, default=str), encoding="utf-8")
    # console summary the report quotes
    for key in ("fp32", "bf16"):
        d = runs[key]; f = d["forfeits"]
        print(f"=== {key}: forfeits by phase {f['invalid_by_phase']} | categories {f['invalid_by_category'][:8]}")
        for cat, ex in list(f["examples"].items())[:8]:
            print("   ", cat, "->", ex[0])
        print("    search effect:", d["search"]); print("    A^S:", {k: v for k, v in d["as_stats"].items() if k != "hist"})
        print("    never-solved cases:", [(c["pmcid"], c["task_kind"], c["dx_attempts"]) for c in d["cases"] if c["dx_attempts"] >= 5 and c["dx_hit"] == 0][:12])
        print("    best cases:", [(c["pmcid"], c["task_kind"], round(c["dx_hit"], 2), c["dx_attempts"]) for c in sorted(d["cases"], key=lambda c: -c["dx_hit"])[:6]])
    print("plots:", sorted(p.name for p in out.glob("*.png")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
