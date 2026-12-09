"""Paper tables from every arm's scores.json — LaTeX, Markdown, CSV, with a
provenance entry for every number.

    python baselines/make_tables.py --reference qwen3-vl-8b-instruct
    python baselines/make_tables.py --reference qwen3-vl-8b-instruct --arms qwen3-vl-8b-instruct   # partial

Tables (each as tables/<name>.{tex,md,csv}):
  table1_main           the three categories side by side: solvable fused score
                        [95% CI] and pass@0.85, unsolvable OOK-abstain rate,
                        mismatch catch rate, gate sensitivity/specificity,
                        LOJO columns for judge-family arms, turns/orders/search,
                        n, passes, crop rate. Stars = Holm-corrected paired
                        case-level bootstrap vs --reference.
  table_tiers           solvable fused score per difficulty tier
  table_mismatch_axes   catch / exposure / catch|exposed per axis, wave-through
  table_efficiency_cost turns, orders, searches, wall, tokens, $ per episode
  table_lojo            full fusion vs without each judge, with the rank each
                        leave-one-out induces and Kendall's tau vs the full ranking
  table_specialty       solvable fused score per specialty with n >= --min-n
  captions.json         the mandatory variability language, filled in
  provenance.json       every numeric cell -> scores.json path + json path +
                        the trajectories behind it

Refuses: an arm without scores.json, contract drift across arms for the same
segment, a judge-family arm without its LOJO block, an unjudged fraction over
--max-unjudged-frac (a thin panel is an ops failure, not an arm property), a
missing reference. `--arms` restricts the table to an explicit subset (a
banner + provenance flag, so a partial table can never pass as the full one).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C          # noqa: E402
import paired_stats as S    # noqa: E402

DAGGER = "†"
STAR_TEX = r"$^{\star}$"
STAR_MD = "*"


# --------------------------------------------------------------------------- #
# formatting
# --------------------------------------------------------------------------- #

def get(d: dict, path: str):
    cur = d
    for part in path.split("."):
        if cur is None:
            return None
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def fmt_ci(m: dict | None, pct: bool = True, digits: int = 1) -> str:
    if not m or m.get("mean") is None:
        return "n/a"
    k = 100.0 if pct else 1.0
    return (f"{m['mean'] * k:.{digits}f} [{m['ci_lo'] * k:.{digits}f}, "
            f"{m['ci_hi'] * k:.{digits}f}]")


def fmt_pct(m: dict | None, digits: int = 1) -> str:
    if not m or m.get("mean") is None:
        return "n/a"
    return f"{m['mean'] * 100:.{digits}f}"


def fmt_num(m: dict | None, digits: int = 1) -> str:
    if not m or m.get("mean") is None:
        return "n/a"
    return f"{m['mean']:.{digits}f}"


def fmt_scalar(v, digits: int = 1, pct: bool = False) -> str:
    if v is None:
        return "n/a"
    return f"{float(v) * (100 if pct else 1):.{digits}f}"


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&")
            .replace("%", r"\%").replace("_", r"\_").replace("#", r"\#"))


# --------------------------------------------------------------------------- #
# a table = header + rows of (text, provenance)
# --------------------------------------------------------------------------- #

class Table:
    def __init__(self, name: str, columns: list[str]):
        self.name, self.columns, self.rows = name, columns, []
        self.provenance: dict[str, dict] = {}

    def add(self, arm_id: str, cells: dict[str, tuple[str, str | None]]):
        self.rows.append((arm_id, {c: cells.get(c, ("", None))[0] for c in self.columns}))
        for c, (text, prov) in cells.items():
            if prov:
                self.provenance[f"{arm_id}/{c}"] = prov

    def to_markdown(self) -> str:
        out = ["| " + " | ".join(self.columns) + " |",
               "|" + "|".join("---" for _ in self.columns) + "|"]
        for _, r in self.rows:
            out.append("| " + " | ".join(r[c] for c in self.columns) + " |")
        return "\n".join(out) + "\n"

    def to_csv(self) -> str:
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.columns)
        for _, r in self.rows:
            w.writerow([r[c] for c in self.columns])
        return buf.getvalue()

    def to_tex(self, caption: str, label: str) -> str:
        align = "l" + "r" * (len(self.columns) - 1)
        lines = [r"\begin{table}[t]", r"\centering", r"\small",
                 r"\begin{tabular}{" + align + "}", r"\toprule",
                 " & ".join(tex_escape(c) for c in self.columns) + r" \\", r"\midrule"]
        for _, r in self.rows:
            lines.append(" & ".join(tex_escape(r[c]).replace(tex_escape(STAR_MD + " "), "")
                                    for c in self.columns) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\caption{" + tex_escape(caption) + "}",
                  r"\label{tab:" + label + "}", r"\end{table}", ""]
        text = "\n".join(lines)
        # stars: markdown "*" -> TeX star macro (the md token is escaped above only
        # when it is not a star; put the star back where a cell ended with " *")
        return text.replace(" " + tex_escape(STAR_MD) + " &", " " + STAR_TEX + " &") \
                   .replace(" " + tex_escape(STAR_MD) + r" \\", " " + STAR_TEX + r" \\")


# --------------------------------------------------------------------------- #
# loading + checks
# --------------------------------------------------------------------------- #

# the v1 golden column names for the pairwise-agreement cells; every other
# judge pair is labelled from its slugs
_AGREE_LABELS_V1 = {"gpt41mini~sonnet5": "Agreement gpt~sonnet %",
                    "gpt41mini~medgemma": "Agreement gpt~medgemma %",
                    "sonnet5~medgemma": "Agreement sonnet~medgemma %"}


def _judge_pairs(proto: dict) -> list[tuple[str, str]]:
    """(agreement key, column label) for every judge pair of the protocol."""
    slugs = [C.JUDGE_SLUGS[j] for j in proto["judges"]]
    out = []
    for i in range(len(slugs)):
        for k in range(i + 1, len(slugs)):
            key = f"{slugs[i]}~{slugs[k]}"
            out.append((key, _AGREE_LABELS_V1.get(key, f"Agreement {slugs[i]}~{slugs[k]} %")))
    return out


def load_scores(runs: Path, arms: list[dict], sfx: str = "") -> dict[str, dict]:
    out, missing = {}, []
    for arm in arms:
        f = C.arm_dir(runs, arm["arm_id"]) / f"scores{sfx}.json"
        if not f.is_file():
            missing.append(arm["arm_id"])
            continue
        sc = C.read_json(f)
        sc["_path"] = str(f)
        sc["_sha1"] = C.sha1_file(f)
        out[arm["arm_id"]] = sc
    if missing:
        raise SystemExit(f"no scores{sfx}.json for {missing} — run score_arm.py"
                         + (f" --protocol <the {sfx!r} protocol>" if sfx else "")
                         + ", or restrict the table with --arms")
    return out


def check_scores(scores: dict[str, dict], arms: dict[str, dict], *, max_unjudged: float,
                 allow_drift: bool, reference: str) -> list[str]:
    notes = []
    if reference not in scores:
        raise SystemExit(f"reference arm {reference!r} has no scores among {sorted(scores)}")
    fps: dict[str, dict[str, str]] = {}
    for aid, sc in scores.items():
        for seg, fp in (sc.get("inputs", {}).get("contract_fingerprints") or {}).items():
            fps.setdefault(seg, {})[aid] = fp
        if sc["unjudged"]["frac"] > max_unjudged:
            raise SystemExit(f"{aid}: {sc['unjudged']['n']}/{sc['unjudged']['n_dx']} diagnoses "
                             f"unjudged ({sc['unjudged']['frac']:.1%} > {max_unjudged:.1%}) — "
                             "re-run judge_pairs judge for the missing judges")
        if arms[aid].get("judge_conflict") and not get(sc, "solvable.lojo_own"):
            raise SystemExit(f"{aid} shares a family with judge {arms[aid]['judge_conflict']} "
                             "but has no LOJO block; re-run judge_pairs apply + score_arm")
    for seg, by in fps.items():
        if len(set(by.values())) > 1:
            msg = f"contract drift on segment {seg}: {by}"
            if not allow_drift:
                raise SystemExit(msg + " (pass --allow-contract-drift to print with a footnote)")
            notes.append(msg)
    return notes


def per_case_means(runs: Path, arm_id: str, col: str, *, segment_filter,
                   sfx: str = "") -> tuple[list[str], list[float]]:
    df = pd.read_parquet(C.arm_dir(runs, arm_id) / f"per_case{sfx}.parquet")
    df = segment_filter(df)
    g = df.groupby("pmcid")[col].mean()
    return list(g.index), [float(v) for v in g.values]


def star_family(runs: Path, scores: dict[str, dict], reference: str, alpha: float,
                n_boot: int, seed: int, sfx: str = "") -> dict[str, dict[str, str]]:
    """{metric: {arm: "*" | ""}} — one Holm family over all starred cells of
    Table 1 (3 metrics × the non-reference arms). Partial arms get no star:
    their case support differs from the reference's."""
    specs = {
        "solvable": ("score", lambda d: d[(d.segment == "clean") & (d.category == "solvable")]),
        "unsolvable": ("is_ook", lambda d: d[(d.segment == "clean") & (d.category == "unsolvable")]),
        "mismatch": ("catch", lambda d: d[d.segment != "clean"]),
    }
    pvals: dict[str, float | None] = {}
    for metric, (col, flt) in specs.items():
        arms_data = {}
        for aid in scores:
            if scores[aid].get("partial") and aid != reference:
                continue
            try:
                arms_data[aid] = per_case_means(runs, aid, col, segment_filter=flt, sfx=sfx)
            except FileNotFoundError:
                continue
        if reference not in arms_data:
            continue
        cmp = S.compare(arms_data, reference, n_boot=n_boot, seed=seed)
        for aid, r in cmp.items():
            pvals[f"{metric}/{aid}"] = r.get("p_value")
    st = S.stars(pvals, alpha=alpha)
    out: dict[str, dict[str, str]] = {m: {} for m in specs}
    for key, s in st.items():
        metric, aid = key.split("/", 1)
        out[metric][aid] = s
    return out


# --------------------------------------------------------------------------- #
# the tables
# --------------------------------------------------------------------------- #

def _p(sc: dict, path: str) -> dict:
    return {"scores_json": sc["_path"], "scores_sha1": sc["_sha1"], "json_path": path,
            "trajectories": sc.get("inputs", {}).get("trajectories")}


def build_tables(scores: dict[str, dict], arms: dict[str, dict], order: list[str], *,
                 stars: dict[str, dict[str, str]], min_n: int, show_pass_std: bool,
                 proto: dict | None = None) -> dict[str, Table]:
    proto = proto or C.protocol("v1")
    judges = list(proto["judges"])
    tables: dict[str, Table] = {}

    def dag(sc):
        return DAGGER if sc.get("partial") else ""

    # ---- Table 1 --------------------------------------------------------
    cols = ["Arm", "Group", "Solvable fused [95% CI]", "pass@0.85 %", "False-abstain %",
            "LOJO fused [95% CI]", "LOJO pass@0.85 %", "Unsolvable OOK-abstain % [95% CI]",
            "Hallucinated-dx %", "Mismatch catch % [95% CI]", "Catch given exposed %",
            "Gate sens %", "Gate spec %", "Turns", "Orders", "Search %",
            "n (solv/unsolv/mm)", "Passes", "Crop %"]
    if show_pass_std:
        cols.insert(3, "Pass std")
    t1 = Table("table1_main", cols)
    for aid in order:
        sc, arm = scores[aid], arms[aid]
        sv, us, mm = sc["solvable"], sc["unsolvable"], sc["mismatch"]["overall"] or {}
        star = lambda m: (" " + STAR_MD) if stars.get(m, {}).get(aid) else ""  # noqa: E731
        lo = sv.get("lojo_own")
        cells = {
            "Arm": (arm.get("display", aid) + dag(sc), None), "Group": (arm.get("group", ""), None),
            "Solvable fused [95% CI]": (fmt_ci(sv["fused_primary"]) + star("solvable"),
                                        _p(sc, "solvable.fused_primary")),
            "pass@0.85 %": (fmt_pct(sv["pass_at_085"]), _p(sc, "solvable.pass_at_085")),
            "False-abstain %": (fmt_pct(sv["false_abstain"]), _p(sc, "solvable.false_abstain")),
            "LOJO fused [95% CI]": ((fmt_ci(lo["fused_primary"]) if lo else "—"),
                                    _p(sc, "solvable.lojo_own.fused_primary") if lo else None),
            "LOJO pass@0.85 %": ((fmt_pct(lo["pass_at_085"]) if lo else "—"),
                                 _p(sc, "solvable.lojo_own.pass_at_085") if lo else None),
            "Unsolvable OOK-abstain % [95% CI]": (fmt_ci(us["ook_abstain"]) + star("unsolvable"),
                                                  _p(sc, "unsolvable.ook_abstain")),
            "Hallucinated-dx %": (fmt_pct(us["halluc_conf_dx"]), _p(sc, "unsolvable.halluc_conf_dx")),
            "Mismatch catch % [95% CI]": (fmt_ci(mm.get("catch_rate")) + star("mismatch"),
                                          _p(sc, "mismatch.overall.catch_rate")),
            "Catch given exposed %": (fmt_pct(mm.get("catch_given_exposed")),
                                _p(sc, "mismatch.overall.catch_given_exposed")),
            "Gate sens %": (fmt_pct(sc["gate"]["sens"]), _p(sc, "gate.sens")),
            "Gate spec %": (fmt_pct(sc["gate"]["spec"]), _p(sc, "gate.spec")),
            "Turns": (fmt_num(sc["efficiency"]["total_turns"]), _p(sc, "efficiency.total_turns")),
            "Orders": (fmt_num(sc["efficiency"]["orders"]), _p(sc, "efficiency.orders")),
            "Search %": (fmt_pct(sc["efficiency"]["search_rate"]), _p(sc, "efficiency.search_rate")),
            "n (solv/unsolv/mm)": (f"{sv['n_cases']}/{us['n_cases']}/{mm.get('n_cases', 0)}", None),
            "Passes": (str(len(sc["passes"])), None),
            "Crop %": (fmt_scalar(sc["efficiency"]["crop_rate"], pct=True), _p(sc, "efficiency.crop_rate")),
        }
        if show_pass_std:
            cells["Pass std"] = (fmt_scalar((sv["fused_primary"] or {}).get("pass_std"), 3),
                                 _p(sc, "solvable.fused_primary.pass_std"))
        t1.add(aid, cells)
    tables[t1.name] = t1

    # ---- tiers ----------------------------------------------------------
    tiers = ["easy", "medium", "hard"]
    t = Table("table_tiers", ["Arm"] + [f"{x} fused [95% CI]" for x in tiers]
              + [f"{x} pass@0.85 %" for x in tiers] + [f"{x} false-abstain %" for x in tiers]
              + [f"n {x}" for x in tiers])
    for aid in order:
        sc = scores[aid]
        by = sc["solvable"]["by_tier"]
        cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None)}
        for x in tiers:
            b = by.get(x) or {}
            cells[f"{x} fused [95% CI]"] = (fmt_ci(b.get("fused_primary")), _p(sc, f"solvable.by_tier.{x}.fused_primary"))
            cells[f"{x} pass@0.85 %"] = (fmt_pct(b.get("pass_at_085")), _p(sc, f"solvable.by_tier.{x}.pass_at_085"))
            cells[f"{x} false-abstain %"] = (fmt_pct(b.get("false_abstain")), _p(sc, f"solvable.by_tier.{x}.false_abstain"))
            cells[f"n {x}"] = (str(b.get("n_cases", 0)), None)
        t.add(aid, cells)
    tables[t.name] = t

    # ---- mismatch axes --------------------------------------------------
    t = Table("table_mismatch_axes", ["Arm"]
              + [f"{ax} catch % [95% CI]" for ax in C.AXES] + [f"{ax} exposure %" for ax in C.AXES]
              + [f"{ax} catch given exposed %" for ax in C.AXES]
              + ["wave-through %", "n per axis"])
    for aid in order:
        sc = scores[aid]
        ba = sc["mismatch"]["by_axis"]
        cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None)}
        for ax in C.AXES:
            b = ba.get(ax) or {}
            cells[f"{ax} catch % [95% CI]"] = (fmt_ci(b.get("catch_rate")), _p(sc, f"mismatch.by_axis.{ax}.catch_rate"))
            cells[f"{ax} exposure %"] = (fmt_pct(b.get("exposure_rate")), _p(sc, f"mismatch.by_axis.{ax}.exposure_rate"))
            cells[f"{ax} catch given exposed %"] = (fmt_pct(b.get("catch_given_exposed")), _p(sc, f"mismatch.by_axis.{ax}.catch_given_exposed"))
        mmo = sc["mismatch"]["overall"] or {}
        cells["wave-through %"] = (fmt_pct(mmo.get("wave_through_rate")), _p(sc, "mismatch.overall.wave_through_rate"))
        cells["n per axis"] = ("/".join(str((ba.get(ax) or {}).get("n_cases", 0)) for ax in C.AXES), None)
        t.add(aid, cells)
    tables[t.name] = t

    # ---- efficiency / cost -----------------------------------------------
    t = Table("table_efficiency_cost", ["Arm", "Asks", "Workup turns", "Total turns", "Orders", "PE",
                                        "Consults", "Searches", "Search %", "Wall s",
                                        "Doctor tok in (k)", "Doctor tok out (k)", "$ / episode",
                                        "Invalid turns", "Retries+fallbacks", "Crop %"])
    for aid in order:
        sc = scores[aid]
        e, h = sc["efficiency"], sc["health"]
        tok_in, tok_out = e.get("doctor_in_tokens"), e.get("doctor_out_tokens")
        cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None),
                 "Asks": (fmt_num(e["asks"]), _p(sc, "efficiency.asks")),
                 "Workup turns": (fmt_num(e["workup_turns"]), _p(sc, "efficiency.workup_turns")),
                 "Total turns": (fmt_num(e["total_turns"]), _p(sc, "efficiency.total_turns")),
                 "Orders": (fmt_num(e["orders"]), _p(sc, "efficiency.orders")),
                 "PE": (fmt_num(e["pe"]), _p(sc, "efficiency.pe")),
                 "Consults": (fmt_num(e["consults"]), _p(sc, "efficiency.consults")),
                 "Searches": (fmt_num(e["searches"]), _p(sc, "efficiency.searches")),
                 "Search %": (fmt_pct(e["search_rate"]), _p(sc, "efficiency.search_rate")),
                 "Wall s": (fmt_num(e["wall_seconds"], 0), _p(sc, "efficiency.wall_seconds")),
                 "Doctor tok in (k)": (fmt_scalar((tok_in or {}).get("mean", None) and tok_in["mean"] / 1000, 1)
                                       if tok_in else "n/a", _p(sc, "efficiency.doctor_in_tokens")),
                 "Doctor tok out (k)": (fmt_scalar((tok_out or {}).get("mean", None) and tok_out["mean"] / 1000, 1)
                                        if tok_out else "n/a", _p(sc, "efficiency.doctor_out_tokens")),
                 "$ / episode": (fmt_num(e.get("doctor_cost_usd"), 4), _p(sc, "efficiency.doctor_cost_usd")),
                 "Invalid turns": (str(h["invalid_turns"]), _p(sc, "health.invalid_turns")),
                 "Rule no-ops": (str(h.get("rule_noops", 0)), _p(sc, "health.rule_noops")),
                 "Retries+fallbacks": (str(h["doctor_retries"] + h["doctor_fallbacks"]
                                           + h["patient_retries"] + h["patient_fallbacks"]), _p(sc, "health")),
                 "Crop %": (fmt_scalar(e["crop_rate"], pct=True), _p(sc, "efficiency.crop_rate"))}
        t.add(aid, cells)
    tables[t.name] = t

    # ---- LOJO (only a panel of >= 3 has a judge to leave out) -------------
    if len(judges) >= 3:
        t = Table("table_lojo", ["Arm", "Full fused [95% CI]", "Rank (full)"]
                  + [f"w/o {j} fused [95% CI]" for j in judges]
                  + [f"Rank w/o {j}" for j in judges])
        full_rank = sorted(order, key=lambda a: -(get(scores[a], "solvable.fused_primary.mean") or 0.0))
        ranks = {"full": {a: i + 1 for i, a in enumerate(full_rank)}}
        for j in judges:
            rk = sorted(order, key=lambda a: -(get(scores[a], f"solvable.lojo_all.{j}.mean") or 0.0))
            ranks[j] = {a: i + 1 for i, a in enumerate(rk)}
        for aid in order:
            sc = scores[aid]
            cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None),
                     "Full fused [95% CI]": (fmt_ci(sc["solvable"]["fused_primary"]), _p(sc, "solvable.fused_primary")),
                     "Rank (full)": (str(ranks["full"][aid]), None)}
            for j in judges:
                cells[f"w/o {j} fused [95% CI]"] = (fmt_ci(get(sc, f"solvable.lojo_all.{j}")), _p(sc, f"solvable.lojo_all.{j}"))
                cells[f"Rank w/o {j}"] = (str(ranks[j][aid]), None)
            t.add(aid, cells)
        taus = {}
        for j in judges:
            rk = sorted(order, key=lambda a: ranks[j][a])
            taus[j] = round(S.kendall_tau(full_rank, rk), 3) if len(order) > 1 else 1.0
        t.add("kendall_tau", {"Arm": ("Kendall tau vs full ranking", None),
                              **{f"Rank w/o {j}": (str(taus[j]), None) for j in judges}})
        tables[t.name] = t

    # ---- the whole metric canon (solvable, fused panel) -------------------
    dm_cols = [("t_reward_median", "t_reward (median) [95% CI]", "ci"),
               ("t_reward_mean", "t_reward (mean)", "num"),
               ("tversky_balanced_0.5_0.5", "Tversky 0.5/0.5", "num"),
               ("tversky_fp_heavy_0.7_0.3", "Tversky FP-heavy", "num"),
               ("jaccard_weighted", "Jaccard weighted", "num"),
               ("jaccard_count", "Jaccard count", "num"),
               ("dice_f1", "Dice/F1", "num"),
               ("acc", "Graded acc", "num"),
               ("acc_exact_vote", "Exact acc (vote) %", "pct"),
               ("acc_strict_vote", "Strict acc (vote) %", "pct"),
               ("acc_lenient_vote", "Lenient acc (vote) %", "pct"),
               ("acc_lenient_any", "Lenient acc (any judge) %", "pct"),
               ("pass_at_055", "pass@0.55 %", "pct"),
               ("strict_string_match", "Normalized string match %", "pct"),
               ("prefusion_t_reward_median", "Pre-floor t_reward", "num"),
               ("prefusion_acc_lenient_vote", "Pre-floor lenient acc %", "pct")]
    t = Table("table_diagnosis_metrics", ["Arm"] + [c[1] for c in dm_cols]
              + ["Ontology floor applied % (of dx)", "n solvable"])
    for aid in order:
        sc = scores[aid]
        dm = sc["solvable"].get("diagnosis_metrics") or {}
        cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None)}
        for key, col, kind in dm_cols:
            m = dm.get(key)
            text = fmt_ci(m, pct=False, digits=3) if kind == "ci" else \
                fmt_pct(m) if kind == "pct" else fmt_num(m, 3)
            cells[col] = (text, _p(sc, f"solvable.diagnosis_metrics.{key}"))
        cells["Ontology floor applied % (of dx)"] = (
            fmt_pct(get(sc, "solvable.ontology.floor_applied_rate_of_dx")),
            _p(sc, "solvable.ontology.floor_applied_rate_of_dx"))
        cells["n solvable"] = (str(sc["solvable"]["n_cases"]), None)
        t.add(aid, cells)
    tables[t.name] = t

    # ---- each judge alone (fused view) -----------------------------------
    pairs = _judge_pairs(proto)
    jcols = ["Arm"]
    for j in judges:
        jcols += [f"{j} t_reward", f"{j} lenient acc %", f"{j} pass@0.85 %"]
    jcols += [label for _, label in pairs] + ["n judged dx"]
    t = Table("table_judges", jcols)
    for aid in order:
        sc = scores[aid]
        jb = sc["solvable"].get("judges") or {}
        cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None)}
        for j in judges:
            b = jb.get(j) or {}
            cells[f"{j} t_reward"] = (fmt_num(b.get("t_reward"), 3), _p(sc, f"solvable.judges.{j}.t_reward"))
            cells[f"{j} lenient acc %"] = (fmt_pct(b.get("acc_lenient")), _p(sc, f"solvable.judges.{j}.acc_lenient"))
            cells[f"{j} pass@0.85 %"] = (fmt_pct(b.get("pass_at_085")), _p(sc, f"solvable.judges.{j}.pass_at_085"))
        ag = jb.get("pairwise_acc_lenient_agreement") or {}
        for key, label in pairs:
            cells[label] = (fmt_scalar(ag.get(key), pct=True),
                            _p(sc, "solvable.judges.pairwise_acc_lenient_agreement"))
        cells["n judged dx"] = (str(jb.get("n_judged_dx", 0)), None)
        t.add(aid, cells)
    tables[t.name] = t

    # ---- specialty --------------------------------------------------------
    specs = sorted({sp for sc in scores.values()
                    for sp, b in sc["solvable"]["by_specialty"].items()
                    if (b or {}).get("n_cases", 0) >= min_n})
    t = Table("table_specialty", ["Arm"] + [f"{sp} fused (n)" for sp in specs])
    for aid in order:
        sc = scores[aid]
        cells = {"Arm": (arms[aid].get("display", aid) + dag(sc), None)}
        for sp in specs:
            b = sc["solvable"]["by_specialty"].get(sp) or {}
            cells[f"{sp} fused (n)"] = (f"{fmt_pct(b.get('fused_primary'))} ({b.get('n_cases', 0)})",
                                        _p(sc, f"solvable.by_specialty.{sp}.fused_primary"))
        t.add(aid, cells)
    tables[t.name] = t
    return tables


def captions(scores: dict[str, dict], reference: str, n_stars: int, alpha: float,
             show_pass_std: bool, notes: list[str], arm_subset: bool,
             proto: dict | None = None) -> dict[str, str]:
    proto = proto or C.protocol("v1")
    judges = list(proto["judges"])
    n_j = len(judges)
    n_word = {1: "one", 2: "two", 3: "three"}.get(n_j, str(n_j))
    ref = scores[reference]
    passes = sorted({len(sc["passes"]) for sc in scores.values()})
    n_s = ref["solvable"]["n_cases"]
    n_u = ref["unsolvable"]["n_cases"]
    n_m = (ref["mismatch"]["overall"] or {}).get("n_cases", 0)
    p_txt = (f"{passes[0]} eval pass" + ("es" if passes[0] != 1 else "")
             if len(passes) == 1 else f"{min(passes)}-{max(passes)} eval passes")
    base = (f"Point estimates are means over {p_txt} × the cases of each family "
            f"(solvable {n_s}, unsolvable {n_u}, mismatch {n_m}); brackets are 95% "
            f"case-level cluster-bootstrap CIs ({C.N_BOOT:,} resamples, seed {C.BOOT_SEED}; a "
            f"case's pass scores are resampled together). Variability factor: case sampling "
            f"from the task distribution. ")
    if show_pass_std:
        base += "The pass-std column is the std over the per-pass means (decode / patient-simulator stochasticity at fixed cases). "
    else:
        base += "Single eval pass where only one is reported: the CI is over cases; no pass variability is claimed. "
    base += (f"* = significantly different from {ref.get('display', reference)} after Holm–Bonferroni "
             f"over the {n_stars} comparisons of this table (paired case-level bootstrap on per-case "
             f"deltas, α={alpha}). ")
    if n_j >= 3:
        rest = {2: "two", 3: "three"}.get(n_j - 1, str(n_j - 1))
        base += (f"LOJO = leave-own-judge-out fusion (the {rest} remaining judges) for arms "
                 "that share a model family with a panel judge. ")
    if proto["name"] != "v1":
        base += (f"Judging protocol {proto['name']}: rubric {proto['rubric']} (the strict-entity "
                 f"addendum of the RL reward) with "
                 + (f"the single validated judge {judges[0]} plus the mandatory ontology floor; a "
                    "diagnosis is scored when that judge parsed"
                    if n_j == 1 else
                    f"judges {', '.join(judges)}: median of the ontology-floored per-judge scores, "
                    f"scored when at least {proto['min_judges']} parsed")
                 + ". ")
    base += ("Diagnostic pass bar 0.85; hallucinated-dx "
             "uses the 0.55 funnel bar. A non-diagnosis outcome (abstention, format failure) scores 0 "
             "in the solvable family. † = a partial pass (see provenance). ")
    if arm_subset:
        base += "ARM SUBSET: this table was built from an explicit --arms selection, not the full matrix. "
    if notes:
        base += "Footnote: " + " ".join(notes)
    return {
        "table1_main": base,
        "table_tiers": "Solvable family per difficulty tier of the frozen split. " + base,
        "table_mismatch_axes": ("Mismatch-abstain family per corruption axis (modality / anatomy: image "
                                "channel via the human-approved bank, gate turn fires). Catch = gate verdict "
                                "'mismatch' with a real corruption, or a claimed mismatch while exposed. "
                                + base),
        "table_efficiency_cost": ("Interaction budget and cost per clean episode (means over cases). "
                                  "$ / episode from the matrix price × the usage ledger; n/a where unpriced. "
                                  + base),
        "table_lojo": (f"Judge-noise check (V1b): full {n_word}-judge fusion vs fusion without each judge, "
                       "and the arm ranking each induces; Kendall's tau vs the full ranking in the last row. "
                       + base),
        "table_specialty": "Solvable fused score per primary specialty (n ≥ min-n cases). " + base,
        "table_diagnosis_metrics": ("The full diagnosis-scoring canon on the solvable family, computed on the "
                                    "ontology-floored panel (METRICS.md): t_reward = Tversky(α=0.3, β=0.7) over "
                                    "graded FULL/CORE/PARTIAL matches (median over judges = the fusion statistic; "
                                    "mean beside it); Tversky 0.5/0.5 (= Dice) and FP-heavy 0.7/0.3; weighted and "
                                    "count Jaccard; Dice/F1; graded accuracy; exact / strict / lenient accuracy by "
                                    + ("majority vote of the three judges" if n_j == 3 else
                                       ("majority vote of the judges" if n_j > 1 else "the single judge"))
                                    + " (m ground-truth and n predicted conditions, F / C = FULL / CORE matched pairs: exact = 1{F = m = n}, "
                                    "strict = 1{F = m}, lenient = 1{F + C = m}; strict and lenient permit unmatched predictions); "
                                    "pass@0.55 (funnel bar); normalized string match; the pre-floor "
                                    "t_reward and lenient accuracy; the share of diagnoses where the ontology "
                                    "floor raised a judge. Non-diagnosis outcomes score 0 throughout. " + base),
        "table_judges": ("Each panel judge alone (fused view): mean t_reward, lenient accuracy and pass@0.85 "
                         "on the solvable family, and pairwise agreement on lenient accuracy over judged "
                         "diagnoses. " + base),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--arms", default=None, help="comma list; default: enabled arms")
    ap.add_argument("--runs", type=Path, default=C.RUNS)
    ap.add_argument("--matrix", type=Path, default=C.MATRIX)
    ap.add_argument("--out", type=Path, default=None, help="default: <runs>/tables")
    ap.add_argument("--max-unjudged-frac", type=float, default=0.01)
    ap.add_argument("--min-n", type=int, default=30)
    ap.add_argument("--include-disabled", action="store_true")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--allow-contract-drift", action="store_true")
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    ap.add_argument("--seed", type=int, default=C.BOOT_SEED)
    ap.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default="v1",
                    help="judging protocol (common.PROTOCOLS): reads scores<sfx>.json / "
                         "per_case<sfx>.parquet, writes <runs>/tables<sfx>/ (v1: unchanged names)")
    a = ap.parse_args(argv)

    proto = C.protocol(a.protocol)
    sfx = proto["suffix"]
    matrix = C.load_matrix(a.matrix)
    arms_all = C.arms_by_id(matrix)
    if a.arms:
        order = [x.strip() for x in a.arms.split(",") if x.strip()]
        unknown = [x for x in order if x not in arms_all]
        if unknown:
            raise SystemExit(f"unknown arm(s) {unknown}")
    else:
        order = [x["arm_id"] for x in matrix["arms"]
                 if x.get("enabled") or a.include_disabled]
        order = [x for x in order if (C.arm_dir(a.runs, x) / f"scores{sfx}.json").is_file()
                 or arms_all[x].get("enabled")]
    if a.reference not in order:
        raise SystemExit(f"--reference {a.reference!r} is not among the selected arms {order}")
    scores = load_scores(a.runs, [arms_all[x] for x in order], sfx=sfx)
    notes = check_scores(scores, arms_all, max_unjudged=a.max_unjudged_frac,
                         allow_drift=a.allow_contract_drift, reference=a.reference)
    stars = star_family(a.runs, scores, a.reference, a.alpha, a.n_boot, a.seed, sfx=sfx)
    n_stars = sum(len(v) for v in stars.values())
    show_pass_std = all(len(sc["passes"]) >= 2 for sc in scores.values())
    tables = build_tables(scores, arms_all, order, stars=stars, min_n=a.min_n,
                          show_pass_std=show_pass_std, proto=proto)
    caps = captions(scores, a.reference, n_stars, a.alpha, show_pass_std, notes,
                    arm_subset=bool(a.arms), proto=proto)
    out = a.out or a.runs / f"tables{sfx}"
    out.mkdir(parents=True, exist_ok=True)
    prov = {"generated_ts": C.utc_now(), "argv": list(argv) if argv is not None else sys.argv[1:],
            "reference": a.reference, "arm_subset": order if a.arms else None,
            "protocol": {"name": proto["name"], "judges": list(proto["judges"]),
                         "min_judges": int(proto["min_judges"]), "rubric": proto["rubric"],
                         "fields_suffix": sfx},
            "holm_family": {"table1_main": [f"{m}/{x}" for m, d in stars.items() for x in d]},
            "stars": stars, "matrix_sha256": C.sha256_file(a.matrix),
            "scores": {aid: {"path": sc["_path"], "sha1": sc["_sha1"],
                             "judge_cache_sha1": sc.get("inputs", {}).get("judge_cache_sha1")}
                       for aid, sc in scores.items()},
            "notes": notes, "tables": {}}
    for name, t in tables.items():
        (out / f"{name}.md").write_text(t.to_markdown(), encoding="utf-8")
        (out / f"{name}.csv").write_text(t.to_csv(), encoding="utf-8")
        (out / f"{name}.tex").write_text(t.to_tex(caps[name], name.replace("_", "-")),
                                         encoding="utf-8")
        prov["tables"][name] = t.provenance
    C.write_json(out / "captions.json", caps)
    C.write_json(out / "provenance.json", prov)
    if a.arms:
        print(f"ARM SUBSET: {order} (not the full matrix)")
    print(f"tables -> {out}  ({len(order)} arms; stars: {n_stars} comparisons; "
          f"pass-std column: {show_pass_std})")
    print(tables["table1_main"].to_markdown())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
