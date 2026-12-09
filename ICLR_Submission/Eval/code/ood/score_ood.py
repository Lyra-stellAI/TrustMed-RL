"""OOD scoring under a named judging PROTOCOL, through the main table's own pipeline.

    python ood/score_ood.py --runs ../runs_ood                       # every runs_ood/<dataset>/<arm>/pass*/trajectories.jsonl
    python ood/score_ood.py --runs ../runs_ood --dry-run             # pairs + cost estimate, no call, no write
    python ood/score_ood.py --records <trajectories.jsonl> --profiles <x_profiles.jsonl>
    python ood/score_ood.py --runs ../runs_ood --protocol v2-primary  # gpt-5-mini-v2 instead of the default

DEFAULT PROTOCOL: `v2-41mini` (baselines/common.PROTOCOLS) = gpt-4.1-mini under
rubric v2 + the mandatory ontology floor, min_judges 1, metrics suffix `_v2m` —
the paper's baseline-table metric (2026-09-12) and the RL reward's own judge
under the eval rubric, so train reward and test metric are ONE scorer. Any
name in `common.PROTOCOLS` is accepted (`v2-primary` = gpt-5-mini-v2 / `_v2`;
`v2-panel` = three v2 judges / `_v2p`; `v1` = the frozen three-judge panel).
A protocol writes ONLY its own fields — `panel<sfx>`, `fused_t_reward<sfx>`,
`fused_lojo<sfx>`, `judging<sfx>` — and never touches another protocol's,
exactly as `judge_pairs.apply` does for the main table.

WHY NOT run_eval.py / judge_pairs.py DIRECTLY. `run_eval` drives the frozen v1
panel. `judge_pairs` enumerates the main table's layout
(runs/<arm>/pass<k>/<segment>/, gold = the split's `orpha_name`, arms from
model_matrix.json). OOD runs live in runs_ood/<dataset>/<arm>/pass<k>/ and
their gold is the converted profile's `diagnosis` (no Orphanet name). This
file does the ENUMERATION and calls the SAME `judge` / `ontology` /
`apply_record` functions: one judge cache per dataset
(runs_ood/<dataset>/judge_cache/, deduplicated across arms and passes), same
pair keys, same reply parse, same floor, same fusion. v5 lowered
`panel_judge.MIN_PANEL_JUDGES` in-process and wrote v1 field names from a
v1-rubric gpt-4.1-mini; that path is gone.

WHAT A SUMMARY CONTAINS (`<trajectories>.<protocol>.summary.json`): the
protocol and its rubric sha; episodes / dx / judged; `fused_primary` and
`pass_at_085` on the main table's per-episode score (baselines/score_arm.episode_row:
a judged dx = its fused t_reward, a non-dx outcome = 0, an UNJUDGED dx = excluded),
averaged over the file's episodes -- one pass, so the plain mean; the table statistic
(per-case mean over passes, case-cluster bootstrap CI) is make_tables_ood's, built
from the same per-episode score; `dx_rate`, `fused_given_dx`; `figure_seen` (the
share of the episodes on figure-bearing cases -- every NEJM case, no MedQA or
MTMedDialog case -- in which the doctor's workup actually returned the picture;
None when no case carries one);
the set of `contract_fingerprint`s the file carries (one, or the file mixes
contracts); the `meta.harness` tags; and a health block counted from the turns
themselves (invalid turns, uncharged rule no-ops, charged format forfeits,
gate turns — the last must be 0). A file that carries an abstention
outcome or a record with `budgets.allow_defer` True could abstain and is refused
before any judge is paid (the 2026-09-03 `runs_ood` trajectories are that case).
A trajectory collected by the v5 runner with abstention off (`meta.harness`
ood_env/1, typically `rule_violation=forfeit`) is scored; its harness tag and its
`contract_fingerprint` are in the summary so a table never mixes contracts unseen.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent
for _p in (str(CODE), str(CODE / "baselines"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C          # noqa: E402  baselines/common.py
import judge_pairs as J     # noqa: E402  baselines/judge_pairs.py

DATASETS = ("medqa", "nejm", "mtmeddialog")
DEFAULT_PROTOCOL = "v2-41mini"
MAX_ATTEMPTS = 2            # judge_pairs' default: a failed parse is retried once
HARNESS_TAG = "ood_env/2"   # what run_ood / ood_env stamp on every record of this table


# --------------------------------------------------------------------------- #
# enumeration
# --------------------------------------------------------------------------- #

def profile_gold(profiles: Path) -> dict[str, str]:
    """pmcid -> gold, `score_records.gold_of`'s rule: `orpha_name` when the row
    carries one, else `diagnosis`. The OOD converters leave `orpha_name` null."""
    out: dict[str, str] = {}
    for r in C.iter_jsonl(profiles):
        out[str(r["pmcid"])] = str(r.get("orpha_name") or r.get("diagnosis") or "").strip()
    return out


def profile_gold_form(profiles: Path) -> dict[str, str]:
    """pmcid -> `gold_form` (MTMedDialog: `entity` = a disease entity, `phrase` =
    a symptom list the corpus calls a diagnosis); {} for corpora without it."""
    out: dict[str, str] = {}
    for r in C.iter_jsonl(profiles):
        if r.get("gold_form"):
            out[str(r["pmcid"])] = str(r["gold_form"])
    return out


def dataset_of(path: Path) -> str | None:
    """The `medqa` / `nejm` directory a file sits under, if any."""
    for part in path.resolve().parts:
        if part in DATASETS:
            return part
    return None


def find_runs(root: Path) -> list[tuple[Path, Path]]:
    """[(trajectories.jsonl, profiles.jsonl)] under runs_ood/<dataset>/<arm>/pass*/."""
    out = []
    for rec in sorted(root.rglob("trajectories.jsonl")):
        ds = dataset_of(rec)
        if ds is None:
            print(f"  skipped (no dataset dir in its path): {rec}", file=sys.stderr)
            continue
        prof = ROOT / "data" / "ood" / f"{ds}_profiles.jsonl"
        if not prof.is_file():
            print(f"  skipped (no profiles): {prof}", file=sys.stderr)
            continue
        out.append((rec, prof))
    return out


def refuse_legacy(rec_path: Path) -> None:
    """A trajectory that could abstain -- collected with `--allow-defer`, or carrying
    an abstention outcome -- is not this table's. Refuse it before a judge is paid.
    An older harness tag (v5's ood_env/1, abstention already off) is NOT refused:
    the summary reports the tag and the contract fingerprint instead."""
    bad: Counter = Counter()
    tags: Counter = Counter()
    for rec in C.iter_jsonl(rec_path):
        if (rec.get("budgets") or {}).get("allow_defer"):
            bad["budgets.allow_defer=True"] += 1
        if str((rec.get("final") or {}).get("kind") or "") == "defer_to_human" or \
                str((rec.get("metrics") or {}).get("outcome_kind") or "").startswith("defer"):
            bad["abstention outcome"] += 1
        tags[str((rec.get("meta") or {}).get("harness") or "")] += 1
    if bad:
        raise SystemExit(f"{rec_path}: could abstain, not this table's -- {dict(bad)}. "
                         "Re-run the arm with ood/run_ood.py (no abstention); "
                         "this scorer never grades a trajectory that could abstain.")
    old = {t: n for t, n in tags.items() if t != HARNESS_TAG}
    if old:
        print(f"  note: {rec_path.name} carries harness tag(s) {old} (this package stamps "
              f"{HARNESS_TAG}); abstention is off in it, so it is scored -- compare its "
              "contract_fingerprint before putting it beside an ood_env/2 row")


def cache_root_for(records: Path, runs: Path | None) -> Path:
    """One judge cache per DATASET: runs_ood/<dataset>/judge_cache/. A lone
    --records file outside that layout gets a cache beside itself."""
    if runs is not None:
        ds = dataset_of(records)
        if ds:
            return runs / ds
    p = records.resolve().parent
    for anc in (p, *p.parents):
        if anc.name in DATASETS:
            return anc
    return p


# --------------------------------------------------------------------------- #
# collect -> judge -> ontology -> apply, per dataset cache
# --------------------------------------------------------------------------- #

def collect(ds_runs: Path, targets: list[tuple[Path, Path]]) -> dict:
    """pairs.jsonl under <ds_runs>/judge_cache from every dx record — the same
    row shape `judge_pairs.collect` writes, so `judge` / `ontology` / `status`
    read it unchanged."""
    import score_records as SR
    cache = J.cache_dir(ds_runs)
    cache.mkdir(parents=True, exist_ok=True)
    existing = J.load_pairs(cache)
    new: dict[str, dict] = {}
    n_dx = n_no_gold = 0
    for rec_path, prof in targets:
        refuse_legacy(rec_path)
        gold = profile_gold(prof)
        for i, rec in enumerate(C.iter_jsonl(rec_path)):
            if SR.classify_outcome(rec)[0] != "dx":
                continue
            pm = str(rec["meta"]["pmcid"])
            gt = gold.get(pm, "")
            if not gt:
                n_no_gold += 1          # cannot be judged; the summary drops it from the denominator too
                continue
            pred = str((rec.get("metrics") or {}).get("final_answer") or "").strip()
            key = C.pair_key(gt, pred)
            n_dx += 1
            row = existing.get(key) or new.get(key)
            if row is not None:
                row["n_refs"] = int(row.get("n_refs") or 0) + 1
            else:
                new[key] = {"key": key, "gold": gt, "pred": pred, "n_refs": 1,
                            "first_seen": {"file": str(rec_path), "line": i, "pmcid": pm},
                            "added_ts": C.utc_now()}
    if new or existing:
        C.write_jsonl_atomic(cache / "pairs.jsonl", list(existing.values()) + list(new.values()))
    return {"dx_records": n_dx, "no_gold": n_no_gold,
            "unique_pairs": len(existing) + len(new), "new_pairs": len(new)}


def estimate(ds_runs: Path, proto: dict, mode: str) -> dict:
    cache = J.cache_dir(ds_runs)
    pairs = J.load_pairs(cache)
    judges = list(proto["judges"])
    per_mode = J.judge_modes(judges, mode)
    missing = {j: J.missing_for(cache, j, list(pairs), MAX_ATTEMPTS) for j in judges}
    return {"unique_pairs": len(pairs), "modes": per_mode,
            "estimate": J.estimate(pairs, missing, J.PRICES, per_mode)}


def score_targets(ds_runs: Path, targets: list[tuple[Path, Path]], proto: dict, *,
                  mode: str = "live", limit: int | None = None, lexical: bool = True,
                  _replies=None, _check=None) -> list[dict]:
    """Judge + floor + write back for one dataset's files. Returns one summary
    per file (also written beside it). `_replies` / `_check` are the canned
    judge / ontology hooks the harness tests use; a real run leaves them None."""
    from judge_adapter import rubric_sha
    if lexical:
        import score_records
        for rec_path, prof in targets:
            # the deterministic pass (outcome classification, lexical fields);
            # `apply_record` re-derives outcome_kind itself, so this is for the
            # lexical fields and the viewers only
            sys.argv = ["score_records.py", "--records", str(rec_path),
                        "--profiles", str(prof), "--mode", "lexical"]
            r = score_records.main()
            if r:
                raise SystemExit(f"score_records exited {r} on {rec_path}")
    judges = list(proto["judges"])
    sfx = proto["suffix"]
    summary = collect(ds_runs, targets)
    print(json.dumps({"collect": summary}, indent=2))
    cache = J.cache_dir(ds_runs)
    if J.load_pairs(cache):
        rc = J.judge(ds_runs, judges, mode=mode, limit=limit, max_attempts=MAX_ATTEMPTS,
                     _replies=_replies)
        if rc:
            raise SystemExit("a judge was unreachable; nothing applied")
        J.ontology(ds_runs, _check=_check)
    details_all = J.parsed_details(cache, judges)
    onto = J.load_ontology(cache)
    min_judges = int(proto["min_judges"])
    stamp = {"protocol": proto["name"], "judges": judges, "rubric": proto["rubric"],
             "rubric_sha": rubric_sha(proto["rubric"]), "min_judges": min_judges}
    out = []
    for rec_path, prof in targets:
        gold = profile_gold(prof)
        rows, counts, missing_onto = [], Counter(), []
        for rec in C.iter_jsonl(rec_path):
            gt = gold.get(str(rec["meta"]["pmcid"]), "")
            c = J.apply_record(rec, gold=gt, details_of=lambda k: details_all.get(k, {}),
                               ontology_of=lambda k: onto.get(k), min_judges=min_judges,
                               suffix=sfx, stamp=stamp)
            if c["no_ontology"]:
                missing_onto.append(rec["metrics"].get("pair_key"))
            counts.update(c)
            rows.append(rec)
        if missing_onto:
            raise SystemExit(f"{rec_path}: {len(missing_onto)} judged pair(s) have no ontology "
                             "verdict — the floor is mandatory; re-run")
        C.write_jsonl_atomic(rec_path, rows)
        s = summarize(rec_path, prof, proto)
        s["apply_counts"] = dict(counts)
        side = rec_path.with_name(f"{rec_path.stem}.{proto['name']}.summary.json")
        side.write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  {rec_path}\n    dx={s['dx']}/{s['episodes']} judged={s['judged']} "
              f"fused_primary={s['fused_primary']} pass@0.85={s['pass_at_085']}\n    -> {side.name}")
        out.append(s)
    return out


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #

def _health(rec: dict) -> dict:
    """Counted from the turns, not from metric names that move between
    harness versions: charged format forfeits, uncharged rule no-ops, gate
    turns (must be 0 on this table)."""
    turns = rec.get("turns") or []
    inv = [t for t in turns if t.get("verb") == "invalid"]
    return {"invalid_turns": len(inv),
            "rule_noops": sum(1 for t in inv if t.get("noop")),
            "format_forfeits": sum(1 for t in inv if not t.get("noop")),
            "gate_turns": sum(1 for t in turns if t.get("phase") == "gate"),
            "conclude_turns": sum(1 for t in turns if t.get("phase") == "conclude")}


def summarize(records: Path, profiles: Path, proto: dict) -> dict:
    from judge_adapter import rubric_sha
    sfx = proto["suffix"]
    k_fused = f"fused_t_reward{sfx}"
    ids = set(profile_gold(profiles))
    recs = [r for r in C.iter_jsonl(records) if str(r["meta"]["pmcid"]) in ids]
    mt = [r.get("metrics") or {} for r in recs]
    n = len(recs)
    dx = [m for m in mt if m.get("outcome_kind") == "dx"]
    # the main table's per-episode score (baselines/score_arm.episode_row): a JUDGED
    # dx contributes its fused t_reward, a non-dx outcome contributes 0, an UNJUDGED
    # dx is excluded (NaN there) -- never silently counted as 0
    scores: list[float] = []
    p85: list[float] = []
    for m in mt:
        if m.get("outcome_kind") == "dx":
            v = m.get(k_fused)
            if v is None:
                continue
            scores.append(float(v))
            p85.append(1.0 if float(v) >= C.PASS_BAR else 0.0)
        else:
            scores.append(0.0)
            p85.append(0.0)
    judged = [float(m[k_fused]) for m in dx if m.get(k_fused) is not None]
    kinds = Counter(str(m.get("outcome_kind") or "?") for m in mt)
    health = Counter()
    for r in recs:
        health.update(_health(r))
    synth = sum(1 for r in recs if (r.get("final") or {}).get("source") == "synthesized")
    # THE FIGURE. The environment serves a case's picture only when the study
    # it hangs off is ordered; a doctor that never orders it diagnoses from the
    # text alone, and the score cannot tell the two apart. So the share of
    # figure-bearing episodes in which the picture actually came back rides
    # beside every number (2026-09-12: base arms saw the NEJM photograph in
    # 3-6% of the dermatology cases). Cases without a figure are not counted.
    with_fig = [m for m in mt if (m.get("records_expected") or 0) > 0]
    fig_seen = sum(1 for m in with_fig if (m.get("assets_injected") or 0) > 0)
    # MTMedDialog: the same numbers per gold_form. An `entity` gold resolves in
    # the ontology ~81% of the time, a `phrase` gold ~6%, so the floor is blind on
    # the second kind -- report the two apart, never averaged together
    by_form: dict = {}
    forms = profile_gold_form(profiles)
    if forms:
        for form in sorted(set(forms.values())):
            sub = [m for r, m in zip(recs, mt) if forms.get(str(r["meta"]["pmcid"])) == form]
            sc = [float(m[k_fused]) if m.get(k_fused) is not None else 0.0
                  for m in sub if m.get("outcome_kind") != "dx" or m.get(k_fused) is not None]
            by_form[form] = {"episodes": len(sub), "n_scored": len(sc),
                             "fused_primary": round(statistics.fmean(sc), 4) if sc else None,
                             "pass_at_085": round(sum(1 for v in sc if v >= C.PASS_BAR) / len(sc), 4) if sc else None}
    return {
        "protocol": proto["name"], "judges": list(proto["judges"]),
        "rubric": proto["rubric"], "rubric_sha": rubric_sha(proto["rubric"]),
        "min_judges": int(proto["min_judges"]), "fields_suffix": sfx,
        "single_judge": len(proto["judges"]) == 1,
        "note": ("one judge under the protocol's rubric + the mandatory ontology floor; "
                 "no three-judge median -- report under the protocol's name, never beside a v1 panel number"),
        "episodes": n, "outcome_kind": dict(kinds.most_common()),
        "dx": len(dx), "judged": len(judged), "unjudged_dx": len(dx) - len(judged),
        "synthesized_finals": synth,
        # score_arm's per-episode `score`, plain mean over this file (one pass);
        # n_scored = episodes minus unjudged dx. The table's case-level mean over
        # passes + cluster-bootstrap CI comes from make_tables_ood.
        "n_scored": len(scores),
        "fused_primary": round(statistics.fmean(scores), 4) if scores else None,
        "pass_at_085": round(statistics.fmean(p85), 4) if p85 else None,
        "dx_rate": round(len(dx) / n, 4) if n else None,
        "fused_given_dx": round(statistics.fmean(judged), 4) if judged else None,
        "figure_episodes": len(with_fig),
        "figure_seen": round(fig_seen / len(with_fig), 4) if with_fig else None,
        "by_gold_form": by_form or None,
        "contract_fingerprints": sorted({C.contract_fingerprint(r) for r in recs}),
        "harness": dict(Counter(str((r.get("meta") or {}).get("harness")) for r in recs)),
        "health": dict(health),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--runs", type=Path, help="runs_ood root: every <dataset>/<arm>/pass*/trajectories.jsonl")
    g.add_argument("--records", type=Path, help="one trajectories.jsonl")
    p.add_argument("--profiles", type=Path, help="with --records: the converted profiles jsonl (gold)")
    p.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default=DEFAULT_PROTOCOL,
                   help=f"judging protocol (baselines/common.PROTOCOLS); default {DEFAULT_PROTOCOL}")
    p.add_argument("--mode", choices=("live", "batch"), default="live",
                   help="API transport for the judges: live (default; the OOD sets are small) "
                        "or batch (half price, 24 h window)")
    p.add_argument("--ontology-db", type=Path, default=None,
                   help="default: $TRUSTMED_ONTOLOGY_DB, else <bundle>/ontology_local.db")
    p.add_argument("--limit", type=int, default=None, help="judge at most N pairs per judge (smoke)")
    p.add_argument("--skip-score", action="store_true",
                   help="skip the deterministic score_records pass (records already carry it)")
    p.add_argument("--dry-run", action="store_true",
                   help="collect the pairs and print the cost estimate; call nothing, write nothing to the records")
    a = p.parse_args(argv)
    if a.records and not a.profiles:
        p.error("--records needs --profiles")

    proto = C.protocol(a.protocol)
    if proto.get("compose"):
        raise SystemExit(f"protocol {proto['name']!r} is composed from the test set's own v2-41mini "
                         "verdicts (judge_pairs.apply_composed) and has no OOD path")
    targets = find_runs(a.runs) if a.runs else [(a.records, a.profiles)]
    if not targets:
        print("no trajectories.jsonl found", file=sys.stderr)
        return 1
    by_ds: dict[Path, list[tuple[Path, Path]]] = {}
    for rec, prof in targets:
        by_ds.setdefault(cache_root_for(rec, a.runs), []).append((rec, prof))
    print(f"protocol {proto['name']}: judges={list(proto['judges'])} rubric={proto['rubric']} "
          f"min_judges={proto['min_judges']} fields *{proto['suffix']}")
    print(f"{len(targets)} trajectory file(s) in {len(by_ds)} dataset cache(s)\n")

    if a.dry_run:
        tot = {"unique_pairs": 0, "usd": 0.0}
        for ds_runs, tg in by_ds.items():
            s = collect(ds_runs, tg)
            e = estimate(ds_runs, proto, a.mode)
            print(f"  {ds_runs}: {json.dumps(s)}\n    {json.dumps(e['estimate'])}")
            tot["unique_pairs"] += e["unique_pairs"]
            tot["usd"] += sum(v["usd"] for v in e["estimate"].values())
        print(f"\ndry run: {tot['unique_pairs']} unique pair(s), ~${tot['usd']:.2f} still to judge; "
              "nothing called, records untouched")
        return 0

    db = a.ontology_db or Path(os.environ.get("TRUSTMED_ONTOLOGY_DB") or ROOT / "ontology_local.db")
    if not db.is_file():
        print(f"ERROR: ontology db not at {db}. The floor is mandatory and never degrades silently; "
              "pass --ontology-db or set TRUSTMED_ONTOLOGY_DB.", file=sys.stderr)
        return 2
    os.environ["TRUSTMED_ONTOLOGY_DB"] = str(db)

    rc = 0
    for ds_runs, tg in by_ds.items():
        print("=" * 72)
        print(f"{ds_runs}  ({len(tg)} file(s))")
        score_targets(ds_runs, tg, proto, mode=a.mode, limit=a.limit, lexical=not a.skip_score)
    print("\n" + "!" * 72)
    print(f"scored under protocol {proto['name']} ({', '.join(proto['judges'])}, rubric {proto['rubric']}); "
          f"fields carry the suffix '{proto['suffix']}'.")
    print("Report OOD numbers next to a main-table column scored under the SAME protocol only.")
    print("!" * 72)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
