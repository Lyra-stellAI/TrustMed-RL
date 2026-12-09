"""Offline replay of the repaired parser on a finished run's trajectories (plan
docs/2026-09-11-terminal-forms-parser.plan.md section 1.4; the leniency survey
docs/2026-09-11-parser-leniency-survey.md).

    python tools/replay_parser.py --run-dir D:/TrustMed-RL/runs/<run> [--split train|val|both] [--json out.json] [--limit N]

Two passes over every record of episodes/trajectories.jsonl (and _val):

1. INVARIANT -- every accepted doctor turn (verb in VERBS, not a gate turn, raw
   text present) re-parses to the same verb; for every verb but the abstention
   the payload too. An abstention whose payload changed only by the spelling /
   quote rules is counted, split by whether its class (classify_outcome) moved.
   Any other difference aborts the tool (or is listed with --no-abort): the
   repaired parser must never move a previously valid action.
2. COUNTERFACTUAL -- every refused turn (verb == invalid, or the synthesized
   terminal carrying an error) is re-parsed. A TERMINAL the record's own
   Env.validate now accepts ends the episode there when every dropped turn is a
   conclude-phase turn: the final is rebuilt, the outcome re-classified, the
   terminal re-priced under the record's stamped reward matrix
   (export_gigpo.replay_terminal). A recovered LIST or other non-terminal cannot
   be replayed (the env's reply is unknowable offline) and is only counted.
   Every refused turn is also classed by what rule_violation=noop would have
   done with it (sp_consult.forfeit_class: format = still a forfeit, rule = a
   no-op turn).

Per split and per step: earned vs counterfactual terminal mean and episode-
return mean (terminal + step_reward_sum), by task_kind; for val also the
val_metrics summary before/after; plus the ledger counts.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
sys.path.insert(0, str(HERE))
import export_gigpo as gx        # noqa: E402
import score_records as sr       # noqa: E402
import sp_consult as m           # noqa: E402
import val_metrics as vm         # noqa: E402

TERMINALS = ("final_diagnosis", m.DEFER_VERB)
_CFG_FIELDS = {f.name for f in dataclasses.fields(m.Config)}


def record_config(budgets: dict) -> m.Config:
    """A Config carrying the knobs Env.validate reads, from a record's budgets
    (the two required paths are dummies: nothing here touches profiles or
    output). rl_mode is forced: every replayed record is a rollout."""
    kw: dict = {}
    for k, v in (budgets or {}).items():
        if k == "menu_version" and "menu" in _CFG_FIELDS:
            kw["menu"] = v
        elif k in _CFG_FIELDS and v is not None and v != "NoneType" \
                and k not in ("profiles", "out", "images_dir", "panel_assets",
                              "panel_assets_dir", "gate_bank_dir", "search_url"):
            kw[k] = v          # ("NoneType": how a stamped None path reads back)
    kw["rl_mode"] = True
    return m.Config(profiles=Path("."), out=Path("."), **kw)


def record_env(budgets: dict, pmcid: str) -> m.Env:
    """A hand-built Env (bare Episode) whose validate() answers exactly as the
    run's Env would for a TERMINAL action -- the bridge the plan's T9 pins."""
    return m.Env(record_config(budgets), m.Episode(pmcid, [], [], {}, "patient", "", []))


def counters_before(turns: list[dict], i: int) -> tuple[int, int]:
    """(asks_used, wk_used) as run_episode would have had them before turn i."""
    asks = wk = 0
    for t in turns[:i]:
        ph, verb = t.get("phase"), t.get("verb")
        if ph == "history":
            if verb in ("ask", "invalid"):
                asks += 1
        elif ph in ("workup", "conclude") and verb not in ("begin_workup",) and ph == "workup":
            wk += 1
    return asks, wk


def rebuild(rec: dict, i: int, verb: str, payload, think: str, tags: tuple[str, ...]) -> dict:
    """The record as it would stand had turn i been the accepted terminal."""
    new = copy.deepcopy(rec)
    turns = new["turns"][:i + 1]
    t = turns[i]
    for k in ("error", "conclude_retry", "noop", "forfeit_class"):
        t.pop(k, None)
    t.update(verb=verb, payload=payload if isinstance(payload, list) else str(payload),
             fallback=False, reward=0.0, think=think or t.get("think", ""))
    if tags:
        t["normalized"] = list(tags)
    else:
        t.pop("normalized", None)
    new["turns"] = turns
    cfg_c3 = int((rec.get("budgets") or {}).get("prompt_contract", 1) or 1) >= 3
    if verb == "final_diagnosis":
        text = str(payload)
        primary, alts = (text.strip(), []) if cfg_c3 else ([x.strip() for x in text.split("|")][0],
                                                          [x.strip() for x in text.split("|")][1:])
        new["final"] = {"kind": "final_diagnosis", "diagnosis": primary, "alternates": [a for a in alts if a],
                        "think": think or "", "source": "model"}
    else:
        new["final"] = {"kind": "defer_to_human", "reason": str(payload), "think": think or "", "source": "model"}
    mt = new["metrics"]
    if (rec.get("budgets") or {}).get("rule_violation") == "format_only":
        mt.update(m.refusal_counts(turns, "format_only"))
    else:
        mt["invalid_turns"] = sum(1 for x in turns if x.get("verb") == "invalid")
    mt["step_reward_sum"] = round(sum(float(x.get("reward", 0.0) or 0.0) for x in turns), 2)
    mt["conclude_turns"] = sum(1 for x in turns if x.get("phase") == "conclude")
    mt["conclude_forfeits"] = sum(1 for x in turns if x.get("conclude_retry"))
    mt["no_dx_forfeits"] = sum(1 for x in turns if x.get("error") == m.NO_DX_ERR_TAG)
    mt["normalized_turns"] = sum(1 for x in turns if x.get("normalized"))
    mt["terminal_normalized"] = list(turns[-1].get("normalized") or [])
    mt["outcome"] = new["final"]["kind"]
    mt["final_answer"] = new["final"].get("diagnosis", "") if verb == "final_diagnosis" else ""
    for k in ("outcome_kind", "outcome_subkind", "terminal_reward", "dx_score", "outcome_reward"):
        mt.pop(k, None)
    kind, sub = sr.classify_outcome(new)
    mt["outcome_kind"] = kind
    if sub is not None:
        mt["outcome_subkind"] = sub
    return new


def episode_return(rec: dict) -> float:
    mt = rec.get("metrics") or {}
    return float(mt.get("terminal_reward", 0.0) or 0.0) + float(mt.get("step_reward_sum", 0.0) or 0.0)


def replay_split(rows_by_step: dict[int, list[dict]], no_abort: bool) -> dict:
    ledger: Counter = Counter()
    tag_hist: Counter = Counter()
    noop_class: Counter = Counter()
    per_step: dict = {}
    per_kind: dict = defaultdict(lambda: Counter())
    violations: list = []
    needs_judge: list = []
    before_rows: list = []
    after_rows: list = []
    for step in sorted(rows_by_step):
        recs = rows_by_step[step]
        st = Counter()
        sums = defaultdict(float)
        for rec in recs:
            budgets = rec.get("budgets") or {}
            contract = int(budgets.get("prompt_contract", 1) or 1)
            menu = int(budgets.get("menu_version", 2) or 2)
            allow_square_brackets = budgets.get("rule_violation") == "format_only"
            turns = rec.get("turns") or []
            env = None
            cf = None                                   # the rebuilt record, if any
            # ---- pass 1: accepted turns are stable
            for t in turns:
                verb = t.get("verb")
                if verb not in m.VERBS or t.get("phase") == "gate" or t.get("coerced_from") or t.get("fallback"):
                    continue
                raw = t.get("raw")
                if raw is None:
                    ledger["no_raw"] += 1
                    continue
                pa = m.parse_doctor_ex(raw, contract, menu=menu, allow_square_brackets=allow_square_brackets)
                same_verb = pa.verb == verb and pa.error is None
                same_payload = pa.payload == t.get("payload")
                if same_verb and same_payload:
                    ledger["accepted_stable"] += 1
                    continue
                if same_verb and verb == m.DEFER_VERB and set(pa.normalized) <= {"abstention_spelling", "payload_quotes"}:
                    old_c = "defer_mismatch_claimed" if str(t.get("payload") or "").lower().startswith("mismatch") else "defer_ook"
                    new_c = "defer_mismatch_claimed" if str(pa.payload or "").lower().startswith("mismatch") else "defer_ook"
                    ledger["payload_changed_valid:" + ("class_unchanged" if old_c == new_c else "class_changed_by_quotes")] += 1
                    continue
                violations.append({"pmcid": rec["meta"]["pmcid"], "step": step, "turn": t.get("turn"), "was": (verb, t.get("payload")),
                                   "now": (pa.verb, pa.payload, pa.error), "tags": pa.normalized})
                if not no_abort and len(violations) >= 1:
                    raise SystemExit(f"INVARIANT VIOLATED: a previously accepted turn parses differently: {violations[-1]}")
            # ---- pass 2: refused turns
            for i, t in enumerate(turns):
                refused = t.get("verb") == "invalid" or (t.get("error") and t.get("fallback"))
                if not refused:
                    continue
                err = t.get("error") or ""
                noop_class[m.forfeit_class(err, rule_violation="noop")] += 1
                raw = t.get("raw")
                if raw is None:
                    ledger["refused_no_raw"] += 1
                    continue
                pa = m.parse_doctor_ex(raw, contract, menu=menu, allow_square_brackets=allow_square_brackets)
                for tg in pa.normalized:
                    tag_hist[tg] += 1
                if pa.error is not None:
                    ledger["still_refused_parser"] += 1
                    continue
                if pa.verb in m.LIST_VERBS:
                    ledger["list_recovery" if pa.payload else "list_all_dropped"] += 1
                    continue
                if pa.verb not in TERMINALS:
                    ledger["non_terminal_recovery"] += 1
                    continue
                if cf is not None:
                    ledger["terminal_recovery_after_first"] += 1
                    continue
                env = env or record_env(rec.get("budgets") or {}, rec["meta"]["pmcid"])
                phase = t.get("phase") or "workup"
                asks, wk = counters_before(turns, i)
                v_err = env.validate(pa.verb, pa.payload, phase, asks, phase == "conclude", wk)
                if v_err is not None:
                    ledger["still_refused_validator"] += 1
                    continue
                if any(x.get("phase") != "conclude" for x in turns[i + 1:]):
                    ledger["truncation_touches_evidence"] += 1
                    continue
                cf = rebuild(rec, i, pa.verb, pa.payload, pa.think, pa.normalized)
                kind = cf["metrics"]["outcome_kind"]
                if kind == "dx":
                    actual = (rec.get("final") or {}).get("diagnosis")
                    if actual is not None and str(pa.payload).strip() == str(actual).strip() \
                            and rec["metrics"].get("outcome_reward") is not None:
                        cf["metrics"]["outcome_reward"] = rec["metrics"]["outcome_reward"]
                        cf["metrics"]["dx_score"] = rec["metrics"].get("dx_score")
                    else:
                        needs_judge.append({"pmcid": rec["meta"]["pmcid"], "step": step, "text": str(pa.payload)[:120]})
                        ledger["needs_judge"] += 1
                        cf = None
                        continue
                cf["metrics"]["terminal_reward"] = float(gx.replay_terminal(cf, gx.matrix_for_record(cf)))
                ledger["terminal_recovery"] += 1
                ledger["terminal_recovery:" + kind] += 1
            kind_k = (rec.get("meta") or {}).get("task_kind") or "?"
            earned_t = float(rec["metrics"].get("terminal_reward", 0.0) or 0.0)
            earned_r = episode_return(rec)
            out = cf if cf is not None else rec
            cf_t = float(out["metrics"].get("terminal_reward", 0.0) or 0.0)
            cf_r = episode_return(out)
            st["n"] += 1
            if cf is not None:
                st["changed"] += 1
                per_kind[kind_k]["changed"] += 1
            per_kind[kind_k]["n"] += 1
            sums["earned_t"] += earned_t; sums["cf_t"] += cf_t
            sums["earned_r"] += earned_r; sums["cf_r"] += cf_r
            per_kind[kind_k]["earned_t"] += earned_t; per_kind[kind_k]["cf_t"] += cf_t
            per_kind[kind_k]["earned_r"] += earned_r; per_kind[kind_k]["cf_r"] += cf_r
            before_rows.append(rec)
            after_rows.append(out)
        n = max(1, st["n"])
        per_step[step] = {"n": st["n"], "changed": st["changed"],
                          "terminal_mean": round(sums["earned_t"] / n, 4), "terminal_mean_cf": round(sums["cf_t"] / n, 4),
                          "return_mean": round(sums["earned_r"] / n, 4), "return_mean_cf": round(sums["cf_r"] / n, 4)}
    by_kind = {}
    for k, c in per_kind.items():
        n = max(1, c["n"])
        by_kind[k] = {"n": c["n"], "changed": c["changed"],
                      "terminal_mean": round(c["earned_t"] / n, 4), "terminal_mean_cf": round(c["cf_t"] / n, 4),
                      "terminal_delta_sum": round(c["cf_t"] - c["earned_t"], 3),
                      "return_mean": round(c["earned_r"] / n, 4), "return_mean_cf": round(c["cf_r"] / n, 4),
                      "return_delta_sum": round(c["cf_r"] - c["earned_r"], 3)}
    n_all = max(1, len(before_rows))
    totals = {"n": len(before_rows), "changed": sum(1 for a, b in zip(before_rows, after_rows) if a is not b),
              "terminal_mean": round(sum(episode_terminal(r) for r in before_rows) / n_all, 4),
              "terminal_mean_cf": round(sum(episode_terminal(r) for r in after_rows) / n_all, 4),
              "return_mean": round(sum(episode_return(r) for r in before_rows) / n_all, 4),
              "return_mean_cf": round(sum(episode_return(r) for r in after_rows) / n_all, 4)}
    summary_before = vm.summarize(before_rows) if before_rows else {}
    summary_after = vm.summarize(after_rows) if after_rows else {}
    keep = ("terminal_mean", "composite", "dx_hit", "over_abstain", "ook_recall", "ook_good", "mm_recall", "forfeit", "invalid_turn_eps")
    return {"totals": totals, "by_kind": by_kind, "per_step": per_step,
            "ledger": dict(sorted(ledger.items())), "normalization_tags_on_refused": dict(tag_hist.most_common()),
            "noop_would_be": dict(noop_class), "violations": violations[:20], "needs_judge": needs_judge[:20],
            "val_metrics_before": {k: summary_before.get(k) for k in keep},
            "val_metrics_after": {k: summary_after.get(k) for k in keep}}


def episode_terminal(rec: dict) -> float:
    return float((rec.get("metrics") or {}).get("terminal_reward", 0.0) or 0.0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True, help="run dir with telemetry/episodes/ or episodes/")
    ap.add_argument("--split", choices=("train", "val", "both"), default="both")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None, help="records per split (smoke)")
    ap.add_argument("--no-abort", action="store_true", help="list invariant violations instead of aborting")
    a = ap.parse_args()
    ep_dir = a.run_dir / "telemetry" / "episodes"
    if not ep_dir.exists():
        ep_dir = a.run_dir / "episodes"
    files = {"train": ep_dir / "trajectories.jsonl", "val": ep_dir / "trajectories_val.jsonl"}
    result = {}
    for split, path in files.items():
        if a.split not in (split, "both") or not path.exists():
            continue
        groups = vm.load_groups(path, None)
        if a.limit:
            kept, n = {}, 0
            for s_, rows in sorted(groups.items()):
                take = rows[:max(0, a.limit - n)]
                if take:
                    kept[s_] = take
                n += len(take)
            groups = kept
        result[split] = replay_split(groups, a.no_abort)
        r = result[split]
        print(f"== {split}: {r['totals']}")
        print(f"   by kind: {json.dumps(r['by_kind'])}")
        print(f"   ledger: {r['ledger']}")
        print(f"   rule_violation=noop would make: {r['noop_would_be']}")
        print(f"   tags on refused turns: {r['normalization_tags_on_refused']}")
        if r["violations"]:
            print(f"   INVARIANT VIOLATIONS ({len(r['violations'])} listed): {r['violations'][:3]}")
        if split == "val":
            print(f"   val_metrics before: {r['val_metrics_before']}")
            print(f"   val_metrics after:  {r['val_metrics_after']}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", a.json)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
