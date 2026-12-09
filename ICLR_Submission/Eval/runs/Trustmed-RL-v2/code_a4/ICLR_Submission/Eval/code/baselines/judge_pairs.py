"""Judge every arm's diagnoses ONCE per unique (gold, pred) pair, with the
frozen panel + the mandatory ontology floor, and write the verdicts back.

    python baselines/judge_pairs.py collect  --runs ../runs/baselines
    python baselines/judge_pairs.py judge    --runs ../runs/baselines --judges gpt-4.1-mini --mode batch
    python baselines/judge_pairs.py judge    --runs ../runs/baselines --judges claude-sonnet-5 --mode batch
    python baselines/judge_pairs.py judge    --runs ../runs/baselines --judges medgemma-27b --mode live \
        --medgemma-url http://BOX:8001/v1
    python baselines/judge_pairs.py ontology --runs ../runs/baselines
    python baselines/judge_pairs.py apply    --runs ../runs/baselines
    python baselines/judge_pairs.py status   --runs ../runs/baselines

WHY A PAIR CACHE. The judges see ONLY the (gold diagnosis, predicted
diagnosis) pair — never the transcript — so the same pair recurring in
another arm, pass or segment is the same question. Ten arms × three passes
produce ~70k dx episodes but only tens of thousands of unique pairs, and
every pair is paid for once (README: "dedupe across arms and passes before
paying"). Everything paid lands under runs/baselines/judge_cache/ and is
append-only; a re-run asks only for what is missing.

WHAT THE HARNESS DECIDES, ONCE.
  * gold = `orpha_name` of the frozen split (never the free-text `diagnosis`);
  * the panel = panel_judge.PANEL (gpt-4.1-mini, claude-sonnet-5, MedGemma-27B),
    called through `panel_judge.run_panel` — the same rubric, parsing and
    Tversky arithmetic as the SFT keep bar;
  * a pair is JUDGED only when ALL THREE judges parsed (common.MIN_PANEL_JUDGES);
    otherwise it is `unjudged` and excluded from every fused number, counted;
  * the ontology floor is applied to EVERY judged pair (not only below the
    0.85 bar as panel_judge.backfill does: the floor can raise a mean even
    where pass@0.85 is already decided) and is MANDATORY — no verdict, no
    fusion (panel_judge.ontology_verdicts raises on a failed lookup);
  * leave-own-judge-out (LOJO) for an arm that shares a family with a judge:
    `fuse_case` over the two remaining judges with the same floored verdict,
    stored beside the full fusion so the report can print both;
  * `assert_judge_not_generator` is deliberately NOT applied (it is the SFT
    keep-bar rule); the conflict is declared in the matrix and enforced here
    by `common.detect_conflict` — a mismatch refuses the apply.

Written back per record: metrics.outcome_kind / outcome_subkind /
claim_specificity (score_records), metrics.pair_key, metrics.panel
(panel_judge.panel_block + unjudged), metrics.fused_t_reward (judged only),
metrics.fused_lojo {dropped judge: fused}. Atomic and idempotent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

CACHE_DIRNAME = "judge_cache"
PRICES = {  # $ per 1M tokens (input, output) — live; batch is half
    "gpt-4.1-mini": (0.40, 1.60),
    "claude-sonnet-5": (3.00, 15.00),
    "medgemma-27b": (0.0, 0.0),
    # rubric-v2 judges (2026-09-07; panel_judge.PANEL_V2)
    "gpt-5-mini-v2": (0.25, 2.00),
    "claude-sonnet-5-v2": (3.00, 15.00),
    "gemma-4-26b-a4b-v2": (0.0, 0.0),
    "gpt-4.1-mini-v2": (0.40, 1.60),      # 2026-09-12: the rubric-v2 build of the v1 judge
    "claude-sonnet-5-5-v2": (2.00, 10.00),  # 2026-11-09
}
JUDGE_OUT_TOKENS = 130          # the rubric JSON runs 90-140 tokens (panel_judge)
JUDGE_OUT_TOKENS_REASONING = 600  # + the hidden reasoning a gpt-5* judge bills for
MEDGEMMA_SERVED_NAME = "MedGemma-27B"
JUDGE_ENDPOINT_NAME = "judge-medgemma-27b.json"


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #

def cache_dir(runs: Path) -> Path:
    return Path(runs) / CACHE_DIRNAME


def load_pairs(cache: Path) -> dict[str, dict]:
    f = cache / "pairs.jsonl"
    return {r["key"]: r for r in C.iter_jsonl(f)} if f.is_file() else {}


def load_details(cache: Path, judge: str) -> dict[str, dict]:
    """Last row per key wins (parsed or failed)."""
    f = cache / "details" / f"{judge}.jsonl"
    out: dict[str, dict] = {}
    if f.is_file():
        for r in C.iter_jsonl(f):
            out[r["key"]] = r
    return out


def load_ontology(cache: Path) -> dict[str, dict | None]:
    f = cache / "ontology.jsonl"
    out: dict[str, dict | None] = {}
    if f.is_file():
        for r in C.iter_jsonl(f):
            out[r["key"]] = r.get("verdict")
    return out


def parsed_details(cache: Path, judges=C.PANEL_JUDGES) -> dict[str, dict[str, dict]]:
    """{key: {judge: detail}} over the judges that PARSED."""
    out: dict[str, dict[str, dict]] = {}
    for j in judges:
        for key, row in load_details(cache, j).items():
            if row.get("detail"):
                out.setdefault(key, {})[j] = row["detail"]
    return out


# --------------------------------------------------------------------------- #
# collect
# --------------------------------------------------------------------------- #

def dx_pairs_of_arm(arm_directory: Path, split, arm_id: str) -> dict[str, dict]:
    """{key: {gold, pred, first_seen}} for every dx record of one arm."""
    import score_records as sr
    out: dict[str, dict] = {}
    for s, seg, i, rec in C.iter_records(arm_directory):
        if sr.classify_outcome(rec)[0] != "dx":
            continue
        pm = rec["meta"]["pmcid"]
        if pm not in split.index:
            raise SystemExit(f"{arm_id} pass{s}/{seg} line {i}: {pm} is not in the split "
                             "— these records did not run on the frozen test set")
        gold = str(split.loc[pm, "orpha_name"]).strip()
        pred = str((rec.get("metrics") or {}).get("final_answer") or "").strip()
        key = C.pair_key(gold, pred)
        row = out.setdefault(key, {"key": key, "gold": gold, "pred": pred, "n_refs": 0,
                                   "first_seen": {"arm": arm_id, "pass": s, "segment": seg,
                                                  "pmcid": pm}})
        row["n_refs"] += 1
    return out


def collect(runs: Path, matrix: dict, split, arms: list[str] | None = None) -> dict:
    cache = cache_dir(runs)
    cache.mkdir(parents=True, exist_ok=True)
    existing = load_pairs(cache)
    new: dict[str, dict] = {}
    n_refs_total = 0
    per_arm: dict[str, int] = {}
    for arm in C.enabled_arms(matrix):
        if arms and arm["arm_id"] not in arms:
            continue
        found = dx_pairs_of_arm(C.arm_dir(runs, arm["arm_id"]), split, arm["arm_id"])
        per_arm[arm["arm_id"]] = sum(r["n_refs"] for r in found.values())
        n_refs_total += per_arm[arm["arm_id"]]
        for key, row in found.items():
            if key in existing:
                existing[key]["n_refs"] = int(existing[key].get("n_refs") or 0) + row["n_refs"]
            elif key in new:
                new[key]["n_refs"] += row["n_refs"]
            else:
                new[key] = dict(row, added_ts=C.utc_now())
    if new or existing:
        C.write_jsonl_atomic(cache / "pairs.jsonl", list(existing.values()) + list(new.values()))
    summary = {"dx_records": n_refs_total, "per_arm": per_arm,
               "unique_pairs": len(existing) + len(new), "new_pairs": len(new)}
    print(json.dumps(summary, indent=2))
    return summary


# --------------------------------------------------------------------------- #
# judge
# --------------------------------------------------------------------------- #

def judge_modes(judges: list[str], mode: str = "batch",
                modes: dict[str, str] | None = None) -> dict[str, str]:
    """The transport per judge: `modes[j]` if given, else `mode`; the local
    judge (MedGemma) is always live — a rented box has no batch queue."""
    import panel_judge as pj
    out = {}
    for j in judges:
        m = (modes or {}).get(j) or mode
        if pj.judge_spec(j)["provider"] == "local":
            m = "live"
        if m not in ("batch", "live"):
            raise SystemExit(f"{j}: mode must be batch or live, got {m!r}")
        out[j] = m
    return out


def estimate(pairs: dict[str, dict], missing_by_judge: dict[str, list[str]],
             prices: dict[str, tuple[float, float]], mode: str | dict[str, str]) -> dict:
    """Cost of what is still to be judged. `mode` = one transport for every
    judge, or {judge: transport}; batch is priced at half of live."""
    from judge_adapter import judge_prompt
    import panel_judge as pj
    out = {}
    for judge, keys in missing_by_judge.items():
        spec = pj.judge_spec(judge)
        rubric = spec.get("rubric", "v1")
        m = mode.get(judge, "batch") if isinstance(mode, dict) else mode
        tok_in = sum(len(judge_prompt(pairs[k]["gold"], pairs[k]["pred"], rubric=rubric)) // 4
                     for k in keys)
        per_out = (JUDGE_OUT_TOKENS_REASONING if spec["provider"] == "openai_reasoning"
                   else JUDGE_OUT_TOKENS)
        tok_out = per_out * len(keys)
        pin, pout = prices.get(judge, (0.0, 0.0))
        usd = (tok_in * pin + tok_out * pout) / 1e6
        out[judge] = {"pairs": len(keys), "input_tokens": tok_in, "output_tokens": tok_out,
                      "mode": m, "usd_live": round(usd, 2),
                      "usd": round(usd * (0.5 if m == "batch" else 1.0), 2)}
    return out


def missing_for(cache: Path, judge: str, keys, max_attempts: int) -> list[str]:
    rows = load_details(cache, judge)
    out = []
    for k in keys:
        r = rows.get(k)
        if r is None or (not r.get("detail") and int(r.get("attempts") or 0) < max_attempts):
            out.append(k)
    return out


def export_medgemma_key(runs: Path, medgemma_url: str | None) -> None:
    """panel_judge.local_live authenticates with MEDGEMMA_API_KEY; the judge
    box's endpoint contract names the variable that holds the box's key."""
    if not medgemma_url or os.environ.get("MEDGEMMA_API_KEY"):
        return
    ep = Path(runs) / "endpoints" / JUDGE_ENDPOINT_NAME
    key_env = "VLLM_API_KEY"
    if ep.is_file():
        key_env = C.read_json(ep).get("api_key_env") or key_env
    val = C.env_value(key_env)
    if val:
        os.environ["MEDGEMMA_API_KEY"] = val


def judge(runs: Path, judges: list[str], *, mode: str = "batch",
          modes: dict[str, str] | None = None,
          medgemma_url: str | None = None, medgemma_model: str | None = None,
          chunk: int = 2000, max_attempts: int = 2, limit: int | None = None,
          dry_run: bool = False, prices: dict | None = None, _replies=None,
          keys_file: Path | None = None) -> int:
    """Judge the missing pairs. `mode` is the default transport; `modes`
    overrides it per judge (the --gpt-live / --claude-live switches).
    `keys_file` (one pair key per line) restricts the run to those keys -- a
    listed key that is not in pairs.jsonl refuses the run, never a silent skip."""
    import panel_judge as pj
    from judge_adapter import rubric_sha
    unknown = [j for j in judges if j not in pj.ALL_JUDGES]
    if unknown:
        raise SystemExit(f"unknown judge(s) {unknown}; known judges: {list(pj.ALL_JUDGES)}")
    per_mode = judge_modes(judges, mode, modes)
    cache = cache_dir(runs)
    pairs = load_pairs(cache)
    if not pairs:
        raise SystemExit("no pairs collected yet: run `collect` first")
    keys = list(pairs)
    if keys_file is not None:
        wanted = [k.strip() for k in Path(keys_file).read_text(encoding="utf-8").splitlines() if k.strip()]
        absent = [k for k in wanted if k not in pairs]
        if absent:
            raise SystemExit(f"{len(absent)} key(s) in {keys_file} are not in pairs.jsonl "
                             f"(first: {absent[:3]}); collect or import them first")
        keys = list(dict.fromkeys(wanted))
        print(f"keys-file: {len(keys)} pair(s) in scope")
    missing = {j: missing_for(cache, j, keys, max_attempts) for j in judges}
    if limit:
        missing = {j: ks[:limit] for j, ks in missing.items()}
    est = estimate(pairs, missing, prices or PRICES, per_mode)
    print(json.dumps({"unique_pairs": len(pairs), "modes": per_mode, "estimate": est}, indent=2))
    if dry_run:
        return 0
    if _replies is None:
        for j in judges:
            if pj.judge_spec(j)["provider"] == "local" and not medgemma_url:
                raise SystemExit(f"{j} needs --medgemma-url (the judge box)")
        export_medgemma_key(runs, medgemma_url)
        # the key each provider needs, resolved from the environment or .env
        # BEFORE the first paid call (a reasoning judge is an OpenAI judge too)
        needs = {"OPENAI_API_KEY": ("openai", "openai_reasoning"),
                 "ANTHROPIC_API_KEY": ("anthropic",)}
        for k, providers in needs.items():
            if any(pj.judge_spec(j)["provider"] in providers for j in judges) \
                    and not os.environ.get(k):
                v = C.env_value(k)
                if not v:
                    raise SystemExit(f"{k} not set (env / .env)")
                os.environ[k] = v
    rc = 0
    for j in judges:
        todo = missing[j]
        if not todo:
            print(f"{j}: nothing to do")
            continue
        (cache / "details").mkdir(parents=True, exist_ok=True)
        (cache / "raw" / j).mkdir(parents=True, exist_ok=True)
        prev = load_details(cache, j)
        ts = C.utc_now().replace(":", "")
        parsed = failed = 0
        unreachable = False
        print(f"{j}: {len(todo)} pair(s) via {per_mode[j]}")
        for ci in range(0, len(todo), chunk):
            batch = todo[ci:ci + chunk]
            sub = {k: (pairs[k]["gold"], pairs[k]["pred"]) for k in batch}
            spec = pj.judge_spec(j)
            # a local judge is addressed by what ITS box serves it as: the spec's
            # served_name (v2 judges) or the MedGemma default; --medgemma-model
            # overrides either
            served = medgemma_model or ((spec.get("served_name") or MEDGEMMA_SERVED_NAME)
                                        if spec["provider"] == "local" else None)
            details, status, raw_rows = pj.run_panel(
                sub, [j], mode=per_mode[j], medgemma_url=medgemma_url,
                medgemma_model=served, _replies=_replies)
            st = status.get(j) or {}
            if st.get("state") == "unreachable":
                print(f"{j}: UNREACHABLE — {st.get('error')}; nothing written for this chunk")
                unreachable = True
                break
            if raw_rows:
                C.write_jsonl_atomic(cache / "raw" / j / f"{ts}_{ci // chunk:04d}.jsonl", raw_rows)
            rows = []
            for k in batch:
                d = (details.get(k) or {}).get(j)
                attempts = int((prev.get(k) or {}).get("attempts") or 0) + 1
                rows.append({"key": k, "judge": j, "detail": d, "attempts": attempts,
                             "ts": C.utc_now(), "chunk": f"{ts}_{ci // chunk:04d}"})
                parsed += int(bool(d))
                failed += int(not d)
            with (cache / "details" / f"{j}.jsonl").open("a", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{j}: chunk {ci // chunk}: {sum(1 for r in rows if r['detail'])}/{len(batch)} parsed")
        spec = pj.judge_spec(j)
        C.write_json(cache / "status" / f"{j}.json",
                     {"judge": j, "ts": C.utc_now(), "mode": per_mode[j], "requested": len(todo),
                      "parsed": parsed, "parse_failed": failed, "unreachable": unreachable,
                      "max_attempts": max_attempts,
                      "model": spec["model"], "provider": spec["provider"],
                      "rubric": spec.get("rubric", "v1"),
                      "rubric_sha": rubric_sha(spec.get("rubric", "v1")),
                      "parse": spec.get("parse", "production")})
        print(f"{j}: {parsed} parsed, {failed} failed" + (" (UNREACHABLE)" if unreachable else ""))
        rc = 1 if unreachable else rc
    return rc


# --------------------------------------------------------------------------- #
# ontology
# --------------------------------------------------------------------------- #

def ontology(runs: Path, _check=None, *, policy: str = "all") -> dict:
    import panel_judge as pj
    cache = cache_dir(runs)
    pairs = load_pairs(cache)
    if not pairs:
        raise SystemExit("no pairs collected yet: run `collect` first")
    have = load_ontology(cache)
    todo = [k for k in pairs if k not in have]
    if _check is None:
        db = pj.require_ontology() if hasattr(pj, "require_ontology") else None
        print(f"ontology backend: local db {db}")
    verdicts = pj.ontology_verdicts({k: (pairs[k]["gold"], pairs[k]["pred"]) for k in todo},
                                    check=_check) if todo else {}
    bad = [k for k, v in verdicts.items()
           if not v or str(v.get("verdict") or "").upper() == "UNAVAILABLE"]
    if bad:
        raise SystemExit(f"{len(bad)} pair(s) came back UNAVAILABLE from the ontology — "
                         "the floor is mandatory; fix the backend and re-run")
    rows = [{"key": k, "verdict": v, "policy": policy, "ts": C.utc_now()}
            for k, v in verdicts.items()]
    if rows:
        with (cache / "ontology.jsonl").open("a", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    out = {"unique_pairs": len(pairs), "already": len(have), "looked_up": len(rows)}
    print(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# apply
# --------------------------------------------------------------------------- #

def lojo_fusions(details: dict[str, dict], verdict: dict | None) -> dict[str, float | None]:
    """{dropped judge: fused median over the others, floored} — for every
    judge present; None where fewer than two would remain."""
    from verdict_fusion import fuse_case
    import panel_judge as pj
    fv = pj._floorable(verdict)
    out: dict[str, float | None] = {}
    for j in details:
        rest = {k: d for k, d in details.items() if k != j}
        out[j] = (round(float(fuse_case(rest, fv)["median_t_reward"]), 4)
                  if len(rest) >= 2 else None)
    return out


# the scoring canon's per-judge metrics (diagnostic_eval_accuracy.score_judge_result)
CONTINUOUS_METRICS = ("t_reward", "tversky_balanced_0.5_0.5", "tversky_fp_heavy_0.7_0.3",
                      "jaccard_weighted", "jaccard_count", "dice_f1", "acc")
# paper definition (2026-09-19), m = gt_count, n = pred_count, F / C = FULL / CORE pairs:
# acc_exact = 1{F = m = n}, acc_strict = 1{F = m}, acc_lenient = 1{F + C = m}
BINARY_METRICS = ("acc_exact", "acc_strict", "acc_lenient")
COUNT_FIELDS = ("gt_count", "pred_count", "full_count", "core_count", "partial_count",
                "matched_count")


def _aggregate(details: dict[str, dict]) -> dict:
    """The panel's numbers from J per-judge detail dicts. Continuous (graded)
    metrics: mean over judges (and the MEDIAN of t_reward, the fusion
    statistic). Binary metrics: majority vote at ceil(J/2), plus any-judge
    and the fraction of judges. METRICS.md's aggregate_case_scores votes the
    GRADED `acc` after int() truncation, which turns it into a second
    acc_exact — here `acc` is averaged like every other graded metric."""
    import math
    import statistics
    vals = list(details.values())
    n = len(vals)
    out: dict = {"n_judges": n}
    for m in CONTINUOUS_METRICS:
        xs = [float(d[m]) for d in vals if d.get(m) is not None]
        out[m + "_mean"] = round(statistics.fmean(xs), 4) if xs else None
    ts = [float(d["t_reward"]) for d in vals if d.get("t_reward") is not None]
    out["t_reward_median"] = round(statistics.median(ts), 4) if ts else None
    thr = math.ceil(n / 2) if n else 1
    for m in BINARY_METRICS:
        xs = [int(round(float(d[m]))) for d in vals if d.get(m) is not None]
        out[m + "_vote"] = int(sum(xs) >= thr) if xs else None
        out[m + "_any"] = int(any(xs)) if xs else None
        out[m + "_mean"] = round(statistics.fmean(xs), 4) if xs else None
    return out


def canon_metrics(detail: dict) -> dict:
    """Every metric of the canon for one judge detail, recomputed from its
    (levels, gt_count, pred_count) through `score_judge_result` — the same
    arithmetic verdict_fusion applies when a floor fires. Needed because the
    judge path scores replies through Reward.compute_diagnosis_reward, whose
    detail carries t_reward and the counts but not Jaccard/Dice/acc_*; the
    detail's own t_reward is kept verbatim so this view and
    metrics.fused_t_reward can never disagree."""
    from diagnostic_eval_accuracy import score_judge_result
    gt = int(detail.get("gt_count") or 0)
    pred = int(detail.get("pred_count") or 0)
    levels = (["full"] * int(detail.get("full_count") or 0)
              + ["core"] * int(detail.get("core_count") or 0)
              + ["partial"] * int(detail.get("partial_count") or 0))[:max(0, min(gt, pred))]
    out = score_judge_result(
        {"gt_count": gt, "pred_count": pred, "matches": [{"level": lv} for lv in levels]},
        core_weight=float(detail.get("core_weight", 0.85)),
        partial_weight=float(detail.get("partial_weight", 0.50)), return_details=True)
    if detail.get("t_reward") is not None:
        out["t_reward"] = float(detail["t_reward"])
    return out


def judging_block(details: dict[str, dict], verdict: dict | None, gold: str, pred: str) -> dict:
    """Everything the judges and the ontology said about one (gold, pred):
    the fused (floored) panel numbers for every canon metric, the same
    numbers before the floor, each judge alone (both views), the ontology
    verdict/floor, the exact-string match and the two pass bars."""
    import panel_judge as pj
    from verdict_fusion import fuse_case, ontology_floor
    fv = pj._floorable(verdict)
    fused = fuse_case(details, fv)
    pre_canon = {j: canon_metrics(d) for j, d in details.items()}
    fused_canon = {j: canon_metrics(fused["judges"][j]) for j in details}
    per_judge = {}
    for j in details:
        pc, fc = pre_canon[j], fused_canon[j]
        per_judge[j] = {
            "prefusion": {**{k: round(float(pc[k]), 4) for k in CONTINUOUS_METRICS + BINARY_METRICS},
                          **{k: int(pc[k]) for k in COUNT_FIELDS}},
            "fused": {**{k: round(float(fc[k]), 4) for k in CONTINUOUS_METRICS + BINARY_METRICS},
                      **{k: int(fc[k]) for k in COUNT_FIELDS}},
            "floored": fused["judges"][j].get("verdict_source") == "ontology_floor",
        }
    median = float(fused["median_t_reward"])
    return {
        "fusion": "median of ontology-floored per-judge t_reward (verdict_fusion.fuse_case)",
        "ontology": {"verdict": (verdict or {}).get("verdict"),
                     "confidence": (verdict or {}).get("confidence"),
                     "floor": ontology_floor(fv), "applied": fused["verdict_source"] == "ontology_floor",
                     "none_conflict": bool(fused["none_conflict"])},
        "fused": _aggregate(fused_canon),
        "prefusion": _aggregate(pre_canon),
        "per_judge": per_judge,
        "strict_match": int(C.norm_text(gold) == C.norm_text(pred)),
        "pass_085": int(median >= C.PASS_BAR),
        "pass_055": int(median >= C.FUNNEL_BAR),
    }


def apply_record(rec: dict, *, gold: str, details_of, ontology_of, min_judges: int,
                 suffix: str = "", stamp: dict | None = None) -> dict:
    """Annotate one record in place; return counters.

    `suffix` is the judging protocol's field suffix (common.PROTOCOLS): the v1
    panel writes `panel`, `fused_t_reward`, `fused_lojo`, `judging`; a v2
    protocol writes the same names with its suffix and never touches the v1
    fields (and vice versa). `pair_key` is shared — it is the same value.
    `stamp` is copied into the judging block (protocol / rubric provenance)."""
    import panel_judge as pj
    import score_records as sr
    m = rec.setdefault("metrics", {})
    k_panel, k_fused = f"panel{suffix}", f"fused_t_reward{suffix}"
    k_lojo, k_judging = f"fused_lojo{suffix}", f"judging{suffix}"
    kind, sub = sr.classify_outcome(rec)
    m["outcome_kind"] = kind
    if sub is not None:
        m["outcome_subkind"] = sub
    else:
        m.pop("outcome_subkind", None)
    if kind == "defer_mismatch_claimed":
        m["claim_specificity"] = sr.claim_specificity(rec)
    else:
        m.pop("claim_specificity", None)
    if kind != "dx":
        for k in ("pair_key", k_panel, k_fused, k_lojo, k_judging):
            m.pop(k, None)
        return {"dx": 0, "judged": 0, "unjudged": 0, "no_ontology": 0}
    pred = str(m.get("final_answer") or "").strip()
    key = C.pair_key(gold, pred)
    m["pair_key"] = key
    details = details_of(key)
    if not details:
        m[k_panel] = {"unjudged": True, "n_judges": 0, "judges": {}, "judges_present": [],
                      "pair_key": key}
        for k in (k_fused, k_lojo, k_judging):
            m.pop(k, None)
        return {"dx": 1, "judged": 0, "unjudged": 1, "no_ontology": 0}
    verdict = ontology_of(key)
    if len(details) >= min_judges and pj._floorable(verdict) is None:
        return {"dx": 1, "judged": 0, "unjudged": 0, "no_ontology": 1}
    block = pj.panel_block(details, verdict)
    block["unjudged"] = block["n_judges"] < min_judges
    block["pair_key"] = key
    m[k_panel] = block
    if block["unjudged"]:
        for k in (k_fused, k_lojo, k_judging):
            m.pop(k, None)
        return {"dx": 1, "judged": 0, "unjudged": 1, "no_ontology": 0}
    m[k_fused] = block["fused_t_reward"]
    m[k_lojo] = lojo_fusions(details, verdict)
    m[k_judging] = {**judging_block(details, verdict, gold, pred), **(stamp or {})}
    return {"dx": 1, "judged": 1, "unjudged": 0, "no_ontology": 0}


def apply(runs: Path, matrix: dict, split, arms: list[str] | None = None,
          min_judges: int | None = None, protocol: str = "v1", *,
          check_only: bool = False, strip: bool = False, backup_dir: Path | None = None) -> dict:
    """Write the verdicts of one judging PROTOCOL (common.PROTOCOLS) back into
    the records. `min_judges` overrides the protocol's bar (suites only).
    A composed protocol (`compose` in its entry) goes through apply_composed;
    `check_only`, `strip` and `backup_dir` exist for that path only."""
    from judge_adapter import rubric_sha
    proto = C.protocol(protocol)
    if proto.get("compose"):
        return apply_composed(runs, matrix, split, arms, proto, check_only=check_only,
                              strip=strip, backup_dir=backup_dir)
    if check_only or strip or backup_dir:
        raise SystemExit("--check / --strip / --backup-dir apply to composed protocols only")
    judges = tuple(proto["judges"])
    sfx = proto["suffix"]
    if min_judges is None:
        min_judges = int(proto["min_judges"])
    # provenance inside the judging block — only for a non-v1 protocol: the v1
    # block keeps the exact shape every existing consumer and golden expects
    stamp = None if proto["name"] == "v1" else {
        "protocol": proto["name"], "judges": list(judges), "rubric": proto["rubric"],
        "rubric_sha": rubric_sha(proto["rubric"]), "min_judges": min_judges}
    cache = cache_dir(runs)
    details_all = parsed_details(cache, judges)
    onto = load_ontology(cache)
    report: dict[str, dict] = {}
    for arm in C.enabled_arms(matrix):
        aid = arm["arm_id"]
        if arms and aid not in arms:
            continue
        adir = C.arm_dir(runs, aid)
        if not adir.is_dir():
            print(f"{aid}: no runs yet")
            continue
        # the declared judge conflict must match what the records say ran
        doctors = {(rec.get("models") or {}).get("doctor") for _, _, _, rec in C.iter_records(adir)}
        for d in doctors:
            found = C.detect_conflict(d or "")
            if found != arm.get("judge_conflict"):
                raise SystemExit(f"{aid}: records ran doctor {d!r} (judge family {found!r}) "
                                 f"but the matrix declares judge_conflict={arm.get('judge_conflict')!r}")
        counts = {"records": 0, "dx": 0, "judged": 0, "unjudged": 0, "no_ontology": 0}
        for s, pdir in C.pass_dirs(adir):
            for seg in C.SEGMENTS:
                f = pdir / seg / "trajectories.jsonl"
                if not f.is_file():
                    continue
                out_rows = []
                missing_onto: list[str] = []
                for rec in C.iter_jsonl(f):
                    pm = rec["meta"]["pmcid"]
                    gold = str(split.loc[pm, "orpha_name"]).strip()
                    c = apply_record(rec, gold=gold, details_of=lambda k: details_all.get(k, {}),
                                     ontology_of=lambda k: onto.get(k), min_judges=min_judges,
                                     suffix=sfx, stamp=stamp)
                    if c["no_ontology"]:
                        missing_onto.append(rec["metrics"]["pair_key"])
                    for k, v in c.items():
                        counts[k] += v
                    counts["records"] += 1
                    out_rows.append(rec)
                if missing_onto:
                    raise SystemExit(f"{aid} pass{s}/{seg}: {len(missing_onto)} judged pair(s) "
                                     "have no ontology verdict — run `ontology` first "
                                     "(the floor is mandatory)")
                C.write_jsonl_atomic(f, out_rows)
        report[aid] = counts
        print(f"{aid}: {counts}")
    return report


COMPOSED_KEYS = ("panel", "fused_t_reward", "fused_lojo", "judging")


def gate_level(entry: dict | None) -> str:
    """One word for a panel judge entry: full / core / partial (one kind of match only),
    mixed (two or more kinds), none."""
    if not entry:
        return "none"
    kinds = [k for k in ("full", "core", "partial") if int(entry.get(k) or 0) > 0]
    return "none" if not kinds else (kinds[0] if len(kinds) == 1 else "mixed")


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_composed(runs: Path, matrix: dict, split, arms: list[str] | None, proto: dict, *,
                   check_only: bool = False, strip: bool = False,
                   backup_dir: Path | None = None) -> dict:
    """A composed protocol (common.PROTOCOLS[...]["compose"]): per diagnosis record the GATE is
    the record's own verdict under `gate_protocol` (`metrics.panel<gate sfx>.judges[gate_judge]`);
    where that verdict has a match of a kind in `relevel_when` the LEVEL judge's cached verdict
    of the same pair replaces it in full (apply_record with that one judge, so unjudged /
    pair_key / lojo / judging are built exactly as for every other protocol); every other
    record gets deep copies of its gate-protocol fields under the composed suffix. The gate is
    read per RECORD, not per pair key: the same pair can carry different gate verdicts in
    different arms (applied from different caches), and the tables used the per-record one.

    Two passes. Pass 1 reads everything and writes nothing: counts per arm, and every relevel
    record whose pair has no parsed level verdict is collected -- one such record refuses the
    whole apply (no silent fallback to the gate). `check_only` stops after pass 1. Pass 2 copies
    each trajectories.jsonl to `backup_dir` first (sha256 manifest beside them) when given, then
    rewrites the file atomically. `strip` removes the composed fields again and, when a manifest
    exists, verifies the file's sha256 is back to the pre-apply value."""
    import copy
    from judge_adapter import rubric_sha
    cp = proto["compose"]
    gate_sfx = C.protocol(cp["gate_protocol"])["suffix"]
    gate_j, level_j, sfx = cp["gate_judge"], cp["level_judge"], proto["suffix"]
    relevel_when = tuple(cp["relevel_when"])
    min_judges = int(proto["min_judges"])
    keys = tuple(f"{k}{sfx}" for k in COMPOSED_KEYS)
    stamp = {"protocol": proto["name"], "judges": list(proto["judges"]),
             "compose": {"gate_protocol": cp["gate_protocol"], "gate_judge": gate_j,
                         "level_judge": level_j, "relevel_when": list(relevel_when)},
             "rubric": proto["rubric"], "rubric_sha": rubric_sha(proto["rubric"]),
             "min_judges": min_judges}
    cache = cache_dir(runs)
    level_details = {k: r["detail"] for k, r in load_details(cache, level_j).items() if r.get("detail")}
    manifest_path = (Path(backup_dir) / "pre_apply_sha256.json") if backup_dir else None
    manifest: dict[str, str] = C.read_json(manifest_path) if manifest_path and manifest_path.is_file() else {}

    targets: list[tuple[str, int, str, Path]] = []
    for arm in C.enabled_arms(matrix):
        aid = arm["arm_id"]
        if arms and aid not in arms:
            continue
        adir = C.arm_dir(runs, aid)
        if not adir.is_dir():
            print(f"{aid}: no runs yet")
            continue
        for s, pdir in C.pass_dirs(adir):
            for seg in C.SEGMENTS:
                f = pdir / seg / "trajectories.jsonl"
                if f.is_file():
                    targets.append((aid, s, seg, f))

    def one_file(f: Path, write: bool) -> tuple[dict, list[str]]:
        counts = {"records": 0, "dx": 0, "relevel": 0, "gate_copied": 0, "unjudged": 0,
                  "missing_level": 0, "stripped": 0}
        missing: list[str] = []
        rows = []
        for rec in C.iter_jsonl(f):
            counts["records"] += 1
            m = rec.setdefault("metrics", {})
            if strip:
                for k in keys:
                    if m.pop(k, None) is not None:
                        counts["stripped"] += 1
                rows.append(rec)
                continue
            if m.get("outcome_kind") != "dx":
                for k in keys:
                    m.pop(k, None)
                rows.append(rec)
                continue
            counts["dx"] += 1
            g = m.get(f"panel{gate_sfx}")
            gj = ((g or {}).get("judges") or {}).get(gate_j) if isinstance(g, dict) else None
            if not g or g.get("unjudged") or not gj or not isinstance(g.get("ontology"), dict):
                m[f"panel{sfx}"] = {"unjudged": True, "n_judges": 0, "judges": {}, "judges_present": [],
                                    "pair_key": m.get("pair_key")}
                for k in keys[1:]:
                    m.pop(k, None)
                counts["unjudged"] += 1
            elif any(int(gj.get(kind) or 0) > 0 for kind in relevel_when):
                pm = rec["meta"]["pmcid"]
                gold = str(split.loc[pm, "orpha_name"]).strip()
                pred = str(m.get("final_answer") or "").strip()
                key = C.pair_key(gold, pred)
                if m.get("pair_key") and m["pair_key"] != key:
                    raise SystemExit(f"{f} {pm}: pair_key {m['pair_key']} != {key} recomputed from the "
                                     "split gold and the record's final_answer")
                d = level_details.get(key)
                if d is None:
                    counts["missing_level"] += 1
                    missing.append(key)
                else:
                    c = apply_record(rec, gold=gold, details_of=lambda _k, d=d: {level_j: d},
                                     ontology_of=lambda _k, v=g["ontology"]: v, min_judges=min_judges,
                                     suffix=sfx, stamp={**stamp, "level_source": "level"})
                    if c["judged"] != 1:
                        raise SystemExit(f"{f} {pm}: relevel record not judged by apply_record: {c}")
                    counts["relevel"] += 1
            else:
                for base, k in zip(COMPOSED_KEYS, keys):
                    src = f"{base}{gate_sfx}"
                    if src in m:
                        m[k] = copy.deepcopy(m[src])
                    else:
                        m.pop(k, None)
                m[f"judging{sfx}"] = {**(m.get(f"judging{sfx}") or {}), **stamp, "level_source": "gate"}
                counts["gate_copied"] += 1
            rows.append(rec)
        if write:
            C.write_jsonl_atomic(f, rows)
        return counts, missing

    def merge(into: dict, add: dict) -> None:
        for k, v in add.items():
            into[k] = into.get(k, 0) + v

    report: dict[str, dict] = {}
    if not strip:
        # pass 1: read-only
        missing_all: list[str] = []
        for aid, s, seg, f in targets:
            counts, missing = one_file(f, write=False)
            merge(report.setdefault(aid, {}), counts)
            missing_all.extend(missing)
        for aid, counts in report.items():
            print(f"{aid}: {counts}")
        total = {k: sum(c.get(k, 0) for c in report.values()) for k in
                 ("records", "dx", "relevel", "gate_copied", "unjudged", "missing_level")}
        print(f"TOTAL: {total}")
        if missing_all:
            uniq = sorted(set(missing_all))
            raise SystemExit(f"{len(missing_all)} relevel record(s) over {len(uniq)} pair(s) have no parsed "
                             f"{level_j} verdict in the cache (first keys: {uniq[:5]}); judge them first "
                             "-- nothing was written")
        if check_only:
            return report
    # pass 2 (or strip): write, with an optional backup + sha256 manifest first
    if backup_dir and not strip:
        bdir = Path(backup_dir)
        bdir.mkdir(parents=True, exist_ok=True)
        import shutil
        for aid, s, seg, f in targets:
            rel = f"{aid}/pass{s}/{seg}/trajectories.jsonl"
            dst = bdir / rel
            if rel in manifest and dst.is_file():
                continue                       # already backed up by an earlier (interrupted) run
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)
            src_sha = _sha256(f)
            if _sha256(dst) != src_sha:
                raise SystemExit(f"backup of {f} is not byte-identical; stopping before any write")
            manifest[rel] = src_sha
            C.write_json(manifest_path, manifest)
        print(f"backup: {len(manifest)} file(s) under {bdir}")
    report = {}
    for aid, s, seg, f in targets:
        counts, _ = one_file(f, write=True)
        merge(report.setdefault(aid, {}), counts)
        if strip and manifest:
            rel = f"{aid}/pass{s}/{seg}/trajectories.jsonl"
            if rel in manifest and _sha256(f) != manifest[rel]:
                raise SystemExit(f"{f}: sha256 after strip differs from the pre-apply manifest -- restore "
                                 f"it from {backup_dir}")
    for aid, counts in report.items():
        print(f"{aid}: {counts}")
    return report


def status(runs: Path, protocol: str = "v1") -> dict:
    proto = C.protocol(protocol)
    judges = tuple(proto["judges"])
    cache = cache_dir(runs)
    pairs = load_pairs(cache)
    out = {"protocol": proto["name"], "unique_pairs": len(pairs),
           "ontology": len(load_ontology(cache)), "judges": {}}
    if proto.get("compose"):
        out["note"] = ("composed protocol: the gate is read per record, so cache-level counts are not "
                       "its coverage -- run `apply --protocol ... --check` for the episode-level report")
    rows_by_judge = {j: load_details(cache, j) for j in judges}   # read each file ONCE
    for j, rows in rows_by_judge.items():
        out["judges"][j] = {"parsed": sum(1 for r in rows.values() if r.get("detail")),
                            "failed": sum(1 for r in rows.values() if not r.get("detail")),
                            "missing": len([k for k in pairs if k not in rows])}
    full = sum(1 for k in pairs
               if all((rows_by_judge[j].get(k) or {}).get("detail") for j in judges))
    out["fully_judged"] = full
    out["cache_sha1"] = C.sha1_file(cache / "pairs.jsonl") if (cache / "pairs.jsonl").is_file() else None
    print(json.dumps(out, indent=2))
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_prices(items) -> dict:
    out = dict(PRICES)
    for it in items or []:
        j, vals = it.split("=", 1)
        pin, pout = vals.split(",")
        out[j.strip()] = (float(pin), float(pout))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--runs", type=Path, default=C.RUNS)
        p.add_argument("--matrix", type=Path, default=C.MATRIX)
        p.add_argument("--split", type=Path, default=C.SPLIT)
        p.add_argument("--profiles", type=Path, default=C.PROFILES)
        p.add_argument("--expect-cases", type=int, default=C.N_TEST_CASES)
        p.add_argument("--arms", default=None, help="comma list (default: enabled arms)")

    p = sub.add_parser("collect"); common(p)
    p = sub.add_parser("judge"); common(p)
    p.add_argument("--judges", required=True,
                   help="comma list from panel_judge.ALL_JUDGES (v1 panel + PANEL_V2)")
    p.add_argument("--mode", choices=("batch", "live"), default="batch",
                   help="default transport for the API judges (batch = half price, "
                        "24 h window; live = immediate)")
    p.add_argument("--gpt-live", action="store_true",
                   help="switch gpt-4.1-mini from batch to live for this run")
    p.add_argument("--claude-live", action="store_true",
                   help="switch claude-sonnet-5 from batch to live for this run")
    p.add_argument("--live-judges", default=None,
                   help="comma list of judge ids to run live regardless of --mode "
                        "(e.g. gpt-5-mini-v2)")
    p.add_argument("--medgemma-url", default=None)
    p.add_argument("--medgemma-model", default=None)
    p.add_argument("--chunk", type=int, default=2000)
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--price-override", action="append", default=[],
                   help="judge=IN,OUT $/1M, e.g. claude-sonnet-5=2.0,10.0")
    p.add_argument("--keys-file", type=Path, default=None,
                   help="one pair key per line: judge only these (a key missing from pairs.jsonl refuses the run)")
    p = sub.add_parser("ontology"); common(p)
    p = sub.add_parser("apply"); common(p)
    p.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default="v1",
                   help="judging protocol: which judges, which acceptance bar, which "
                        "metrics-field suffix (common.PROTOCOLS)")
    p.add_argument("--check", action="store_true",
                   help="composed protocols: pass 1 only (per-arm counts, missing level verdicts), write nothing")
    p.add_argument("--strip", action="store_true",
                   help="composed protocols: remove the protocol's fields again (verified against the backup manifest)")
    p.add_argument("--backup-dir", type=Path, default=None,
                   help="composed protocols: copy every trajectories.jsonl here (sha256 manifest) before writing")
    p = sub.add_parser("status"); common(p)
    p.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default="v1")
    a = ap.parse_args(argv)

    arms = [x.strip() for x in a.arms.split(",")] if a.arms else None
    if a.cmd == "status":
        status(a.runs, protocol=a.protocol)
        return 0
    if a.cmd == "judge":
        judges = [j.strip() for j in a.judges.split(",") if j.strip()]
        modes = {}
        if a.gpt_live:
            modes["gpt-4.1-mini"] = "live"
        if a.claude_live:
            modes["claude-sonnet-5"] = "live"
        for j in (a.live_judges or "").split(","):
            if j.strip():
                modes[j.strip()] = "live"
        return judge(a.runs, judges, mode=a.mode, modes=modes, medgemma_url=a.medgemma_url,
                     medgemma_model=a.medgemma_model, chunk=a.chunk,
                     max_attempts=a.max_attempts, limit=a.limit, dry_run=a.dry_run,
                     prices=_parse_prices(a.price_override), keys_file=a.keys_file)
    if a.cmd == "ontology":
        ontology(a.runs)
        return 0
    matrix = C.load_matrix(a.matrix)
    split = C.load_split(a.split, a.profiles, expect_n=a.expect_cases)
    if a.cmd == "collect":
        collect(a.runs, matrix, split, arms)
        return 0
    if a.cmd == "apply":
        apply(a.runs, matrix, split, arms, protocol=a.protocol, check_only=a.check, strip=a.strip,
              backup_dir=a.backup_dir)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
