"""Recover actor-visible contexts, capabilities and blinded operational labels from raw telemetry."""

import argparse
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

import orjson
import pyarrow as pa
import pyarrow.parquet as pq

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parent / "core"))
import export_sft as sft
from anchor_rollouts import GRPO, ORDER, PHASES, PROFILE_COLUMNS, action_kind, norm, sc
from required_tests import load_rubrics

AWAITING = re.compile(r"-> consult ([a-zA-Z_]+)")
RAW_ORDER = re.compile(
    r"<action>\s*(order_tests|physical_examination)\s*:\s*([^<>]+?)\s*</action>", re.IGNORECASE
)


def digest(*parts):
    return hashlib.sha256(orjson.dumps(parts)).digest()


class PackedImages:
    """Path-like member lookup for the exact image pack used by the historical jobs."""

    def __init__(self, names, name=""):
        self.names, self.name = names, name

    def __truediv__(self, name):
        return PackedImages(self.names, str(name).replace(chr(92), "/"))

    def exists(self):
        return self.name in self.names

    def __str__(self):
        return self.name


def configuration(budgets, data, images):
    args = {k: v for k, v in budgets.items() if k in sc.Config.__dataclass_fields__}
    args.update(
        profiles=data / "profiles.parquet",
        images_dir=data,
        out=data,
        search_url="x" if budgets.get("search_enabled") else None,
    )
    if budgets.get("panel_assets"):
        args.update(panel_assets=data / "panel_assets.parquet", panel_assets_dir=images)
    return sc.Config(**args)


def capability(phase, asks, used, searches, cfg, departments):
    history = phase == "history"
    workup = phase == "workup"
    ask_left = max(0, cfg.max_asks - asks)
    work_left = max(0, cfg.max_workup_turns - used)
    search_left = max(0, cfg.max_searches - searches) if cfg.search_url and workup else 0
    may_close = not history or asks >= cfg.min_asks
    final = (
        may_close
        and (not history or cfg.allow_history_final)
        and (phase == "conclude" or used >= cfg.min_workup_actions or (history and cfg.prompt_contract >= 3))
    )
    flags = (
        history and ask_left > 0,
        history and may_close,
        workup and work_left > 0,
        search_left > 0,
        final,
        cfg.allow_defer and not (history and cfg.prompt_contract >= 3),
    )
    mask = sum(int(bool(flag)) << i for i, flag in enumerate(flags))
    return mask, ",".join(departments) if workup else "", ask_left if history else work_left, search_left


def attempted_order(t):
    if t["verb"] in ORDER:
        return set(action_kind(t)[1])
    if t["verb"] == "invalid":
        match = RAW_ORDER.search(t.get("raw") or "")
        if match:
            return set(
                action_kind({"verb": match[1].lower(), "payload": [v.strip() for v in match[2].split(",")]})[
                    1
                ]
            )
    return set()


def supplemental(rec, profile, cfg, has_rubric):
    aliases = sft.alias_maps(rec)[0]
    assets = set(aliases)
    for t in rec["turns"]:
        assets.update((t.get("gate") or {}).get("assets") or [])
        assets.update(sft.ASSET_RE.findall(t.get("observation") or ""))
    samples = sft.export_episode(rec, profile, cfg, {a: a for a in assets}, include_invalid=True)
    if len(samples) != len(rec["turns"]):
        raise ValueError("Actor prompt replay lost an archived decision")
    latest = digest(rec["opening"]["answer"], [])
    asks = used = searches = ordinal = 0
    executed = set()
    for t, sample in zip(rec["turns"], samples):
        phase, verb = t["phase"], t["verb"]
        if (sample["phase"], sample["turn"]) != (phase, t["turn"]):
            raise ValueError("Actor prompt replay and raw record out of order")
        if phase == "gate":
            gate = t["gate"]
            batch = gate.get("batch") or {}
            latest = digest(
                "gate",
                gate.get("verdict"),
                gate.get("axes"),
                gate.get("reason"),
                batch.get("delivery_obs"),
                sample["images"],
            )
            continue
        prompt = sample["prompt"]
        departments = sorted({d.lower() for d in AWAITING.findall(prompt)})
        cap, pending, budget, search = capability(phase, asks, used, searches, cfg, departments)
        attempted = attempted_order(t)
        label = 0
        if phase == "workup" and attempted and attempted <= executed:
            label = -1
        elif phase == "workup" and verb == "consult_specialist" and norm(str(t["payload"])) in departments:
            label = 1
        yield {
            "turn": t["turn"],
            "ordinal": ordinal,
            "phase_index": PHASES.index(phase),
            "action_type": verb,
            "latest": digest(latest.hex(), sample["images"]),
            "context": digest(prompt, sample["images"]),
            "capabilities": cap,
            "pending": pending,
            "budget": budget,
            "searches_left": search,
            "action_label": label,
            "has_rubric": has_rubric,
        }
        ordinal += 1
        # Update only after emitting the current state. An empty physical/lab order is
        # exhausted too: the historical simulator has a fixed chart for the whole visit.
        if verb in ORDER:
            executed.update(attempted)
        if verb == "ask":
            latest = digest(t["patient"]["answer"], [])
            asks += 1
        else:
            latest = digest(t.get("observation") or ("begin_workup" if verb == "begin_workup" else ""), [])
            if phase == "history" and verb == "invalid":
                if asks < cfg.max_asks:
                    asks += 1
                else:
                    used += 1
        if phase == "workup":
            used += 1
        searches += verb == "search"


def prepare(stem, features, archive, out, data, profiles, rubric, images):
    audit = json.loads((features / f"{stem}.json").read_text())
    visits, openings, buffer = {}, {}, []
    tmp = out / f"{stem}-states.tmp"
    writer = None
    count = 0
    cfg_cache = {}
    try:
        for source, src in enumerate(audit["sources"]):
            path = archive / src["file"]
            offset = src["effective_step_offset"]
            lineage = [(0, 0)] if offset else audit["lineage"]
            digest_in = hashlib.sha256()
            with path.open("rb") as f:
                for line in f:
                    pos = f.tell() - len(line)
                    digest_in.update(line)
                    if not line.strip():
                        continue
                    rec = orjson.loads(line)
                    m, b, mt = rec["meta"], rec["budgets"], rec["metrics"]
                    step, gen = m["global_step"], m["run_generation"]
                    if gen != max((s, g) for s, g in lineage if s <= step)[1]:
                        continue
                    if (
                        m["task_kind"] == "corrupt"
                        or mt.get("corruption_armed")
                        or rec.get("corruption")
                        or mt["outcome_kind"] in ("defer_mismatch", "defer_mismatch_claimed")
                    ):
                        continue
                    case = m["pmcid"]
                    key = step + offset, gen, m["attempt"], case, m["task_kind"], b.get("corrupt_seed")
                    visit = visits.setdefault(key, len(visits))
                    opening = rec["opening"]["answer"]
                    if openings.setdefault(visit, opening) != opening:
                        raise ValueError(f"Opening differs in original visit {stem}/{visit}")
                    cfg_id = orjson.dumps(
                        {
                            k: v
                            for k, v in b.items()
                            if k in sc.Config.__dataclass_fields__ or k == "search_enabled"
                        },
                        option=orjson.OPT_SORT_KEYS,
                    )
                    if cfg_id not in cfg_cache:
                        cfg_cache[cfg_id] = configuration(b, data, images)
                    fields = {
                        "visit": visit,
                        "roll": m["rollout_idx"],
                        "case": case,
                        "checkpoint": step + offset,
                        "generation": gen,
                        "attempt": m["attempt"],
                        "task": m["task_kind"],
                        "difficulty": m.get("difficulty", "unknown"),
                        "source": source,
                        "byte_offset": pos,
                    }
                    for row in supplemental(rec, profiles[case], cfg_cache[cfg_id], case in rubric):
                        row.update(fields)
                        buffer.append(row)
                        count += 1
                    if len(buffer) >= 8192:
                        table = pa.Table.from_pylist(buffer)
                        if writer is None:
                            writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
                        writer.write_table(table)
                        buffer.clear()
            if digest_in.hexdigest() != src["sha256"]:
                raise ValueError(f"Source digest differs for {path}")
        if buffer:
            writer.write_table(pa.Table.from_pylist(buffer))
    finally:
        if writer is not None:
            writer.close()
    if count != audit["totals"]["eligible_turns"] or len(visits) != audit["eligible_visits"]:
        raise ValueError(f"Replay and v5 features disagree on cohort {stem}")
    tmp.replace(out / f"{stem}-states.parquet")
    print(stem, count, "pre-action states", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--data", type=Path, default=GRPO / "data")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with tarfile.open(a.data / "full_images_v4.tar") as pack:
        images = PackedImages({m.name.removeprefix("./") for m in pack if m.isfile()})
    profiles = {
        r["pmcid"]: r
        for batch in pq.ParquetFile(a.data / "profiles.parquet").iter_batches(columns=PROFILE_COLUMNS)
        for r in batch.to_pylist()
    }
    rubric, _ = load_rubrics(a.data / "key_evidence_rl_train.jsonl")
    # parse_profile's immutable chart depends on case, menu, panel policy, contract
    # and post-baseline data. The mutable replay deck/environment is new every episode.
    original, cache = sft.parse_profile, {}

    def cached(row, cfg):
        k = (
            row["pmcid"],
            id(row),
            cfg.menu_version,
            cfg.prompt_contract,
            cfg.post_baseline,
            cfg.panel_assets,
            cfg.panel_policy,
            cfg.serving_version,
        )
        if row is not profiles.get(row["pmcid"]):
            return original(row, cfg)
        if k not in cache:
            cache[k] = original(row, cfg)
        return cache[k]

    sft.parse_profile = cached
    for stem in a.models:
        prepare(stem, a.features, a.archive, a.out, a.data, profiles, rubric, images)


if __name__ == "__main__":
    main()
