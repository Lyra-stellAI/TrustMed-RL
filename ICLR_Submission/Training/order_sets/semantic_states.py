"""Export decision-time snapshots from doctor rollouts for offline annotation and replay."""
import argparse
import hashlib
import json
import os
import re
from tempfile import NamedTemporaryFile
from pathlib import Path

from context_inputs import ClinicalText, snapshots


STATE_FIELDS = ("turn", "reasoning", "prior_history", "prior_workup", "prior_orders")
LATER_RESULT = re.compile(r"\((?:post[- ](?:treatment|procedure)|at discharge)\b", re.I)


def visible_state(row, clean):
    turn = row.get("turn")
    if turn is not None and (type(turn) is not int or turn < 0):
        raise ValueError("Invalid decision turn")
    state = {"reasoning": clean.reasoning(row["reasoning"]).strip(), "turn": turn}
    for key, fields in (("prior_history", ("question", "answer")), ("prior_workup", ("result",)),
                        ("prior_orders", ("actions",))):
        events = row.get(key, row.get("history", []) if key == "prior_history" else []) or []
        if isinstance(events, str) and key != "prior_orders":
            events = [{"turn": 0, fields[-1]: events}]
        if turn is None and events and key == "prior_orders":
            raise ValueError("Supply the decision turn with the accepted order ledger")
        visible = []
        for i, event in enumerate(events):
            n = event["turn"] if key == "prior_orders" else event.get("turn", i)
            if type(n) is not int or n < 0:
                raise ValueError("Invalid event turn")
            if turn is not None and n >= turn:
                continue
            item = {"turn": n}
            for field in fields:
                if field == "actions":
                    if not isinstance(event[field], list) or not all(isinstance(a, str) for a in event[field]):
                        raise ValueError("Expected a list of accepted order categories")
                    item[field] = sorted(set(event[field]))
                elif event.get(field):
                    value = event[field]
                    if field == "result":
                        value = clean.result("\n".join(line for line in value.splitlines() if not LATER_RESULT.search(line)))
                    else:
                        value = clean.clean(value)
                    if value:
                        item[field] = value
            if len(item) > 1:
                visible.append(item)
        state[key] = sorted(visible, key=lambda x: x["turn"])
    return state


def state_digest(pmcid, state):
    visible = {key: state[key] for key in STATE_FIELDS}
    raw = json.dumps([pmcid, visible], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def packet(row, clean):
    if row.get("turn") is None or not row.get("pmcid") or not row.get("row_id"):
        raise ValueError("Teacher snapshots require a case, row identity and decision turn")
    state = visible_state(row, clean)
    return {"row_id": row["row_id"], "pmcid": row["pmcid"], **state,
            "state_sha256": state_digest(row["pmcid"], state)}


def episode_states(ep, episode_id, clean, mapper):
    from reasoning_data import public_turns
    turns = ep["turns"]
    wanted = dict(public_turns(ep))
    if not wanted:
        return
    # Some harnesses save rewritten reasoning in think and preserve the original doctor's response separately.
    for step in turns:
        if step["turn"] in wanted and "doctor_raw" in step:
            original = re.search(r"<(think|reasoning)>(.*?)</\1>", step.get("doctor_raw") or "", re.I | re.S)
            if original and original[2].strip():
                wanted[step["turn"]] = original[2]
            else:
                del wanted[step["turn"]]
    if not wanted:
        return
    ledger = mapper.ledger(turns, wanted)
    for turn, _, history, workup in snapshots(ep, wanted, clean):
        row = {"row_id": f"{episode_id}/t{turn}", "pmcid": ep["meta"].get("source_pmcid") or ep["meta"]["pmcid"], "turn": turn,
               "reasoning": wanted[turn], "prior_history": history, "prior_workup": workup,
               "prior_orders": ledger[turn][0]}
        item = packet(row, clean)
        if item["reasoning"]:
            yield item


def export(episodes, menu, policy_id, out, train_index=None, limit_episodes=None, *, order_entries=False):
    from skip_order_data import ROOT, LedgerMapper, records
    allowed, indexed_lines = set(), set()
    if train_index:
        for row in records(train_index):
            allowed.add(row["pmcid"])
            origin = row["origin"]
            if (ROOT / origin["episode_file"]).resolve() == episodes.resolve():
                indexed_lines.add(origin["episode_line"])
    clean = ClinicalText([t["action"] for t in menu])
    mapper = None if order_entries else LedgerMapper(menu)
    counts = {"episodes": 0, "states": 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    path = episodes.resolve()
    source_name = path.relative_to(ROOT.resolve()).as_posix() if path.is_relative_to(ROOT.resolve()) else path.name
    file_id = hashlib.sha256(source_name.encode()).hexdigest()[:12]
    with NamedTemporaryFile(dir=out.parent, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with episodes.open("rb") as source, tmp.open("w", encoding="utf-8", newline="\n") as dest:
            for line, raw in enumerate(source, 1):
                if line in indexed_lines:
                    continue
                ep = json.loads(raw)
                if order_entries:
                    case = ep.get("source_pmcid") or ep["pmcid"]
                    if "visited_state" not in ep or train_index and case not in allowed:
                        continue
                    rid = f"{policy_id}/{ep['router_sha256']}/{file_id}/{line}"
                    item = packet({**ep["visited_state"], "row_id": rid, "pmcid": case}, clean)
                    dest.write(json.dumps(item, ensure_ascii=False) + "\n")
                    counts["states"] += 1
                    continue
                case = ep["meta"].get("source_pmcid") or ep["meta"]["pmcid"]
                if train_index and case not in allowed:
                    continue
                episode_id = f"{policy_id}/{file_id}/{line}"
                emitted = False
                for item in episode_states(ep, episode_id, clean, mapper):
                    dest.write(json.dumps(item, ensure_ascii=False) + "\n")
                    counts["states"] += 1
                    emitted = True
                counts["episodes"] += int(emitted)
                if limit_episodes and counts["episodes"] >= limit_episodes:
                    break
        try:
            # Windows rename refuses an existing destination and works on volumes without hard links.
            if os.name == "nt":
                os.rename(tmp, out)
            else:
                os.link(tmp, out)
        except FileExistsError:
            with tmp.open("rb") as new, out.open("rb") as old:
                if hashlib.file_digest(new, "sha256").digest() != hashlib.file_digest(old, "sha256").digest():
                    raise ValueError(f"A different visited-state export already exists at {out}")
    finally:
        tmp.unlink(missing_ok=True)
    return {"states": counts["states"]} if order_entries else counts


if __name__ == "__main__":
    from skip_order_data import DATA
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--episodes", type=Path, help="Doctor trajectory JSONL")
    source.add_argument("--order-entries", type=Path, help="Semantic router order_entry.jsonl from the staged hospital")
    cli.add_argument("--catalog", type=Path, default=DATA.parent.parent / "order_tools_history_gru_20261204/tool_catalog.json")
    cli.add_argument("--policy-id", required=True, help="Identity of the doctor/router which produced the trajectory")
    cli.add_argument("--train-index", type=Path, help="Keep registered training patients and skip episodes already indexed in this file")
    cli.add_argument("--limit-episodes", type=int)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.limit_episodes is not None and (args.order_entries or args.limit_episodes < 1):
        cli.error("--limit-episodes requires a positive count and --episodes")
    print(export(args.episodes or args.order_entries, json.loads(args.catalog.read_bytes()), args.policy_id, args.out,
                 args.train_index, args.limit_episodes, order_entries=bool(args.order_entries)))
