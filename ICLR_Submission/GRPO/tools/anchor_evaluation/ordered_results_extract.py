"""Link actual workup requisitions to their public written findings and receipt times."""
import argparse
import json
import re
from collections import Counter, defaultdict

import pandas as pd
import pyarrow.parquet as pq

from event_credit_extract import OUT as EVENT_RUN
from workup_extract import CLASSES, OUT as PRIOR, ROOT, SEEDS, ar, has_finding, input_paths, reward

OUT = ROOT / "analysis/workup_ordered_results_20261208"
PE = ar.norm(ar.sc.PE_VIRTUAL_L1)
IHC = "pathology/immunohistochemistry"
PE_SECTIONS = {ar.norm(k): {ar.norm(x) for x in v} for k, v in ar.sc.PE_MENU_MAP.items()}
CLASS_BITS = {ar.norm(c): 1 << j for j, c in enumerate(CLASSES)}
CLASS_BITS[PE] = CLASS_BITS["physical_examination"]


def key_for(raw, verb):
    return (PE + "/" if verb == "physical_examination" and "/" not in raw else "") + ar.norm(raw)


class Chart:
    def __init__(self, flat, cfg, panels, event_ids):
        self.public = ar.Chart(flat, cfg, {}, panels)
        self.ids = event_ids
        self.cache = {}

    def matches(self, item, label, picture, asset=None):
        stamp = item, label, picture, asset
        if stamp not in self.cache:
            src = self.public.by_name if picture else self.public.by_result
            kind, _, category = item.partition("/")
            records = []
            for r in src.get(ar.norm(label), ()):
                cat = ar.norm(r.category)
                if kind == PE and r.l1 == "Physical_Examination" and cat in PE_SECTIONS.get(category, set()):
                    records.append(r)
                elif ar.norm(r.l1) == kind and cat == category:
                    records.append(r)
            if asset and len(records) > 1:
                matched = [r for r in records if asset in self.public.assets[r.rid]] or [
                    r for r in records if r.asset_id == asset.partition("#")[0]]
                if matched:
                    records = matched
            self.cache[stamp] = tuple(r.rid for r in records)
        return self.cache[stamp]


def load_charts():
    src = reward.GRPO / "data"
    crosswalk = pd.read_parquet(EVENT_RUN / "archive_source_events.parquet", columns=["case","rid","event_ids"])
    by_case = {c: dict(zip(d.rid, map(tuple, d.event_ids))) for c, d in crosswalk.groupby("case", sort=False)}
    cfg = ar.gym.kwargs_to_config(dict(max_asks=4, max_workup_turns=6, max_searches=0, search_enabled=False),
                                 profiles=src/"profiles.parquet", images_dir=src, out=OUT, post_baseline=True, menu_version=2)
    panels = ar.sc.load_panel_assets(src/"panel_assets.parquet")["map"]
    result = {}
    for batch in pq.ParquetFile(src/"profiles.parquet").iter_batches(columns=ar.PROFILE_COLUMNS, batch_size=128):
        for flat in batch.to_pylist():
            c = flat["pmcid"]
            if c in by_case:
                result[c] = Chart(flat, cfg, panels, by_case[c])
    assert result.keys() == by_case.keys()
    return result


class Visit:
    def __init__(self, chart, pools, audit):
        self.chart, self.pools, self.audit = chart, pools, audit
        self.orders, self.deliveries, self.steps = {}, [], []
        self.tokens, self.focus, self.fresh, self.images_seen, self.public_seen = set(), set(), set(), set(), set()
        self.issued_events, self.pending = set(), defaultdict(dict)
        self.mask = 0
        self.unbound = self.ihc_unbound = False

    def snapshot(self, ordinal, turn):
        recent_focus = frozenset(p for p in self.fresh if p[0] == IHC)
        self.steps.append((ordinal, turn, ar.intern(self.pools["set"], frozenset(self.tokens)),
                           ar.intern(self.pools["set"], frozenset(self.focus)), self.mask, self.unbound, self.ihc_unbound,
                           len(self.tokens), ar.intern(self.pools["set"], frozenset(self.fresh)), len(self.fresh),
                           any(p[1].startswith("?") for p in self.fresh),
                           ar.intern(self.pools["set"], recent_focus), len(recent_focus),
                           any(p[1].startswith("?") for p in recent_focus)))

    def deliver(self, origin, item, name, finding, rid, turn, delayed):
        if not has_finding(finding):
            self.audit["placeholder_lines"] += 1
            return
        o = self.orders[origin]
        if item not in o["requested"] or turn < o["turn"]:
            raise ValueError("A report did not follow its own requisition")
        visible = (item, ar.norm(name), ar.norm(finding))
        ids = self.chart.ids[rid] if rid is not None else ()
        if visible in self.public_seen or (ids and all(e in self.issued_events for e in ids)):
            self.audit["repeat_written_lines"] += 1
            return
        self.public_seen.add(visible)
        if ids:
            new_ids = [e for e in ids if e not in self.issued_events]
            self.issued_events.update(new_ids)
        else:
            new_ids = ["?" + str(ar.intern(self.pools["unbound"], visible))]
            self.unbound = True
            self.ihc_unbound |= item == IHC
        for eid in new_ids:
            token = (item, eid)
            self.tokens.add(token)
            if item == IHC:
                self.focus.add(token)
            self.fresh.add(token)
        self.mask |= CLASS_BITS[item.partition("/")[0]]
        o["returned"].add(item)
        o["delayed" if delayed else "direct"] += 1
        self.deliveries.append((o["ordinal"], o["turn"], turn, item, rid, list(ids), bool(delayed), name))

    def read_batch(self, origin, verb, items, obs, waiting, turn):
        for raw, line in ar.public_results(items, obs):
            item = key_for(raw, verb)
            if item not in self.orders[origin]["requested"]:
                raise ValueError(f"Unrequested line in an order batch: {raw}")
            match = ar.PICTURE.search(line)
            if match and line.rstrip().endswith("]"):
                if match["kind"] not in ("image pending", "image not delivered"):
                    waiting.append((item, line[:match.start()]))
                continue
            possible = self.chart.matches(item, line, False)
            rid = possible[0] if len(possible) == 1 else None
            if possible:
                record = self.chart.public.ep.records[possible[0]]
                name, finding = record.name, record.findings
            else:
                name, _, finding = line.partition(": ")
            self.deliver(origin, item, name, finding, rid, turn, False)

    def images(self, origin, waiting, records):
        if records and (len(records) != len(waiting) or any(
                ar.norm(r[1]) != ar.norm(p[1]) for r, p in zip(records, waiting))):
            raise ValueError("Public images do not match the recorded gate attachment list")
        for i, (item, label) in enumerate(waiting):
            asset = records[i][0] if records else None
            possible = self.chart.matches(item, label, True, asset)
            for rid in possible:
                owners = self.pending[rid]
                owners[(origin,item)] = owners.get((origin,item), False) or len(possible) == 1
            # Identical attachments of the same study are one visual observation.
            picture = (item, ar.norm(label), asset or (possible if possible else "unspecified"))
            if picture not in self.images_seen:
                self.images_seen.add(picture)
                self.orders[origin]["images"] += 1
        waiting.clear()

    def order(self, ordinal, t, gates):
        initial = t["payload"] if isinstance(t["payload"], list) else [t["payload"]]
        requested = set(ar.action_kind(t)[1])
        self.orders[ordinal] = dict(ordinal=ordinal, turn=t["turn"], verb=t["verb"], requested=requested,
                                    returned=set(), direct=0, delayed=0, images=0)
        waiting = []
        self.read_batch(ordinal, t["verb"], initial, t.get("observation") or "", waiting, t["turn"])
        for gate in gates:
            data = (gate.get("gate") or {}).get("batch") or {}
            if data.get("order_turn") is not None and data["order_turn"] != t["turn"]:
                raise ValueError("Gate referenced a different originating order")
            if data.get("delivery_obs"):
                self.read_batch(ordinal, t["verb"], data["ordered"], data["delivery_obs"], waiting, gate["turn"])
            self.images(ordinal, waiting, data.get("records") or ())
        self.images(ordinal, waiting, ())

    def consult(self, t):
        text = ar.norm(t.get("observation") or "")
        for release in t.get("released") or ():
            rid = release["rid"]
            r = self.chart.public.ep.records[rid]
            if not has_finding(r.findings):
                self.audit["empty_consult_lines"] += 1
                continue
            name, finding = ar.norm(r.name), ar.norm(r.findings)
            if name != ar.norm(release["name"]):
                raise ValueError("Specialist report name differs from its recorded source")
            opening = ar.norm(f"- {r.name} (")
            tail = "): " + finding
            printed = opening + ar.norm(release.get("category") or "") + tail
            if printed not in text and not re.search(re.escape(opening) + r"[^:]*?" + re.escape(tail), text):
                raise ValueError(f"Unverified specialist report for record {rid}: {text[:300]}")
            for_owner = self.pending.get(rid, {})
            if not for_owner:
                self.audit["consult_without_proven_order"] += 1
                continue
            first = min(for_owner)
            if len(for_owner) > 1 and not for_owner[first]:
                self.audit["ambiguous_consult_origin"] += 1
                continue
            self.deliver(*first, r.name, r.findings, rid, t["turn"], True)

    def replay(self, rec):
        turns = rec["turns"]
        indices = [i for i,t in enumerate(turns) if t["phase"] != "gate"]
        for ordinal, i in enumerate(indices):
            t = turns[i]
            stop = indices[ordinal + 1] if ordinal + 1 < len(indices) else len(turns)
            gates = turns[i+1:stop]
            if t["phase"] == "workup":
                self.snapshot(ordinal, t["turn"])
            self.fresh.clear()
            if t["verb"] in ar.ORDER:
                if t["phase"] != "workup":
                    raise ValueError("Order outside the workup cohort")
                self.order(ordinal,t,gates)
            elif t["verb"] == "consult_specialist":
                self.consult(t)
            elif any((g.get("gate") or {}).get("batch") for g in gates):
                raise ValueError("Gate delivery followed an action other than an order")


STEP = ["ordinal","turn","all_events","focus","written_mask","bad_all","bad_focus","held","last","last_n",
        "last_bad","last_ihc","last_ihc_n","last_ihc_bad"]
ORD = ["ordinal","turn","verb","items","asked_exams","returned_items","returned_exams","direct","delayed",
       "images","ihc_requested","ihc_returned","returned_categories"]
RECEIPT = ["ordinal","order_turn","receipt_turn","ordered_item","rid","event_ids","via_specialist","study"]


def run(stem, charts):
    _, sources = input_paths(stem)
    eps = pd.read_parquet(PRIOR/"features"/f"{stem}-episodes.parquet", columns=[
        "visit","roll","source","byte_offset","case","checkpoint","decisions","order_actions","test_items","exam_items"])
    steps, orders, receipts, audit, pools = [], [], [], Counter(), defaultdict(dict)
    for source, episodes in eps.groupby("source"):
        src = sources[source]
        with (reward.DEFAULT_ARCHIVE/src["file"]).open("rb") as stream:
            for ep in episodes.sort_values("byte_offset").itertuples():
                stream.seek(ep.byte_offset)
                rec = ar.load_json(stream.readline())
                m = rec["meta"]
                if (m["pmcid"],m["rollout_idx"],m["global_step"]+src["effective_step_offset"]) != (ep.case,ep.roll,ep.checkpoint):
                    raise ValueError("Archived rollout identity mismatch")
                v = Visit(charts[ep.case], pools, audit)
                v.replay(rec)
                if len(v.steps)!=ep.decisions or len(v.orders)!=ep.order_actions:
                    raise ValueError("Workup or order count differs from the archived action ledger")
                ident = (ep.visit, ep.roll)
                steps.extend(ident + s for s in v.steps)
                n_items = 0
                for o in v.orders.values():
                    ask, ret = o["requested"], o["returned"]
                    n_items += len(ask)
                    orders.append(ident + (o["ordinal"],o["turn"],o["verb"],len(ask),sum(k.startswith(PE+"/") for k in ask),
                                           len(ret),sum(k.startswith(PE+"/") for k in ret),o["direct"],o["delayed"],
                                           o["images"],IHC in ask,IHC in ret,"|".join(sorted(ret))))
                if n_items != ep.test_items + ep.exam_items:
                    raise ValueError("Requested category count differs from saved orders")
                receipts.extend(ident + r for r in v.deliveries)
    for label, rows, cols in [("steps",steps,STEP),("orders",orders,ORD),("receipts",receipts,RECEIPT)]:
        df = pd.DataFrame.from_records(rows, columns=["visit","roll",*cols])
        df.to_parquet(OUT/f"{stem}-{label}.parquet",index=False)
    (OUT/f"{stem}-provenance.json").write_text(json.dumps(audit, indent=2))
    print(stem, "orders",len(orders),"new written findings",len(receipts),"audit",dict(audit),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems", nargs="+", default=SEEDS)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    charts = load_charts()
    for selected in args.stems:
        run(selected, charts)
