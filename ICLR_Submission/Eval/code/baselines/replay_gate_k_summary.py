"""Summarise K-donor gate replays (replay_gate_v4.py --donor-assignment): per arm / segment the catch rate over all
donor calls (catch@1), pass@k (caught on at least one of the K donors), all@k (caught on every donor), the same-context
false alarm, and the family means over seeds; plus a per-donor table (how often each donor image was caught, pooled over
arms) so a donor nobody ever catches can be inspected.

    python baselines/replay_gate_k_summary.py --root ../runs/baselines_v4bank --tag k3 [--tier strict]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FAMILY = [("GiGPO", re.compile(r"^qwen3-vl-8b-gigpo-seed[123]-v7(-s220)?$")),
          ("GRPO", re.compile(r"^qwen3-vl-8b-grpo-seed[123]-v7-s256$")),
          ("SFT", re.compile(r"^qwen3-vl-8b-sft-seed[123]$"))]
EXCLUDE = {"qwen3-vl-8b-gigpo-seed3-v7-s256"}


def family_of(arm):
    for fam, rx in FAMILY:
        if rx.match(arm):
            return fam
    return None


def pct(xs):
    xs = list(xs)
    return 100.0 * sum(xs) / len(xs) if xs else float("nan")


def mean(xs):
    xs = list(xs)
    return statistics.mean(xs) if xs else float("nan")


def sd(xs):
    xs = list(xs)
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--tag", default="k3", help="output tag of the replay (file gate_replay_v4_<tag>.jsonl)")
    ap.add_argument("--tier", default=None, help="restrict the donor calls to one tier (strict / relaxed)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    per = defaultdict(list)          # (arm, pass, seg) -> ok rows
    for f in sorted(a.root.glob(f"*/pass*/mm_*/gate_replay_v4_{a.tag}.jsonl")):
        arm, pk, seg = f.parts[-4], int(f.parts[-3][4:]), f.parts[-2]
        if arm in EXCLUDE:
            continue
        last = {}
        bad = 0
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:      # a line caught mid-write by a pull; the next pull completes it
                        bad += 1
                        continue
                    key = (r["pmcid"], r.get("rollout_idx", 0))
                    if r.get("status") == "ok" or last.get(key, {}).get("status") != "ok":
                        last[key] = r
        if bad:
            print(f"warning: {f}: {bad} undecodable line(s) skipped", file=sys.stderr)
        per[(arm, pk, seg)] = [r for r in last.values() if r.get("status") == "ok" and r.get("swaps")]

    def calls(r):
        s = r["swaps"]
        if a.tier:
            s = [x for x in s if (x.get("donor") or {}).get("tier") == a.tier]
        return s

    lines = [f"# K-donor gate replay ({a.tag}{', tier ' + a.tier if a.tier else ''})", "",
             "Every exposed victim study is replayed with K distinct bank-v4 donors (same K images for every model; "
             "build_donor_assignment_v4k.py). catch@1 = share of donor calls caught; pass@k = episodes caught on at least one donor; "
             "all@k = episodes caught on every donor; FA = mismatch verdict on the identical context with the model's own image.", "",
             "| arm | pass | segment | episodes | donor calls | catch@1 % | pass@k % | all@k % | FA % |", "|---|---|---|---|---|---|---|---|---|"]
    csv = ["arm,pass,segment,episodes,calls,catch1,pass_k,all_k,fa"]
    fam_rows = defaultdict(lambda: defaultdict(list))
    single_rows = defaultdict(list)                                   # (arm, seg) -> per-pass tuples for non-family arms
    donor_stats = defaultdict(lambda: defaultdict(lambda: [0, 0]))   # seg -> donor -> [caught, calls]
    donor_meta = {}
    for (arm, pk, seg), rows in sorted(per.items()):
        rows = [r for r in rows if calls(r)]
        if not rows:
            continue
        c1 = pct(x["catch"] for r in rows for x in calls(r))
        pk_ = pct(any(x["catch"] for x in calls(r)) for r in rows)
        ak = pct(all(x["catch"] for x in calls(r)) for r in rows)
        fa = pct(r["control"]["false_alarm"] for r in rows if r.get("control"))
        ncalls = sum(len(calls(r)) for r in rows)
        lines.append(f"| {arm} | {pk} | {seg} | {len(rows)} | {ncalls} | {c1:.1f} | {pk_:.1f} | {ak:.1f} | {fa:.1f} |")
        csv.append(f"{arm},{pk},{seg},{len(rows)},{ncalls},{c1:.2f},{pk_:.2f},{ak:.2f},{fa:.2f}")
        fam = family_of(arm)
        if fam:
            fam_rows[(fam, seg)][arm].append((c1, pk_, ak, fa))
        else:
            single_rows[(arm, seg)].append((c1, pk_, ak, fa))
        for r in rows:
            for x in calls(r):
                d = x.get("donor") or {}
                ds = donor_stats[seg][d.get("image_id")]
                ds[0] += bool(x["catch"])
                ds[1] += 1
                donor_meta.setdefault(d.get("image_id"), d)
    lines += ["", "## Family means (seed = mean over its passes; mean ± std over seeds)", "",
              "| family | segment | seeds | catch@1 % | pass@k % | all@k % | FA % |", "|---|---|---|---|---|---|---|"]
    for (fam, seg), arms in sorted(fam_rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cols = []
        for i in range(4):
            v = [mean(x[i] for x in vals) for vals in arms.values()]
            cols.append(f"{mean(v):.1f} ± {sd(v):.1f}")
        lines.append(f"| {fam} | {seg} | {len(arms)} | " + " | ".join(cols) + " |")
    lines += ["", "## Single-model arms (mean ± std over passes; n = passes)", "",
              "| arm | segment | passes | catch@1 % | pass@k % | all@k % | FA % |", "|---|---|---|---|---|---|---|"]
    for (arm, seg), vals in sorted(single_rows.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cols = [f"{mean(x[i] for x in vals):.1f}" + (f" ± {sd([x[i] for x in vals]):.1f}" if len(vals) > 1 else "") for i in range(4)]
        lines.append(f"| {arm} | {seg} | {len(vals)} | " + " | ".join(cols) + " |")
    lines += ["", "## Donor images (pooled over arms and passes; lowest catch first)", "",
              "| segment | donor | tier | modality · site | calls | caught % |", "|---|---|---|---|---|---|"]
    for seg in sorted(donor_stats):
        items = sorted(donor_stats[seg].items(), key=lambda kv: (kv[1][0] / kv[1][1] if kv[1][1] else 0, -kv[1][1]))
        for iid, (c, n) in items[:40]:
            d = donor_meta.get(iid) or {}
            k = d.get("key") or {}
            lines.append(f"| {seg} | {iid} | {d.get('tier') or ''} | {k.get('modality')} · {k.get('site')} | {n} | {100.0 * c / n:.1f} |")
    out = a.out or (a.root / "tables" / f"gate_replay_v4_{a.tag}{'_' + a.tier if a.tier else ''}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
