"""Reproduce a reasoning-only validation review. No logged actions or predictions are read."""
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from make_reasoning_targets import OUT,dump
from reasoning_text import ReasoningText


def packet():
    raw=OUT/"reasonings/rl_validation.jsonl"
    with raw.open(encoding="utf-8") as f:
        rows=sorted((json.loads(l) for l in f),key=lambda r:hashlib.sha256(("blind-tools-v1"+r["row_id"]).encode()).digest())
    groups=defaultdict(list)
    cases=set()
    for r in rows:
        tail=r["reasoning"][-500:].lower()
        g=("consult" if re.search(r"consult|no further|final diagnosis",tail) else "exam" if re.search(r"physical exam|focused exam",tail)
           else "order" if re.search(r"order|obtain|request",tail) else "other")
        if len(groups[g])>=8 or r["pmcid"] in cases: continue
        cases.add(r["pmcid"])
        groups[g].append({k:r[k] for k in ("row_id","pmcid","turn","reasoning")})
    clean=ReasoningText(json.loads((OUT/"actions.json").read_bytes()))
    packet=[r for rows in groups.values() for r in rows]
    for r in packet: r["reasoning"]=clean(r["reasoning"])
    return packet


def lock():
    pack=packet()
    dump(OUT/"review_packet.json",pack)
    notes=Path(__file__).with_name("reasoning_review.tsv")
    with notes.open(encoding="utf-8",newline="") as f:
        review={r["row_id"]:r for r in csv.DictReader(f,delimiter="\t")}
    actions=set(json.loads((OUT/"actions.json").read_bytes()))
    assert set(review)=={r["row_id"] for r in pack}
    with (OUT/"reasoning_review.jsonl").open("w",encoding="utf-8") as f:
        for r in pack:
            a=review[r["row_id"]]
            if a["status"]=="unresolved": continue
            y=sorted(a["actions"].split("|")) if a["actions"] else []
            assert a["status"] in ("complete","partial") and set(y)<=actions
            f.write(json.dumps(dict(r,target=y,complete=a["status"]=="complete",reviewer_note=a["reviewer_note"]),ensure_ascii=False)+"\n")
    p=OUT/"experiment_splits.json"
    manifest=json.loads(p.read_bytes())
    manifest["files"]["reasoning_review"]="reasoning_review.jsonl"
    dump(p,manifest)
    print("Locked",len(pack),"validation turns from distinct cases; review SHA-256",hashlib.sha256(notes.read_bytes()).hexdigest())


if __name__=="__main__": lock()
