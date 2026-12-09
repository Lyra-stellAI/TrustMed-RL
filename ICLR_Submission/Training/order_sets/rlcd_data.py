"""Prepare the calibrated order experiment from the frozen RSI and its development splits."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from experiment import labelled, read_json, write_json
from rlcd_model import EvidenceEncoder
from rsi_feedback import DATA, OUT as RSI, ROOT, run_lock


OUT = ROOT / "analysis/order_tools_rlcd_20261204"
KEYS = ("common","view","router","valid")
FIELDS = ("row_id","pmcid","turn","prior_history","prior_workup","reasoning","target","complete")


def read_rows(group):
    path = DATA / read_json(DATA / "experiment_splits.json")["files"][group]
    with path.open(encoding="utf-8") as stream:
        return [{**{k:r[k] for k in FIELDS},"source":r.get("origin",{}).get("source","review")}
                for r in map(json.loads,stream)]


def parent_path():
    record = read_json(RSI / "frozen.json")["champion"]
    path = RSI / record["file"]
    if digest(path) != record["sha256"]:
        raise ValueError("Frozen RSI checksum changed.")
    return path


def save_pt(path, obj):
    temp = path.with_suffix(".part")
    torch.save(obj,temp)
    temp.replace(path)


def encode_rows(rows, encoder, raw=None):
    chunks = []
    for i in range(0,len(rows),128):
        chunk = rows[i:i+128]
        chunks.append(encoder.batch(chunk,None if raw is None else raw[i:i+len(chunk)]))
        if i and i % 4096 == 0:
            print(f"Encoded {i:,}/{len(rows):,} turns",flush=True)
    packed = {k:torch.cat([b[k] for b in chunks]) for k in chunks[0]}
    y, complete = labelled(rows,encoder.actions)
    return {**packed,"y":y.bool(),"complete":complete}


def export_training_rows():
    """Publish the exact ordered examples used by the RLCD fit and trace three labels to their source text."""
    source = DATA/read_json(DATA/"experiment_splits.json")["files"]["train"]
    catalog = read_json(DATA/"tool_catalog.json")
    samples, n = {}, 0
    dest = OUT/"training_rows.jsonl"
    temp = dest.with_suffix(".part")
    with source.open(encoding="utf-8") as src, temp.open("w",encoding="utf-8",newline="\n") as output:
        for line, rec in enumerate(map(json.loads,src),1):
            row = {**{k:rec[k] for k in FIELDS},"source":rec["origin"]["source"]}
            if row["complete"]:
                output.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
                n += 1
            key = None
            if row["complete"] and row["source"]=="RL":
                if len(row["target"])>=2:
                    key = "multi"
                elif not row["target"]:
                    key = "empty"
            if row["row_id"]=="sft-PMC5177716-11":
                key = "partial"
            if key and key not in samples:
                samples[key] = {**row,"used_in_rlcd_loss":row["complete"],"original_train_jsonl_line":line,
                                "rlcd_training_jsonl_line":n if row["complete"] else None,
                                "decision_quote":rec["decision_quote"],"label_evidence":rec["evidence"]}
    temp.replace(dest)
    write_json(OUT/"training_preview.json",{"catalog_size":len(catalog),
        "encoding":"Complete: membership in target is 1 and all other tools are 0. Partial: only listed positives are known.",
        "rows":[samples[k] for k in ("multi","empty","partial")]})
    return {"file":dest.name,"sha256":digest(dest),"rows":n}


def prepare():
    fb = read_json(RSI / "feedback.json")
    files = read_json(DATA / "experiment_splits.json")["files"]
    inputs = {g:digest(DATA/files[g]) for g in ("train","calibration")}
    inputs.update(catalog=digest(DATA/"tool_catalog.json"),parent=digest(parent_path()),
                  feedback=digest(RSI/"feedback.npz"),encoder=digest(Path(__file__).with_name("rlcd_model.py")))
    if any(inputs[k]!=fb["inputs"][k+"_sha256"] for k in ("catalog","train","calibration")) or inputs["feedback"]!=fb["cache_sha256"]:
        raise ValueError("Development data and frozen feedback disagree.")
    receipt = OUT/"preparation.json"
    if receipt.exists():
        old = read_json(receipt)
        if inputs!=old["inputs"]:
            raise ValueError("This output belongs to a different data or encoder version.")
        if all((OUT/f).is_file() and digest(OUT/f)==h for f,h in old["cache_hashes"].items()):
            exported = old.get("training_export",{})
            if (not (OUT/"training_preview.json").is_file() or not (OUT/"training_rows.jsonl").is_file()
                    or exported.get("sha256")!=digest(OUT/"training_rows.jsonl")):
                old["training_export"] = export_training_rows()
                if old["training_export"]["rows"]!=old["splits"]["train"]["complete"]:
                    raise ValueError("Export and fitted training counts differ.")
                write_json(receipt,old)
            return
    parent = torch.load(parent_path(),map_location="cpu",weights_only=True)
    encoder = EvidenceEncoder(parent)
    if encoder.menu!=read_json(DATA/"tool_catalog.json"):
        raise ValueError("Catalog mismatch")
    cases, stats, hashes = {}, {}, {}
    with np.load(RSI/"feedback.npz",allow_pickle=False) as feedback:
        for group in ("train","calibration"):
            rows = read_rows(group)
            ids = np.array([r["row_id"] for r in rows])
            if not np.array_equal(ids,feedback[group+"_ids"]):
                raise ValueError("Feedback row identities differ from the data.")
            cases[group] = {r["pmcid"] for r in rows}
            kept = [i for i,r in enumerate(rows) if r["complete"]]
            stats[group] = {"all":len(rows),"complete":len(kept),"all_cases":len(cases[group]),
                "complete_cases":len({rows[i]["pmcid"] for i in kept}),
                "complete_source":dict(Counter(rows[i]["source"] for i in kept)),
                "partial":len(rows)-len(kept)}
            selected = [rows[i] for i in kept]
            data = encode_rows(selected,encoder,feedback[group][kept])
            if group=="calibration":
                fit = feedback["tuning"][kept]
                cut = ~fit & np.array([r["source"].upper()=="RL" for r in selected])
                if {r["pmcid"] for r,m in zip(selected,fit) if m} & {r["pmcid"] for r,m in zip(selected,cut) if m}:
                    raise ValueError("Probability fit and decision threshold have overlapping cases.")
                data.update(prob_fit=torch.from_numpy(fit),cut_fit=torch.from_numpy(cut))
                stats[group].update(prob_fit=int(fit.sum()),cut_fit=int(cut.sum()))
            dest = OUT/("prepared_"+group+".pt")
            save_pt(dest,data)
            hashes[dest.name] = digest(dest)
            print(group,stats[group],flush=True)
    if cases["train"] & cases["calibration"]:
        raise ValueError("Training and calibration cases overlap.")
    exported = export_training_rows()
    if exported["rows"]!=stats["train"]["complete"]:
        raise ValueError("Export and fitted training counts differ.")
    write_json(receipt,{"inputs":inputs,"splits":stats,"cache_hashes":hashes,"training_export":exported})


if __name__=="__main__":
    torch.set_num_threads(4)
    with run_lock(OUT):
        prepare()
