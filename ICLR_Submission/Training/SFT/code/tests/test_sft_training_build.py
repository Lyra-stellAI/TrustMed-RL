"""Builder test: export pairs + qc manifest -> verl SFT parquet.

Run: python tests/test_sft_training_build.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

LH = Path(r"D:\TrustMed-RL\Long-Horizon")
TMP = Path(tempfile.mkdtemp())

# two tiny real image files (1x1 PNG)
PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c626001000000ffff03000006000557bfabd40000000049"
    "454e44ae426082")
img_a, img_b = TMP / "a.png", TMP / "b.png"
img_a.write_bytes(PNG)
img_b.write_bytes(PNG)


def pair(pmcid, turn, imgs):
    return {"pmcid": pmcid, "turn": turn, "phase": "workup",
            "images": [str(p) for p in imgs],
            "prompt": f"state of {pmcid} at turn {turn}",
            "response": "<reasoning>r</reasoning>\n<action>ask: q?</action>"}


train = [pair("PMC1", 1, []), pair("PMC1", 2, [img_a, img_b]),
         pair("PMC2", 1, [img_a]), pair("PMC3", 1, [])]
val = [pair("PMC9", 1, [img_b])]
qc = {"schema": "sft_qc_manifest/v1",
      "episodes": [{"pmcid": "PMC1", "reasons": []},
                   {"pmcid": "PMC2", "reasons": ["fused-below-bar"]},
                   {"pmcid": "PMC3", "reasons": []},
                   {"pmcid": "PMC9", "reasons": []}]}
(TMP / "train.jsonl").write_text("\n".join(json.dumps(p) for p in train),
                                 encoding="utf-8")
(TMP / "val.jsonl").write_text("\n".join(json.dumps(p) for p in val),
                               encoding="utf-8")
(TMP / "qc.json").write_text(json.dumps(qc), encoding="utf-8")

r = subprocess.run(
    [sys.executable, str(LH / "sft_training" / "build_verl_sft_dataset.py"),
     "--train", str(TMP / "train.jsonl"), "--val", str(TMP / "val.jsonl"),
     "--qc-manifest", str(TMP / "qc.json"), "--out-dir", str(TMP / "out")],
    capture_output=True, text=True)
assert r.returncode == 0, r.stderr

tr = pd.read_parquet(TMP / "out" / "sft_train.parquet")
va = pd.read_parquet(TMP / "out" / "sft_val.parquet")
# qc gate: PMC2 dropped (nonempty reasons), PMC1 keeps both pairs, PMC3 one
assert sorted(tr.pmcid) == ["PMC1", "PMC1", "PMC3"], sorted(tr.pmcid)
assert list(va.pmcid) == ["PMC9"]

row = tr[(tr.pmcid == "PMC1") & (tr.turn == 2)].iloc[0]
msgs = list(row["messages"])
assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
content = list(msgs[0]["content"])
# images BEFORE text, Qwen-VL convention
assert [c["type"] for c in content] == ["image", "image", "text"]
assert content[0]["image"] == str(img_a) and content[2]["text"] == row["prompt"]
a_content = list(msgs[1]["content"])
assert a_content[0]["type"] == "text" and a_content[0]["text"] == row["response"]
assert list(row["images"]) == [str(img_a), str(img_b)]

man = json.loads((TMP / "out" / "dataset_manifest.json").read_text())
assert man["train"]["pairs"] == 3 and man["train"]["episodes"] == 2
assert man["train"]["images_per_pair"].get("2") == 1 \
    or man["train"]["images_per_pair"].get(2) == 1
assert man["train"]["missing_images"] == 0

# missing image file -> hard failure
bad = [pair("PMC1", 3, [TMP / "nope.png"])]
(TMP / "bad.jsonl").write_text(json.dumps(bad[0]), encoding="utf-8")
r2 = subprocess.run(
    [sys.executable, str(LH / "sft_training" / "build_verl_sft_dataset.py"),
     "--train", str(TMP / "bad.jsonl"), "--val", str(TMP / "val.jsonl"),
     "--out-dir", str(TMP / "out2")],
    capture_output=True, text=True)
assert r2.returncode != 0 and "missing" in (r2.stderr + r2.stdout)

# train/val pmcid overlap -> hard failure
(TMP / "val_overlap.jsonl").write_text(json.dumps(pair("PMC1", 9, [])),
                                       encoding="utf-8")
r3 = subprocess.run(
    [sys.executable, str(LH / "sft_training" / "build_verl_sft_dataset.py"),
     "--train", str(TMP / "train.jsonl"),
     "--val", str(TMP / "val_overlap.jsonl"), "--out-dir", str(TMP / "out3")],
    capture_output=True, text=True)
assert r3.returncode != 0 and "overlap" in (r3.stderr + r3.stdout)

print("SFT TRAINING BUILD TESTS PASSED")
