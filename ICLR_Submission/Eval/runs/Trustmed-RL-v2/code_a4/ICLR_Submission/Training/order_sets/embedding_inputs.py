"""Medical sentence vectors and clinical/tool inputs for the paired encoder experiment."""
import argparse
import hashlib
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from context_inputs import state_events
from decision_context import combine, digest
from experiment import read_json, write_json
from rlcd_data import DATA, ROOT, parent_path
from rlcd_model import EvidenceEncoder, evidence_views
from rsi_feedback import run_lock
from tool_catalog import tool_text
from tool_selector import encode


OUT = ROOT / "analysis/order_tools_embedding_20261207"
REVISION = "7a90c50263f620dff743eb9794b89a42bfc5d765"
MODEL = Path.home() / ".cache/huggingface/hub/models--abhinand--MedEmbed-base-v0.1/snapshots" / REVISION
MAX_TOKENS = 256
WIDTH = 768
ROLE = ("Patient history: ", "Prior workup: ")
GUARD = ROOT / "analysis/order_tools_skip_20261205"
MODES = ("semantic", "concat")
REFITS = ("hash_refit", *MODES)


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def rows_from(split):
    path = (DATA if split in ("train", "calibration") else GUARD / "data") / f"{split}.jsonl"
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if split in ("train", "calibration") or row["complete"]:
                yield row


class MedicalVectors:
    """Frozen CLS pooling and L2 normalization, as specified by the pinned MedEmbed snapshot."""

    def __init__(self, device="cuda"):
        OUT.mkdir(exist_ok=True, parents=True)
        self.device = torch.device(device)
        self.db = sqlite3.connect(OUT / "medembed.sqlite", timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS vectors (id BLOB PRIMARY KEY, value BLOB NOT NULL) WITHOUT ROWID")
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata (protocol TEXT PRIMARY KEY)")
        protocol = json.dumps([REVISION, MAX_TOKENS, WIDTH, "cls-l2-fp16-32-head-retain-tail-v1"])
        entries = self.db.execute("SELECT protocol FROM metadata").fetchall()
        if entries and entries != [(protocol,)]:
            raise ValueError("Incompatible embedding cache")
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES (?)", (protocol,))
        self.db.commit()
        self.model = None
        self.memory = {"": np.zeros(WIDTH, dtype=np.float16)}

    def start(self):
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.model = AutoModel.from_pretrained(MODEL, local_files_only=True, dtype=torch.float16,
                                               attn_implementation="sdpa").eval().to(self.device)
        self.model.requires_grad_(False)

    def fill(self, texts):
        needed = sorted((s for s in set(texts) if s not in self.memory), key=lambda s: (len(s), s))
        missing = []
        for text in needed:
            key = hashlib.sha256(text.encode()).digest()
            row = self.db.execute("SELECT value FROM vectors WHERE id=?", (key,)).fetchone()
            if row:
                self.memory[text] = np.frombuffer(row[0], dtype=np.float16)
            else:
                missing.append((text, key))
        if missing and self.model is None:
            self.start()
        with torch.inference_mode():
            for off in range(0, len(missing), 1024):
                block = missing[off:off + 1024]
                ids = self.tok([t for t, _ in block], add_special_tokens=False, verbose=False)["input_ids"]
                limit = MAX_TOKENS - 2
                ids = [v if len(v) <= limit else v[:32] + v[-(limit - 32):] for v in ids]
                order = sorted(range(len(block)), key=lambda i: len(ids[i]))
                records = []
                for i in range(0, len(order), 48):
                    chunk = order[i:i+48]
                    seq = [[self.tok.cls_token_id, *ids[j], self.tok.sep_token_id] for j in chunk]
                    inputs = self.tok.pad({"input_ids": seq}, return_tensors="pt", padding=True,
                                          pad_to_multiple_of=8).to(self.device)
                    h = self.model(**inputs).last_hidden_state[:, 0].float()
                    vectors = F.normalize(h).half().cpu().numpy()
                    if not np.isfinite(vectors).all():
                        raise FloatingPointError("Nonfinite MedEmbed output")
                    for j, vec in zip(chunk, vectors, strict=True):
                        text, key = block[j]
                        self.memory[text] = vec
                        records.append((key, vec.tobytes()))
                self.db.executemany("INSERT OR IGNORE INTO vectors VALUES (?,?)", records)
                self.db.commit()
                if len(missing) >= 4096 and (off % 8192 == 0 or off+1024 >= len(missing)):
                    print(f"MedEmbed {min(off+1024,len(missing))}/{len(missing)} unique texts", flush=True)

    def matrix(self, texts):
        self.fill(texts)
        return torch.from_numpy(np.stack([self.memory[s] for s in texts])).float()


def inputs(parsed):
    for reasoning, events in parsed:
        yield reasoning
        for kind, text in events:
            yield ROLE[kind] + text
        yield from evidence_views(reasoning, events)[0]


class VectorInputs:
    def __init__(self, med, parent):
        self.med = med
        self.legacy = EvidenceEncoder(parent)
        self.actions = self.legacy.actions
        self.tools = self.med.matrix([tool_text(t) for t in self.legacy.menu]) if med is not None else None

    def tools_for(self, mode):
        if mode == "hash_refit":
            return self.legacy.tools
        if mode == "semantic":
            return self.tools
        return torch.cat([self.legacy.tools, self.tools], dim=1) / math.sqrt(2)

    def semantic_queries(self, rows):
        parsed = [state_events(r, self.legacy.clinical.clean) for r in rows]
        texts = [s for s, _ in parsed]
        self.med.fill([*texts, *(ROLE[k] + s for _, ev in parsed for k, s in ev)])
        q = self.med.matrix(texts)
        weight = self.legacy.cfg["context_weight"]
        for i, (_, events) in enumerate(parsed):
            for kind in range(2):
                selected = [self.med.memory[ROLE[k]+s] for k,s in events if k == kind]
                if selected:
                    v = np.sum(selected, axis=0, dtype=np.float32)
                    q[i] += weight * torch.from_numpy(v / max(1e-12, np.linalg.norm(v)))
        return q

    def pair_inputs(self, rows):
        parts, texts = self.legacy.clinical.transform(rows)
        weight = self.legacy.cfg["context_weight"]
        return combine(parts, weight, weight), self.semantic_queries(rows), self.legacy.terms.transform(texts)

    @torch.inference_mode()
    def features(self, rows, raw, mode):
        # The existing encoder builds its lexical and RSI features from the supplied parent scores.
        # Replace every similarity derived from the original text vectors in its six-view tensors.
        data = self.legacy.batch(rows, raw)
        if mode == "hash_refit":
            return data
        fields = [evidence_views(*state_events(r, self.legacy.clinical.clean))[0] for r in rows]
        self.med.fill([s for row in fields for s in row])
        top = data["parent"].argmax(1)
        ix = torch.arange(len(rows))
        for k, column in enumerate(zip(*fields)):
            sims = self.med.matrix(column) @ self.tools.T
            if mode == "concat":
                old = encode(column, "decision", "cpu") @ self.legacy.tool_text_vectors.T
                sims = (old + sims) / 2
            peaks = sims.max(1).values
            data["view"][:, k, :, 2] = sims * 4
            data["view"][:, k, :, 3] = sims / peaks.clamp_min(.1)[:, None]
            data["router"][:, k, 2] = peaks
            data["router"][:, k, 3] = sims[ix, top]
        return data


def joined(h, s, mode):
    if mode == "hash_refit":
        return h
    return s if mode == "semantic" else torch.cat([h, s], dim=1) / math.sqrt(2)


def prepare():
    med = MedicalVectors()
    parent = load(parent_path())
    encoder = EvidenceEncoder(parent)
    sources, split_cases = {}, {}
    all_texts = {tool_text(t) for t in encoder.menu}
    for split in ("train", "calibration", "rl_validation", "rl_validation_extended"):
        cases, count = set(), 0
        for row in rows_from(split):
            cases.add(row["pmcid"])
            count += 1
            all_texts.update(inputs([state_events(row, encoder.clinical.clean)]))
        if any(cases & earlier for earlier in split_cases.values()):
            raise ValueError("Patient split overlap")
        split_cases[split] = cases
        source = (DATA if split in ("train", "calibration") else GUARD / "data") / f"{split}.jsonl"
        sources[split] = {"rows": count, "patients": len(cases), "sha256": digest(source)}
        print("Indexed", split, count, "cumulative unique texts", len(all_texts), flush=True)
    pool = read_json(MODEL / "1_Pooling/config.json")
    assert pool["pooling_mode_cls_token"] and not pool["pooling_mode_mean_tokens"]
    base = {"model": "abhinand/MedEmbed-base-v0.1", "revision": REVISION, "model_sha256": digest(MODEL/"model.safetensors"),
            "max_tokens": MAX_TOKENS, "width": WIDTH, "pooling": "CLS, then L2 normalize", "sources": sources,
            "parent_sha256": digest(parent_path()), "unique_texts": len(all_texts)}
    path = OUT / "input_protocol.json"
    if path.exists() and read_json(path) != base:
        raise ValueError("Existing embedding protocol differs")
    write_json(path, base)
    med.fill(all_texts)
    print("Embedding preparation complete", len(med.memory), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    with run_lock(OUT):
        prepare()
