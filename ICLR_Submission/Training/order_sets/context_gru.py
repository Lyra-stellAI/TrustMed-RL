"""Chronological multi-label tool selection with signed feature hashing and a trainable GRU."""
import hashlib
import json
import math
import time
import zlib
from array import array
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from context_inputs import ClinicalText, state_events
from experiment import SEED, dataset, evaluate, labelled, read_json, write_json
from objective import set_loss
from tool_catalog import PE, simulator_action, tool_calls, tool_text
from tool_selector import CatalogTerms, PairHead, WORDS, calibration_cutoff


HASH_BINS = 65536
WIDTH = 64
BLOCK_WORDS = 128
BATCH = 192


@lru_cache(maxsize=262144)
def term_hash(term):
    return zlib.crc32(term.encode("utf-8"))


class BlockTable:
    """Intern text blocks for speed. IDs index a cache only and never enter the network."""
    def __init__(self, bins):
        if bins <= 1 or bins & (bins - 1):
            raise ValueError("The number of hash buckets must be a power of two")
        self.bins = bins
        self.block_ids = {"": 0}
        self.ptr = [0, 0]
        self.indices = array("i")
        self.weights = array("f")
        self.text_cache = {}

    def add(self, words):
        key = " ".join(words)
        if key in self.block_ids:
            return self.block_ids[key]
        block = len(self.block_ids)
        counts = {}
        hashes = [term_hash(word) for word in words]
        hashes.extend(term_hash(a + " " + b) for a, b in zip(words, words[1:]))
        for h in hashes:
            bucket = h & (self.bins - 1)
            counts[bucket] = counts.get(bucket, 0) + (1 if h >> 31 == 0 else -1)
        norm = math.sqrt(sum(v*v for v in counts.values())) or 1
        for k, v in counts.items():
            if v:
                self.indices.append(k)
                self.weights.append(v / norm)
        self.ptr.append(len(self.indices))
        self.block_ids[key] = block
        return block

    def blocks(self, text):
        if text not in self.text_cache:
            words = WORDS.findall(text.lower())
            first = len(words) % BLOCK_WORDS or BLOCK_WORDS
            chunks = [words[:first]] + [words[i:i+BLOCK_WORDS] for i in range(first, len(words), BLOCK_WORDS)]
            self.text_cache[text] = tuple(self.add(v) for v in chunks)
        return self.text_cache[text]

    def finish(self):
        return SparseBlocks(np.asarray(self.ptr), np.frombuffer(self.indices, dtype=np.int32),
                            np.frombuffer(self.weights, dtype=np.float32))


class SparseBlocks:
    def __init__(self, ptr, indices, weights):
        self.ptr, self.indices, self.weights = ptr, indices, weights

    def select(self, blocks, device):
        starts = self.ptr[blocks]
        counts = self.ptr[blocks + 1] - starts
        offsets = np.empty(len(counts) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        items = np.repeat(starts - offsets[:-1], counts) + np.arange(offsets[-1])
        return (torch.from_numpy(self.indices[items]).to(device),
                torch.from_numpy(offsets.astype(np.int32)).to(device),
                torch.from_numpy(self.weights[items]).to(device))


def encode_row(row, table, clinical):
    reasoning, earlier = state_events(row, clinical)
    seq = [b*3+kind for kind, text in [*earlier, (2, reasoning)] for b in table.blocks(text)]
    return np.asarray(seq, dtype=np.int32), reasoning


def tool_blocks(catalog, table):
    # Descriptions are static candidate information. Keep the full text in one tool bag.
    return np.asarray([table.add(WORDS.findall(tool_text(t).lower())) for t in catalog], dtype=np.int32)


def mask_sequence(seq, variant):
    if variant == "context":
        return seq
    if variant == "reasoning_only":
        return seq[seq % 3 == 2]
    if variant == "without_history":
        return seq[seq % 3 != 0]
    if variant == "without_workup":
        return seq[seq % 3 != 1]
    raise ValueError("Unknown context variant: " + variant)


class ContextGRU(nn.Module):
    def __init__(self, bins, width):
        super().__init__()
        self.features = nn.EmbeddingBag(bins, width, mode="sum", include_last_offset=True)
        self.kind = nn.Embedding(3, width)
        self.input_norm = nn.LayerNorm(width)
        self.gru = nn.GRU(width, width, batch_first=True)
        self.output_norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(.1)
        self.head = PairHead(width)
        nn.init.normal_(self.features.weight, std=.065)
        nn.init.normal_(self.kind.weight, std=.02)

    def forward(self, sequences, sparse, tools, literal):
        device = self.features.weight.device
        n = len(sequences)
        lengths = np.asarray([len(v) for v in sequences])
        padded = np.zeros((n, max(lengths)), dtype=np.int32)
        for i, seq in enumerate(sequences):
            padded[i, :len(seq)] = seq
        unique, inverse = np.unique(np.concatenate((padded.ravel() // 3, tools)), return_inverse=True)
        ids, offsets, weights = sparse.select(unique, device)
        embeddings = self.features(ids, offsets, per_sample_weights=weights)
        inverse = torch.from_numpy(inverse).to(device)
        features = embeddings[inverse[:padded.size].reshape(padded.shape)]
        kinds = torch.from_numpy(padded % 3).to(device)
        states, _ = self.gru(self.dropout(self.input_norm(features + self.kind(kinds))))
        rows = torch.arange(n, device=device)
        end = torch.from_numpy(lengths - 1).to(device)
        # The last real block belongs to current reasoning. Right padding never affects this readout.
        query = self.output_norm(states[rows, end] + self.input_norm(features[rows, end]))
        return self.head(query, embeddings[inverse[padded.size:]], literal.to(device))


@torch.inference_mode()
def probabilities(model, seqs, sparse, tools, matches):
    model.eval()
    ranks = np.argsort([len(s) for s in seqs], kind="stable")
    outputs = torch.empty(len(seqs), len(tools))
    for start in range(0, len(ranks), BATCH):
        idx = ranks[start:start+BATCH]
        outputs[idx] = model([seqs[i] for i in idx], sparse, tools, matches[idx]).sigmoid().cpu()
    return outputs


def fit_one(sequences, sparse, tools, matches, labels, actions, device, variant):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = ContextGRU(HASH_BINS, WIDTH).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0013, weight_decay=.01)
    train = [mask_sequence(v, variant) for v in sequences["train"]]
    cal = [mask_sequence(v, variant) for v in sequences["calibration"]]
    lengths = np.asarray([len(v) for v in train])
    y, c = labels["train"]
    cy, cc = labels["calibration"]
    best, best_epoch = -1., 0
    history = []
    for epoch in range(1, 13):
        start_time = time.monotonic()
        model.train()
        total = torch.zeros((), device=device)
        order = rng.permutation(len(train))
        batches = []
        for start in range(0, len(order), 8 * BATCH):
            pool = order[start:start + 8 * BATCH]
            pool = pool[np.argsort(lengths[pool], kind="stable")]
            batches.extend(pool[i:i+BATCH] for i in range(0, len(pool), BATCH))
        rng.shuffle(batches)
        for idx in batches:
            logits = model([train[i] for i in idx], sparse, tools, matches["train"][idx])
            loss = set_loss(logits, y[idx].to(device), c[idx].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.detach() * len(idx)
        pp = probabilities(model, cal, sparse, tools, matches["calibration"])
        cut = calibration_cutoff(pp, cy, cc)
        score = evaluate(pp, cy, cc, cut, actions)["complete"]["micro_f1"] or 0.
        history.append({"epoch": epoch, "loss": total.item() / len(train), "calibration_f1": score,
                        "threshold": cut, "seconds": round(time.monotonic()-start_time, 2)})
        print(variant, json.dumps(history[-1]), flush=True)
        if score > best:
            best, best_epoch, threshold = score, epoch, cut
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch-best_epoch >= 3:
            break
    model.load_state_dict(state)
    return model, state, best_epoch, threshold, history


def fit(root, out, device):
    begin = time.monotonic()
    manifest = read_json(root / "experiment_splits.json")
    if manifest["case_input"] != ["prior_history", "prior_workup", "reasoning"]:
        raise ValueError("The GRU fit requires the chronological context dataset")
    groups = dataset(root)
    catalog = read_json(root / "tool_catalog.json")
    actions = [t["action"] for t in catalog]
    clinical, terms = ClinicalText(actions), CatalogTerms(catalog, True)
    table = BlockTable(HASH_BINS)
    tools = tool_blocks(catalog, table)
    sequences, matches, labels, row_ids = {}, {}, {}, {}
    for g, rows in groups.items():
        encoded = [encode_row(r, table, clinical) for r in rows]
        sequences[g] = [v for v, _ in encoded]
        matches[g] = terms.transform([s for _, s in encoded])
        labels[g] = labelled(rows, actions)
        row_ids[g] = [r["row_id"] for r in rows]
        print("Encoded", g, len(rows), "rows,", len(table.ptr)-1, "distinct blocks", flush=True)
        groups[g] = None
    del encoded, rows, groups
    sparse = table.finish()
    del table
    with (root / "train.jsonl").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    result = {"arm": "context_gru", "train_sha256": digest, "device": str(device),
              "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
              "torch": str(torch.__version__), "variants": {}}
    scores = {}
    out.mkdir(parents=True, exist_ok=True)
    for variant in ("context", "reasoning_only"):
        model, state, epoch, cut, hist = fit_one(sequences, sparse, tools, matches, labels, actions, device, variant)
        cfg = {"mode": "context_gru", "arm": "context_gru", "bins": HASH_BINS, "width": WIDTH, "threshold": cut,
               "actions": actions, "tools": catalog, "legacy_arguments": clinical.reasoning.legacy, "seed": SEED,
               "input_format": "clinical_events_v1", "train_sha256": digest, "selected_epoch": epoch,
               "block_words": BLOCK_WORDS, "trainable_parameters": sum(p.numel() for p in model.parameters())}
        if variant == "context":
            torch.save({"config": cfg, "state_dict": state}, out / "context_gru.pt")
        tests = {}
        masks = ("context", "without_history", "without_workup", "reasoning_only") if variant == "context" else (variant,)
        for mask in masks:
            key = variant if mask == variant else variant + "_" + mask
            tests[key] = {}
            for g, seqs in sequences.items():
                if g == "train":
                    continue
                p = probabilities(model, [mask_sequence(v, mask) for v in seqs], sparse, tools, matches[g])
                scores[key+"_"+g] = p.numpy()
                scores[g+"_ids"] = np.asarray(row_ids[g])
                tests[key][g] = evaluate(p, *labels[g], cut, actions)
        result["variants"][variant] = {"threshold": cut, "epoch": epoch, "history": hist, "evaluation": tests,
                                       "trainable_parameters": cfg["trainable_parameters"]}
        result["elapsed_seconds"] = round(time.monotonic()-begin, 2)
        write_json(out / "context_gru_metrics.json", result)
        np.savez_compressed(out / "context_gru_scores.npz", **scores)


class ContextToolAgent:
    def __init__(self, checkpoint, device):
        self.cfg = checkpoint["config"]
        self.catalog = self.cfg["tools"]
        self.clinical = ClinicalText(self.cfg["actions"], self.cfg["legacy_arguments"])
        self.terms = CatalogTerms(self.catalog, True)
        self.model = ContextGRU(self.cfg["bins"], self.cfg["width"]).to(device).eval()
        self.model.load_state_dict(checkpoint["state_dict"])

    @torch.inference_mode()
    def probabilities(self, row):
        if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
            raise ValueError("Supply nonempty current reasoning")
        table = BlockTable(self.cfg["bins"])
        tools = tool_blocks(self.catalog, table)
        seq, reasoning = encode_row(row, table, self.clinical)
        if not WORDS.search(reasoning.lower()):
            return torch.zeros(len(self.catalog))
        return self.model([seq], table.finish(), tools, self.terms.transform([reasoning])).sigmoid().cpu()[0]

    def choose(self, row, max_items=None):
        probabilities = self.probabilities(row)
        selected = [a for a, p in zip(self.cfg["actions"], probabilities) if p >= self.cfg["threshold"]]
        calls = tool_calls(selected, self.catalog, max_items)
        return {"test_categories": [a for a in selected if not a.startswith(PE)],
                "physical_examinations": [a[len(PE):] for a in selected if a.startswith(PE)],
                "tool_calls": calls, "simulator_actions": [simulator_action(c) for c in calls]}
