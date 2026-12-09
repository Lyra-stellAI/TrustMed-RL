"""A chronological text encoder and a joint decision head for either simulator menu."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from context_gru import term_hash
from context_inputs import state_events
from rlcd_model import COMMON_DIM, EvidenceEncoder
from rlcd_refinement import MediumSelector, RefinedOrderAgent
from tool_selector import WORDS


BINS, WIDTH, HIDDEN = 65536, 64, 128
EVENTS, WORDS_PER_BLOCK = 10, 64
TEXT_KEYS = ("word_ids", "event_kind")


def bag_ids(words):
    # Form bigrams before truncation so a gap never creates an artificial word pair.
    bigrams = [a + " " + b for a, b in zip(words, words[1:])]
    def bounded(values, n):
        return values if len(values) <= n else values[:16] + values[-(n-16):]
    terms = bounded(words, WORDS_PER_BLOCK) + bounded(bigrams, WORDS_PER_BLOCK-1)
    return [1 + term_hash(t) % BINS for t in terms]


@lru_cache(maxsize=8192)
def event_ids(text):
    return bag_ids(WORDS.findall(text.lower()))


def text_batch(rows, clinical):
    ids = np.zeros((len(rows), EVENTS, 2*WORDS_PER_BLOCK-1), dtype=np.int32)
    kinds = np.zeros((len(rows), EVENTS), dtype=np.int32)
    for i, row in enumerate(rows):
        current, prior = state_events(row, clinical)
        kept = set(range(max(0, len(prior)-5), len(prior)))
        if prior:
            kept.add(0)
        latest = {kind: j for j,(kind, _) in enumerate(prior)}
        kept.update(latest.values())
        blocks = [(prior[j][0]+1, event_ids(prior[j][1])) for j in sorted(kept)]
        words = WORDS.findall(current.lower())
        if len(words) > WORDS_PER_BLOCK:
            blocks.append((3, bag_ids(words[:-WORDS_PER_BLOCK])))
        blocks.append((4, bag_ids(words[-WORDS_PER_BLOCK:])))
        for j, (kind, tokens) in enumerate(blocks):
            kinds[i, j] = kind
            ids[i, j, :len(tokens)] = tokens
    return {"word_ids": torch.from_numpy(ids), "event_kind": torch.from_numpy(kinds)}


class LargeEvidenceEncoder(EvidenceEncoder):
    def batch(self, rows, raw=None):
        return {**super().batch(rows, raw), **text_batch(rows, self.clinical.clean)}


class LargeSelector(MediumSelector):
    def __init__(self, n_actions):
        super().__init__(n_actions)
        self.words = nn.EmbeddingBag(BINS+1, WIDTH, mode="mean", padding_idx=0)
        self.kinds = nn.Embedding(5, WIDTH, padding_idx=0)
        self.text_norm = nn.LayerNorm(WIDTH)
        self.history_gru = nn.GRU(WIDTH, HIDDEN, batch_first=True)
        self.state_norm = nn.LayerNorm(HIDDEN)
        self.dropout = nn.Dropout(.15)
        self.text_readout = nn.Linear(HIDDEN, n_actions)
        width = COMMON_DIM * n_actions + HIDDEN
        self.joint = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(),
                                   nn.Dropout(.15), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, n_actions))
        nn.init.normal_(self.words.weight, std=.12)
        nn.init.normal_(self.kinds.weight, std=.02)
        with torch.no_grad():
            self.words.weight[0].zero_()
            self.kinds.weight[0].zero_()
        for layer in (self.joint[-1], self.text_readout):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, batch):
        logits, log_policy = super().forward(batch)
        ids, kinds = batch["word_ids"], batch["event_kind"]
        embedded = self.words(ids.reshape(-1, ids.size(-1))).reshape(*kinds.shape, WIDTH)
        events = self.dropout(self.text_norm(embedded + self.kinds(kinds)))
        states, _ = self.history_gru(events)
        last = kinds.ne(0).sum(1) - 1
        state = self.state_norm(states[torch.arange(len(last), device=last.device), last])
        joint = torch.cat((batch["common"].float().flatten(1), state), dim=1)
        delta = self.text_readout(self.dropout(state)) + self.joint(joint)
        return logits + delta[:, None, :], log_policy


class LargeOrderAgent(RefinedOrderAgent):
    def __init__(self, ck, device):
        self.cfg = ck["config"]
        self.catalog = self.cfg["tools"]
        self.device = device
        self.encoder = LargeEvidenceEncoder(ck["parent"], device)
        self.net = LargeSelector(len(self.catalog)).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.vocabulary = {r["term"] for r in self.cfg["rules"]}

    def choose(self, row, max_items=None):
        return super().choose(row, self.cfg["call_caps"] if max_items is None else max_items)
