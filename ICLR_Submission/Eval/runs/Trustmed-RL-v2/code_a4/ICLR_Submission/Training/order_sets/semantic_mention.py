"""A bounded correction to reference intent logits for tools mentioned in the current reasoning."""
import numpy as np
import torch
from torch import nn

from rlcd_model import marginal
from rlcd_refinement import readout
from semantic_router import CLAUSES, CUES, GLOBAL_TASKS, TOOL_TASKS
from tool_selector import WORDS, feature_hash


BINS = 128
MENTION_DIM = BINS + 2*len(CUES) + 4
CONTEXT_DIM = 2*MENTION_DIM + 1


def aliases(words, terms):
    for start, word in enumerate(words):
        node = terms.trie.get(word)
        end, cols, pos = start, (), start+1
        while node is not None:
            if "" in node:
                end, cols = pos, node[""]
            if pos == len(words):
                break
            node = node.get(words[pos])
            pos += 1
        if cols:
            yield start, end, cols


def mention_pairs(texts, terms):
    row_ids, columns, contexts = [], [], []
    for i, text in enumerate(texts):
        clauses = [w for c in CLAUSES.split(text.lower()) if (w := WORDS.findall(c))]
        mentions = {}
        for ci, words in enumerate(clauses):
            matches = list(aliases(words, terms))
            if not matches:
                continue
            sentence = " ".join(words)
            cues = [bool(p.search(sentence)) for p in CUES]
            for start, end, tools in matches:
                v = np.zeros(MENTION_DIM, np.float32)
                left, right = words[:start], words[end:]
                for side, tokens in (("before", left[-9:]), ("after", right[:9])):
                    for phrase in [*tokens, *(a+" "+b for a,b in zip(tokens, tokens[1:]))]:
                        h = feature_hash(side+" "+phrase)
                        v[h % BINS] += 1 if h < 2048 else -1
                v[:BINS] /= max(1., np.linalg.norm(v[:BINS]))
                before = " ".join(left)
                v[BINS:] = [*cues, *(bool(p.search(before)) for p in CUES),
                            (ci+1)/len(clauses), 1/(len(clauses)-ci),
                            (start+1)/len(words), min(1., len(left)/12.)]
                for j in tools:
                    mentions.setdefault(j, []).append(v)
        for j, values in sorted(mentions.items()):
            row_ids.append(i)
            columns.append(j)
            contexts.append(np.concatenate((values[-1], np.mean(values, axis=0), [min(1., len(values)/4)])))
    ctx = np.asarray(contexts, dtype=np.float32).reshape(-1, CONTEXT_DIM)
    return torch.tensor(row_ids, dtype=torch.long), torch.tensor(columns, dtype=torch.long), torch.from_numpy(ctx)


def pair_input(values, ix, col, context):
    device = values["global"].device
    ix, col = ix.to(device), col.to(device)
    return torch.cat((context.to(device), values["global"][ix].sigmoid(), values["tools"][ix,col].sigmoid()), dim=-1)


class MentionReadout(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.tool = nn.Embedding(n_actions, 6)
        self.score = readout((CONTEXT_DIM+len(GLOBAL_TASKS)+len(TOOL_TASKS)+6, 40, 1))

    def forward(self, features, cols):
        x = torch.cat((features, self.tool(cols)), dim=-1)
        return 6 * (self.score(x).squeeze(-1)/6).tanh()


def adjust(reference, ix, col, delta, weight):
    if not weight or not len(ix):
        return reference
    out = reference.clone()
    ix, col = ix.to(out.device), col.to(out.device)
    z = torch.logit(out[ix, col].clamp(1e-7, 1-1e-7))
    out[ix, col] = (z + weight*delta.to(out.device)).sigmoid()
    return out


def components(reference, head, batch, semantic_values, texts, terms):
    z, lp = reference(batch)
    p = marginal(z, lp)
    ix, col, ctx = mention_pairs(texts, terms)
    features = pair_input(semantic_values, ix, col, ctx)
    delta = head(features, col.to(features.device))
    return p, ix, col, delta, z, lp
