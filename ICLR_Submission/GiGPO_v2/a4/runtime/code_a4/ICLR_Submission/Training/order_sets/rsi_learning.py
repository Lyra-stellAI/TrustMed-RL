"""Mine and fit additive corrections to the current model's category-level errors."""
from array import array
from collections import defaultdict

import numpy as np
import torch

from rsi_policy import FEATURES, log_odds, phrase_terms, score_prob, shared_margin


class PhraseIndex:
    def __init__(self, texts, vocabulary=None):
        posts = defaultdict(lambda:array("i"))
        for i, text in enumerate(texts):
            for term in phrase_terms(text):
                if vocabulary is None or term in vocabulary:
                    posts[term].append(i)
        self.terms = sorted(term for term, ids in posts.items()
                            if vocabulary is not None or 8 <= len(ids) <= .7*len(texts))
        self.posts = {t:np.frombuffer(posts[t], dtype=np.int32) for t in self.terms}
        self.matrix = None
        if vocabulary is None and self.terms:
            lengths = [len(self.posts[t]) for t in self.terms]
            ptr = np.cumsum([0, *lengths], dtype=np.int64)
            col = np.concatenate([self.posts[t] for t in self.terms])
            self.matrix = torch.sparse_csr_tensor(torch.from_numpy(ptr), torch.from_numpy(col.astype(np.int64)),
                                                  torch.ones(len(col)), size=(len(lengths),len(texts)), check_invariants=True)


def apply_policy(base, features, index, policy, actions):
    result = shared_margin(base, features, policy)
    columns = {a:i for i,a in enumerate(actions)}
    for rule in policy["rules"]:
        ids = index.posts.get(rule["term"])
        if ids is not None:
            result[ids,columns[rule["action"]]] += rule["weight"]
    return result


def weights(margin, y, complete, cut):
    """Partial rows supervise known positives only. Complete rows emphasize the top competing negatives."""
    pos = y.astype(np.float32)
    neg = ~y & complete[:,None]
    order = np.where(neg, margin, -np.inf)
    k = min(6, y.shape[1])
    top = np.argpartition(order, -k, axis=1)[:,-k:]
    hard = np.zeros_like(neg)
    np.put_along_axis(hard, top, True, axis=1)
    hard &= neg
    w = (pos / np.maximum(1, pos.sum(1,keepdims=True))
         + .9*hard / np.maximum(1, hard.sum(1,keepdims=True)) + .1*neg / np.maximum(1, neg.sum(1,keepdims=True)))
    prediction = margin >= log_odds(cut)
    return (w * (1 + (prediction != y).astype(np.float32))).astype(np.float32)


def derivatives(margin, y, w, cut):
    p = score_prob(margin - log_odds(cut)).numpy()
    return w*(y-p), w*p*(1-p)


def shared_step(features, gradient, curvature, shrink):
    dim = len(FEATURES)
    a, b = np.eye(dim)*32., np.zeros(dim)
    for start in range(0, len(features), 512):
        f = torch.from_numpy(features[start:start+512].reshape(-1,dim))
        h = torch.from_numpy(curvature[start:start+512].reshape(-1,1))
        g = torch.from_numpy(gradient[start:start+512].ravel())
        a += (f.T @ (h*f)).numpy()
        b += (f.T @ g).numpy()
    return (shrink * np.clip(np.linalg.solve(a,b), -3., 3.)).astype(np.float32)


def propose(policy, parent_margin, features, index, actions, y, complete, case_ids, cut, tried, rejections,
            lexical_only=False):
    shrink = .70 if lexical_only else .70 * .65**min(rejections, 2)
    w = weights(parent_margin, y, complete, cut)
    gradient, curvature = derivatives(parent_margin, y, w, cut)
    step = np.zeros(len(FEATURES), dtype=np.float32) if lexical_only else shared_step(features, gradient, curvature, shrink)
    updated = parent_margin + features @ step
    gradient, curvature = derivatives(updated, y, w, cut)
    chosen = []
    if index.matrix is not None:
        gsum = torch.sparse.mm(index.matrix, torch.from_numpy(gradient)).numpy()
        hsum = torch.sparse.mm(index.matrix, torch.from_numpy(curvature)).numpy()
        gain = gsum**2 / (hsum+5.)
        pred = parent_margin >= log_odds(cut)
        for col, action in enumerate(actions):
            order = np.argsort(-gain[:,col], kind="stable")[:200]
            picked, docs = [], []
            for j in order:
                term = index.terms[j]
                if gain[j,col] < 1.0 or len(picked) == 3:
                    break
                if (term,action) in tried:
                    continue
                ids = index.posts[term]
                if gsum[j,col] > 0:
                    errors = (~pred[ids,col]) & y[ids,col]
                else:
                    errors = pred[ids,col] & ~y[ids,col] & complete[ids]
                supporting_cases = len(np.unique(case_ids[ids[errors]]))
                if supporting_cases < 4:
                    continue
                if any(len(np.intersect1d(ids, d, assume_unique=True)) > .8*min(len(d),len(ids)) for d in docs):
                    continue
                picked.append((j,supporting_cases))
                docs.append(ids)
            if not picked:
                continue
            js = [j for j,_ in picked]
            a = np.diag(hsum[js,col].astype(np.float64)+5.)
            for k in range(len(js)):
                for l in range(k):
                    common = np.intersect1d(docs[k], docs[l], assume_unique=True)
                    a[k,l] = a[l,k] = curvature[common,col].sum()
            coeffs = shrink * np.clip(np.linalg.solve(a,gsum[js,col]), -4., 4.)
            for (j,support), coeff in zip(picked,coeffs):
                chosen.append({"term":index.terms[j],"action":action,"weight":float(coeff),"error_cases":support})
    shared = np.asarray(policy["shared"]) + step
    correction = [{k:r[k] for k in ("term","action","weight")} for r in chosen]
    return {"shared":shared.tolist(),"rules":policy["rules"]+correction}, chosen, shrink


def rates(p, y, complete, cut):
    pred = p >= cut
    ref, sel = y[complete], pred[complete]
    tp = int((ref & sel).sum())
    fp, fn = int((~ref & sel).sum()), int((ref & ~sel).sum())
    multi = ref.sum(1)>1
    partial_n = int(y[~complete].sum())
    return {"n":len(sel),"f1":2*tp/max(1,2*tp+fp+fn),"fp":fp,"fn":fn,
            "extras_per_turn":fp/max(1,len(sel)),"misses_per_turn":fn/max(1,len(sel)),
            "multi_n":int(multi.sum()),"multi_exact":float((sel[multi]==ref[multi]).all(1).mean()) if multi.any() else None,
            "partial_recall":int((pred[~complete] & y[~complete]).sum())/partial_n if partial_n else None}


def tune_cutoff(p, y, complete, incumbent):
    scores = p[complete].ravel()
    labels = y[complete].ravel()
    if not len(scores):
        raise ValueError("Threshold tuning requires complete reference rows.")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:])+1, len(order)]
    counts = np.r_[0, ends]
    tp = np.r_[0, np.cumsum(labels[order], dtype=np.int64)[ends-1]]
    positives = int(labels.sum())
    fp, fn = counts-tp, positives-tp
    budget = counts<=positives
    eligible = budget & (fp<=incumbent["fp"]) & (fn<=incumbent["fn"])
    if not eligible.any():
        eligible = budget
    f1 = 2*tp/np.maximum(counts+positives,1)
    n = counts[np.argmax(np.where(eligible, f1, -1))]
    return cutoff_at_count(ranked, n)


def cutoff_at_count(ranked, n):
    hi = float(ranked[n-1]) if n else 1.
    lo = float(ranked[n]) if n < len(ranked) else 0.
    cut = np.float32((hi+lo)/2)
    if cut <= lo:
        cut = np.nextafter(np.float32(lo), np.float32(1.))
    return float(cut)


def promotion(parent, candidate):
    return (candidate["f1"] >= parent["f1"]+.001 and candidate["fp"] <= parent["fp"]
            and candidate["fn"] <= parent["fn"] and (parent["multi_exact"] is None or
            candidate["multi_exact"] >= parent["multi_exact"])
            and (parent["partial_recall"] is None or candidate["partial_recall"] >= parent["partial_recall"]-.01))


def error_report(p, y, complete, cut, rows, actions):
    pred = p >= cut
    fp = pred & ~y & complete[:,None]
    fn = ~pred & y
    def top(mask):
        counts = mask.sum(0)
        return [{"action":actions[i],"items":int(counts[i])} for i in np.argsort(-counts,kind="stable")[:8] if counts[i]]
    examples = []
    for mask in (fp, fn):
        for i in np.flatnonzero(mask.any(1))[:2]:
            examples.append({"row_id":rows[i]["row_id"],"complete":bool(complete[i]),"target":rows[i]["target"],
                             "extra":[actions[j] for j in np.flatnonzero(fp[i])],
                             "missing":[actions[j] for j in np.flatnonzero(fn[i])]})
    return {"false_positives_complete":int(fp.sum()),"missed_known_positives":int(fn.sum()),
            "most_added":top(fp),"most_missed":top(fn),"examples":examples}
