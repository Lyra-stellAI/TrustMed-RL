"""Score a final-turn replay against the v3 golds: judge the new (gold item, new prediction) pairs with the corpus judge
into the probe cache `runs_ood/<corpus>/judge_cache_v3_medgen_probe/` (same as the MedGen probe; canonical caches and
tables untouched), re-score with the unchanged v3 `score_episode`, and compare with the arm's original per-case scores.

  python replay_score.py --corpus mtmeddialog --replay replay_out --arms a,b,c --hints primary_care,standard_name
Writes <replay>/score_<corpus>.csv (per episode) and prints per arm x hint: lenient / strict / T original vs replayed,
share finalized, share changed. A not-finalized replay scores 0 (conservative), also reported with the original kept.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROBE = Path('C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/9d485f27-74f4-455a-87c5-9d9422e11a53/scratchpad/medgen_probe')
sys.path.insert(0, str(PROBE))
import medgen_probe as MP  # noqa: E402  (ProbeCache, fill_ontology_safe, S3, C, JUDGE_OF, SRC)

S3, C = MP.S3, MP.C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--replay', required=True)
    ap.add_argument('--arms', required=True)
    ap.add_argument('--hints', default='primary_care,standard_name')
    ap.add_argument('--max-usd', type=float, default=30.0)
    a = ap.parse_args()
    corpus = a.corpus
    S3.JUDGE = MP.JUDGE_OF[corpus]
    gd = S3.golds_for(corpus)
    orig = pd.read_csv(MP.SRC[corpus]); orig = orig[orig.corpus == corpus]
    orig['prediction'] = orig.prediction.fillna('').astype(str)
    replay = Path(a.replay)
    rows = []
    for arm in a.arms.split(','):
        oa = orig[orig.arm == arm]
        # the stored pass the replay was built from: pass0 when it exists, else the lowest stored pass (grpo seed1/seed3 = pass2)
        pk = 0 if (oa['pass'] == 0).any() else (int(oa['pass'].min()) if len(oa) else 0)
        o = oa[oa['pass'] == pk].set_index('case_id')
        for hint in a.hints.split(','):
            f = replay / corpus / arm / f'{hint}.jsonl'
            if not f.is_file():
                print('missing', f); continue
            for line in open(f, encoding='utf-8'):
                r = json.loads(line)
                if r['pmcid'] not in o.index:
                    continue
                base = o.loc[r['pmcid']]
                rows.append({'corpus': corpus, 'arm': arm, 'hint': hint, 'case_id': r['pmcid'], 'orig_pred': base.prediction,
                             'orig_T': base['T'], 'orig_lenient': base.lenient, 'orig_strict': base.strict, 'orig_is_dx': int(base.is_dx),
                             'new_pred': r['new_pred'], 'finalized': int(r['verb'] == 'final_diagnosis'), 'verb': r['verb']})
    d = pd.DataFrame(rows)
    if not len(d):
        raise SystemExit('nothing to score')
    # pairs to judge + needed keys
    pairs, needed = {}, set()
    for r in d.itertuples(index=False):
        g = gd.get(r.case_id)
        if g is None:
            continue
        items = MP.gold_items(g)
        for it in items:
            needed.add(C.pair_key(it, r.orig_pred))
        if r.finalized and r.new_pred:
            for it in items:
                k = C.pair_key(it, r.new_pred); pairs[k] = (it, r.new_pred); needed.add(k)
    cache = MP.ProbeCache(corpus, needed)
    new = [k for k in pairs if k not in cache.details]
    est = len(new) * MP.PRICE[S3.JUDGE]
    print(f'{corpus}: {len(d)} replayed rows, pairs {len(pairs)}, uncached {len(new)}, est ${est:.2f}', flush=True)
    if est > a.max_usd:
        raise SystemExit(f'estimate ${est:.2f} > --max-usd {a.max_usd}; not judging')
    MP.fill_ontology_safe(cache, pairs)
    cache.judge_missing(pairs, chunk=1000)
    sc = []
    for r in d.itertuples(index=False):
        g = gd.get(r.case_id)
        if g is None:
            sc.append((np.nan, np.nan, np.nan, 0)); continue
        if r.finalized and r.new_pred:
            s = S3.score_episode(g, r.new_pred, cache)
            sc.append((s['T'], s['lenient'], s['strict'], s['judged']))
        else:
            sc.append((0.0, 0, 0, 1))
    d[['new_T', 'new_lenient', 'new_strict', 'judged']] = pd.DataFrame(sc, index=d.index)
    d['changed'] = ((d.new_pred.str.strip().str.lower() != d.orig_pred.str.strip().str.lower()) & (d.finalized == 1)).astype(int)
    d.to_csv(replay / f'score_{corpus}.csv', index=False)
    pd.set_option('display.width', 250)
    summ = d.groupby(['arm', 'hint']).agg(n=('case_id', 'size'), finalized=('finalized', 'mean'), changed=('changed', 'mean'),
                                          orig_lenient=('orig_lenient', 'mean'), new_lenient=('new_lenient', 'mean'),
                                          orig_strict=('orig_strict', 'mean'), new_strict=('new_strict', 'mean'),
                                          orig_T=('orig_T', 'mean'), new_T=('new_T', 'mean'), unjudged=('judged', lambda x: int((x == 0).sum())))
    for c in summ.columns:
        if c not in ('n', 'unjudged'):
            summ[c] = (100 * summ[c]).round(1)
    # variant: keep the original answer where the replay did not finalize
    d['new_lenient_keep'] = np.where(d.finalized == 1, d.new_lenient, d.orig_lenient)
    summ['new_lenient_keep_orig_if_not_finalized'] = (100 * d.groupby(['arm', 'hint']).new_lenient_keep.mean()).round(1)
    print(summ.to_string())
    summ.to_csv(replay / f'summary_{corpus}.csv')


if __name__ == '__main__':
    main()
