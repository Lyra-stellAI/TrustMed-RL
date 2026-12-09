"""Read-out of the misses-only MTMedDialog replay: DoctorAgent-RL's final prompt (`doctoragent`) vs our prompt re-sampled (`none`).

Input: <replay>/score_mtmeddialog.csv written by replay_score.py (one row per arm x hint x replayed case).
Output: <dest>/report.md + summary.csv + per_case.csv. Numbers: flip rate on the replayed misses under each hint, the paired
difference with a case bootstrap CI, whole-set lenient/strict/T with the stored hits kept, the leak split, answer-form stats.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

EVAL = Path('D:/TrustMed-RL/ICLR_Submission/Eval')
TABLES = EVAL / 'runs_ood' / 'tables'
LEAK = TABLES / 'gigpo_seed_errors_2026-09-24' / 'mtmd_canonical_leak_flags.csv'
SRC = TABLES / 'v3_gpt-5-mini-v2_2026-09-23' / 'per_case_ood_v3.csv'
PROBE = Path('C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/9d485f27-74f4-455a-87c5-9d9422e11a53/scratchpad/medgen_probe')
import sys
sys.path.insert(0, str(PROBE))
import medgen_probe as MP  # noqa: E402  (S3.golds_for, gold_items, C.pair_key)

SYMPTOM = re.compile(r'\b(pain|ache|cough|fever|diarrh|vomit|nausea|rash|itch|swelling|numbness|dizz|fatigue|bleed|discharge|headache|'
                     r'symptom|weakness|cramp|bloat|palpitation|insomnia|dyspnea|sore|lump|redness|irritation|dysuria)', re.I)


def ci(d, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d)
    if n == 0:
        return np.nan, np.nan
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', default=str(EVAL / 'runs_ood' / 'replay_doctoragent' / 'replay_out'))
    ap.add_argument('--dest', default=str(TABLES / 'mtmd_doctoragent_prompt_2026-09-24'))
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(Path(a.replay) / 'score_mtmeddialog.csv'); d['new_pred'] = d.new_pred.fillna('').astype(str)
    leak = pd.read_csv(LEAK, index_col=0).iloc[:, 0].astype(bool); leak.index = leak.index.astype(str)
    d['leak'] = d.case_id.map(leak).fillna(False).astype(bool)
    # judge's predicted-condition count per replayed answer (max over the case's gold items), from the probe cache details
    details = {}
    for f in (EVAL / 'runs_ood' / 'mtmeddialog' / 'judge_cache_v3_medgen_probe' / 'details').glob('*.jsonl'):
        for line in open(f, encoding='utf-8'):
            j = json.loads(line); det = j.get('detail')
            if isinstance(det, str):
                try:
                    det = eval(det, {'__builtins__': {}}, {})  # repr of a dict
                except Exception:  # noqa: BLE001
                    det = {}
            details[j['key']] = (det or {}).get('pred_count')
    gd = MP.S3.golds_for('mtmeddialog')
    def pc(row):
        g = gd.get(row.case_id)
        if g is None or not row.new_pred:
            return np.nan
        vals = [details.get(MP.C.pair_key(it, row.new_pred)) for it in MP.gold_items(g)]
        vals = [v for v in vals if v is not None]
        return max(vals) if vals else np.nan
    d['pred_count'] = d.apply(pc, axis=1)
    src = pd.read_csv(SRC, low_memory=False); src = src[(src.corpus == 'mtmeddialog') & (src['pass'] == 0)]
    md = ['# MTMedDialog misses-only final-turn replay: DoctorAgent-RL final prompt vs our prompt (control), 2026-09-24', '',
          'Replayed = every pass-0 episode with lenient = 0 under the v3 table (gold = canonical groups, judge gpt-5-mini-v2). '
          '`doctoragent` = DoctorAgent-RL final_diagnosis_system_prompt on our interview (ask turns only, no search context), '
          'T 0.7 / top_p 0.9 / 512 tokens; `none` = our terminal prompt, menu forced to final_diagnosis, re-sampled at T 0.7. '
          'Not-finalized replays score 0. Whole-set numbers keep the stored hits. Leak = canonical gold entity present in the served '
          'patient facts (489 / 1,750).', '']
    rows = []
    for arm, g in d.groupby('arm', sort=False):
        base = src[src.arm == arm].set_index('case_id')
        n_all = len(base); hits = base[base.lenient == 1]
        h = {hint: x.set_index('case_id') for hint, x in g.groupby('hint')}
        md += [f'## {arm}', '', f'stored: n = {n_all}, lenient {100*base.lenient.mean():.1f}, strict {100*base.strict.mean():.1f}, T {100*base["T"].mean():.1f}; replayed misses = {len(h.get("doctoragent", []))}', '',
               '| hint | finalized % | flip to lenient=1 % of misses | flip strict % | mean T on misses | whole-set lenient | whole-set strict | whole-set T | leaked misses flip % | clean misses flip % | ans words | symptom-phrase % | judge pred_count mean | pred_count>=2 % |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for hint in ('none', 'doctoragent'):
            if hint not in h:
                continue
            x = h[hint]
            ws_len = (hits.lenient.sum() + x.new_lenient.sum()) / n_all
            ws_str = (hits.strict.sum() + x.new_strict.sum()) / n_all
            ws_T = (hits['T'].sum() + x.new_T.sum()) / n_all
            r = {'arm': arm, 'hint': hint, 'n_miss': len(x), 'finalized': 100 * x.finalized.mean(), 'flip_lenient': 100 * x.new_lenient.mean(),
                 'flip_strict': 100 * x.new_strict.mean(), 'miss_T': 100 * x.new_T.mean(), 'ws_lenient': 100 * ws_len, 'ws_strict': 100 * ws_str,
                 'ws_T': 100 * ws_T, 'flip_leaked': 100 * x[x.leak].new_lenient.mean() if x.leak.any() else np.nan,
                 'flip_clean': 100 * x[~x.leak].new_lenient.mean(), 'ans_words': x.new_pred.str.split().str.len().mean(),
                 'symptom_pct': 100 * x.new_pred.map(lambda s: bool(SYMPTOM.search(s))).mean(),
                 'pred_count': x.pred_count.mean(), 'pred_ge2': 100 * (x.pred_count >= 2).mean()}
            rows.append(r)
            md.append(f"| {hint} | {r['finalized']:.1f} | {r['flip_lenient']:.1f} | {r['flip_strict']:.1f} | {r['miss_T']:.1f} | {r['ws_lenient']:.1f} | {r['ws_strict']:.1f} | {r['ws_T']:.1f} | {r['flip_leaked']:.1f} | {r['flip_clean']:.1f} | {r['ans_words']:.1f} | {r['symptom_pct']:.1f} | {r['pred_count']:.2f} | {r['pred_ge2']:.1f} |")
        if 'none' in h and 'doctoragent' in h:
            ids = h['doctoragent'].index.intersection(h['none'].index)
            dl = (h['doctoragent'].loc[ids].new_lenient - h['none'].loc[ids].new_lenient).values
            ds = (h['doctoragent'].loc[ids].new_strict - h['none'].loc[ids].new_strict).values
            dT = (h['doctoragent'].loc[ids].new_T - h['none'].loc[ids].new_T).values
            lo, hi = ci(dl); lo2, hi2 = ci(ds); lo3, hi3 = ci(dT)
            md += ['', f'paired doctoragent − control over the {len(ids)} replayed misses: lenient {100*dl.mean():+.1f} [{100*lo:+.1f}, {100*hi:+.1f}] '
                   f'(wins {int((dl > 0).sum())} / losses {int((dl < 0).sum())}), strict {100*ds.mean():+.1f} [{100*lo2:+.1f}, {100*hi2:+.1f}], '
                   f'T {100*dT.mean():+.1f} [{100*lo3:+.1f}, {100*hi3:+.1f}]', '']
            gold = {}
            for line in open(TABLES / 'mtmd_gold_canon' / 'gold_canon_v3.jsonl', encoding='utf-8'):
                j = json.loads(line); gold[j['pmcid']] = j.get('gold')
            win = [c for c in ids if dl[list(ids).index(c)] > 0][:8]
            loss = [c for c in ids if dl[list(ids).index(c)] < 0][:5]
            md.append('Examples (gold — control answer — doctoragent answer):')
            for c in win:
                md.append(f"- WIN {c}: *{gold.get(c, '?')}* — {h['none'].loc[c].new_pred[:70]} — **{h['doctoragent'].loc[c].new_pred[:70]}**")
            for c in loss:
                md.append(f"- LOSS {c}: *{gold.get(c, '?')}* — {h['none'].loc[c].new_pred[:70]} — {h['doctoragent'].loc[c].new_pred[:70]}")
            md.append('')
    pd.DataFrame(rows).round(2).to_csv(dest / 'summary.csv', index=False)
    d.to_csv(dest / 'per_case.csv', index=False)
    (dest / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
