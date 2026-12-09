"""Soft recall and precision per arm for the DoctorAgent-prompt replay (and the stored original-prompt run).

recall = s / n_gold_groups, precision = s / m_predicted, with s = F + 0.85 C + 0.5 P from the v3 scorer (per-case, then mean).
A replay that did not finalize (no diagnosis) counts recall = precision = 0, like lenient. All judge pairs are already cached
(no API calls; the script refuses to run if any pair is uncached). Writes tables/mtmd_doctoragent_allarms_2026-09-25/results_recall_precision.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROBE = Path('C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/9d485f27-74f4-455a-87c5-9d9422e11a53/scratchpad/medgen_probe')
sys.path.insert(0, str(PROBE))
import medgen_probe as MP  # noqa: E402

S3, C = MP.S3, MP.C
EVAL = Path('D:/TrustMed-RL/ICLR_Submission/Eval')
T = EVAL / 'runs_ood' / 'tables'
REPLAY = EVAL / 'runs_ood' / 'replay_doctoragent' / 'replay_out'
OUT = T / 'mtmd_doctoragent_allarms_2026-09-25' / 'results_recall_precision.csv'
LABEL = {'qwen3-vl-8b-gigpo-seed1-v7-s240': ('GiGPO s1 s240', 'GiGPO'), 'qwen3-vl-8b-gigpo-seed2-v7-s256': ('GiGPO s2 s256 (submission)', 'GiGPO'),
         'qwen3-vl-8b-gigpo-seed3-v7-s220': ('GiGPO s3 s220', 'GiGPO'), 'qwen3-vl-8b-grpo-seed1-v7-s256': ('GRPO s1 s256', 'GRPO'),
         'qwen3-vl-8b-grpo-seed2-v7-s256': ('GRPO s2 s256', 'GRPO'), 'qwen3-vl-8b-grpo-seed3-v7-s256': ('GRPO s3 s256', 'GRPO'),
         'qwen3-vl-8b-sft-seed1': ('SFT s1', 'SFT'), 'qwen3-vl-8b-sft-seed2': ('SFT s2', 'SFT'), 'qwen3-vl-8b-sft-seed3': ('SFT s3', 'SFT'),
         'qwen3-vl-8b-instruct': ('Qwen3-VL-8B base', 'baseline'), 'huatuogpt-vision-7b-qwen2.5vl': ('HuatuoGPT-Vision-7B', 'baseline'),
         'medvlthinker-7b-rl-m23k': ('MedVLThinker-7B', 'baseline'), 'qwen3-vl-32b-instruct': ('Qwen3-VL-32B', 'baseline'),
         'medvlthinker-32b-rl-m23k': ('MedVLThinker-32B', 'baseline'), 'lingshu-32b': ('Lingshu-32B', 'baseline'), 'qoq-med-vl-32b': ('QoQ-Med-VL-32B', 'baseline'),
         'medgemma-27b-it': ('MedGemma-27B', 'baseline'), 'healthgpt-pro-27b': ('HealthGPT-Pro-27B', 'baseline'),
         'hulu-med-32b': ('Hulu-Med-32B', 'baseline'), 'qwen3-vl-2b-sft-seed1': ('Qwen3-VL-2B SFT s1', 'baseline'), 'qwen3-vl-2b-instruct': ('Qwen3-VL-2B base', 'baseline')}
rng = np.random.default_rng(0)


def boot(v, B=2000):
    v = np.asarray(v, float); n = len(v); m = [v[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def stats(v):
    v = np.asarray(v, float); lo, hi = boot(v)
    return round(100 * v.mean(), 2), round(100 * v.std(ddof=1), 2), round(100 * lo, 2), round(100 * hi, 2)


def main():
    S3.JUDGE = MP.JUDGE_OF['mtmeddialog']
    gd = S3.golds_for('mtmeddialog')
    sc = pd.read_csv(REPLAY / 'score_mtmeddialog.csv'); sc['new_pred'] = sc.new_pred.fillna('').astype(str)
    parts = []
    for arm, g in sc.groupby('arm'):
        h = 'doctoragent_ext' if (g.hint == 'doctoragent_ext').any() else 'doctoragent'
        parts.append(g[g.hint == h])
    d = pd.concat(parts, ignore_index=True)
    pairs, needed = {}, set()
    for r in d.itertuples(index=False):
        g = gd.get(r.case_id)
        if g is None or not (r.finalized and r.new_pred):
            continue
        for it in MP.gold_items(g):
            k = C.pair_key(it, r.new_pred); pairs[k] = (it, r.new_pred); needed.add(k)
    cache = MP.ProbeCache('mtmeddialog', needed)
    missing = [k for k in pairs if k not in cache.details]
    if missing:
        raise SystemExit(f'{len(missing)} pairs not judged yet; run replay_score.py first')
    MP.fill_ontology_safe(cache, pairs)
    rec, prec = [], []
    for r in d.itertuples(index=False):
        g = gd.get(r.case_id)
        if g is None:
            rec.append(np.nan); prec.append(np.nan); continue
        if not (r.finalized and r.new_pred):
            rec.append(0.0); prec.append(0.0); continue
        s = S3.score_episode(g, r.new_pred, cache)
        n, m, sc_ = s['n'], s['m'], s['s']
        rec.append(min(1.0, sc_ / n) if n else np.nan)
        prec.append(min(1.0, sc_ / m) if (m and not np.isnan(m) and m > 0) else 0.0)
    d['recall'] = rec; d['precision'] = prec
    d.to_csv(T / 'mtmd_doctoragent_allarms_2026-09-25' / 'per_case_recall_precision.csv', index=False)
    # original-prompt per-case recall/precision for every arm from the stored v3 table
    pc = pd.read_csv(T / 'v3_gpt-5-mini-v2_2026-09-23' / 'per_case_ood_v3.csv', low_memory=False); pc = pc[pc.corpus == 'mtmeddialog']
    pc = pc[pc.n > 0].copy()
    pc['recall'] = np.minimum(1.0, pc.s / pc.n)
    pc['precision'] = np.where((pc.m > 0) & pc.m.notna(), np.minimum(1.0, pc.s / pc.m.replace(0, np.nan)), 0.0)
    pc['precision'] = pc.precision.fillna(0.0)
    rows = []
    for arm, (lab, fam) in LABEL.items():
        o = pc[pc.arm == arm]
        if len(o):
            o = o[o['pass'] == o['pass'].min()]
        nw = d[d.arm == arm]
        r = {'arm': lab, 'family': fam, 'n_cases_new': len(nw), 'n_cases_orig': len(o)}
        for name, sub, col in [('new', nw, 'recall'), ('new', nw, 'precision'), ('orig', o, 'recall'), ('orig', o, 'precision')]:
            if len(sub):
                mu, sd, lo, hi = stats(sub[col].dropna())
            else:
                mu = sd = lo = hi = np.nan
            r.update({f'{col}_{name}_mean': mu, f'{col}_{name}_std': sd, f'{col}_{name}_ci95_lo': lo, f'{col}_{name}_ci95_hi': hi})
        rows.append(r)
    df = pd.DataFrame(rows)
    T975 = 4.302653
    fam_rows = []
    for fam in ['GiGPO', 'GRPO', 'SFT']:
        g = df[df.family == fam]
        r = {'arm': f'{fam} (3 seeds)', 'family': fam, 'n_cases_new': int(g.n_cases_new.sum()), 'n_cases_orig': int(g.n_cases_orig.sum())}
        for col in ['recall_new', 'precision_new', 'recall_orig', 'precision_orig']:
            v = g[f'{col}_mean'].values; mu = v.mean(); sd = v.std(ddof=1); h = T975 * sd / np.sqrt(3)
            r.update({f'{col}_mean': round(mu, 2), f'{col}_std': round(sd, 2), f'{col}_ci95_lo': round(mu - h, 2), f'{col}_ci95_hi': round(mu + h, 2)})
        fam_rows.append(r)
    df = pd.concat([df, pd.DataFrame(fam_rows)], ignore_index=True)
    order = {'GiGPO': 0, 'GRPO': 1, 'SFT': 2, 'baseline': 3}
    df['_o'] = df.family.map(order); df['_f'] = df.arm.str.contains('3 seeds').astype(int)
    df = df.sort_values(['_o', '_f', 'recall_new_mean'], ascending=[True, False, False]).drop(columns=['_o', '_f'])
    df['note'] = 'recall = s/n_gold_groups, precision = s/m_predicted, s = F + 0.85C + 0.5P (v3 scorer); not finalized = 0; std = sample std over cases; CI = case bootstrap (2000); 3-seed rows: std over seeds, t(df=2) CI'
    df.to_csv(OUT, index=False)
    pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
    print(df[['arm', 'n_cases_new', 'recall_new_mean', 'recall_new_ci95_lo', 'recall_new_ci95_hi', 'precision_new_mean', 'precision_new_ci95_lo', 'precision_new_ci95_hi',
              'recall_orig_mean', 'precision_orig_mean']].to_string(index=False))
    print('written', OUT)


if __name__ == '__main__':
    main()
