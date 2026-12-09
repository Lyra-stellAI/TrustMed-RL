"""OOD MedQA / NEJM pass@1 and pass@3 (lenient + strict) for every arm, from a v3 per-case table (Amber 2026-09-25 05:14 EDT:
"show me the entire table. pass 1 and pass3 lenient, strict, nejm, including SFT-8B, Qwen3-VL-8B, MedVLThinker-7B,
HuatuoGPT-7B"). pass@1 = mean over passes (± sample std); pass@3 = share of cases solved by at least one of the three
passes of the same weights; SFT 8B = 3 trained seeds x 3 passes (pass@1 over 9 runs, pass@3 per seed averaged).

    python passk_full.py [tables folder, default v3_2026-09-25]
"""
import sys
import numpy as np
import pandas as pd

ROOT = 'D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/tables'
DA = sys.argv[1] if len(sys.argv) > 1 else 'v3_2026-09-25'
d = pd.read_csv(f'{ROOT}/{DA}/per_case_ood_v3.csv')
d = d[(d.relation != 'none') & (d.n > 0)]
DISPLAY = {
    'qwen3-vl-8b-gigpo-seed1-v7-s240': 'TrustMed-RL GiGPO 8B (s1, step 240)',
    'qwen3-vl-8b-grpo-seed2-v7-s256': 'TrustMed GRPO 8B (s2, step 256)',
    'qwen3-vl-8b-sft': 'TrustMed SFT 8B (3 seeds)', 'qwen3-vl-8b-instruct': 'Qwen3-VL-8B',
    'qwen3-vl-32b-instruct': 'Qwen3-VL-32B-Instruct', 'medgemma-27b-it': 'MedGemma-27B-it',
    'healthgpt-pro-27b': 'HealthGPT-Pro-27B', 'lingshu-32b': 'Lingshu-32B', 'hulu-med-32b': 'Hulu-Med-32B',
    'medvlthinker-7b-rl-m23k': 'MedVLThinker-7B', 'medvlthinker-32b-rl-m23k': 'MedVLThinker-32B-RL',
    'qoq-med-vl-32b': 'QoQ-Med-VL-32B', 'huatuogpt-vision-7b-qwen2.5vl': 'HuatuoGPT-Vision-7B',
}
SEEDS = ['qwen3-vl-8b-sft-seed1', 'qwen3-vl-8b-sft-seed2', 'qwen3-vl-8b-sft-seed3']


def stats(x):
    runs = x.groupby('pass')[['lenient', 'strict']].mean()
    g = x.groupby('case_id')
    k = len(runs)
    return dict(runs=k, l1=100 * runs.lenient.mean(), l1s=100 * runs.lenient.std(ddof=1) if k > 1 else np.nan,
                s1=100 * runs.strict.mean(), s1s=100 * runs.strict.std(ddof=1) if k > 1 else np.nan,
                lk=100 * g.lenient.max().mean() if k > 1 else np.nan, sk=100 * g.strict.max().mean() if k > 1 else np.nan)


rows = []
for arm, name in DISPLAY.items():
    r = {'model': name}
    for c in ('medqa', 'nejm'):
        if arm == 'qwen3-vl-8b-sft':
            per = [stats(d[(d.arm == s) & (d.corpus == c)]) for s in SEEDS]
            per = [p for p in per if p['runs'] > 0]
            if not per:
                continue
            runs = d[(d.arm.isin(SEEDS)) & (d.corpus == c)].groupby(['arm', 'pass'])[['lenient', 'strict']].mean()
            st = dict(runs=len(runs), l1=100 * runs.lenient.mean(), l1s=100 * runs.lenient.std(ddof=1),
                      s1=100 * runs.strict.mean(), s1s=100 * runs.strict.std(ddof=1),
                      lk=np.mean([p['lk'] for p in per]), sk=np.mean([p['sk'] for p in per]))
        else:
            x = d[(d.arm == arm) & (d.corpus == c)]
            if not len(x):
                continue
            st = stats(x)
        r[c] = st
    rows.append(r)


def f(v, s=None):
    if v != v:
        return '—'
    return f'{v:.1f}' + (f' ± {s:.1f}' if s is not None and s == s else '')


hdr = ('| Model | runs (MedQA/NEJM) | MedQA lenient pass@1 | pass@3 | strict pass@1 | pass@3 | NEJM lenient pass@1 | pass@3 '
       '| strict pass@1 | pass@3 |\n|---|---|---|---|---|---|---|---|---|---|')
lines, csv = [], []
for r in rows:
    m, n = r.get('medqa', {}), r.get('nejm', {})
    cells = [r['model'], f"{m.get('runs', '—')}/{n.get('runs', '—')}",
             f(m.get('l1', np.nan), m.get('l1s')), f(m.get('lk', np.nan)), f(m.get('s1', np.nan), m.get('s1s')), f(m.get('sk', np.nan)),
             f(n.get('l1', np.nan), n.get('l1s')), f(n.get('lk', np.nan)), f(n.get('s1', np.nan), n.get('s1s')), f(n.get('sk', np.nan))]
    lines.append('| ' + ' | '.join(cells) + ' |')
    csv.append({'model': r['model'], **{f'medqa_{k}': v for k, v in m.items()}, **{f'nejm_{k}': v for k, v in n.items()}})
note = ('\n\npass@1 = mean over sampling passes (± sample std over passes; SFT 8B: 3 trained seeds x 3 passes = 9 runs); pass@3 = share of '
        'cases solved by at least one of the 3 passes of the same weights (SFT 8B: per-seed pass@3 averaged over the 3 seeds). 20-turn '
        'contract, gold v3, gpt-4.1-mini judge. Single-pass arms show — for pass@3. 2B models dropped (Amber 09-24).\n')
out = f'# OOD MedQA / NEJM: pass@1 and pass@3, lenient and strict ({DA})\n\n' + hdr + '\n' + '\n'.join(lines) + note
open(f'{ROOT}/{DA}/table_passk_full.md', 'w', encoding='utf-8').write(out)
pd.DataFrame(csv).to_csv(f'{ROOT}/{DA}/table_passk_full.csv', index=False)
print(out)
