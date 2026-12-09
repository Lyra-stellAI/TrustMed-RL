"""OOD precision and recall per model (Amber 2026-09-25 11:01 EDT "Give me Recall of each model" + "and precision"), with the
paper's soft counts (testset_v2h_tables.py soft_counts): TP = F + 0.85 C + 0.5 P; FP = max(0, m_pred - TP);
FN = max(0, n_gold - TP); precision = TP/(TP+FP); recall = TP/(TP+FN); an episode without a diagnosis scores 0 on both.
MedQA / NEJM from tables/v3_2026-09-25 (20-turn contract, gpt-4.1-mini judge); MTMedDialog from
tables/v3_gpt-5-mini-v2_2026-09-23 (gpt-5-mini judge). Mean ± sample std over runs (SFT 8B pooled over 3 seeds x passes).
Writes tables/v3_2026-09-25/precision_recall_by_model.{md,csv}.
"""
import numpy as np
import pandas as pd

T = 'D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/tables'
NAMES = {
    'qwen3-vl-8b-gigpo-seed1-v7-s240': 'TrustMed-RL GiGPO 8B (s1, step 240)', 'qwen3-vl-8b-grpo-seed2-v7-s256': 'TrustMed GRPO 8B (s2, step 256)',
    'qwen3-vl-8b-sft': 'TrustMed SFT 8B (3 seeds)', 'qwen3-vl-8b-instruct': 'Qwen3-VL-8B', 'qwen3-vl-32b-instruct': 'Qwen3-VL-32B-Instruct',
    'medgemma-27b-it': 'MedGemma-27B-it', 'healthgpt-pro-27b': 'HealthGPT-Pro-27B', 'lingshu-32b': 'Lingshu-32B', 'hulu-med-32b': 'Hulu-Med-32B',
    'medvlthinker-7b-rl-m23k': 'MedVLThinker-7B', 'medvlthinker-32b-rl-m23k': 'MedVLThinker-32B-RL', 'qoq-med-vl-32b': 'QoQ-Med-VL-32B',
    'huatuogpt-vision-7b-qwen2.5vl': 'HuatuoGPT-Vision-7B', 'qwen3-vl-2b-sft-seed1': 'TrustMed 2B SFT s1', 'qwen3-vl-2b-instruct': 'Qwen3-VL-2B',
    'qwen3-vl-8b-gigpo-seed2-v7-s256': 'GiGPO s2 s256', 'qwen3-vl-8b-gigpo-seed3-v7-s220': 'GiGPO s3 s220',
    'qwen3-vl-8b-grpo-seed1-v7-s256': 'GRPO s1 s256', 'qwen3-vl-8b-grpo-seed3-v7-s256': 'GRPO s3 s256',
}
SEEDS = ['qwen3-vl-8b-sft-seed1', 'qwen3-vl-8b-sft-seed2', 'qwen3-vl-8b-sft-seed3']
SRC = {'medqa': f'{T}/v3_2026-09-25/per_case_ood_v3.csv', 'nejm': f'{T}/v3_2026-09-25/per_case_ood_v3.csv',
       'mtmeddialog': f'{T}/v3_gpt-5-mini-v2_2026-09-23/per_case_ood_v3.csv'}
rows, csv = {}, []
for c, p in SRC.items():
    d = pd.read_csv(p)
    d = d[(d.corpus == c) & (d.relation != 'none') & (d.n > 0)].copy()
    tp, n, m = d.s.astype(float), d.n.astype(float), d.m.astype(float)
    d['recall'] = np.where(d.is_dx == 1, tp / np.maximum(tp, n), 0.0)
    d['precision'] = np.where(d.is_dx == 1, tp / np.maximum(tp, m), 0.0)
    d['arm2'] = d.arm.where(~d.arm.isin(SEEDS), 'qwen3-vl-8b-sft')
    for arm, x in d.groupby('arm2'):
        runs = x.groupby(['arm', 'pass'])[['precision', 'recall']].mean() * 100
        k = len(runs)
        rows.setdefault(arm, {})[c] = {mt: (runs[mt].mean(), runs[mt].std(ddof=1) if k > 1 else np.nan, k) for mt in ('precision', 'recall')}
        for mt in ('precision', 'recall'):
            csv.append(dict(model=NAMES.get(arm, arm), arm=arm, corpus=c, metric=mt, runs=k, mean=round(runs[mt].mean(), 2),
                            std=round(runs[mt].std(ddof=1), 2) if k > 1 else None))


def f(v):
    if v is None:
        return '—'
    mean, sd, _ = v
    return f'{mean:.1f} ± {sd:.1f}' if sd == sd else f'{mean:.1f}'


order = [a for a in NAMES if a in rows] + sorted(set(rows) - set(NAMES))
lines = ['| Model | runs (MedQA/NEJM/MTMD) | MedQA precision | recall | NEJM precision | recall | MTMedDialog precision | recall |',
         '|---|---|---|---|---|---|---|---|']
for a in order:
    r = rows[a]
    g = lambda c, mt: f(r[c][mt]) if c in r else '—'
    ks = '/'.join(str(r[c]['recall'][2]) if c in r else '—' for c in ('medqa', 'nejm', 'mtmeddialog'))
    lines.append(f"| {NAMES.get(a, a)} | {ks} | {g('medqa', 'precision')} | {g('medqa', 'recall')} | {g('nejm', 'precision')} | "
                 f"{g('nejm', 'recall')} | {g('mtmeddialog', 'precision')} | {g('mtmeddialog', 'recall')} |")
head = ('# OOD precision and recall per model (paper soft counts: TP = F + 0.85 C + 0.5 P; precision = TP/(TP+FP), FP = max(0, m_pred - TP); '
        'recall = TP/(TP+FN), FN = max(0, n_gold - TP); no diagnosis = 0). MedQA/NEJM: 20-turn contract, gpt-4.1-mini judge (v3_2026-09-25); '
        'MTMedDialog: gpt-5-mini judge (v3_gpt-5-mini-v2_2026-09-23). Mean ± std over runs.\n\n')
out = head + '\n'.join(lines) + '\n'
open(f'{T}/v3_2026-09-25/precision_recall_by_model.md', 'w', encoding='utf-8').write(out)
pd.DataFrame(csv).to_csv(f'{T}/v3_2026-09-25/precision_recall_by_model.csv', index=False)
print(out)
