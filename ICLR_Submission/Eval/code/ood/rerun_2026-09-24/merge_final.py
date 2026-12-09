"""Final OOD table, everything under the ORIGINAL 20-turn contract (Amber 2026-09-24 20:52 EDT: "use the original 20 runs",
RL rows = GiGPO s1 s240 + GRPO s2 s256 only, 2B-Instruct dropped). MedQA + NEJM rows from the canonical v3 folder DA
(gpt-4.1-mini judge), MTMedDialog from DB (gpt-5-mini judge). Writes <ROOT>/<DA>/table_ood_final.{md,csv}.

    python merge_final.py [DA] [DB]
"""
import sys
import pandas as pd

ROOT = 'D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/tables'
DA = sys.argv[1] if len(sys.argv) > 1 else 'v3_2026-09-24'
DB = sys.argv[2] if len(sys.argv) > 2 else 'v3_gpt-5-mini-v2_2026-09-23'
RL_KEEP = ['qwen3-vl-8b-gigpo-seed1-v7-s240', 'qwen3-vl-8b-grpo-seed2-v7-s256']
RL_DROP = ['qwen3-vl-8b-gigpo-seed2-v7-s256', 'qwen3-vl-8b-gigpo-seed3-v7-s220',
           'qwen3-vl-8b-grpo-seed1-v7-s256', 'qwen3-vl-8b-grpo-seed3-v7-s256']
# Amber 2026-09-24 22:06 EDT: "Do not run SFT model and 2b MODEL. JUST RL arm compare against other model" -> no SFT / 2B rows
DROP = ['llava-med-v1.5-7b-pad', 'qwen3-vl-2b-instruct', 'qwen3-vl-2b-sft-seed1',
        'qwen3-vl-8b-sft-seed1', 'qwen3-vl-8b-sft-seed2', 'qwen3-vl-8b-sft-seed3', 'qwen3-vl-8b-sft'] + RL_DROP
A = pd.read_csv(f'{ROOT}/{DA}/summary_v3.csv')
B = pd.read_csv(f'{ROOT}/{DB}/summary_v3.csv')
sm = pd.concat([A[A.corpus.isin(['medqa', 'nejm']) & ~A.arm.isin(DROP)],
                B[(B.corpus == 'mtmeddialog') & ~B.arm.isin(DROP)]], ignore_index=True)

SEED_ARMS = ['qwen3-vl-8b-sft-seed1', 'qwen3-vl-8b-sft-seed2', 'qwen3-vl-8b-sft-seed3']
POOLED_ID = 'qwen3-vl-8b-sft'
pcA = pd.read_csv(f'{ROOT}/{DA}/per_case_ood_v3.csv')
pcB = pd.read_csv(f'{ROOT}/{DB}/per_case_ood_v3.csv')
pc = pd.concat([pcA[pcA.corpus.isin(['medqa', 'nejm'])], pcB[pcB.corpus == 'mtmeddialog']], ignore_index=True)
pc = pc[(pc.arm.isin(SEED_ARMS)) & (pc.relation != 'none') & (pc.n > 0)]
pooled = []
for c in ('medqa', 'nejm', 'mtmeddialog'):
    runs = pc[pc.corpus == c].groupby(['arm', 'pass']).agg(T=('T', 'mean'), lenient=('lenient', 'mean'), strict=('strict', 'mean'),
                                                          n=('case_id', 'size'))
    if len(runs):
        row = {'corpus': c, 'arm': POOLED_ID, 'runs': int(len(runs)), 'n_cases': int(runs.n.iloc[0])}
        for col in ('T', 'lenient', 'strict'):
            row[col] = float(runs[col].mean()); row[f'{col}_std'] = float(runs[col].std(ddof=1))
        pooled.append(row)
sm = pd.concat([sm[~sm.arm.isin(SEED_ARMS)], pd.DataFrame(pooled)], ignore_index=True)
sm = sm[~sm.arm.isin(DROP)]          # the pooled SFT row is dropped too (RL vs the other models only)

CORPORA = [('medqa', 'MedQA'), ('nejm', 'NEJM'), ('mtmeddialog', 'MTMedDialog')]
DISPLAY = {
    'qwen3-vl-8b-instruct': ('Qwen3-VL-8B', '8B'), 'qwen3-vl-32b-instruct': ('Qwen3-VL-32B-Instruct', '32B'),
    'medgemma-27b-it': ('MedGemma-27B-it', '27B'), 'healthgpt-pro-27b': ('HealthGPT-Pro-27B', '27B'),
    'lingshu-32b': ('Lingshu-32B', '32B'), 'hulu-med-32b': ('Hulu-Med-32B', '32B'),
    'medvlthinker-7b-rl-m23k': ('MedVLThinker-7B', '7B'), 'medvlthinker-32b-rl-m23k': ('MedVLThinker-32B-RL', '32B'),
    'qoq-med-vl-32b': ('QoQ-Med-VL-32B', '32B'), 'huatuogpt-vision-7b-qwen2.5vl': ('HuatuoGPT-Vision-7B', '7B'),
    'qwen3-vl-2b-sft-seed1': ('TrustMed 2B SFT s1', '2B'), 'qwen3-vl-8b-sft': ('TrustMed 8B SFT (3 seeds)', '8B'),
    'qwen3-vl-8b-grpo-seed2-v7-s256': ('TrustMed GRPO 8B (s2 v7, step 256)', '8B'),
    'qwen3-vl-8b-gigpo-seed1-v7-s240': ('TrustMed-RL GiGPO 8B (s1 v7, step 240)', '8B'),
}
ORDER = list(DISPLAY)


def cell(r, col, pct):
    if r is None:
        return '—'
    v = r[col] * (100 if pct else 1); nd = 1 if pct else 3
    txt = f'{v:.{nd}f}'
    if r['runs'] > 1 and r.get(f'{col}_std') == r.get(f'{col}_std'):
        txt += f' ± {r[f"{col}_std"] * (100 if pct else 1):.{nd}f}'
    return txt


hdr = ('| Model | Size | runs | MedQA T | lenient % | strict % | NEJM T | lenient % | strict % | MTMedDialog T | lenient % | strict % |\n'
       '|---|---|---|---|---|---|---|---|---|---|---|---|')
rows, csv_rows, short = [], [], []
arms = [a for a in ORDER if a in set(sm.arm)] + sorted(set(sm.arm) - set(ORDER))
for arm in arms:
    name, size = DISPLAY.get(arm, (arm, ''))
    cells, runs_c, crow = [name, size], [], {'model': name, 'arm': arm}
    for c, label in CORPORA:
        r = sm[(sm.corpus == c) & (sm.arm == arm)]
        r = r.iloc[0] if len(r) else None
        runs_c.append('—' if r is None else str(int(r['runs'])))
        for col, pct in (('T', False), ('lenient', True), ('strict', True)):
            cells.append(cell(r, col, pct)); crow[f'{c}_{col}'] = None if r is None else r[col]
            crow[f'{c}_{col}_std'] = None if r is None else r.get(f'{col}_std')
        crow[f'{c}_runs'] = None if r is None else int(r['runs'])
    cells.insert(2, '/'.join(runs_c) if len(set(runs_c)) > 1 else runs_c[0])
    if arm in RL_KEEP:
        cells[0] = f'**{name}**'
    if any(x != '3' and x != '9' for x in runs_c[:2]):
        short.append(f'{name}: MedQA/NEJM runs {runs_c[0]}/{runs_c[1]}')
    rows.append('| ' + ' | '.join(cells) + ' |'); csv_rows.append(crow)
head = ('# OOD table (final, every MedQA/NEJM row under the original 20-turn contract; gold v3; MedQA/NEJM judge gpt-4.1-mini, '
        f'MTMedDialog judge gpt-5-mini)\n\nMedQA/NEJM from {DA}, MTMedDialog from {DB}. runs > 1: mean ± sample std over sampling '
        'passes (TrustMed 8B SFT: 3 trained seeds x 3 passes = 9). RL rows (bold) = the strongest GiGPO seed and the strongest GRPO '
        'seed. Dropped: LLaVA-Med, Qwen3-VL-2B-Instruct, the other four RL seeds.\n\n')
note = ('\n\nArms still short of 3 MedQA/NEJM passes: ' + '; '.join(short) + '\n') if short else '\n\nEvery arm has 3 MedQA/NEJM passes.\n'
open(f'{ROOT}/{DA}/table_ood_final.md', 'w', encoding='utf-8').write(head + hdr + '\n' + '\n'.join(rows) + note)
pd.DataFrame(csv_rows).to_csv(f'{ROOT}/{DA}/table_ood_final.csv', index=False)
print(head + hdr + '\n' + '\n'.join(rows) + note)
