"""OOD table for the 2026-09-24 rerun: MedQA + NEJM rows of the two rerun RL arms come from the orders3+search3 tree
(runs_ood_wk/tables/v3, judge gpt-4.1-mini-v2), every other arm from the canonical 20-turn tables (DA, default
v3_2026-09-23; pass DA_NEW after the legacy extra passes are rescored), MTMedDialog from DB (gpt-5-mini judge, unchanged,
not rerun). The six 20-turn RL rows are dropped from the main table and listed in a second table next to their rerun
values so the contract effect is visible. Writes <WK>/table_ood_v3_merged_wk.{md,csv} and <WK>/table_rl_contract.md.

    python merge_wk.py [DA] [DB] [WK]
"""
import sys
import pandas as pd

ROOT = 'D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/tables'
DA = sys.argv[1] if len(sys.argv) > 1 else 'v3_2026-09-23'
DB = sys.argv[2] if len(sys.argv) > 2 else 'v3_gpt-5-mini-v2_2026-09-23'
WK = sys.argv[3] if len(sys.argv) > 3 else 'D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood_wk/tables/v3'
RL_OLD = ['qwen3-vl-8b-gigpo-seed1-v7-s240', 'qwen3-vl-8b-gigpo-seed2-v7-s256', 'qwen3-vl-8b-gigpo-seed3-v7-s220',
          'qwen3-vl-8b-grpo-seed1-v7-s256', 'qwen3-vl-8b-grpo-seed2-v7-s256', 'qwen3-vl-8b-grpo-seed3-v7-s256']
A = pd.read_csv(f'{ROOT}/{DA}/summary_v3.csv')
B = pd.read_csv(f'{ROOT}/{DB}/summary_v3.csv')
W = pd.read_csv(f'{WK}/summary_v3.csv')
W = W[W.corpus.isin(['medqa', 'nejm'])]
RL_NEW = sorted(W.arm.unique())
DROP = ['llava-med-v1.5-7b-pad', 'qwen3-vl-2b-instruct']   # LLaVA-Med dropped 09-23; 2B-Instruct dropped (Amber 09-24 20:52 EDT)
base = A[A.corpus.isin(['medqa', 'nejm']) & ~A.arm.isin(RL_OLD) & ~A.arm.isin(DROP)]
mt = B[B.corpus == 'mtmeddialog']
mt = mt[~mt.arm.isin(DROP)]
mt = mt[~mt.arm.isin(set(RL_OLD) - set(RL_NEW))]      # MTMD rows only for arms that are in the table
sm = pd.concat([base, W, mt], ignore_index=True)

# pooled TrustMed 8B SFT (three trained seeds x three passes), as in merge_v3_tables.py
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

CORPORA = [('medqa', 'MedQA'), ('nejm', 'NEJM'), ('mtmeddialog', 'MTMedDialog')]
DISPLAY = {
    'qwen3-vl-2b-instruct': ('Qwen3-VL-2B', '2B'), 'qwen3-vl-8b-instruct': ('Qwen3-VL-8B', '8B'),
    'qwen3-vl-32b-instruct': ('Qwen3-VL-32B-Instruct', '32B'), 'medgemma-27b-it': ('MedGemma-27B-it', '27B'),
    'healthgpt-pro-27b': ('HealthGPT-Pro-27B', '27B'), 'lingshu-32b': ('Lingshu-32B', '32B'),
    'hulu-med-32b': ('Hulu-Med-32B', '32B'), 'medvlthinker-7b-rl-m23k': ('MedVLThinker-7B', '7B'),
    'medvlthinker-32b-rl-m23k': ('MedVLThinker-32B-RL', '32B'), 'qoq-med-vl-32b': ('QoQ-Med-VL-32B', '32B'),
    'huatuogpt-vision-7b-qwen2.5vl': ('HuatuoGPT-Vision-7B', '7B'),
    'qwen3-vl-2b-sft-seed1': ('TrustMed 2B SFT s1', '2B'), 'qwen3-vl-8b-sft': ('TrustMed 8B SFT (3 seeds)', '8B'),
    'qwen3-vl-8b-gigpo-seed1-v7-s240': ('TrustMed-RL GiGPO 8B (s1 v7, step 240)', '8B'),
    'qwen3-vl-8b-gigpo-seed2-v7-s256': ('TrustMed GiGPO 8B (s2 v7, step 256)', '8B'),
    'qwen3-vl-8b-gigpo-seed3-v7-s220': ('TrustMed GiGPO 8B (s3 v7, step 220)', '8B'),
    'qwen3-vl-8b-grpo-seed1-v7-s256': ('TrustMed GRPO 8B (s1 v7, step 256)', '8B'),
    'qwen3-vl-8b-grpo-seed2-v7-s256': ('TrustMed GRPO 8B (s2 v7, step 256)', '8B'),
    'qwen3-vl-8b-grpo-seed3-v7-s256': ('TrustMed GRPO 8B (s3 v7, step 256)', '8B'),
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


def table(sm, arms, note_arm=None):
    rows, csv_rows = [], []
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
        if arm in RL_NEW:
            cells[0] = f'**{name}**'
        rows.append('| ' + ' | '.join(cells) + ' |'); csv_rows.append(crow)
    return rows, csv_rows


hdr = ('| Model | Size | runs | MedQA T | lenient % | strict % | NEJM T | lenient % | strict % | MTMedDialog T | lenient % | strict % |\n'
       '|---|---|---|---|---|---|---|---|---|---|---|---|')
arms = [a for a in ORDER if a in set(sm.arm)] + sorted(set(sm.arm) - set(ORDER))
rows, csv_rows = table(sm, arms)
head = ('# OOD table, gold definition v3 (MedQA/NEJM: gpt-4.1-mini judge; MTMedDialog: gpt-5-mini judge)\n\n'
        f'RL rows (bold) = the 2026-09-24 rerun under the orders3+search3 contract (3 evidence actions + 3 searches per episode, '
        f'asks 10; runs_ood_wk); every other MedQA/NEJM row = the 20-turn contract ({DA}); MTMedDialog unchanged ({DB}, '
        f'3 workup turns, no tests to order). runs > 1: mean ± sample std over sampling passes.\n\n')
open(f'{WK}/table_ood_v3_merged_wk.md', 'w', encoding='utf-8').write(head + hdr + '\n' + '\n'.join(rows) + '\n')
pd.DataFrame(csv_rows).to_csv(f'{WK}/table_ood_v3_merged_wk.csv', index=False)
print(head + hdr + '\n' + '\n'.join(rows))

# contract table: the six 20-turn RL rows next to the rerun rows
old_rl = A[A.corpus.isin(['medqa', 'nejm']) & A.arm.isin(RL_OLD)].copy()
old_rl['arm'] = old_rl.arm + ' [20-turn]'
new_rl = W.copy(); new_rl['arm'] = new_rl.arm + ' [orders3+search3]'
both = pd.concat([old_rl, new_rl], ignore_index=True)
for a in RL_OLD + [x + ' [20-turn]' for x in RL_OLD] + [x + ' [orders3+search3]' for x in RL_NEW]:
    if a.endswith(']'):
        base_id = a.split(' [')[0]
        DISPLAY[a] = (DISPLAY[base_id][0] + ' ' + a[a.index('['):], '8B')
arms2 = [x + ' [20-turn]' for x in RL_OLD] + [x + ' [orders3+search3]' for x in RL_NEW]
rows2, _ = table(both, arms2)
hdr2 = '| Model | Size | runs | MedQA T | lenient % | strict % | NEJM T | lenient % | strict % |\n|---|---|---|---|---|---|---|---|---|'
rows2 = ['| ' + ' | '.join(r.strip('|').split(' | ')[:9]).strip() + ' |' for r in rows2]
open(f'{WK}/table_rl_contract.md', 'w', encoding='utf-8').write(
    '# RL arms: 20-turn contract (09-23 table) vs the orders3+search3 rerun (2026-09-24), MedQA/NEJM, gpt-4.1-mini judge\n\n'
    + hdr2 + '\n' + '\n'.join(rows2) + '\n')
print('\n' + hdr2 + '\n' + '\n'.join(rows2))
