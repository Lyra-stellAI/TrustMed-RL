"""Append the MedQA / NEJM results (mean, std, 95 % CI) to the other session's MTMedDialog results CSV
(Amber 2026-09-25 09:29 EDT: "put all the results with std and 95%CI in
tables/mtmd_doctoragent_allarms_2026-09-25/results_mean_std_ci.csv").

The existing rows (MTMedDialog under DoctorAgent-RL's final prompt) are kept verbatim and get corpus =
"mtmeddialog (DoctorAgent-RL prompt)"; the original file is backed up first. New rows follow the file's own two
conventions: a multi-run row = mean over runs, std = sample std over runs, CI = t(0.975, df=n-1) * std / sqrt(n); a
single-run row = mean over cases, std = sample std over cases, CI = case bootstrap (2000, percentile). Sources:
runs_ood/tables/v3_2026-09-25 (20-turn contract, all arms, 3 passes except Hulu) and runs_ood_wk/tables/v3 (the
orders3+search3 rerun of GiGPO s1 / GRPO s2, kept for the record).
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

T = Path('D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/tables')
OUT = T / 'mtmd_doctoragent_allarms_2026-09-25' / 'results_mean_std_ci.csv'
BACKUP = OUT.with_name('results_mean_std_ci.pre_ood_2026-09-25.csv')
SRC = {'medqa': T / 'v3_2026-09-25' / 'per_case_ood_v3.csv', 'nejm': T / 'v3_2026-09-25' / 'per_case_ood_v3.csv'}
WK = Path('D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood_wk/tables/v3/per_case_ood_v3.csv')
N_BOOT, SEED = 2000, 20260814
METRICS = ('lenient', 'strict', 'T')

NAMES = {   # arm id -> (display name as in the existing file, family)
    'qwen3-vl-8b-gigpo-seed1-v7-s240': ('GiGPO s1 s240', 'GiGPO'), 'qwen3-vl-8b-gigpo-seed2-v7-s256': ('GiGPO s2 s256 (submission)', 'GiGPO'),
    'qwen3-vl-8b-gigpo-seed3-v7-s220': ('GiGPO s3 s220', 'GiGPO'), 'qwen3-vl-8b-grpo-seed1-v7-s256': ('GRPO s1 s256', 'GRPO'),
    'qwen3-vl-8b-grpo-seed2-v7-s256': ('GRPO s2 s256', 'GRPO'), 'qwen3-vl-8b-grpo-seed3-v7-s256': ('GRPO s3 s256', 'GRPO'),
    'qwen3-vl-8b-sft-seed1': ('SFT s1', 'SFT'), 'qwen3-vl-8b-sft-seed2': ('SFT s2', 'SFT'), 'qwen3-vl-8b-sft-seed3': ('SFT s3', 'SFT'),
    'qwen3-vl-8b-instruct': ('Qwen3-VL-8B base', 'baseline'), 'healthgpt-pro-27b': ('HealthGPT-Pro-27B', 'baseline'),
    'qoq-med-vl-32b': ('QoQ-Med-VL-32B', 'baseline'), 'medvlthinker-32b-rl-m23k': ('MedVLThinker-32B', 'baseline'),
    'medgemma-27b-it': ('MedGemma-27B', 'baseline'), 'medvlthinker-7b-rl-m23k': ('MedVLThinker-7B', 'baseline'),
    'qwen3-vl-2b-sft-seed1': ('Qwen3-VL-2B SFT s1', 'baseline'), 'lingshu-32b': ('Lingshu-32B', 'baseline'),
    'hulu-med-32b': ('Hulu-Med-32B', 'baseline'), 'qwen3-vl-32b-instruct': ('Qwen3-VL-32B', 'baseline'),
    'qwen3-vl-2b-instruct': ('Qwen3-VL-2B base', 'baseline'), 'huatuogpt-vision-7b-qwen2.5vl': ('HuatuoGPT-Vision-7B', 'baseline'),
}
FAMILIES = {'GiGPO': ['qwen3-vl-8b-gigpo-seed1-v7-s240', 'qwen3-vl-8b-gigpo-seed2-v7-s256', 'qwen3-vl-8b-gigpo-seed3-v7-s220'],
            'GRPO': ['qwen3-vl-8b-grpo-seed1-v7-s256', 'qwen3-vl-8b-grpo-seed2-v7-s256', 'qwen3-vl-8b-grpo-seed3-v7-s256'],
            'SFT': ['qwen3-vl-8b-sft-seed1', 'qwen3-vl-8b-sft-seed2', 'qwen3-vl-8b-sft-seed3']}


def t_ci(vals):
    vals = np.asarray(vals, dtype=float)
    n = len(vals)
    m = vals.mean()
    if n < 2:
        return m, np.nan, np.nan, np.nan
    sd = vals.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return m, sd, m - h, m + h


def boot_ci(x, rng):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def scale(metric, v):
    return 100 * v if metric in ('lenient', 'strict', 'T') else v


def rows_for(pc, corpus_label, arms):
    rng = np.random.default_rng(SEED)
    out = []
    for arm in arms:
        x = pc[pc.arm == arm]
        if not len(x):
            continue
        name, fam = NAMES.get(arm, (arm, 'baseline'))
        k = x['pass'].nunique()
        n_cases = len(x)
        row = {'arm': name, 'corpus': corpus_label, 'family': fam, 'n_cases': n_cases,
               'finalized_pct': round(100 * x.is_dx.mean(), 1)}
        if k > 1:
            runs = x.groupby('pass')[list(METRICS)].mean()
            for mt in METRICS:
                m, sd, lo, hi = t_ci(scale(mt, runs[mt].values))
                row.update({f'{mt}_mean': round(m, 2), f'{mt}_std': round(sd, 2), f'{mt}_ci95_lo': round(lo, 2), f'{mt}_ci95_hi': round(hi, 2)})
            row['ci_method'] = f'mean over {k} passes; std = sample std over passes (n={k}); CI = t(0.975,df={k-1})*std/sqrt({k})'
        else:
            for mt in METRICS:
                v = scale(mt, x[mt].values)
                lo, hi = boot_ci(v, rng)
                row.update({f'{mt}_mean': round(v.mean(), 2), f'{mt}_std': round(v.std(ddof=1), 2), f'{mt}_ci95_lo': round(lo, 2), f'{mt}_ci95_hi': round(hi, 2)})
            row['ci_method'] = 'case bootstrap (2000, percentile); std = sample std over cases'
        out.append(row)
    # family rows: per-seed means (each seed = mean over its passes), n = 3 seeds
    for fam, seeds in FAMILIES.items():
        per_seed = {mt: [] for mt in METRICS}
        n_cases = 0
        dx = []
        for s in seeds:
            x = pc[pc.arm == s]
            if not len(x):
                continue
            n_cases += len(x)
            dx.append(x.is_dx.mean())
            for mt in METRICS:
                per_seed[mt].append(scale(mt, x.groupby('pass')[mt].mean().mean()))
        if len(per_seed['lenient']) < 2:
            continue
        n = len(per_seed['lenient'])
        row = {'arm': f'{fam} ({n} seeds)', 'corpus': corpus_label, 'family': fam, 'n_cases': n_cases, 'finalized_pct': round(100 * np.mean(dx), 1)}
        for mt in METRICS:
            m, sd, lo, hi = t_ci(per_seed[mt])
            row.update({f'{mt}_mean': round(m, 2), f'{mt}_std': round(sd, 2), f'{mt}_ci95_lo': round(lo, 2), f'{mt}_ci95_hi': round(hi, 2)})
        row['ci_method'] = f'mean over {n} seeds (each seed = mean over its passes); std = sample std over seeds (n={n}); CI = t(0.975,df={n-1})*std/sqrt({n})'
        out.append(row)
    # SFT: also the 9-run flavour used by the paper table (3 seeds x 3 passes)
    sft = pc[pc.arm.isin(FAMILIES['SFT'])]
    if len(sft):
        runs = sft.groupby(['arm', 'pass'])[list(METRICS)].mean()
        n = len(runs)
        row = {'arm': f'SFT ({n} runs: 3 seeds x 3 passes)', 'corpus': corpus_label, 'family': 'SFT', 'n_cases': len(sft),
               'finalized_pct': round(100 * sft.is_dx.mean(), 1)}
        for mt in METRICS:
            m, sd, lo, hi = t_ci(scale(mt, runs[mt].values))
            row.update({f'{mt}_mean': round(m, 2), f'{mt}_std': round(sd, 2), f'{mt}_ci95_lo': round(lo, 2), f'{mt}_ci95_hi': round(hi, 2)})
        row['ci_method'] = f'mean over {n} runs; std = sample std over runs (n={n}); CI = t(0.975,df={n-1})*std/sqrt({n})'
        out.append(row)
    return out


existing = pd.read_csv(OUT)
if 'corpus' not in existing.columns:
    if not BACKUP.exists():
        shutil.copyfile(OUT, BACKUP)
    existing.insert(1, 'corpus', 'mtmeddialog (DoctorAgent-RL prompt)')
else:
    existing = existing[existing.corpus == 'mtmeddialog (DoctorAgent-RL prompt)']   # rebuild the OOD rows idempotently

new = []
pc_all = pd.read_csv(SRC['medqa'])
pc_all = pc_all[(pc_all.relation != 'none') & (pc_all.n > 0)]
for corpus in ('medqa', 'nejm'):
    pc = pc_all[pc_all.corpus == corpus]
    arms = [a for a in NAMES if a in set(pc.arm)] + sorted(set(pc.arm) - set(NAMES))
    new += rows_for(pc, f'{corpus} (20-turn contract)', arms)
wk = pd.read_csv(WK)
wk = wk[(wk.relation != 'none') & (wk.n > 0)]
for corpus in ('medqa', 'nejm'):
    pc = wk[wk.corpus == corpus]
    new += [r for r in rows_for(pc, f'{corpus} (orders3+search3 rerun)', sorted(pc.arm.unique())) if '(' not in r['arm'] or 'seeds' not in r['arm']]

cols = list(existing.columns)
df = pd.concat([existing, pd.DataFrame(new)[cols]], ignore_index=True)
df.to_csv(OUT, index=False)
print(f'{OUT}: {len(existing)} MTMD rows kept + {len(new)} OOD rows appended = {len(df)} rows; backup {BACKUP.name}')
print(df[df.corpus.str.startswith('medqa (20')][['arm', 'n_cases', 'lenient_mean', 'lenient_std', 'lenient_ci95_lo', 'lenient_ci95_hi', 'strict_mean', 'T_mean']].to_string(index=False))
