"""All-arm MTMedDialog table under DoctorAgent-RL's final-diagnosis prompt (every case replayed), scored with our v3 protocol.

Reads <replay>/score_mtmeddialog.csv (hint = doctoragent, one row per arm x case) and the stored v3 table for the original
numbers; writes tables/mtmd_doctoragent_allarms_2026-09-25/{table.md,table.csv}. Columns: original lenient/strict/T (our prompt,
stored pass) and replayed lenient/strict/T (their prompt), paired delta with a case bootstrap CI, leak split, answer form.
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
LABEL = {'qwen3-vl-8b-gigpo-seed1-v7-s240': 'GiGPO s1 s240', 'qwen3-vl-8b-gigpo-seed2-v7-s256': 'GiGPO s2 s256 (submission)',
         'qwen3-vl-8b-gigpo-seed3-v7-s220': 'GiGPO s3 s220', 'qwen3-vl-8b-grpo-seed1-v7-s256': 'GRPO s1 s256',
         'qwen3-vl-8b-grpo-seed2-v7-s256': 'GRPO s2 s256', 'qwen3-vl-8b-grpo-seed3-v7-s256': 'GRPO s3 s256',
         'qwen3-vl-8b-sft-seed1': 'SFT s1', 'qwen3-vl-8b-sft-seed2': 'SFT s2', 'qwen3-vl-8b-sft-seed3': 'SFT s3',
         'qwen3-vl-8b-instruct': 'Qwen3-VL-8B base', 'huatuogpt-vision-7b-qwen2.5vl': 'HuatuoGPT-Vision-7B',
         'medvlthinker-7b-rl-m23k': 'MedVLThinker-7B', 'qwen3-vl-32b-instruct': 'Qwen3-VL-32B', 'medvlthinker-32b-rl-m23k': 'MedVLThinker-32B',
         'lingshu-32b': 'Lingshu-32B', 'qoq-med-vl-32b': 'QoQ-Med-VL-32B', 'medgemma-27b-it': 'MedGemma-27B',
         'healthgpt-pro-27b': 'HealthGPT-Pro-27B', 'hulu-med-32b': 'Hulu-Med-32B'}
ORDER = list(LABEL)


def ci(d, B=2000, seed=0):
    rng = np.random.default_rng(seed); d = np.asarray(d, float); n = len(d)
    if n == 0:
        return np.nan, np.nan
    bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', default=str(EVAL / 'runs_ood' / 'replay_doctoragent' / 'replay_out'))
    ap.add_argument('--dest', default=str(TABLES / 'mtmd_doctoragent_allarms_2026-09-25'))
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    d0 = pd.read_csv(Path(a.replay) / 'score_mtmeddialog.csv'); d0['new_pred'] = d0.new_pred.fillna('').astype(str)
    # per arm: the 1,024-token rerun (HuatuoGPT, which truncates at 512) replaces the 512-token file when present
    parts = []
    for arm, g in d0.groupby('arm'):
        h = 'doctoragent_ext' if (g.hint == 'doctoragent_ext').any() else 'doctoragent'
        parts.append(g[g.hint == h])
    d = pd.concat(parts, ignore_index=True)
    leak = pd.read_csv(LEAK, index_col=0).iloc[:, 0].astype(bool); leak.index = leak.index.astype(str)
    d['leak'] = d.case_id.map(leak).fillna(False).astype(bool)
    rows = []
    for arm in [x for x in ORDER if x in set(d.arm)]:
        g = d[d.arm == arm].set_index('case_id')
        n = len(g); fin = g.finalized.mean()
        dl = (g.new_lenient - g.orig_lenient).values; ds = (g.new_strict - g.orig_strict).values; dT = (g.new_T - g.orig_T).values
        lo, hi = ci(dl); lo2, hi2 = ci(ds); lo3, hi3 = ci(dT)
        tag = ''
        rows.append({'arm': LABEL.get(arm, arm) + tag, 'n': n, 'finalized%': 100 * fin,
                     'orig_lenient': 100 * g.orig_lenient.mean(), 'new_lenient': 100 * g.new_lenient.mean(), 'd_lenient': 100 * dl.mean(), 'd_lenient_lo': 100 * lo, 'd_lenient_hi': 100 * hi,
                     'orig_strict': 100 * g.orig_strict.mean(), 'new_strict': 100 * g.new_strict.mean(), 'd_strict': 100 * ds.mean(), 'd_strict_lo': 100 * lo2, 'd_strict_hi': 100 * hi2,
                     'orig_T': 100 * g.orig_T.mean(), 'new_T': 100 * g.new_T.mean(), 'd_T': 100 * dT.mean(), 'd_T_lo': 100 * lo3, 'd_T_hi': 100 * hi3,
                     'new_lenient_clean': 100 * g[~g.leak].new_lenient.mean(), 'new_lenient_leaked': 100 * g[g.leak].new_lenient.mean(),
                     'orig_lenient_clean': 100 * g[~g.leak].orig_lenient.mean(), 'orig_lenient_leaked': 100 * g[g.leak].orig_lenient.mean(),
                     'ans_words': g.new_pred.str.split().str.len().mean(), 'orig_words': g.orig_pred.fillna('').astype(str).str.split().str.len().mean()})
    t = pd.DataFrame(rows)
    t.round(1).to_csv(dest / 'table.csv', index=False)
    md = ['# MTMedDialog, every case replayed under DoctorAgent-RL\'s final-diagnosis prompt (2026-09-25)', '',
          'Interview = the stored pass (our SP, our converted facts, asks only); terminal turn regenerated with DoctorAgent-RL\'s '
          '`final_diagnosis_system_prompt` (no search context, T 0.7, top_p 0.9, 512 tokens); prediction = the `Diagnosis:` span; '
          'scored with our v3 protocol (canonical gold groups, gpt-5-mini-v2, ontology floor). "orig" = the stored answer under our '
          'prompt, same cases. n = 1,750 (1,747 scored). Delta = paired per-case difference, 95 % case bootstrap. '
          'Leak = canonical gold entity present in the patient facts (489 cases).', '',
          '| arm | finalized % | lenient orig → their prompt (Δ [CI]) | strict orig → their (Δ [CI]) | T orig → their (Δ [CI]) | lenient clean orig → their | lenient leaked orig → their | words orig → their |',
          '|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append(f"| {r['arm']} | {r['finalized%']:.1f} | {r['orig_lenient']:.1f} → **{r['new_lenient']:.1f}** ({r['d_lenient']:+.1f} [{r['d_lenient_lo']:+.1f}, {r['d_lenient_hi']:+.1f}]) | "
                  f"{r['orig_strict']:.1f} → {r['new_strict']:.1f} ({r['d_strict']:+.1f} [{r['d_strict_lo']:+.1f}, {r['d_strict_hi']:+.1f}]) | "
                  f"{r['orig_T']:.1f} → {r['new_T']:.1f} ({r['d_T']:+.1f} [{r['d_T_lo']:+.1f}, {r['d_T_hi']:+.1f}]) | "
                  f"{r['orig_lenient_clean']:.1f} → {r['new_lenient_clean']:.1f} | {r['orig_lenient_leaked']:.1f} → {r['new_lenient_leaked']:.1f} | {r['orig_words']:.1f} → {r['ans_words']:.1f} |")
    (dest / 'table.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
