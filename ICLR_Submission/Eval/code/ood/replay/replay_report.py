"""Paired read-out of the MTMedDialog final-turn replay: per arm, hint vs the `none` control (same forced-final re-sample,
original wording) and vs the original stored answer. Writes replay_report.md (+ CSV) into --dest."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPLAY = Path('C:/Users/Amber/AppData/Local/Temp/claude/D--Agent/9d485f27-74f4-455a-87c5-9d9422e11a53/scratchpad/replay')
LABEL = {'qwen3-vl-8b-gigpo-seed2-v7-s256': 'GiGPO s2 (submission)', 'qwen3-vl-8b-grpo-seed2-v7-s256': 'GRPO s2',
         'qwen3-vl-8b-sft-seed2': 'SFT 8B s2', 'qwen3-vl-8b-instruct': 'Qwen3-VL-8B base'}
HINT_TEXT = {'none': 'control: original wording, menu restricted to final_diagnosis, re-sampled',
             'primary_care': 'primary-care label instruction', 'standard_name': 'single standard clinical name, no qualifiers'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default=str(REPLAY / 'report'))
    a = ap.parse_args()
    dest = Path(a.dest); dest.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(REPLAY / 'replay_out' / 'score_mtmeddialog.csv')
    d['new_pred'] = d.new_pred.fillna('').astype(str)
    md = ['# MTMedDialog final-turn replay: primary-care label vs standard-name vs control (2026-09-24)', '',
          'Only the terminal turn of every stored pass-0 episode is re-sampled from the same checkpoint (vLLM, same decode '
          'flags, T 0.7, seed 20260814), with the menu restricted to `final_diagnosis` plus the sentence "No other action is '
          'available in this turn: you must give the final diagnosis now." and the bracket text of that line replaced per hint. '
          'Judge gpt-5-mini-v2 (v3 golds, ontology floor, probe cache), scorer = the unchanged v3 `score_episode`. A replay '
          'that still refused to finalize (asked / searched five times) is scored 0 in the "all" columns and keeps the original '
          'answer in the "keep" columns. Numbers x100 over 1,750 cases.', '',
          '| hint | meaning |', '|---|---|'] + [f'| {k} | {v} |' for k, v in HINT_TEXT.items()] + ['']
    rows = []
    for arm, g in d.groupby('arm', sort=False):
        md += [f'## {LABEL.get(arm, arm)}', '', '| hint | finalized % | changed answer % | lenient orig | lenient replay (all) | lenient replay (keep orig if not finalized) | strict orig | strict replay | T orig | T replay | Δ lenient vs control (paired, both finalized) | n paired |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|']
        ctrl = g[g.hint == 'none'].set_index('case_id')
        for hint in ('none', 'primary_care', 'standard_name'):
            h = g[g.hint == hint].set_index('case_id')
            if not len(h):
                continue
            keep = np.where(h.finalized == 1, h.new_lenient, h.orig_lenient)
            ids = h.index.intersection(ctrl.index)
            both = (h.loc[ids].finalized == 1) & (ctrl.loc[ids].finalized == 1)
            paired = (h.loc[ids].new_lenient[both] - ctrl.loc[ids].new_lenient[both]) if hint != 'none' else pd.Series(dtype=float)
            dl = f'{100*paired.mean():+.1f} (win {int((paired > 0).sum())} / loss {int((paired < 0).sum())})' if len(paired) else '—'
            r = {'arm': arm, 'hint': hint, 'finalized': 100 * h.finalized.mean(), 'changed': 100 * h.changed.mean(),
                 'orig_lenient': 100 * h.orig_lenient.mean(), 'new_lenient': 100 * h.new_lenient.mean(), 'keep_lenient': 100 * keep.mean(),
                 'orig_strict': 100 * h.orig_strict.mean(), 'new_strict': 100 * h.new_strict.mean(), 'orig_T': 100 * h.orig_T.mean(), 'new_T': 100 * h.new_T.mean(),
                 'paired_delta_vs_control': 100 * paired.mean() if len(paired) else np.nan, 'n_paired': int(both.sum())}
            rows.append(r)
            md.append(f"| {hint} | {r['finalized']:.1f} | {r['changed']:.1f} | {r['orig_lenient']:.1f} | {r['new_lenient']:.1f} | {r['keep_lenient']:.1f} | "
                      f"{r['orig_strict']:.1f} | {r['new_strict']:.1f} | {r['orig_T']:.1f} | {r['new_T']:.1f} | {dl} | {r['n_paired']} |")
        md.append('')
        # examples: primary_care right where control wrong
        h = g[g.hint == 'primary_care'].set_index('case_id')
        ids = h.index.intersection(ctrl.index)
        win = [c for c in ids if h.loc[c].new_lenient == 1 and ctrl.loc[c].new_lenient == 0 and h.loc[c].finalized == 1 and ctrl.loc[c].finalized == 1]
        loss = [c for c in ids if h.loc[c].new_lenient == 0 and ctrl.loc[c].new_lenient == 1 and h.loc[c].finalized == 1 and ctrl.loc[c].finalized == 1]
        gold = {}
        try:
            for line in open('D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/tables/mtmd_gold_canon/gold_canon_v3.jsonl', encoding='utf-8'):
                j = json.loads(line); gold[j['pmcid']] = j.get('gold')
        except Exception:  # noqa: BLE001
            pass
        md += [f'Primary-care hint vs control, paired: wins {len(win)}, losses {len(loss)}. Examples (gold — control answer — primary-care answer):', '']
        for c in win[:8]:
            md.append(f"- WIN {c}: *{gold.get(c, '?')}* — {ctrl.loc[c].new_pred[:70]} — **{h.loc[c].new_pred[:70]}**")
        for c in loss[:5]:
            md.append(f"- LOSS {c}: *{gold.get(c, '?')}* — {ctrl.loc[c].new_pred[:70]} — {h.loc[c].new_pred[:70]}")
        md.append('')
    pd.DataFrame(rows).round(2).to_csv(dest / 'replay_summary.csv', index=False)
    (dest / 'replay_report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
