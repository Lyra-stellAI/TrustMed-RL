"""Step 2: score every OOD arm (every pass) under the v3 gold definition (RULES_v3.md).

Gold per case = required GROUPS (sets of alternatives) + OPTIONAL items:
  MedQA / NEJM : groups = [[profile diagnosis]] (single disease names; identical to the pairs already judged)
  MTMedDialog  : groups / optional from tables/mtmd_gold_canon/gold_canon_v3.jsonl (gpt-5-mini canonicalisation)
Judge = the paper's protocol judge (gpt-4.1-mini, rubric v2, mandatory ontology floor), called once per ITEM with the
item as ground truth and the model's full final answer as prediction. Verdicts already in runs_ood/<corpus>/judge_cache
are reused (same pair key = sha1(norm(item) + norm(pred))); new pairs are judged live into judge_cache_v3 (the original
cache is never written).

Per episode: item level = full / core / partial / none from the floored counts; group level = best item; F/C/P over
groups; n = #groups; m = judge's predicted-condition count (max over item calls) - (extra alternatives matched inside a
group) - (predictions matching only optional items), floored at 1; s = F + 0.85 C + 0.5 P; T = s/(0.7 n + 0.3 m);
J = M/(m + n - M); D = 2s/(m + n); A = s/max(m, n); lenient = every group >= core; strict = every group full; exact = strict and m == n (no unmatched prediction) --
the paper's 2026-09-19 definition: exact 1{F = |G| = |P|}, strict 1{F = |G|}, lenient 1{F + C = |G|} (here n = |G| groups, m = |P|).
Non-diagnosis episode = 0 on every metric. relation none / symptom_list episodes are scored but flagged; the main
table excludes them (reported as counts).

Usage: python score_v3.py [--dry-run] [--corpus medqa,nejm,mtmeddialog]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE = 'D:/TrustMed-RL/ICLR_Submission/Eval/code'
sys.path.insert(0, CODE + '/baselines')
sys.path.insert(0, CODE)
import common as C  # noqa: E402
import panel_judge as pj  # noqa: E402
import paired_stats as S  # noqa: E402
import judge_pairs as JP  # noqa: E402
from verdict_fusion import fuse_case  # noqa: E402

ROOT = Path('D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood')
RUNS = ROOT            # the tree whose <corpus>/<arm>/pass*/trajectories.jsonl are scored (--runs-root)
DATA = Path('D:/TrustMed-RL/ICLR_Submission/Eval/data/ood')
CANON = ROOT / 'tables/mtmd_gold_canon/gold_canon_v3.jsonl'
OUT = ROOT / 'tables/v3'
JUDGE = 'gpt-4.1-mini-v2'
LEVEL_W = {'full': 1.0, 'core': 0.85, 'partial': 0.5, 'none': 0.0}
N_BOOT, SEED = 10000, 20260814
CORPORA = ['medqa', 'nejm', 'mtmeddialog']
DISPLAY = {
    'qwen3-vl-32b-instruct': 'Qwen3-VL-32B-Instruct', 'medgemma-27b-it': 'MedGemma-27B-it',
    'healthgpt-pro-27b': 'HealthGPT-Pro-27B', 'lingshu-32b': 'Lingshu-32B', 'hulu-med-32b': 'Hulu-Med-32B',
    'medvlthinker-32b-rl-m23k': 'MedVLThinker-32B-RL', 'qoq-med-vl-32b': 'QoQ-Med-VL-32B',
    'qwen3-vl-2b-instruct': 'Qwen3-VL-2B', 'qwen3-vl-8b-instruct': 'Qwen3-VL-8B',
    'huatuogpt-vision-7b-qwen2.5vl': 'HuatuoGPT-Vision-7B', 'medvlthinker-7b-rl-m23k': 'MedVLThinker-7B',
    'qwen3-vl-2b-sft-seed1': 'TrustMed 2B SFT s1', 'qwen3-vl-8b-sft-seed1': 'TrustMed 8B SFT s1',
    'qwen3-vl-8b-sft-seed2': 'TrustMed 8B SFT s2', 'qwen3-vl-8b-sft-seed3': 'TrustMed 8B SFT s3',
    'qwen3-vl-8b-gigpo-seed1-v7-s240': 'TrustMed GiGPO 8B s1 (v7), step 240',
    'qwen3-vl-8b-gigpo-seed2-v7-s256': 'TrustMed-RL 8B (s2 v7, step 256, submission)',
    'qwen3-vl-8b-gigpo-seed3-v7-s220': 'TrustMed GiGPO 8B s3 (v7), step 220',
    'qwen3-vl-8b-grpo-seed1-v7-s256': 'TrustMed GRPO 8B s1 (v7), step 256',
    'qwen3-vl-8b-grpo-seed2-v7-s256': 'TrustMed GRPO 8B s2 (v7), step 256',
    'qwen3-vl-8b-grpo-seed3-v7-s256': 'TrustMed GRPO 8B s3 (v7), step 256',
}
ORDER = ['qwen3-vl-2b-instruct', 'qwen3-vl-8b-instruct', 'qwen3-vl-32b-instruct', 'medgemma-27b-it', 'healthgpt-pro-27b',
         'lingshu-32b', 'hulu-med-32b', 'medvlthinker-7b-rl-m23k', 'medvlthinker-32b-rl-m23k', 'qoq-med-vl-32b',
         'huatuogpt-vision-7b-qwen2.5vl', 'qwen3-vl-2b-sft-seed1',
         'qwen3-vl-8b-sft-seed1', 'qwen3-vl-8b-sft-seed2', 'qwen3-vl-8b-sft-seed3',
         'qwen3-vl-8b-gigpo-seed1-v7-s240', 'qwen3-vl-8b-gigpo-seed2-v7-s256', 'qwen3-vl-8b-gigpo-seed3-v7-s220',
         'qwen3-vl-8b-grpo-seed1-v7-s256', 'qwen3-vl-8b-grpo-seed2-v7-s256', 'qwen3-vl-8b-grpo-seed3-v7-s256']

# Amber 2026-09-23: LLaVA-Med-1.5-7B dropped from every OOD table (run dirs kept on disk).
EXCLUDE_ARMS = {'llava-med-v1.5-7b-pad'}


def key3():
    for line in open('D:/TrustMed-RL/.env', encoding='utf-8'):
        if line.startswith('OPENAI_API_KEY3='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    raise SystemExit('no OPENAI_API_KEY3')


# ---------------------------------------------------------------- gold definitions
def golds_for(corpus):
    """case_id -> {'groups': [[items]], 'optional': [items], 'relation': str, 'has_disease': bool, 'gold': str}"""
    out = {}
    if corpus == 'mtmeddialog':
        for line in open(CANON, encoding='utf-8'):
            j = json.loads(line)
            if j.get('relation') == 'ERROR':
                continue
            out[j['pmcid']] = {'groups': j['groups'] or [], 'optional': j.get('optional') or [],
                               'relation': j['relation'], 'has_disease': bool(j.get('has_disease')), 'gold': j['gold']}
    else:
        for line in open(DATA / f'{corpus}_profiles.jsonl', encoding='utf-8'):
            j = json.loads(line)
            out[j['pmcid']] = {'groups': [[j['diagnosis']]], 'optional': [], 'relation': 'single', 'has_disease': True,
                               'gold': j['diagnosis']}
    return out


# ---------------------------------------------------------------- run enumeration
def arm_dirs(corpus):
    """[(arm_id, pass_idx, trajectories path)] over runs_ood/<c>/<arm>/pass*/ (flat since 2026-09-22; the nested <c>/<c>/ level is gone)"""
    out = []
    for root in (RUNS / corpus, RUNS / corpus / corpus):
        if not root.is_dir():
            continue
        for ad in sorted(root.iterdir()):
            if not ad.is_dir() or ad.name in ('judge_cache', 'judge_cache_v3', 'tables', corpus):
                continue
            for pdir in sorted(ad.glob('pass*')):
                tj = pdir / 'trajectories.jsonl'
                if tj.is_file() and pdir.name[4:].isdigit():
                    out.append((ad.name, int(pdir.name[4:]), tj))
    return out


# ---------------------------------------------------------------- judge cache (read old + v3, write v3 only)
class Cache:
    def __init__(self, corpus):
        self.old = ROOT / corpus / 'judge_cache'
        self.new = ROOT / corpus / 'judge_cache_v3'
        (self.new / 'details').mkdir(parents=True, exist_ok=True)
        self.details = {}
        self.verdicts = {}
        extra = [RUNS / corpus / 'judge_cache'] if RUNS != ROOT else []
        for cdir in (self.old, self.new, *extra):
            f = cdir / 'details' / f'{JUDGE}.jsonl'
            if f.is_file():
                for r in C.iter_jsonl(f):
                    if r.get('detail'):
                        self.details[r['key']] = r['detail']
            f = cdir / 'ontology.jsonl'
            if f.is_file():
                for r in C.iter_jsonl(f):
                    self.verdicts[r['key']] = r.get('verdict')

    def has(self, key):
        return key in self.details and key in self.verdicts

    def judge_missing(self, pairs, chunk=1000, dry_run=False, offline=False):
        """pairs: {key: (item, pred)} -> judge + ontology for the keys not cached, append to judge_cache_v3."""
        todo = {k: v for k, v in pairs.items() if k not in self.details}
        need_ont = {k: v for k, v in pairs.items() if k not in self.verdicts}
        print(f'  pairs {len(pairs)} | judge cached {len(pairs) - len(todo)} | to judge {len(todo)} | ontology to look up {len(need_ont)}')
        if dry_run:
            return
        if offline and (todo or need_ont):
            raise SystemExit(f'--offline: {len(todo)} pair(s) unjudged and {len(need_ont)} without an ontology verdict -- refusing to call any backend')
        if todo:
            os.environ['OPENAI_API_KEY'] = key3()   # the shell's default key is revoked; KEY3 is the live one
            pj.LIVE_WORKERS = 32
            pj.REASONING_LIVE_WORKERS = 64   # gpt-5-mini answers in ~10 s; 16 workers = 7 h for 45k pairs
            keys = list(todo)
            with (self.new / 'pairs.jsonl').open('a', encoding='utf-8') as fp:
                for k in keys:
                    fp.write(json.dumps({'key': k, 'gold': todo[k][0], 'pred': todo[k][1], 'ts': C.utc_now()}, ensure_ascii=False) + '\n')
            # keep the judge's verbatim replies, same layout as judge_pairs.py (added 2026-09-22: the 09-18 MTMedDialog
            # gpt-5-mini run kept only the parsed verdicts, its raw reply text is lost)
            (self.new / 'raw' / JUDGE).mkdir(parents=True, exist_ok=True)
            run_ts = C.utc_now().replace(':', '')
            for ci in range(0, len(keys), chunk):
                batch = {k: todo[k] for k in keys[ci:ci + chunk]}
                details, status, raw = pj.run_panel(batch, [JUDGE], mode='live')
                st = status.get(JUDGE) or {}
                if st.get('state') == 'unreachable':
                    raise SystemExit(f'judge unreachable: {st.get("error")}')
                if raw:
                    C.write_jsonl_atomic(self.new / 'raw' / JUDGE / f'{run_ts}_{ci // chunk:04d}.jsonl', raw)
                with (self.new / 'details' / f'{JUDGE}.jsonl').open('a', encoding='utf-8') as fh:
                    for k in batch:
                        d = (details.get(k) or {}).get(JUDGE)
                        fh.write(json.dumps({'key': k, 'judge': JUDGE, 'detail': d, 'ts': C.utc_now()}, ensure_ascii=False) + '\n')
                        if d:
                            self.details[k] = d
                print(f'    judged {min(ci + chunk, len(keys))}/{len(keys)}')
        if need_ont:
            os.environ.setdefault('TRUSTMED_ONTOLOGY_DB', 'D:/TrustMed-RL/ICLR_Submission/GRPO/reward/ontology_local.db')
            verdicts = pj.ontology_verdicts(need_ont)
            with (self.new / 'ontology.jsonl').open('a', encoding='utf-8') as fh:
                for k, v in verdicts.items():
                    fh.write(json.dumps({'key': k, 'verdict': v, 'ts': C.utc_now()}, ensure_ascii=False) + '\n')
                    self.verdicts[k] = v

    def item_result(self, key):
        """(level, pred_count) for one (item, prediction) pair AFTER the ontology floor, or None if unjudged.
        Same path as judge_pairs.judging_block: verdict_fusion.fuse_case raises the judge's matches to the floor,
        judge_pairs.canon_metrics re-scores the raised detail (panel_block's `judges` block is the pre-floor view)."""
        d = self.details.get(key)
        if not d:
            return None
        fv = pj._floorable(self.verdicts.get(key))
        fused = fuse_case({JUDGE: d}, fv)
        j = JP.canon_metrics(fused['judges'][JUDGE])
        n, F, Cc, P = int(j['gt_count']), int(j['full_count']), int(j['core_count']), int(j['partial_count'])
        if n >= 1 and F >= n:
            lvl = 'full'
        elif n >= 1 and F + Cc >= n:
            lvl = 'core'
        elif F + Cc + P >= 1:
            lvl = 'partial'
        else:
            lvl = 'none'
        return lvl, int(j['pred_count'])


# ---------------------------------------------------------------- per-episode scoring
RANK = {'full': 3, 'core': 2, 'partial': 1, 'none': 0}


def score_episode(gdef, pred, cache):
    groups, optional = gdef['groups'], gdef['optional']
    n = len(groups)
    res = {'n': n, 'm': np.nan, 'F': 0, 'C': 0, 'P': 0, 'M': 0, 's': 0.0, 'T': 0.0, 'J': 0.0, 'D': 0.0, 'A': 0.0,
           'lenient': 0, 'strict': 0, 'exact': 0, 'judged': 1, 'group_levels': ''}
    if n == 0:
        return res
    levels, pred_counts, extra_alt = [], [], 0
    for g in groups:
        best, k_matched = 'none', 0
        for item in g:
            r = cache.item_result(C.pair_key(item, pred))
            if r is None:
                res['judged'] = 0
                return res
            lvl, pc = r
            pred_counts.append(pc)
            if RANK[lvl] > RANK[best]:
                best = lvl
            k_matched += int(lvl != 'none')
        levels.append(best)
        extra_alt += max(0, k_matched - 1)
    opt_matched = 0
    for item in optional:
        r = cache.item_result(C.pair_key(item, pred))
        if r is None:
            res['judged'] = 0
            return res
        pred_counts.append(r[1])
        opt_matched += int(r[0] != 'none')
    F = sum(1 for l in levels if l == 'full')
    Cc = sum(1 for l in levels if l == 'core')
    P = sum(1 for l in levels if l == 'partial')
    M = F + Cc + P
    # m = predicted conditions: the judge's count, minus extra alternatives matched inside one group and predictions
    # that matched only optional items; never below the number of matched groups (a prediction that satisfies two
    # groups, e.g. the disease that explains two symptoms, is consumed once per group), never below 1.
    m = max(1, M, max(pred_counts) - extra_alt - opt_matched)
    s = F + 0.85 * Cc + 0.5 * P
    res.update(m=m, F=F, C=Cc, P=P, M=M, s=round(s, 4), T=round(min(1.0, s / (0.7 * n + 0.3 * m)), 4),
               J=round(min(1.0, M / (m + n - M)), 4) if (m + n - M) else 1.0, D=round(min(1.0, 2 * s / (m + n)), 4),
               A=round(min(1.0, s / max(m, n)), 4),
               lenient=int(all(l in ('full', 'core') for l in levels)), strict=int(all(l == 'full' for l in levels)),
               exact=int(all(l == 'full' for l in levels) and m == n),
               group_levels='/'.join(levels))
    return res


def main():
    global JUDGE, OUT, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--offline', action='store_true', help='score from the caches only; abort on any cache miss (no judge / ontology call)')
    ap.add_argument('--corpus', default=','.join(CORPORA))
    ap.add_argument('--judge', default=JUDGE, help='gpt-4.1-mini-v2 (protocol v2-41mini) or gpt-5-mini-v2 (v2-primary)')
    ap.add_argument('--out', default=None, help='output dir (default tables/v3 for gpt-4.1-mini-v2, tables/v3_<judge> otherwise)')
    ap.add_argument('--runs-root', default=None, help='runs tree to score (default the canonical runs_ood)')
    ap.add_argument('--arms', default=None, help='comma list: score only these arms')
    a = ap.parse_args()
    JUDGE = a.judge
    if a.runs_root:
        RUNS = Path(a.runs_root)
    if a.out:
        OUT = Path(a.out)
    elif a.runs_root:
        OUT = RUNS / ('tables/v3' if JUDGE == 'gpt-4.1-mini-v2' else f'tables/v3_{JUDGE}')
    elif JUDGE != 'gpt-4.1-mini-v2':
        OUT = ROOT / f'tables/v3_{JUDGE}'
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for corpus in a.corpus.split(','):
        gd = golds_for(corpus)
        cache = Cache(corpus)
        runs = [r for r in arm_dirs(corpus) if r[0] not in EXCLUDE_ARMS]
        if a.arms:
            runs = [r for r in runs if r[0] in a.arms.split(',')]
        print(f'== {corpus}: {len(runs)} arm-passes, {len(gd)} golds')
        episodes = []
        pairs = {}
        for arm, k, tj in runs:
            for line in open(tj, encoding='utf-8'):
                r = json.loads(line)
                m = r['metrics']
                cid = r['meta']['pmcid']
                g = gd.get(cid)
                if g is None:
                    continue
                is_dx = m.get('outcome_kind') == 'dx'
                pred = str(m.get('final_answer') or '').strip() if is_dx else ''
                episodes.append((corpus, arm, k, cid, is_dx, pred, g))
                if is_dx:
                    for item in [x for grp in g['groups'] for x in grp] + g['optional']:
                        pairs[C.pair_key(item, pred)] = (item, pred)
        cache.judge_missing(pairs, dry_run=a.dry_run, offline=a.offline)
        if a.dry_run:
            continue
        for corpus_, arm, k, cid, is_dx, pred, g in episodes:
            sc = score_episode(g, pred, cache) if is_dx else {'n': len(g['groups']), 'm': np.nan, 'F': 0, 'C': 0, 'P': 0, 'M': 0,
                                                                's': 0.0, 'T': 0.0, 'J': 0.0, 'D': 0.0, 'A': 0.0, 'lenient': 0, 'exact': 0,
                                                                'strict': 0, 'judged': 1, 'group_levels': ''}
            rows.append({'corpus': corpus_, 'arm': arm, 'pass': k, 'case_id': cid, 'is_dx': int(is_dx), 'prediction': pred,
                         'gold': g['gold'], 'relation': g['relation'], 'has_disease': int(g['has_disease']),
                         'groups': ' ; '.join('{' + ' | '.join(x) + '}' for x in g['groups']),
                         'optional': ' | '.join(g['optional']), **sc})
    if a.dry_run:
        return
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'per_case_ood_v3.csv', index=False)
    print('episodes', len(df), 'unjudged dx', int(((df.is_dx == 1) & (df.judged == 0)).sum()))
    build_tables(df)


# ---------------------------------------------------------------- tables
def ci(x):
    r = S.case_ci(np.asarray(x, dtype=float), n_boot=N_BOOT, seed=SEED)
    return r['mean'], r['ci_lo'], r['ci_hi']


def build_tables(df):
    # main: every gold with at least one group (single-symptom golds such as "constipation" are the corpus's own
    # diagnoses and stay in); only relation `none` (no condition named) is excluded. Variant: also drop multi-symptom
    # lists (symptom_list with n >= 2), written as table_ood_v3_excl_multisymptom.md.
    main = df[(df.relation != 'none') & (df.n > 0)]
    variant = main[~((main.relation == 'symptom_list') & (main.n >= 2))]
    _build(main, 'table_ood_v3.md', 'summary_v3.csv', 'relation none (no condition named)')
    _build(variant, 'table_ood_v3_excl_multisymptom.md', 'summary_v3_excl_multisymptom.csv',
           'relation none + symptom_list golds with 2 or more symptoms')


def _build(scored, table_name, summary_name, excluded_desc):
    summ = []
    for (corpus, arm), g in scored.groupby(['corpus', 'arm']):
        per_pass = g.groupby('pass').agg(T=('T', 'mean'), lenient=('lenient', 'mean'), strict=('strict', 'mean'), exact=('exact', 'mean'),
                                        J=('J', 'mean'), D=('D', 'mean'), A=('A', 'mean'), n=('case_id', 'size'),
                                        dx=('is_dx', 'mean'))
        row = {'corpus': corpus, 'arm': arm, 'runs': len(per_pass), 'n_cases': int(g.groupby('pass').size().iloc[0])}
        for col in ('T', 'lenient', 'strict', 'exact', 'J', 'D', 'A', 'dx'):
            vals = per_pass[col].to_numpy()
            row[col] = float(vals.mean())
            row[f'{col}_std'] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
        # case bootstrap over per-case means (across passes)
        cm = g.groupby('case_id').T.mean()
        row['T_lo'], row['T_hi'] = ci(cm)[1:]
        cm = g.groupby('case_id').lenient.mean()
        row['lenient_lo'], row['lenient_hi'] = ci(cm)[1:]
        for lv in ('full', 'core', 'partial', 'none'):
            pass0 = g[g['pass'] == g['pass'].min()]
            row[f'n_{lv}'] = int(((pass0.is_dx == 1) & (pass0.apply(lambda r: level_of(r) == lv, axis=1))).sum())
        row['n_no_dx'] = int((g[g['pass'] == g['pass'].min()].is_dx == 0).sum())
        summ.append(row)
    sm = pd.DataFrame(summ)
    sm.to_csv(OUT / summary_name, index=False)
    n_scored = {c: int(scored[(scored.corpus == c) & (scored['pass'] == 0)].case_id.nunique()) for c in CORPORA}

    def cell(r, col, pct):
        v = r[col] * (100 if pct else 1)
        nd = 1 if pct else 3
        txt = f'{v:.{nd}f}'
        if r['runs'] > 1 and r[f'{col}_std'] == r[f'{col}_std']:
            txt += f' ± {r[f"{col}_std"] * (100 if pct else 1):.{nd}f}'
        return txt

    lines = ['| Model | runs | MedQA T | lenient % | strict % | exact % | NEJM T | lenient % | strict % | exact % | MTMedDialog T | lenient % | strict % | exact % |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    arms = [x for x in ORDER if x in set(sm.arm)] + sorted(set(sm.arm) - set(ORDER))
    for arm in arms:
        cells = [DISPLAY.get(arm, arm)]
        runs = ''
        for corpus in CORPORA:
            r = sm[(sm.corpus == corpus) & (sm.arm == arm)]
            if len(r):
                r = r.iloc[0]
                runs = runs or str(int(r['runs']))
                cells += [cell(r, 'T', False), cell(r, 'lenient', True), cell(r, 'strict', True), cell(r, 'exact', True)]
            else:
                cells += ['—', '—', '—', '—']
        lines.append('| ' + ' | '.join([cells[0], runs] + cells[1:]) + ' |')
    header = (f'# OOD results under the v3 gold definition (RULES_v3.md) -- {table_name}\n\n'
              'Judge gpt-4.1-mini, rubric v2, ontology floor, one call per gold item. MedQA / NEJM golds are single names '
              '(identical pairs to the v2m scoring); MTMedDialog golds are gpt-5-mini canonicalised groups. Mean over the '
              'scored cases; multi-pass arms = mean ± sample std over passes; no-diagnosis = 0. Accuracy (2026-09-19): lenient = every '
              'gold group matched FULL or CORE, strict = every group FULL, exact = strict and no unmatched prediction; strict and '
              'lenient permit unmatched predictions. '
              f'Excluded: {excluded_desc}. Cases scored per corpus: {n_scored}. Bootstrap CIs and match-level counts in '
              f'{summary_name}.\n\n')
    (OUT / table_name).write_text(header + '\n'.join(lines) + '\n', encoding='utf-8')
    print(header + '\n'.join(lines))


def level_of(r):
    if r['is_dx'] != 1:
        return 'no_dx'
    if r['strict'] == 1:
        return 'full'
    if r['lenient'] == 1:
        return 'core'
    if r['M'] >= 1:
        return 'partial'
    return 'none'


if __name__ == '__main__':
    main()
