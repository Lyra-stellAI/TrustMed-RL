"""Final-turn replay on an OOD corpus: re-sample ONLY the terminal turn of every stored episode with a modified
final-diagnosis instruction, from the same checkpoint served by vLLM. (Amber 2026-09-24 01:54 EDT: "只跑我们的模型，
replay一下最后回答的那个环节，看一下有没有提升先".)

The state the policy saw is rebuilt byte-identically by export_sft.export_episode under the corpus's ood_env menus;
the last sample's prompt is the terminal prompt. Only the `<action>final_diagnosis: [...]</action>` menu line is
rewritten (HINTS below). One user message, temperature 0.7, the run's seed, sp_consult's own parser; a sample whose
action is not final_diagnosis is retried up to --retries times and then recorded as `not_finalized` (scored 0).

Usage (on the box, with vLLM serving the checkpoint under --model):
  python final_turn_replay.py --corpus mtmeddialog --arm qwen3-vl-8b-gigpo-seed2-v7-s256 \
      --runs D:/.../Eval/runs_ood --model trustmed-rl-qwen3-vl-8b --base-url http://127.0.0.1:8000/v1 \
      --hint primary_care --out replay_out [--limit N] [--workers 32]
Writes <out>/<corpus>/<arm>/<hint>.jsonl: one row per episode (pmcid, orig_pred, new_pred, verb, raw, n_samples).
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sys
import time
from pathlib import Path

CODE = Path(os.environ.get('TRUSTMED_EVAL_CODE', 'D:/TrustMed-RL/ICLR_Submission/Eval/code'))
GRPO_CORE = Path(os.environ.get('TRUSTMED_GRPO_CORE', 'D:/TrustMed-RL/ICLR_Submission/GRPO/core'))
for p in (str(CODE), str(CODE / 'ood'), str(GRPO_CORE)):
    sys.path.insert(0, p)
import sp_consult  # noqa: E402
import ood_env  # noqa: E402
from export_sft import export_episode, asset_paths_for  # noqa: E402
from sp_consult import Config, load_profiles, parse_doctor_ex  # noqa: E402

FINAL_LINE = '<action>final_diagnosis: [the most likely diagnosis]</action>'
HINTS = {
    'primary_care': ('<action>final_diagnosis: [the most likely diagnosis, stated as the common primary-care label a general '
                     'practitioner would record for this presentation (for example: upper respiratory tract infection, '
                     'gastritis, constipation, infantile diarrhea) — one condition, its standard name, no qualifiers]</action>'),
    'standard_name': ('<action>final_diagnosis: [the single most likely diagnosis, by its standard clinical name — one '
                      'condition, no alternatives, no qualifiers, no parentheses]</action>'),
    'none': FINAL_LINE,
}
MENU_MODE = {'mtmeddialog': dict(evidence_surface=False), 'medqa': dict(evidence_surface=True, consult=False),
             'nejm': dict(evidence_surface=True, consult=True)}


def cfg_from(b: dict, profiles: Path) -> Config:
    return Config(profiles=profiles, out=Path('.'), max_asks=b['max_asks'], min_asks=b['min_asks'],
                  max_workup_turns=b['max_workup_turns'], max_items_per_action=b['max_items_per_action'],
                  prompt_version=b.get('prompt_version', 1), menu_version=b.get('menu_version', 1),
                  post_baseline=b.get('post_baseline', False), identity_anchor=b.get('identity_anchor', False),
                  allow_defer=b.get('allow_defer', False), integrity_hint=b.get('integrity_hint', True),
                  max_searches=b.get('max_searches', 3), min_workup_actions=b.get('min_workup_actions', 0),
                  prompt_contract=b.get('prompt_contract', 1), serving_version=b.get('serving_version', 1),
                  deliver_mode=b.get('deliver_mode', 'legacy'), conclude_mode=b.get('conclude_mode', 'conclude_retry'),
                  deliver_chunk=b.get('deliver_chunk', 6), max_batches_per_order=b.get('max_batches_per_order', 1),
                  allow_history_final=b.get('allow_history_final', True),
                  search_url='x' if b.get('search_enabled') else None)


ACTIONS_HEAD = 'Your admissible actions are:'


def force_final_menu(prompt: str) -> str:
    """Keep only the final_diagnosis action (and its note) in the admissible-actions block, so the replayed turn must
    answer -- the same situation the env creates at the conclude phase. Paragraphs = blank-line groups; the block ends at
    the first paragraph that is not an <action> paragraph (the 'Output:' instructions)."""
    i = prompt.find(ACTIONS_HEAD)
    if i < 0:
        raise ValueError('admissible-actions block not found')
    head, rest = prompt[:i + len(ACTIONS_HEAD)], prompt[i + len(ACTIONS_HEAD):]
    paras = rest.split('\n\n')
    kept, tail_from = [], None
    for k, p in enumerate(paras):
        s = p.strip()
        if not s:
            continue
        if s.startswith('<action>'):
            if 'final_diagnosis' in s:
                kept.append(p)
            continue
        tail_from = k
        break
    assert kept, 'final_diagnosis action paragraph not found'
    tail = '\n\n'.join(paras[tail_from:]) if tail_from is not None else ''
    forced = 'No other action is available in this turn: you must give the final diagnosis now.'
    return head + '\n\n' + '\n\n'.join(kept) + '\n\n' + forced + ('\n\n' + tail if tail else '')


def terminal_prompt(rec: dict, row: dict, cfg: Config) -> tuple[str, dict] | None:
    samples = export_episode(rec, row, cfg, asset_paths_for(rec, row, cfg))
    if not samples:
        return None
    last = samples[-1]
    if 'final_diagnosis' not in last['response'].split('<action>')[-1]:
        return None                                   # episode did not end in a doctor-emitted final (synthesized)
    return last['prompt'], last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True, choices=list(MENU_MODE))
    ap.add_argument('--arm', required=True, help='folder under <runs>/<corpus>/ (pass0 is replayed)')
    ap.add_argument('--runs', required=True)
    ap.add_argument('--profiles', default=None, help='default <Eval>/data/ood/<corpus>_profiles.jsonl')
    ap.add_argument('--model', required=True, help='served model name')
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--api-key', default=os.environ.get('DOCTOR_API_KEY', 'ood-local'))
    ap.add_argument('--hint', default='primary_care', choices=list(HINTS))
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--case-ids', default=None, help='file with one pmcid per line: replay only these episodes (2026-09-24, misses-only control)')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--retries', type=int, default=4)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--seed', type=int, default=20260814)
    ap.add_argument('--max-tokens', type=int, default=2048)
    ap.add_argument('--force-final', dest='force_final', action='store_true', default=True,
                    help='restrict the replayed menu to the final_diagnosis action (default on)')
    ap.add_argument('--full-menu', dest='force_final', action='store_false', help='keep the original menu (model may not finalize)')
    a = ap.parse_args()
    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key=a.api_key, timeout=600, max_retries=2)
    profiles = Path(a.profiles) if a.profiles else CODE.parent / 'data' / 'ood' / f'{a.corpus}_profiles.jsonl'
    rows = {r['pmcid']: r for r in load_profiles(profiles)}
    traj = Path(a.runs) / a.corpus / a.arm / 'pass0' / 'trajectories.jsonl'
    recs = [json.loads(l) for l in open(traj, encoding='utf-8')]
    if a.case_ids:
        keep = {l.strip() for l in open(a.case_ids, encoding='utf-8') if l.strip()}
        recs = [r for r in recs if r['meta']['pmcid'] in keep]
    if a.limit:
        recs = recs[:a.limit]
    out = Path(a.out) / a.corpus / a.arm
    out.mkdir(parents=True, exist_ok=True)
    out_f = out / f'{a.hint}.jsonl'
    done = set()
    if out_f.is_file():
        done = {json.loads(l)['pmcid'] for l in open(out_f, encoding='utf-8')}
    todo = [r for r in recs if r['meta']['pmcid'] not in done]
    print(f'{a.corpus}/{a.arm}: {len(recs)} episodes, {len(done)} done, {len(todo)} to replay, hint={a.hint}', flush=True)
    # rebuild every terminal prompt first (single-threaded: ood_env patches module state)
    ood_env.install(**MENU_MODE[a.corpus])
    jobs = []
    try:
        for r in todo:
            pmcid = r['meta']['pmcid']
            row = rows.get(pmcid)
            if row is None:
                continue
            cfg = cfg_from(r['budgets'], profiles)
            tp = terminal_prompt(r, row, cfg)
            orig = str((r.get('metrics') or {}).get('final_answer') or '')
            if tp is None:
                jobs.append((pmcid, None, None, orig, cfg))
                continue
            prompt, last = tp
            assert FINAL_LINE in prompt, (pmcid, 'final line not found in the rebuilt prompt')
            if a.force_final:
                prompt = force_final_menu(prompt)
            jobs.append((pmcid, prompt.replace(FINAL_LINE, HINTS[a.hint]), last, orig, cfg))
    finally:
        ood_env.uninstall()
    print(f'rebuilt {len(jobs)} terminal prompts ({sum(1 for j in jobs if j[1] is None)} without a doctor-emitted final)', flush=True)

    def one(job):
        pmcid, prompt, last, orig, cfg = job
        if prompt is None:
            return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': '', 'verb': 'no_terminal_prompt', 'raw': '', 'n_samples': 0}
        raws = []
        for k in range(a.retries + 1):
            try:
                rsp = client.chat.completions.create(model=a.model, messages=[{'role': 'user', 'content': prompt}],
                                                     temperature=a.temperature, max_tokens=a.max_tokens, seed=a.seed + k)
            except Exception as e:  # noqa: BLE001  (server warming up / transient transport error: record, never crash the run)
                time.sleep(5 * (k + 1))
                if k == a.retries:
                    return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': '', 'verb': f'error:{type(e).__name__}',
                            'phase': last['phase'], 'turn': last['turn'], 'raw': '', 'n_samples': len(raws)}
                continue
            raw = rsp.choices[0].message.content or ''
            raws.append(raw)
            pa = parse_doctor_ex(raw, cfg.prompt_contract, menu=cfg.menu)
            if pa.error is None and pa.verb == 'final_diagnosis':
                payload = pa.payload
                payload = ', '.join(payload) if isinstance(payload, list) else str(payload)
                return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': payload.strip(), 'verb': 'final_diagnosis',
                        'phase': last['phase'], 'turn': last['turn'], 'raw': raw, 'n_samples': k + 1}
        pa = parse_doctor_ex(raws[-1], cfg.prompt_contract, menu=cfg.menu)
        return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': '', 'verb': f'not_finalized:{pa.verb or pa.error}',
                'phase': last['phase'], 'turn': last['turn'], 'raw': raws[-1], 'n_samples': len(raws)}

    t0 = time.time(); n = 0
    with out_f.open('a', encoding='utf-8') as fh, cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for res in pool.map(one, jobs):
            fh.write(json.dumps(res, ensure_ascii=False) + '\n'); fh.flush()
            n += 1
            if n % 100 == 0:
                print(f'  {n}/{len(jobs)} {time.time()-t0:.0f}s', flush=True)
    rows_out = [json.loads(l) for l in open(out_f, encoding='utf-8')]
    fin = sum(1 for r in rows_out if r['verb'] == 'final_diagnosis')
    changed = sum(1 for r in rows_out if r['verb'] == 'final_diagnosis' and r['new_pred'].strip().lower() != r['orig_pred'].strip().lower())
    print(f'done: {len(rows_out)} rows, finalized {fin}, changed answer {changed}, {time.time()-t0:.0f}s -> {out_f}', flush=True)


if __name__ == '__main__':
    main()
