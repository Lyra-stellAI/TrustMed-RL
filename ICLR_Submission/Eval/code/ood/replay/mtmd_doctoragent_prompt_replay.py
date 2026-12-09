"""Replay the terminal turn of stored MTMedDialog episodes under DoctorAgent-RL's own final-diagnosis prompt.

Amber 2026-09-24 19:59/20:49 EDT: "改最后诊断的prompt 用MTmedilogue的prompt … 只在错误的答案上重放最后一轮。Rubric 还是用我们的打分。"

For every selected stored episode (`runs_ood/mtmeddialog/<arm>/pass0/trajectories.jsonl`) the messages are rebuilt exactly the
way `JarvisUSTC/DoctorAgent-RL` builds them when its 10-turn cap forces a diagnosis
(`ragen/env/medical_consultation/evaluation/inference_fast_for_patientllm.py`, `generate_final_diagnosis` + line 776):

    system : FINAL_DIAGNOSIS_SYSTEM_PROMPT (verbatim)
    user   : "Patient self-report:\n{self_report}"            (raw MTMedDialog_test.json[id-1]['self_report'])
    assistant / user pairs for every `ask` turn of OUR episode:
        assistant: "<think>{think}</think><answer>Question: {question}</answer>"   (their doctor's raw-response format)
        user:      "{patient answer}\nTurn {k}/10. You have to give a diagnosis and a recommendation before the end of the conversation."

`begin_workup`, `search`, `invalid` and conclude turns are NOT in the history (their doctor has no literature or workup;
`--with-search` appends the search observations as one extra user message). Generation = their eval settings
(temperature 0.7, top_p 0.9, max_tokens 512), one sample per episode, seed 20260814. The `Diagnosis:` span (their regex) is the
new prediction, the `Recommendation:` span is stored. Output rows use the same schema as `final_turn_replay.py`
(pmcid, orig_pred, new_pred, verb, raw, n_samples) so `replay_score.py --hints doctoragent` scores them with OUR v3 protocol.

    python mtmd_doctoragent_prompt_replay.py --arm qwen3-vl-8b-gigpo-seed1-v7-s240 --runs <Eval>/runs_ood \
        --model qwen3-vl-8b-gigpo-seed1-v7-s240 --base-url http://127.0.0.1:18001/v1 --api-key ... \
        --case-ids <Eval>/runs_ood/replay_doctoragent/miss_ids/<arm>.txt --out <Eval>/runs_ood/replay_doctoragent/replay_out
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

EVAL = Path(os.environ.get('TRUSTMED_EVAL', 'D:/TrustMed-RL/ICLR_Submission/Eval'))
RAW_TEST = EVAL / 'data' / 'ood' / 'MTMedDialog_test.json'

# DoctorAgent-RL, inference_fast_for_patientllm.py :: self.final_diagnosis_system_prompt (verbatim, incl. trailing newline)
FINAL_DIAGNOSIS_SYSTEM_PROMPT = """You are an experienced doctor who must provide a diagnosis and recommendation based on existing information. You have already asked enough questions and must now give the final diagnosis and treatment advice.

Based on the available information, please provide your best possible diagnosis and recommendation, even if the information is incomplete.

Respond strictly in the following format:
<think> [your thinking] </think>
<answer>
Diagnosis: (the most likely disease or condition)
Recommendation: (corresponding treatment plan or suggestion)
</answer>

Do not include any other content. Be concise.
"""
MAX_ITERATIONS = 10   # their eval cap (run_eval_patientllm_category.sh: MAX_ITERATIONS=10)
TURN_TRAILER = '\nTurn {k}/{n}. You have to give a diagnosis and a recommendation before the end of the conversation.'
DX_RE = re.compile(r'Diagnosis[:：](.*?)(?=Recommendation[:：]|$)', re.S)
REC_RE = re.compile(r'Recommendation[:：](.*?)(?=\n|$)', re.S)


def raw_index(pmcid: str) -> int:
    return int(pmcid.split('-')[1]) - 1


def build_messages(rec: dict, self_report: str, with_search: bool = False) -> tuple[list[dict], int]:
    """DoctorAgent-RL's forced-final message list from one of our stored episodes. Returns (messages, n_asks)."""
    msgs = [{'role': 'system', 'content': FINAL_DIAGNOSIS_SYSTEM_PROMPT},
            {'role': 'user', 'content': f'Patient self-report:\n{self_report}'}]
    k = 0
    search_obs = []
    for t in rec['turns']:
        verb = t.get('verb')
        if verb == 'ask':
            k += 1
            think = str(t.get('think') or '').strip()
            q = str(t.get('payload') or '').strip()
            ans = str(((t.get('patient') or {}).get('answer')) or '').strip()
            msgs.append({'role': 'assistant', 'content': f'<think>{think}</think><answer>Question: {q}</answer>'})
            msgs.append({'role': 'user', 'content': ans + TURN_TRAILER.format(k=k, n=MAX_ITERATIONS)})
        elif verb == 'search' and with_search:
            obs = str(t.get('observation') or '').strip()
            if obs:
                search_obs.append(obs)
    if with_search and search_obs:
        msgs.append({'role': 'user', 'content': 'Literature consulted:\n' + '\n\n'.join(search_obs)})
    return msgs, k


def parse_final(text: str) -> tuple[str, str, bool]:
    """(diagnosis, recommendation, parse_ok) with DoctorAgent-RL's regexes; answer block preferred when present."""
    body = text
    m = re.search(r'<answer>(.*?)</answer>', text, re.S)
    if m:
        body = m.group(1)
    dm = DX_RE.search(body)
    rm = REC_RE.search(body)
    dx = dm.group(1).strip() if dm else ''
    rec = rm.group(1).strip() if rm else ''
    return dx, rec, bool(dm and dx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, help='folder under <runs>/mtmeddialog/ (pass0 is replayed)')
    ap.add_argument('--runs', required=True)
    ap.add_argument('--model', required=True, help='served model name')
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--api-key', default=os.environ.get('DOCTOR_API_KEY', 'ood-local'))
    ap.add_argument('--case-ids', default=None, help='file with one pmcid per line; default = every episode')
    ap.add_argument('--out', required=True)
    ap.add_argument('--hint', default='doctoragent', help='output file name <out>/mtmeddialog/<arm>/<hint>.jsonl')
    ap.add_argument('--with-search', action='store_true')
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--retries', type=int, default=3)
    ap.add_argument('--temperature', type=float, default=0.7)
    ap.add_argument('--top-p', type=float, default=0.9)
    ap.add_argument('--max-tokens', type=int, default=512)
    ap.add_argument('--seed', type=int, default=20260814)
    ap.add_argument('--extra-body', default=None, help='JSON passed as extra_body (e.g. chat_template_kwargs for HealthGPT-Pro)')
    a = ap.parse_args()
    extra_body = json.loads(a.extra_body) if a.extra_body else None
    from openai import OpenAI
    client = OpenAI(base_url=a.base_url, api_key=a.api_key, timeout=600, max_retries=2)
    raw = json.load(open(RAW_TEST, encoding='utf-8'))
    traj = Path(a.runs) / 'mtmeddialog' / a.arm / 'pass0' / 'trajectories.jsonl'
    if not traj.is_file():   # arms whose only stored pass is not pass0 (grpo seed1/seed3 = pass2): take the lowest existing pass
        cands = sorted((Path(a.runs) / 'mtmeddialog' / a.arm).glob('pass*/trajectories.jsonl'))
        if not cands:
            raise SystemExit(f'no trajectories for {a.arm}')
        traj = cands[0]
    print(f'trajectories: {traj}', flush=True)
    recs = [json.loads(l) for l in open(traj, encoding='utf-8')]
    if a.case_ids:
        keep = {l.strip() for l in open(a.case_ids, encoding='utf-8') if l.strip()}
        recs = [r for r in recs if r['meta']['pmcid'] in keep]
    if a.limit:
        recs = recs[:a.limit]
    out = Path(a.out) / 'mtmeddialog' / a.arm
    out.mkdir(parents=True, exist_ok=True)
    out_f = out / f'{a.hint}.jsonl'
    done = set()
    if out_f.is_file():
        done = {json.loads(l)['pmcid'] for l in open(out_f, encoding='utf-8')}
    todo = [r for r in recs if r['meta']['pmcid'] not in done]
    print(f'mtmeddialog/{a.arm}: {len(recs)} selected, {len(done)} done, {len(todo)} to replay, hint={a.hint}', flush=True)
    meta = {'prompt_sha256': hashlib.sha256(FINAL_DIAGNOSIS_SYSTEM_PROMPT.encode()).hexdigest(), 'temperature': a.temperature,
            'top_p': a.top_p, 'max_tokens': a.max_tokens, 'seed': a.seed, 'with_search': a.with_search, 'model': a.model,
            'max_iterations': MAX_ITERATIONS, 'source': 'JarvisUSTC/DoctorAgent-RL inference_fast_for_patientllm.py'}
    (out / f'{a.hint}.meta.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')

    def one(rec):
        pmcid = rec['meta']['pmcid']
        orig = str((rec.get('metrics') or {}).get('final_answer') or '')
        case = raw[raw_index(pmcid)]
        msgs, n_asks = build_messages(rec, str(case.get('self_report') or ''), a.with_search)
        raws = []
        for k in range(a.retries + 1):
            try:
                rsp = client.chat.completions.create(model=a.model, messages=msgs, temperature=a.temperature, top_p=a.top_p,
                                                     max_tokens=a.max_tokens, seed=a.seed + k,
                                                     **({'extra_body': extra_body} if extra_body else {}))
            except Exception as e:  # noqa: BLE001
                time.sleep(5 * (k + 1))
                if k == a.retries:
                    return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': '', 'recommendation': '', 'verb': f'error:{type(e).__name__}',
                            'raw': '', 'n_samples': len(raws), 'n_asks': n_asks}
                continue
            text = rsp.choices[0].message.content or ''
            raws.append(text)
            dx, rec_txt, ok = parse_final(text)
            if ok:
                return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': dx, 'recommendation': rec_txt, 'verb': 'final_diagnosis',
                        'raw': text, 'n_samples': k + 1, 'n_asks': n_asks,
                        'finish_reason': rsp.choices[0].finish_reason, 'completion_tokens': getattr(rsp.usage, 'completion_tokens', None)}
        return {'pmcid': pmcid, 'orig_pred': orig, 'new_pred': '', 'recommendation': '', 'verb': 'not_finalized:no_diagnosis_span',
                'raw': raws[-1] if raws else '', 'n_samples': len(raws), 'n_asks': n_asks}

    t0 = time.time(); n = 0
    with out_f.open('a', encoding='utf-8') as fh, cf.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for res in pool.map(one, todo):
            fh.write(json.dumps(res, ensure_ascii=False) + '\n'); fh.flush()
            n += 1
            if n % 100 == 0:
                print(f'  {n}/{len(todo)} {time.time()-t0:.0f}s', flush=True)
    rows = [json.loads(l) for l in open(out_f, encoding='utf-8')]
    fin = sum(1 for r in rows if r['verb'] == 'final_diagnosis')
    changed = sum(1 for r in rows if r['verb'] == 'final_diagnosis' and r['new_pred'].strip().lower() != r['orig_pred'].strip().lower())
    print(f'done: {len(rows)} rows, finalized {fin}, changed answer {changed}, {time.time()-t0:.0f}s -> {out_f}', flush=True)


if __name__ == '__main__':
    main()
