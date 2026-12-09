"""Offline checks for mtmd_doctoragent_prompt_replay.py: message construction on a stored episode, DoctorAgent-RL's regexes,
and the pmcid -> raw-record mapping.  python test_mtmd_doctoragent.py [--runs <Eval>/runs_ood]"""
import argparse
import json
import re
from pathlib import Path

import mtmd_doctoragent_prompt_replay as M


def check_messages(rec, self_report):
    msgs, k = M.build_messages(rec, self_report)
    asks = [t for t in rec['turns'] if t.get('verb') == 'ask']
    assert k == len(asks), (k, len(asks))
    assert msgs[0]['role'] == 'system' and msgs[0]['content'] == M.FINAL_DIAGNOSIS_SYSTEM_PROMPT
    assert msgs[1] == {'role': 'user', 'content': f'Patient self-report:\n{self_report}'}
    assert len(msgs) == 2 + 2 * k
    for i, t in enumerate(asks):
        a, u = msgs[2 + 2 * i], msgs[3 + 2 * i]
        assert a['role'] == 'assistant' and u['role'] == 'user'
        assert a['content'].startswith('<think>') and f"<answer>Question: {t['payload'].strip()}</answer>" in a['content']
        assert u['content'].startswith(t['patient']['answer'].strip())
        assert u['content'].endswith(f'\nTurn {i + 1}/10. You have to give a diagnosis and a recommendation before the end of the conversation.')
    # no search / workup / invalid content leaks into the history
    joined = ' '.join(m['content'] for m in msgs[2:])
    for t in rec['turns']:
        if t.get('verb') in ('search', 'invalid', 'begin_workup'):
            obs = str(t.get('observation') or '')[:60]
            assert not obs or obs not in joined
    return msgs


def check_regex():
    cases = [
        ('<think>x</think>\n<answer>\nDiagnosis: Acute gastritis\nRecommendation: Antacids, bland diet.\n</answer>', 'Acute gastritis', 'Antacids, bland diet.', True),
        ('Diagnosis: Pertussis (whooping cough)\nRecommendation: Macrolide antibiotics', 'Pertussis (whooping cough)', 'Macrolide antibiotics', True),
        ('<answer>Diagnosis：viral URI\nRecommendation：rest</answer>', 'viral URI', 'rest', True),
        ('<answer>Diagnosis: Functional dyspepsia; Recommendation: PPI trial</answer>', 'Functional dyspepsia;', 'PPI trial', True),
        ('<answer>I need more information.</answer>', '', '', False),
        ('<think>only thinking, cut off', '', '', False),
    ]
    for text, dx, rec, ok in cases:
        got = M.parse_final(text)
        assert got == (dx, rec, ok), (text[:40], got)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default=str(M.EVAL / 'runs_ood'))
    a = ap.parse_args()
    check_regex()
    raw = json.load(open(M.RAW_TEST, encoding='utf-8'))
    traj = Path(a.runs) / 'mtmeddialog' / 'qwen3-vl-8b-gigpo-seed1-v7-s240' / 'pass0' / 'trajectories.jsonl'
    n = 0
    with open(traj, encoding='utf-8') as fh:
        for line in fh:
            rec = json.loads(line)
            case = raw[M.raw_index(rec['meta']['pmcid'])]
            # the profile's chief complaint sentence must come from this raw record's self_report
            msgs = check_messages(rec, case['self_report'])
            n += 1
            if n == 1:
                print(json.dumps(msgs[:4], ensure_ascii=False, indent=1)[:1500])
            if n >= 200:
                break
    print(f'ok: regex fixtures 6/6, message construction on {n} episodes')


if __name__ == '__main__':
    main()
