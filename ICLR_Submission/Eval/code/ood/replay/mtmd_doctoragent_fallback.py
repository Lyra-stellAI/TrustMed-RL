"""Content fallback for answers that ignored DoctorAgent-RL's 'Diagnosis:' format.

DoctorAgent-RL's parser scores an answer without a `Diagnosis:` span as "Unable to determine diagnosis" (0). Two kinds of
non-compliant outputs occur here: (1) the model asks ANOTHER QUESTION (`<answer>Question: …</answer>`) instead of finalizing
— a genuine refusal, kept as not finalized; (2) the model gives its diagnosis in prose without the label — recovered here as
the first sentence of the answer block (before any recommendation/treatment marker), flagged parse=fallback.
Writes <arm>/doctoragent_ext.jsonl = strict rows + recovered rows, same schema (+ parse field).
"""
import argparse
import json
import re
from pathlib import Path

QUESTION = re.compile(r'^\s*(?:Question\s*[:：]|\*\*Question|Q\s*[:：])|\?\s*$', re.I)
CUT = re.compile(r'\b(?:Recommendation|Recommendations|Treatment|Plan|Advice|Management|I recommend|I would recommend|I suggest|'
                 r'Next steps?|Please|You should|We recommend)\b[:：]?', re.I)
SENT = re.compile(r'(?<=[a-z0-9\)])\.\s+(?=[A-Z])')


def fallback_pred(raw: str) -> tuple[str, str]:
    """(prediction, reason) or ('', reason) when nothing usable."""
    text = raw or ''
    m = re.search(r'<answer>(.*?)</answer>', text, re.S)
    body = m.group(1) if m else re.split(r'</think>', text, maxsplit=1)[-1]
    body = re.sub(r'<[^>]+>', ' ', body).strip()
    if not body:
        return '', 'empty'
    if QUESTION.search(body.strip().splitlines()[0]):
        return '', 'asked_question'
    if len(body.split()) < 3:
        return '', 'too_short'
    head = CUT.split(body, maxsplit=1)[0].strip()
    head = SENT.split(head, maxsplit=1)[0].strip() if len(head.split()) > 60 else head
    head = re.sub(r'^\s*(?:Diagnosis|Assessment|Impression)\s*[:：]\s*', '', head, flags=re.I).strip(' .;:-—–*')
    words = head.split()
    if len(words) > 60:
        head = ' '.join(words[:60])
    if len(head) < 3:
        return '', 'no_head'
    return head, 'fallback_first_sentence'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', default='D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/replay_doctoragent/replay_out')
    ap.add_argument('--arms', default=None, help='comma list; default every arm folder')
    a = ap.parse_args()
    root = Path(a.replay) / 'mtmeddialog'
    arms = a.arms.split(',') if a.arms else sorted(p.name for p in root.iterdir() if (p / 'doctoragent.jsonl').is_file())
    for arm in arms:
        f = root / arm / 'doctoragent.jsonl'
        rows = [json.loads(l) for l in open(f, encoding='utf-8')]
        # a 1,024-token rerun of the cut-off cases (doctoragent1024.jsonl) takes precedence over the 512-token row it replaces
        ext1024 = {}
        f1024 = root / arm / 'doctoragent1024.jsonl'
        if f1024.is_file():
            for l in open(f1024, encoding='utf-8'):
                r = json.loads(l); ext1024[r['pmcid']] = r
        out, n_fb, reasons, n_1024 = [], 0, {}, 0
        for r in rows:
            if r['verb'] != 'final_diagnosis' and r['pmcid'] in ext1024:
                r = ext1024[r['pmcid']]; n_1024 += 1
            r2 = dict(r)
            if r['verb'] == 'final_diagnosis':
                r2['parse'] = 'strict' if r['pmcid'] not in ext1024 else 'strict_1024'
            else:
                pred, why = fallback_pred(r.get('raw', ''))
                reasons[why] = reasons.get(why, 0) + 1
                if pred:
                    r2.update({'new_pred': pred, 'verb': 'final_diagnosis', 'parse': 'fallback', 'verb_strict': r['verb']}); n_fb += 1
                else:
                    r2['parse'] = why
            out.append(r2)
        (root / arm / 'doctoragent_ext.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf-8')
        fin = sum(1 for r in out if r['verb'] == 'final_diagnosis')
        print(f'{arm:34s} rows {len(out)} strict {sum(1 for r in out if str(r.get("parse")).startswith("strict"))} (from 1024 rerun {n_1024}) +fallback {n_fb} -> finalized {fin}  unrecovered {reasons}')
        for r in [r for r in out if r.get('parse') == 'fallback'][:2]:
            print('     fb:', r['new_pred'][:110])


if __name__ == '__main__':
    main()
