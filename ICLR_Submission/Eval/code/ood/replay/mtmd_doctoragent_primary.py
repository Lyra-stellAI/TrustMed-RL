"""Split the DoctorAgent-prompt answers into their PRIMARY condition (the first-named one) so the gain can be decomposed into
'the top pick changed' vs 'a later alternative / restated symptom covered the gold'.

Reads <replay>/mtmeddialog/<arm>/doctoragent.jsonl, writes <replay>/mtmeddialog/<arm>/doctoragent_primary.jsonl with the same
schema and new_pred = primary entity, so replay_score.py --hints doctoragent_primary scores it with the v3 protocol.
"""
import argparse
import json
import re
from pathlib import Path

LEAD = re.compile(r'^\s*[(]?\s*(?:the\s+)?(?:most\s+likely|likely|probable|probably|possible|suspected)\s*[)]?\s*'
                  r'(?:diagnos[ie]s|causes?|conditions?|explanations?|etiolog(?:y|ies))?\s*'
                  r'(?:\([^)]*\)\s*)?'
                  r'(?:is|are|would\s+be|appears?\s+to\s+be|seems?\s+to\s+be|include|[:—–-])?\s*', re.I)
ADJ = {'ongoing', 'chronic', 'acute', 'recurrent', 'infectious', 'functional', 'mild', 'severe', 'early', 'intermittent',
       'persistent', 'transient', 'viral', 'bacterial', 'primary', 'secondary', 'simple', 'uncomplicated', 'possible', 'probable',
       'suspected', 'likely', 'benign', 'common', 'typical', 'atypical', 'subacute', 'recent', 'new', 'localized', 'generalized',
       'superficial', 'deep', 'upper', 'lower', 'left', 'right', 'bilateral', 'unilateral', 'postprandial', 'nocturnal',
       'stress', 'stress-related', 'stress-induced', 'drug', 'drug-induced', 'food', 'food-related', 'diet-related', 'dietary'}
LEAD2 = re.compile(r'^\s*(?:this\s+is\s+|it\s+is\s+|a\s+case\s+of\s+|an?\s+|the\s+)+', re.I)
# alternative / qualifier separators: the primary is what stands before the first of them
SEP = re.compile(r'\s+(?:or|versus|vs\.?|and/or|with|due\s+to|from|secondary\s+to|caused\s+by|causing|related\s+to|'
                 r'associated\s+with|given|after|following|in\s+(?:a|an|the)\b|—|–|-)\s+|\s*[,;:(/]\s*', re.I)


def primary_of(text: str) -> str:
    t = re.sub(r'\s+', ' ', str(text or '')).strip()
    t = re.split(r'(?<=[a-z]{2})\.\s+(?=[A-Z])|\n', t)[0]   # sentence end, but not "H. pylori" / "eg. anal"
    for _ in range(3):
        t2 = LEAD.sub('', t, count=1)
        t2 = LEAD2.sub('', t2, count=1)
        if t2 == t:
            break
        t = t2
    pieces = SEP.split(t)
    head = ''
    for k in range(1, len(pieces) + 1):
        cand = ' '.join(x.strip() for x in pieces[:k] if x.strip()).strip(' .;:,—–-')
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z.'‑-]*", cand)]
        # accept the shortest prefix that is a noun phrase: >= 2 words, or one word that is not a bare adjective
        if len(words) >= 2 or (len(words) == 1 and words[0].lower() not in ADJ and len(words[0]) >= 4):
            head = cand
            break
    if len(head) < 3:
        head = t.strip(' .;:,—–-')
    return head[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--replay', default='D:/TrustMed-RL/ICLR_Submission/Eval/runs_ood/replay_doctoragent/replay_out')
    ap.add_argument('--show', type=int, default=12)
    a = ap.parse_args()
    for f in sorted(Path(a.replay).glob('mtmeddialog/*/doctoragent.jsonl')):
        rows = [json.loads(l) for l in open(f, encoding='utf-8')]
        out = []
        for r in rows:
            r2 = dict(r); r2['new_pred_full'] = r['new_pred']; r2['new_pred'] = primary_of(r['new_pred']) if r['verb'] == 'final_diagnosis' else ''
            out.append(r2)
        of = f.with_name('doctoragent_primary.jsonl')
        of.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in out), encoding='utf-8')
        words = sum(len(r['new_pred'].split()) for r in out if r['new_pred']) / max(1, sum(1 for r in out if r['new_pred']))
        print(f'{of}: {len(out)} rows, primary mean words {words:.1f}')
        for r in out[:a.show]:
            print('   ', r['new_pred_full'][:90].replace('\n', ' '), ' ==> ', r['new_pred'])


if __name__ == '__main__':
    main()
