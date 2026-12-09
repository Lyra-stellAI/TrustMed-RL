"""Check the stamped host copies (score_ood adds metrics fields) against the fresh box pulls: same case order, same
final answers, same outcomes. Run from scratchpad/ood_rerun/verify."""
import json
from pathlib import Path

E = Path('D:/TrustMed-RL/ICLR_Submission/Eval')
bad = n = 0
for f in sorted(list(Path('runs_ood_wk').glob('*/*/pass*/trajectories.jsonl')) +
                list(Path('runs_ood_legacy').glob('*/*/pass*/trajectories.jsonl'))):
    rel = f.as_posix()
    host = E / rel.replace('runs_ood_legacy/', 'runs_ood/')
    a = [json.loads(l) for l in open(f, encoding='utf-8')]
    b = [json.loads(l) for l in open(host, encoding='utf-8')]
    key = lambda r: (r['meta']['pmcid'], r['metrics'].get('final_answer'), r['metrics'].get('outcome'), len(r['turns']))
    n += 1
    if len(a) != len(b) or [key(r) for r in a] != [key(r) for r in b]:
        bad += 1
        print('CONTENT MISMATCH', rel, len(a), len(b))
print(f'content check vs stamped host copies: {n} files, {bad} mismatches')
