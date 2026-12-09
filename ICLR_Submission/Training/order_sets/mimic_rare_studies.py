"""Review infrequent documented study names across line breaks in the full local notes."""
import argparse
import bisect
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from mimic_full_events import rows
from mimic_note_supervision import NONCURRENT, SECTIONS


PATTERN=r"dermoscop[a-z]*|dermatoscop[a-z]*|(?:clinical|skin|lesion|wound|dermatology) photo(?:s|graph[a-z]*)?|(?:cold(?: water)?|ice water|vestibular) caloric[a-z]*|caloric (?:testing|responses?|reflex[a-z]*|stimulation)|(?:video|electro)?nystagmograph[a-z]*|(?:miscellaneous|other) (?:physical examination|examination system|bedside examination)"
TERM=re.compile(r"\b(?:"+PATTERN+r")\b",re.I)
PROOF=re.compile(r"(?i)\b(?:underwent|performed|obtained|completed|demonstrated|revealed|showed|shows|confirmed|elicited|no (?:response|reaction)|no longer responded|absent|intact|unresponsive|negative|positive|reviewed|taken|uploaded|recorded|documented|on derm(?:at)?oscopy|under derm(?:at)?oscopy|by derm(?:at)?oscopy|using derm(?:at)?oscopy)\b")
PAST=re.compile(r"(?i)\b(?:prior|historical|years? ago|last year|outside hospital|outpatient|family history|referral|will|should|could|may need|would|previously|not performed|not done|not possible|did not perform)\b")


def verified(text):
    sections=list(SECTIONS.finditer(text))
    starts=[s.start() for s in sections]
    for m in TERM.finditer(text):
        i=bisect.bisect_right(starts,m.start())-1
        if i<0: continue
        title=sections[i]["title"].lower()
        term=m.group().lower()
        if not any(k in title for k in ("physical exam","hospital course","result","procedur","studies","diagnostic imaging","findings")):
            continue
        left=max(sections[i].end(),m.start()-180)
        right=min(starts[i+1] if i+1<len(starts) else len(text),m.end()+180)
        left=max(left,text.rfind(".",left,m.start())+1,text.rfind("\n\n",left,m.start())+1)
        for delim in (".","\n\n"):
            stop=text.find(delim,m.end(),right)
            if stop>=0: right=min(right,stop)
        sent=" ".join(text[left:right].split())
        if NONCURRENT.search(sent) or PAST.search(sent): continue
        if term.startswith(("other","miscellaneous")):
            if "physical exam" not in title or not re.match(r"\s*:\s*[A-Za-z]",text[m.end():right]): continue
            if re.search(r"\bno\s*$",text[left:m.start()],re.I):continue
            category="Physical examination/other"
        elif "caloric" in term or "nystagmo" in term:
            if not PROOF.search(sent): continue
            category="Physiologic/Vestibular testing"
        else:
            if "photo" in term and not re.search(r"(?i)\b(?:skin|lesion|rash|ulcer|wound|dermatology)\b",sent):
                continue
            if not PROOF.search(sent):continue
            category="Imaging/Dermatologic imaging"
        yield category,m.start(),m.end()


def run(note_file,root):
    # Line numbers narrow the costly section/temporal review. CSV resolution restores whole, individual notes.
    pr=subprocess.run(["rg","--json","-i",PATTERN,str(note_file)],capture_output=True)
    if pr.returncode not in (0,1): raise RuntimeError(pr.stderr.decode(errors="replace"))
    lines=[j["data"]["line_number"] for j in map(json.loads,pr.stdout.splitlines()) if j["type"]=="match"]
    admissions={int(r["hadm_id"]):int(r["subject_id"]) for r in rows(root/"release","hosp/admissions")}
    csv.field_size_limit(32<<20)
    candidates=Counter()
    verified_counts=Counter()
    private=[]
    with note_file.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        cursor=0
        for rowno,r in enumerate(reader,1):
            if cursor==len(lines):break
            if reader.line_num<lines[cursor]:continue
            cursor=bisect.bisect_right(lines,reader.line_num,lo=cursor)
            hadm=int(r["hadm_id"])
            if admissions.get(hadm)!=int(r["subject_id"]):continue
            text=r["text"]
            candidates.update(m.group().lower() for m in TERM.finditer(text))
            for category,lo,hi in verified(text):
                assert TERM.fullmatch(text[lo:hi])
                private.append([hadm,rowno,category,lo,hi])
                verified_counts[category]+=1
    if cursor!=len(lines): raise ValueError("Physical lines could not be reconciled to CSV records")
    result={"candidates":candidates,"verified_spans":verified_counts,"evidence":private}
    (root/"rare_studies.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print("Verified study spans",dict(verified_counts),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("note_file",type=Path)
    p.add_argument("root",type=Path)
    run(**vars(p.parse_args()))
