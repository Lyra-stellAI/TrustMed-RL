"""Extract local, admission-level documentation targets. Notes are never fed to the order policy."""
import argparse
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tool_catalog import HERE, PE


SECTIONS = re.compile(
    r"(?im)^[ \t]*(?:\*+[ \t]*)?(?P<title>(?:admission |discharge |on admission |on discharge )?physical exam(?:ination)?(?: on (?:admission|discharge))?"
    r"|(?:pertinent |significant )(?:results|studies|findings)|(?:major )?surgical (?:or invasive )?procedures?"
    r"|(?:admission |discharge )?(?:laboratory (?:data|results)|diagnostic studies|diagnostic imaging)"
    r"|allergies|chief complaint|history of present illness|past (?:medical|surgical) history|review of systems|social history|family history"
    r"|(?:brief )?hospital course|(?:discharge |admission )?(?:diagnos[ie]s|medications|condition|disposition|instructions)"
    r"|medications on admission|follow[ -]?up(?: instructions)?|transitional issues)[ \t]*:[ \t]*")
HEADINGS = {
    "vital signs": "vitals|vital signs|vs", "general": "gen|general|general appearance|constitutional",
    "skin": "skin|integument|dermatologic", "lymph nodes": "lymph|lymphatic|lymphatics|lymph nodes|lymphadenopathy",
    "head": "head|scalp", "eyes": "eyes?|ophthalmologic", "ears": "ears?|otoscopy", "nose": "nose|nasal|nares",
    "mouth and throat": "mouth|oropharynx|oral cavity|throat", "neck": "neck", "respiratory": "resp|respiratory|lungs?|pulm|pulmonary",
    "cardiovascular": "cv|cvs|cardiac|heart|cardiovascular", "breast": "breasts?",
    "abdomen": "abd|abdomen|abdominal", "genitourinary": "gu|genitourinary|genitalia|pelvic(?: exam)?",
    "rectal": "rectal(?: exam)?|dre", "musculoskeletal": "msk|musculoskeletal|joints?", "extremities": "ext|extremities|limbs",
    "neurologic": "neuro|neurologic(?:al)?|cranial nerves", "mental status": "mental status|psych|psychiatric",
    "other": "other (?:physical|bedside) exam(?:ination)?",
}
FINDINGS = {
    "head": r"normocephalic|atraumatic scalp", "eyes": r"perrla?|eomi|anicteric sclerae?|pupils (?:are )?equal",
    "ears": r"tympanic membranes?|external auditory canals?", "nose": r"nares (?:are )?(?:patent|clear)|nasal mucosa",
    "mouth and throat": r"moist mucous membranes|oropharynx (?:is )?clear|oral mucosa",
    "lymph nodes": r"(?:no |without )(?:cervical |axillary |inguinal )?(?:lymphadenopathy|adenopathy)",
}
SKIP_EXAM = re.compile(r"(?i)^(?:[\W_]*$|(?:not (?:examined|assessed|performed|done|tested|evaluated|applicable)|defer(?:red)?|unable to (?:assess|examine)|refused|declined|not available|n/?a|unknown)\b)")
NONCURRENT = re.compile(r"(?i)\b(?:if|consider(?:ed)?|recommend(?:ed)?|plan(?:ned)?|scheduled|pending|await(?:ing)?|repeat as outpatient|outpatient follow|family history|previous (?:admission|hospitalization)|last year|was not performed|not done|not obtained|unable to obtain|cancelled|canceled|declined|deferred|rule out with|no indication for|without (?:obtaining|performing))\b")
PERFORMANCE = re.compile(r"(?i)\b(?:underwent|performed|obtained|completed|demonstrated|revealed|showed|confirmed|negative for|was (?:normal|positive|negative|unremarkable)|were (?:normal|positive|negative|unremarkable))\b")
RARE_STUDY = re.compile(r"(?i)\b(?:dermoscop\w*|dermatoscop\w*|(?:(?:clinical|serial|total.body|dermatolog\w*|wound|skin|lesion) photograph\w*)|(?:cold(?: water)?|ice water|vestibular) calorics?|caloric (?:testing|stimulation|reflex(?:es)?|responses?)|(?:video|electro)nystagmograph\w*)\b")
TOKEN = re.compile(r"[A-Za-z0-9]+")
LINE = re.compile(r"[^\r\n]+")


class NoteLabels:
    def __init__(self):
        with (HERE / "tool_descriptions.tsv").open(encoding="utf-8", newline="") as f:
            tools = list(csv.DictReader(f, delimiter="\t"))
        self.actions = [x["action"] for x in tools]
        self.index = {a: i for i, a in enumerate(self.actions)}
        self.trie = {}
        extras = {
            "Imaging/Computed tomography": ["ct scan","head ct","chest ct","abdominal ct","ct abdomen","ct head","ct chest"],
            "Imaging/Dental and maxillofacial imaging": ["panorex","panoramic dental radiograph","orthopantomogram"],
            "Imaging/Dermatologic imaging": ["dermoscopy","dermatoscopy","dermoscopic examination","dermatoscopic examination","total body photography","skin lesion photography"],
            "Physiologic/Vestibular testing": ["vestibular caloric test","cold caloric testing","cold water calorics","ice water calorics","caloric stimulation","bithermal caloric testing"],
            "Pathology/Immunofluorescence": ["direct immunofluorescence","indirect immunofluorescence of tissue"],
            "Laboratory/Cytogenetics": ["cytogenetics","chromosome analysis"],
            "Pathology/Hematopathology": ["bone marrow histology","marrow histology"],
            "Physiologic/Audiology": ["audiologic evaluation","audiological evaluation"],
        }
        for row in tools:
            a = row["action"]
            if a.startswith(PE):
                continue
            for phrase in [*row["request_aliases"].split("|"), *extras.get(a, [])]:
                words = TOKEN.findall(phrase.lower())
                if not words or (len(words) == 1 and words[0] in {"ct","mr","us","pet","oct","pt","er","pe","fa","ca","cu","iop"}):
                    continue
                node = self.trie
                for w in words:
                    node = node.setdefault(w,{})
                node.setdefault("", set()).add(self.index[a])
        self.exam = re.compile(r"(?im)(?:^|(?<=[.;])[ \t]+)[ \t*\-]*(?:" +
                "|".join(f"(?P<e{i}>{expr})" for i,expr in enumerate(HEADINGS.values())) + r")[ \t]*[:\-][ \t]*")
        self.exam_ids = [self.index[PE+a] for a in HEADINGS]
        self.findings = [(self.index[PE+a], re.compile(r"(?i)\b(?:"+expr+r")\b")) for a,expr in FINDINGS.items()]

    def extract(self, text):
        matches = list(SECTIONS.finditer(text))
        hits = {}
        scopes = set()
        for i, section in enumerate(matches):
            title = section["title"].lower()
            start = section.end()
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            body = text[start:end]
            if "physical exam" in title:
                if not body.strip():
                    continue
                scopes.add("exams")
                headings = list(self.exam.finditer(body))
                for j,m in enumerate(headings):
                    stop = headings[j+1].start() if j+1 < len(headings) else len(body)
                    content = body[m.end():stop].strip(" \t\r\n.*-")
                    if not content or SKIP_EXAM.search(content) or not re.search("[A-Za-z0-9]",content):
                        continue
                    if re.match(r"^[A-Za-z][A-Za-z /]{1,25}:\s*",content):
                        continue
                    ix = int(m.lastgroup[1:])
                    first_nonblank=body.find(content[:1],m.end(),stop)
                    stop_span=min(stop,first_nonblank+min(len(content.splitlines()[0]),96))
                    hits.setdefault(self.exam_ids[ix], (start+m.start(m.lastgroup), start+max(m.end(),stop_span)))
                for j, pattern in self.findings:
                    m = pattern.search(body)
                    if m:
                        hits.setdefault(j,(start+m.start(), start+m.end()))
            elif "hospital course" in title or any(k in title for k in ("results","studies","findings","procedur","laboratory","diagnostic imaging")):
                if not body.strip():
                    continue
                course="hospital course" in title
                if not course:
                    scopes.add("tests")
                for line in LINE.finditer(body):
                    value = line.group()
                    if NONCURRENT.search(value):
                        continue
                    if course and not PERFORMANCE.search(value):
                        continue
                    for rare in RARE_STUDY.finditer(value):
                        term = rare.group().lower()
                        local = value[max(0,rare.start()-64):rare.end()+90]
                        if re.search(r"(?i)\b(?:old|prior|outpatient|recommend|will obtain|tomorrow|previously|if needed|not performed|not done)\b",local):
                            continue
                        if "photograph" in term:
                            if not re.search(r"(?i)\b(?:skin|rash|lesion|wound|ulcer|dermatology|dermatologist)\b",local):
                                continue
                            if not re.search(r"(?i)\b(?:taken|obtained|reviewed|uploaded|documented|performed|in (?:the )?chart)\b",local):
                                continue
                        a="Physiologic/Vestibular testing" if ("caloric" in term or "nystagmo" in term) else "Imaging/Dermatologic imaging"
                        scopes.add("tests")
                        hits.setdefault(self.index[a],(start+line.start()+rare.start(),start+line.start()+rare.end()))
                    tokens = list(TOKEN.finditer(value))
                    words = [t.group().lower() for t in tokens]
                    for j,w in enumerate(words):
                        node = self.trie.get(w)
                        k = j
                        while node:
                            targets = node.get("", ())
                            if len(targets) == 1:
                                a, = targets
                                lo = start+line.start()+tokens[j].start()
                                hi = start+line.start()+tokens[k].end()
                                if not re.search(r"(?i)\b(?:no|without|needs?|order(?:ed)?|will obtain)\s*$",value[:tokens[j].start()]):
                                    hits.setdefault(a,(lo,hi))
                                    scopes.add("tests")
                            k += 1
                            node = node.get(words[k]) if k < len(words) else None
        return hits, scopes


def run(raw_notes, cleaned_dir, release, out):
    if (out / "summary.json").exists():
        return
    csv.field_size_limit(32 << 20)
    parser = NoteLabels()
    with gzip.open(release/"hosp/admissions.csv.gz","rt",encoding="utf-8-sig",newline="") as f:
        admissions = {int(r["hadm_id"]):int(r["subject_id"]) for r in csv.DictReader(f)}
    out.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        ready=Path(tmp)/"notes"
        ready.mkdir()
        counts=Counter()
        per_admission={}
        raw_ids=set()
        by_category=Counter()
        with gzip.open(ready/"evidence.tsv.gz","wt",encoding="utf8",newline="",compresslevel=2) as evidence:
            wr=csv.writer(evidence,delimiter="\t")
            wr.writerow(["source","row","category","start","end"])
            files=[raw_notes, *sorted(cleaned_dir.glob("14k mimiciv gpt-cleaned*.csv"))]
            for n,path in enumerate(files):
                with path.open(encoding="utf-8-sig",newline="") as f:
                    for rowno,row in enumerate(csv.DictReader(f),1):
                        origin="raw" if n==0 else "cleaned"
                        counts[origin+"_rows"]+=1
                        try:
                            hadm, subject = int(row["hadm_id"]),int(row["subject_id"])
                        except (ValueError,TypeError):
                            counts[origin+"_unlinked"]+=1
                            continue
                        if admissions.get(hadm)!=subject:
                            counts[origin+"_unlinked"]+=1
                            continue
                        if n and hadm in raw_ids:
                            counts["cleaned_duplicate_raw_admission"]+=1
                            continue
                        if not n:
                            raw_ids.add(hadm)
                        txt=row["text"] if not n else row["extracted_text"]
                        hits,scopes=parser.extract(txt)
                        if hits:
                            target,mask=per_admission.get(hadm,(0,0))
                            for a,(lo,hi) in hits.items():
                                assert 0 <= lo < hi <= len(txt) and txt[lo:hi].strip()
                                wr.writerow((n,rowno,a,lo,hi))
                                target |= 1<<a
                                by_category[parser.actions[a]]+=1
                            mask |= int("tests" in scopes)+2*int("exams" in scopes)
                            per_admission[hadm]=(target,mask)
                        if not n and rowno%50000==0:
                            print("Scanned",rowno,"original notes",flush=True)
        keys=sorted(per_admission)
        bits=np.array([[v & ((1<<64)-1), v>>64] for v,_ in (per_admission[k] for k in keys)],np.uint64)
        np.savez(ready/"targets.npz",hadm=np.asarray(keys,np.int32),subject=np.asarray([admissions[k] for k in keys],np.int32),
                 scope=np.asarray([per_admission[k][1] for k in keys],np.uint8),target=bits)
        summary=dict(counts=counts, raw_admissions=len(raw_ids), labeled_admissions=len(keys),
                     actions=parser.actions, documented_notes_by_category=by_category, source_files=[p.name for p in files])
        (ready/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
        ready.rename(out)
    print("Note admissions",len(keys),"categories",len(by_category),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("raw_notes","cleaned_dir","release","out"):
        p.add_argument(name,type=Path)
    run(**vars(p.parse_args()))
