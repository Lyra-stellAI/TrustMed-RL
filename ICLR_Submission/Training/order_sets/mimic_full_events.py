"""Build both the original 103-category targets and an unrestricted source-code vocabulary."""
import argparse
import csv
import gzip
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as ac

from mimic_event_catalog import DIAGNOSTIC, EXAM, LAB, MICRO, POE, lab, match, menu
from mimic_iv_intake import normalize
from mimic_pretrain_corpus import ACTIONS, DAYS, FLAGGED, ORDERED, PARTS, PERFORMED, POSTED, day_column, integers, key, type_for


RAW_WIDTH = 131072
SPECS = {
    "labs": ("hosp/labevents", "subject_id hadm_id charttime storetime itemid flag value"),
    "exam": ("icu/chartevents", "subject_id hadm_id charttime storetime itemid value"),
    "micro": ("hosp/microbiologyevents", "subject_id hadm_id charttime storetime chartdate storedate test_itemid test_name"),
    "poe": ("hosp/poe", "subject_id hadm_id ordertime order_type order_subtype transaction_type"),
    "procedures": ("hosp/procedures_icd", "subject_id hadm_id chartdate icd_version icd_code"),
    "hcpcs": ("hosp/hcpcsevents", "subject_id hadm_id chartdate hcpcs_cd short_description"),
    "omr": ("hosp/omr", "subject_id chartdate result_name result_value"),
    "icu_procedures": ("icu/procedureevents", "subject_id hadm_id starttime storetime itemid statusdescription"),
    "icu_output": ("icu/outputevents", "subject_id hadm_id charttime storetime itemid value"),
    "icu_datetime": ("icu/datetimeevents", "subject_id hadm_id charttime storetime itemid value"),
}
OUTPATIENT = ("labs","micro","omr")


def rows(root, table):
    with gzip.open(root/(table+".csv.gz"),"rt",encoding="utf-8-sig",newline="") as f:
        yield from csv.DictReader(f)


def native_lab(row):
    s = normalize(row["label"])
    if re.search(r"chorionic gonadotropin|pregnancy test|\bhcg\b",s):
        return "Laboratory/Reproductive laboratory studies"
    if re.search(r"acylcarnitine|organic acids|amino acid (?:profile|screen|analysis)",s):
        return "Laboratory/Biochemical genetics"
    if "cytogenetic" in s or "karyotyp" in s:
        return "Laboratory/Cytogenetics"
    if re.search(r"histocompatibility|hla (?:typing|b27|antibod)",s):
        return "Laboratory/HLA and transplantation testing"
    if re.search(r"malaria|parasite smear",s):
        return "Laboratory/Parasitology"
    if re.search(r"mutation (?:analysis|testing)|gene sequenc|factor v leiden",s):
        return "Laboratory/Molecular genetics"
    if row["fluid"] == "Bone Marrow":
        if re.search(r"^cd\s*\d|flow cytometr|immunophenotyp",s):
            return "Laboratory/Flow cytometry and immunophenotyping"
        if re.search(r"blasts|erythro|myelo|metamyelo|marrow differential",s):
            return "Laboratory/Hematology"
    return lab(row)


PROCEDURES = [
    (r"bone mineral density|bone densitometr|dual energy x ray", "Imaging/Bone densitometry"),
    (r"(?:ct|computed tomography|computerized tomograph\w*) (?:angio|veno)|\bcta\b", "Imaging/CT angiography and venography"),
    (r"(?:mr|magnetic resonance) (?:angio|veno)|\bmra\b", "Imaging/MR angiography and venography"),
    (r"^fluoroscopy|^barium (?:swallow|enema)|fluoroscopic examination", "Imaging/Fluoroscopy"),
    (r"echocardiogra|(?:trans\s?esophageal|transthoracic) echo|ultrasonography of (?:heart|aortic valve|mitral valve)", "Imaging/Echocardiography"),
    (r"\bdoppler\b|duplex scan", "Imaging/Doppler and vascular ultrasonography"),
    (r"^ultrasonography|^ultrasound|^diagnostic ultrasound", "Imaging/Ultrasonography"),
    (r"^plain radiography|^radiography|\bx ray\b", "Imaging/Radiography"),
    (r"\bvenogra|\barteriogra|^angiogra", "Imaging/Catheter angiography"),
    (r"positron emission tomography|scintigraph|^planar nuclear medicine|^tomographic nuclear medicine", "Imaging/Nuclear medicine"),
    (r"(?:ct|ultrasound|image|radiologically) guided (?:needle )?(?:biopsy|aspiration)", "Diagnostic procedures/Image-guided sampling"),
    (r"^diagnostic (?:laparo|thoraco|mediastino)scop|^exploratory (?:laparoscop|thoracoscop)", "Diagnostic procedures/Surgical diagnostic procedures"),
    (r"\b(?:bronchoscop|laryngoscop)", "Diagnostic procedures/Airway endoscopy"),
    (r"\b(?:colonoscop|gastroscop|esophagogastroduodenoscop|sigmoidoscop|enteroscop|ercp)\b|\b(?:colonoscopy|gastroscopy|esophagogastroduodenoscopy|sigmoidoscopy|enteroscopy)\b", "Diagnostic procedures/Gastrointestinal endoscopy"),
    (r"cardiac cath|heart catheterization|^measurement of cardiac (?:pressure|sampling)", "Diagnostic procedures/Invasive hemodynamics"),
    (r"lumbar puncture|bone marrow (?:biopsy|aspiration)|diagnostic spinal tap|amniocentesis", "Diagnostic procedures/Diagnostic sampling"),
    (r"\beeg\b|\bemg\b|electroencephalogra|electromyogra|nerve conduction", "Physiologic/Neurophysiology"),
    (r"\bekg\b|\becg\b|electrocardiogra|holter", "Physiologic/Cardiac rhythm testing"),
    (r"audiometr|audiogram|tympanometr", "Physiologic/Audiology"),
    (r"polysomnogra|sleep study", "Physiologic/Sleep testing"),
    (r"spirometr|pulmonary function test", "Physiologic/Respiratory function"),
    (r"\burodynamic|uroflowmetr|cystometr", "Physiologic/Urodynamics"),
    (r"electrophysiologic(?:al)? stud", "Physiologic/Cardiac electrophysiology"),
    (r"cardiac stress test|treadmill stress", "Physiologic/Cardiac stress testing"),
    (r"esophageal manometr|anorectal manometr", "Physiologic/Gastrointestinal function"),
    (r"\bperimetr|tonometr|electroretinogra", "Physiologic/Ophthalmic function"),
    (r"vestibular (?:test|function)|caloric test", "Physiologic/Vestibular testing"),
    (r"tilt table|autonomic (?:function|testing)", "Physiologic/Autonomic testing"),
    (r"ankle brachial|toe brachial", "Physiologic/Vascular function"),
    (r"six minute walk|cardiopulmonary exercise test", "Physiologic/Exercise capacity"),
]
PROCEDURES = [(re.compile(p),a) for p,a in PROCEDURES if a]
EXTRA_PROC = {"hysteroscopy":"Diagnostic procedures/Gynecologic endoscopy","cystoscopy":"Diagnostic procedures/Urologic endoscopy",
              "ureteroscopy":"Diagnostic procedures/Urologic endoscopy"}
def diagnostic(description):
    s=normalize(description)
    if re.search(r"\b(no |not performed|not screened|history of|documentation of|referred for|referral|travel to|received in|sent to)",s):
        return None,False
    # Guidance during therapy or device placement alone is not a separately ordered diagnostic study.
    therapy=bool(re.search(r"\b(ablation|stent|dilation|destruction|replacement|implantation|repair|reposition|bypass|removal|occlusion)\b",s))
    if therapy and not re.search(r"\bdiagnostic\b|with biopsy",s):
        return None,False
    for w,a in EXTRA_PROC.items():
        if w in s: return a,True
    native=match(s,PROCEDURES) or match(s,DIAGNOSTIC)
    if not native and ("biopsy" in s or
            (s.endswith("diagnostic") and s.startswith(("drainage of ","excision of ","extraction of ")))):
        native="Diagnostic procedures/Diagnostic sampling"
    raw=bool(native or re.search(r"\bdiagnostic\b|biopsy|\bexamination\b|^measurement of|^monitoring of|specimen collect|swallow (evaluation|screening)",s))
    return native,raw


def chart_item(r):
    s,cat=normalize(r["label"]),r["category"]
    if cat=="Labs" or cat=="Toxicology":
        if re.search(r"outdate|quality control|\bqc\b",s):
            return None,False
        clean=s.removeprefix("z") if s.startswith("z") else s
        a=match(clean,LAB)
        if re.search(r"blood gas|arterial o2 pressure|arterial co2 pressure|^ph arterial|^ph venous|po2 mixed venous|arterial base excess|hco3 serum",clean):
            a="Blood gases"
        return "Laboratory/"+a if a else None,True
    if cat=="Routine Vital Signs":
        if re.search(r"temperature site|cuff size|alarm|location|source|\bmethod\b",s):
            return None,False
        a="Physical examination/vital signs" if re.search(r"heart rate|respiratory rate|temperature|blood pressure|\bbp[sd]?\b|pulseoxymetry",s) else "Physiologic/Bedside physiologic monitoring"
        return a,True
    if cat=="Hemodynamics" and re.search(r"pressure|output|cardiac index|resistance|\bpcwp\b|\bsvo2\b",s):
        return "Physiologic/Cardiovascular monitoring",True
    if cat=="OB-GYN" and re.search(r"fundus|lochia",s):
        return "Physical examination/genitourinary",True
    if s in {"nares r","nares l"}: return "Physical examination/nose",True
    if s.startswith("exam "):
        mapping={"exam gu":"genitourinary","exam gi gu":"abdomen","exam neuro":"neurologic","exam skin":"skin","exam ext msk":"musculoskeletal"}
        return "Physical examination/"+mapping[s] if s in mapping else None,True
    if s.startswith(("pupil size","pupil response","npi ")): return "Physical examination/eyes",True
    if s in {"stool guaiac","gi guaiac"}: return "Laboratory/Stool studies",True
    if s in {"bladder scanned","bladder scan estimate"}: return "Physiologic/Urodynamics",True
    if s in {"daily weight","height","height cm","admission weight kg","admission weight lbs"}: return None,True
    a=match(s,EXAM)
    if a: return "Physical examination/"+a,True
    if cat in {"Skin - Assessment","Skin - Impairment","Skin - Incisions"} and re.search(r"appearance|condition|color|drainage|odor|diameter|length|width|depth|integrity|turgor|granulation|injury (?:location|stage)|tissue type",s):
        return "Physical examination/skin",True
    if re.search(r"range of motion|muscle strength|joint mobility",s): return "Physical examination/musculoskeletal",True
    if cat=="Neurological" and re.search(r"reflex|motor|strength|sensation|cranial nerve|pronator drift|coordination",s):
        return "Physical examination/neurologic",True
    if cat in {"Neurological","Pulmonary","GI/GU","Respiratory","Cardiovascular (Pulses)","Scores - APACHE II","Scores - APACHE IV","Scores - APACHE IV (2)","RDOS"} and re.search(
            r"assessment|score|reflex|\bpulse\b|sounds|pattern|appearance|color|consistency|size|spontaneous movement|effort|orientation|distress|\bgcs\b",s):
        if re.search(r"catheter|tube|ventilator|cuff|cannula|ostomy|alarm|drain |insertion|settings|\bplan\b",s):
            return None,False
        return None,True
    if cat in {"Bronchoscopy","Paracentesis","Lumbar Puncture","Thoracentesis"} and re.search(r"specimen|fluid appearance|opening pressure|findings",s):
        return ("Diagnostic procedures/Airway endoscopy" if cat=="Bronchoscopy" else
                "Diagnostic procedures/Diagnostic sampling" if cat=="Lumbar Puncture" else None),True
    return None,False


class Vocabulary:
    def __init__(self, root, source):
        self.source=source
        self.actions={a:i for i,a in enumerate(menu())}
        self.entries=[]
        self.indices={}
        self.numeric=None
        self.descriptions={}
        if source in {"labs","exam","icu_procedures","icu_output","icu_datetime"}:
            charge=[]
            for r in rows(root,"hosp/d_labitems" if source=="labs" else "icu/d_items"):
                code=int(r["itemid"])
                if source=="labs":
                    name=r["label"]+" ("+r["fluid"]+")"
                    a,eligible=native_lab(r),True
                else:
                    if r["linksto"]!=SPECS[source][0].split("/")[1]:
                        continue
                    name=r["label"]
                    a,eligible=None,False
                    if source=="exam": a,eligible=chart_item(r)
                    if source=="icu_output": eligible=True
                    if source=="icu_procedures":
                        a,eligible=diagnostic(name)
                        if r["category"]=="5-Imaging" and normalize(name) not in {"interventional radiology","travel to radiology"}:
                            eligible=True
                        if r["category"]=="6-Cultures":
                            eligible=True
                            if "culture" in name.lower(): a="Laboratory/Bacteriology"
                    if source=="icu_datetime":
                        # This table contains dates of historical events, devices and care plans.
                        # Only a dictionary item documenting an actual test at chart time could be used.
                        eligible=False
                ix=self.add(str(code),name,a) if eligible else -1
                charge.append((code,ix))
            self.numeric=np.full(max((k for k,_ in charge),default=0)+2,-1,np.int32)
            for k,v in charge: self.numeric[k]=v
        elif source=="procedures":
            self.descriptions={r["icd_version"]+"|"+r["icd_code"]:r["long_title"] for r in rows(root,"hosp/d_icd_procedures")}
        elif source=="hcpcs":
            self.descriptions={r["code"]:r["long_description"] or r["short_description"] for r in rows(root,"hosp/d_hcpcs")}

    def add(self,code,label,action):
        ix=len(self.entries)
        if ix>=RAW_WIDTH: raise ValueError("Source test code exceeds packing width")
        self.entries.append((code,label,self.actions[action] if action else -1))
        return ix

    def dynamic(self,value):
        if value in self.indices: return self.indices[value]
        a,eligible,label=None,False,value
        if self.source=="micro":
            _,label=value.split("|",1)
            eligible=bool(label.strip() or value.split("|",1)[0].strip())
            s=normalize(label)
            native=match(s,MICRO)
            if "cytogenet" in s: native="Cytogenetics"
            if "potassium hydroxide" in s: native="Mycology"
            if re.search(r"rubella|rubeola|varicella|\bhbv\b|\bhcv\b|epstein barr",s): native="Virology"
            if native: a="Laboratory/"+native
        elif self.source=="poe":
            typ,sub=value.split("|",1)
            label=typ+" "+(sub or "unspecified")
            a=POE.get((typ,sub))
            specific={
                ("Lab","Blood Gases/Whole Blood"):"Laboratory/Blood gases",("Lab","CSF"):"Laboratory/CSF and other body fluids",
                ("Lab","Drug Monitoring"):"Laboratory/Toxicology and drug monitoring", ("Lab","Urine"):"Laboratory/Urine studies",
                ("Cardiology","Cardiac Cath"):"Diagnostic procedures/Invasive hemodynamics",
                ("Cardiology","Echo - TEE (Transesophageal)"):"Imaging/Echocardiography",
                ("Neurology","EMG"):"Physiologic/Neurophysiology",("Neurology","Evoked Potential"):"Physiologic/Neurophysiology",
                ("Neurology","TCD"):"Imaging/Doppler and vascular ultrasonography",
                ("Critical Care","Cardiac monitoring"):"Physiologic/Cardiovascular monitoring",
                ("Critical Care","Intra-cranial monitoring"):"Physiologic/Bedside physiologic monitoring"}
            a=specific.get((typ,sub),a)
            s=normalize(sub)
            if s=="vitals monitoring": a="Physical examination/vital signs"
            if s=="hemodynamic monitoring": a="Physiologic/Cardiovascular monitoring"
            if s=="fetal monitoring": a="Physiologic/Bedside physiologic monitoring"
            eligible=bool(a or typ.lower() in {"lab","laboratory","radiology","microbiology"} and not s.startswith(("interventional","cross sectional interventional")))
        elif self.source=="omr":
            s=normalize(value)
            eligible=True
            if "blood pressure" in s: a="Physical examination/vital signs"
            if s=="egfr": a="Laboratory/Renal chemistry"
        elif self.source=="procedures":
            label=self.descriptions.get(value,"")
            a,eligible=diagnostic(label)
        elif self.source=="hcpcs":
            code,short=value.split("|",1)
            label=self.descriptions.get(code,short) or short
            a,eligible=diagnostic(label)
        index=self.add(value,label,a) if eligible else -1
        self.indices[value]=index
        return index

    def lookup(self,cols):
        if self.numeric is not None:
            arr=integers(cols["itemid"])
            return self.numeric[np.where((arr>=0)&(arr<len(self.numeric)),arr,-1)]
        names={"poe":["order_type","order_subtype"],"micro":["test_itemid","test_name"],"hcpcs":["hcpcs_cd","short_description"],
               "procedures":["icd_version","icd_code"],"omr":["result_name"]}[self.source]
        args=[pc.fill_null(cols[n].cast(pa.string()),"") for n in names]
        values=args[0] if len(args)==1 else pc.binary_join_element_wise(*args,"|")
        e=pc.dictionary_encode(values)
        indices=np.array([self.dynamic(x) for x in e.dictionary.to_pylist()]+[-1],np.int32)
        return indices[integers(e.indices)]


def append_buckets(packed,scale,temp,name):
    packed=np.unique(packed)
    bins=(packed//scale)%PARTS
    for part in np.unique(bins):
        with (temp/f"{name}-{part}.bin").open("ab") as f:
            packed[bins==part].tofile(f)


def scan(root,out,source):
    dest=out/source
    if (dest/"counts.json").exists(): return
    out.mkdir(parents=True,exist_ok=True)
    table,fields=SPECS[source]
    fields=fields.split()
    types={n:type_for(n) for n in fields}
    for n in fields:
        if n=="test_itemid": types[n]=pa.int32()
        if source=="micro" and n.endswith("date"): types[n]=pa.timestamp("s")
        if source=="icu_procedures" and n.endswith("time"): types[n]=pa.timestamp("us")
    vocab=Vocabulary(root,source)
    size=np.zeros(len(vocab.actions),np.int64)
    rawfreq=np.zeros(RAW_WIDTH,np.int64)
    counts=dict(source=source,table=table,rows=0,raw_dated_rows=0,mapped_rows_with_date=0,raw_code_days=0,unique_encounter_day_category_roles=0)
    with TemporaryDirectory(dir=out,prefix="scan-"+source) as work:
        temp=Path(work)
        ready=temp/"ready"
        ready.mkdir()
        (ready/"raw").mkdir()
        reader=ac.open_csv(root/(table+".csv.gz"),read_options=ac.ReadOptions(block_size=12<<20),
                parse_options=ac.ParseOptions(newlines_in_values=True),convert_options=ac.ConvertOptions(include_columns=fields,column_types=types))
        for batch in reader:
            cols=dict(zip(batch.schema.names,batch.columns))
            counts["rows"]+=batch.num_rows
            subject=integers(cols["subject_id"])
            admission=integers(cols["hadm_id"]) if "hadm_id" in cols else np.full(len(subject),-1)
            entity=np.where(admission>0,admission,-subject)
            event=day_column(cols[next(n for n in ("ordertime","starttime","charttime","chartdate") if n in cols)])
            if source=="micro": event=np.where(event>=0,event,day_column(cols["chartdate"]))
            ix=vocab.lookup(cols)
            good=(ix>=0)&(subject>0)&(event>=0)&(event<DAYS)
            if source=="poe":
                good &= pc.equal(cols["transaction_type"],"New").fill_null(False).to_numpy(zero_copy_only=False)
            if source in {"exam","omr","icu_output","icu_datetime"}:
                value=cols["result_value"] if source=="omr" else cols["value"]
                good &= (integers(pc.utf8_length(value),0)>0)
                good &= ~pc.match_substring_regex(value,r"(?i)^\s*(?:not (?:assessed|done|performed|applicable|available)|unable to assess|deferred|refused|n/a)\s*$").fill_null(False).to_numpy(zero_copy_only=False)
            if source=="icu_procedures":
                good &= ~pc.match_substring_regex(cols["statusdescription"],"(?i)rewritten|cancel|not given|planned").fill_null(False).to_numpy(zero_copy_only=False)
            if not good.any(): continue
            counts["raw_dated_rows"]+=int(good.sum())
            rawfreq[:len(vocab.entries)]+=np.bincount(ix[good],minlength=len(vocab.entries))
            append_buckets((entity[good]*DAYS+event[good])*RAW_WIDTH+ix[good],RAW_WIDTH*DAYS,temp,"raw")
            category=np.array([x[2] for x in vocab.entries]+[-1],dtype=np.int16)[ix]
            good &= category>=0
            counts["mapped_rows_with_date"]+=int(good.sum())
            if not good.any(): continue
            size+=np.bincount(category[good],minlength=len(size))
            role=ORDERED if source=="poe" else PERFORMED
            arr=[key(entity[good],event[good],category[good].astype(np.int64),role)]
            if "storetime" in cols or source=="omr":
                posted=day_column(cols["storetime"]) if "storetime" in cols else event
                if "storedate" in cols: posted=np.where(posted>=0,posted,day_column(cols["storedate"]))
                visible=good & (posted>=0) & (posted<DAYS)
                if "value" in cols: visible &= integers(pc.utf8_length(cols["value"]),0)>0
                posted=np.maximum(event,posted)
                arr.append(key(entity[visible],posted[visible],category[visible].astype(np.int64),POSTED))
                if source=="labs":
                    abnormal=visible & pc.equal(cols["flag"],"abnormal").fill_null(False).to_numpy(zero_copy_only=False)
                    arr.append(key(entity[abnormal],posted[abnormal],category[abnormal].astype(np.int64),FLAGGED))
            append_buckets(np.concatenate(arr),4*ACTIONS*DAYS,temp,"mapped")
        for name,sub,total in (("raw",ready/"raw","raw_code_days"),("mapped",ready,"unique_encounter_day_category_roles")):
            for part in range(PARTS):
                path=temp/f"{name}-{part}.bin"
                unique=np.unique(np.fromfile(path,np.int64)) if path.is_file() else np.empty(0,np.int64)
                counts[total]+=len(unique)
                np.save(sub/f"{part}.npy",unique,allow_pickle=False)
        counts["rows_by_category"]={a:int(size[i]) for a,i in vocab.actions.items() if size[i]}
        counts["raw_codes_observed"]=int((rawfreq>0).sum())
        with (ready/"vocabulary.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            w.writerow(("raw_index","source_code","label","native_index","dated_rows"))
            w.writerows((*((i,)+entry),int(rawfreq[i])) for i,entry in enumerate(vocab.entries))
        (ready/"counts.json").write_text(json.dumps(counts,indent=2),encoding="utf-8")
        ready.rename(dest)
    print(source,counts["rows"],"rows,",counts["raw_code_days"],"distinct test/exam-code days,",counts["raw_codes_observed"],"observed codes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--sources",nargs="+",choices=SPECS,default=list(SPECS))
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda s:scan(args.root,args.out,s),args.sources))
