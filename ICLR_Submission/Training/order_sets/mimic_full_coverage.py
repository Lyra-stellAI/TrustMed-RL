"""Count every raw test/exam code by strictly prior context for exact grouped pretraining."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from mimic_full_events import OUTPATIENT, RAW_WIDTH, SPECS, rows
from mimic_pretrain_corpus import DAYS, PARTS
from mimic_pretrain_states import build, checked_rows, metadata


def demographics(patients, subject, days):
    demo=checked_rows(patients,subject)
    year=days.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int32)+1970
    return np.digitize(demo[:,2]+year-demo[:,1],[18,35,50,65,80])*2+demo[:,3]


def include_rare(root, actions, admissions, subj, hadm, scope, bits):
    audit=json.loads((root/"rare_studies.json").read_bytes())
    extra=sorted(set(r[0] for r in audit["evidence"])-set(hadm.tolist()))
    if extra:
        added=np.asarray(extra,dtype=np.int32)
        hadm=np.concatenate((hadm,added))
        subj=np.concatenate((subj,checked_rows(admissions,added)[:,1]))
        scope=np.concatenate((scope,np.zeros(len(extra),dtype=scope.dtype)))
        bits=np.concatenate((bits,np.zeros((len(extra),2),np.uint64)))
    index={int(k):i for i,k in enumerate(hadm)}
    new=0
    for admission,_,category,_,_ in audit["evidence"]:
        i,j=index[admission],actions.index(category)
        b=np.uint64(1)<<np.uint64(j%64)
        if not bits[i,j//64]&b:
            new+=1
        bits[i,j//64]|=b
        scope[i]|=2 if category.startswith("Physical examination/") else 1
    return subj,hadm,scope,bits,{"spans":audit["verified_spans"],"new_admission_categories":new,"new_admissions":len(extra)}


def count_codes(root):
    out=root/"auxiliary"
    if (out/"manifest.json").exists():
        return
    patients,admissions,icu=metadata(root/"release")
    seen=np.zeros(len(patients),bool)
    source_reports={}
    with TemporaryDirectory(dir=root) as tmp:
        ready=Path(tmp)/"ready"
        ready.mkdir()
        for source in SPECS:
            base=root/"events"/source
            check=json.loads((base/"counts.json").read_bytes())
            with (base/"vocabulary.csv").open(encoding="utf8",newline="") as f:
                vocab=list(csv.DictReader(f))
            width=len(vocab)
            counts=np.zeros((108,width),np.int64)
            exposure=np.zeros(108,np.int64)
            for i in range(PARTS):
                packed=np.load(base/"raw"/f"{i}.npy",mmap_mode="r")
                if not len(packed):
                    continue
                days,inv=np.unique(packed//RAW_WIDTH,return_inverse=True)
                entity,date=days//DAYS,days%DAYS
                linked=entity>0
                subject=-entity
                subject[linked]=checked_rows(admissions,entity[linked])[:,1]
                seen[np.searchsorted(patients[:,0],subject)]=True
                demo=demographics(patients,subject,date)
                starts=np.flatnonzero(np.r_[True,entity[1:]!=entity[:-1]])
                prior=(np.arange(len(days))-np.repeat(starts,np.diff(np.r_[starts,len(days)]))).clip(0,2)
                # A transfer later on the target day is unavailable at the prediction cutoff.
                setting=linked.astype(np.int32)+np.isin(days-1,icu).astype(np.int32)
                ctx=(demo*3+setting)*3+prior
                exposure+=np.bincount(ctx,minlength=108)
                offsets=ctx[inv]*width+packed%RAW_WIDTH
                counts+=np.bincount(offsets,minlength=108*width).reshape(108,width)
            active=np.flatnonzero(counts.sum(0))
            assert len(active)==check["raw_codes_observed"] and counts.sum()==check["raw_code_days"]
            if np.any(counts>exposure[:,None]):
                raise ValueError("Duplicate raw code within a decision day")
            np.savez(ready/(source+".npz"),positive=counts[:,active],opportunities=exposure[:,None],raw_index=active)
            labels=[vocab[j]["label"] or vocab[j]["source_code"] for j in active]
            (ready/(source+".json")).write_text(json.dumps(labels),encoding="utf8")
            source_reports[source]={"codes":len(active),"code_days":int(counts.sum()),"source_days":int(exposure.sum()),
                                    "raw_rows":check["raw_dated_rows"],"rows_scanned":check["rows"]}
            print("Counted",source,source_reports[source],flush=True)

        notes=json.loads((root/"notes_verified/summary.json").read_bytes())
        actions=notes["actions"]
        with np.load(root/"notes_verified/targets.npz") as f:
            subj,hadm,scope,bits=(f[k] for k in ("subject","hadm","scope","target"))
        subj,hadm,scope,bits,rare=include_rare(root,actions,admissions,subj,hadm,scope,bits)
        if not np.array_equal(checked_rows(admissions,hadm)[:,1],subj):
            raise ValueError("Note and release identifiers disagree")
        structured_patients=int(seen.sum())
        seen[np.searchsorted(patients[:,0],subj)]=True
        admit_date={int(r["hadm_id"]):np.datetime64(r["admittime"][:10],"D").astype(int) for r in rows(root/"release","hosp/admissions")}
        demo=demographics(patients,subj,np.array([admit_date[int(k)] for k in hadm]))
        ctx=(demo*3+1)*3  # Admission context, no within-stay results or discharge text.
        category=np.arange(len(actions))
        y=(bits[:,category//64]>>(category%64).astype(np.uint64))&1
        exam=np.array([a.startswith("Physical examination/") for a in actions])
        available=((scope[:,None] & np.where(exam,2,1))!=0)
        if np.any(y & ~available): raise ValueError("Note labels outside an available section")
        pos=np.zeros((108,len(actions)),np.int64)
        opp=np.zeros_like(pos)
        for group in np.unique(ctx):
            ix=ctx==group
            pos[group]=y[ix].sum(0)
            opp[group]=available[ix].sum(0)
        active=np.flatnonzero(pos.sum(0))
        np.savez(ready/"notes.npz",positive=pos[:,active],opportunities=opp[:,active],raw_index=active)
        (ready/"notes.json").write_text(json.dumps([actions[i] for i in active]),encoding="utf8")
        source_reports["notes"]={"codes":len(active),"admissions":len(hadm),"positive_category_admissions":int(pos.sum()),"rare_audit":rare,
                                "positive_admissions_by_category":dict(zip(actions,pos.sum(0).tolist()))}
        manifest={"sources":source_reports,"structured_raw_patients":structured_patients,"raw_or_note_patients":int(seen.sum()),
                  "release_patients":len(patients),"release_admissions":len(admissions)}
        (ready/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        ready.rename(out)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--step",choices=("counts","states","both"),default="both")
    args=p.parse_args()
    if args.step in {"counts","both"}:
        count_codes(args.root)
    if args.step in {"states","both"}:
        build(args.root/"release",args.root/"events",args.root/"states",SPECS,OUTPATIENT)
