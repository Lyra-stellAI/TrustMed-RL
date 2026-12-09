"""Use the pinned terminology snapshots; never manufacture terminology codes."""
import re, json, unicodedata
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
V1=ROOT/'artifacts/test_name_standardization_14995_20261123'
V2=ROOT/'artifacts/test_name_standardization_14995_v2_20261123'
SCT='http://snomed.info/sct'
LOINC='http://loinc.org'
NCIT='http://ncicb.nci.nih.gov/xml/owl/EVS/Thesaurus.owl'
MESH='http://id.nlm.nih.gov/mesh'
LOINC_EXAMPLES={
 'hemoglobin':['718-7'],'hematocrit':['4544-3'],'wbc':['26464-8','6690-2'],'platelet':['777-3'],'mcv':['787-2'],
 'cbc_diff':['57021-8'],'cbc_no_diff':['58410-2'],'sodium':['2951-2'],'potassium':['2823-3'],'chloride':['2075-0'],
 'bicarbonate':['2028-9'],'creatinine':['2160-0'],'glucose':['2345-7'],'bun':['3094-0'],'calcium_total':['17861-6'],
 'alt':['1742-6'],'ast':['1920-8'],'alp':['6768-6'],'albumin':['1751-7'],'protein_total':['2885-2'],
 'bilirubin_total':['1975-2'],'ldh':['2532-0'],'esr':['4537-7'],'crp':['1988-5'],'hs_crp':['30522-7'],
 'hba1c':['4548-4'],'tsh':['3016-3'],'ck_total':['2157-6'],'ck_mb':['13969-1','32673-6'],
 'troponin_i':['10839-9'],'troponin_t':['6598-7'],'pt':['5902-2'],'inr':['6301-6'],'aptt':['14979-9'],
 'ferritin':['2276-4'],'transferrin':['3034-6'],'hiv_ab':['48345-3','7917-8'],
}

def norm(s):
    s=unicodedata.normalize('NFKC',s or '').casefold()
    for a,b in [('α',' alpha '),('β',' beta '),('γ',' gamma '),('κ',' kappa '),('λ',' lambda '),('µ',' micro '),('μ',' micro ')]:s=s.replace(a,b)
    s=re.sub(r'\((procedure|observable entity|regime/therapy)\)$','',s)
    s=s.replace('haem','hem').replace('oesoph','esoph').replace('oestrogen','estrogen').replace('foetal','fetal')
    s=s.replace('tumour','tumor').replace('leucocyt','leukocyt').replace('immunohistochemical','immunohistochemistry')
    return re.sub(r'[^a-z0-9]+',' ',s).strip()

def lab_norm(s):
    s=norm(s)
    s=re.sub(r'\b(initial|repeat|repeated|serial|follow up|baseline|preoperative|postoperative|admission)\b',' ',s)
    s=re.sub(r'\b(levels?|concentration|measurement|measurements|estimation|determination|testing|test|tests|assay|analysis)\b',' ',s)
    s=re.sub(r'\b(antibodies)\b','antibody',s)
    return re.sub(r'\s+',' ',s).strip()

class Terminology:
    def __init__(self):
        self.refs={};self.index=defaultdict(list);self.labindex=defaultdict(list)
        wanted={c for codes in LOINC_EXAMPLES.values() for c in codes}
        for line in open(V1/'loinc_reference.jsonl',encoding='utf-8'):
            r=json.loads(line)
            if r['code'] in wanted and r.get('active',True):
                self.refs[(LOINC,r['code'])]={k:r.get(k,'') for k in ['system','code','display','version']}
                self.refs[(LOINC,r['code'])]['semantic_kind']='result_or_panel_term_orderability_not_in_snapshot'
        for path in [V1/'snomed_reference.jsonl',V2/'ncit_reference.jsonl',V2/'mesh_reference.jsonl']:
            for line in open(path,encoding='utf-8'):
                r=json.loads(line);system=r['system']
                if not r.get('active',True):continue
                tags=' '.join(r.get('designations',[]))
                if system==NCIT:
                    if re.search('retired|obsolete|pending|provisional|header',r.get('status',''),re.I):continue
                    if not set(r.get('semantic_types',[])) & {'Laboratory Procedure','Diagnostic Procedure'}:continue
                    kind='test_procedure'
                elif system==SCT:
                    kind='observable' if '(observable entity)' in tags else 'test_procedure'
                else:
                    if not r.get('diagnostic_or_investigative'):continue
                    kind='broad_descriptor'
                ref={k:r.get(k,'') for k in ['system','code','display','version']};ref['semantic_kind']=kind
                self.refs[(system,r['code'])]=ref
                # MeSH entry terms are related terms, not guaranteed exact synonyms.
                names=[r['display']]+(r.get('designations',[]) if system!=MESH else [])
                for n in set(names):
                    k=norm(n)
                    if k and ref not in self.index[k]:self.index[k].append(ref)
                    if system!=MESH:
                        k=lab_norm(n)
                        if len(k)>2 and ref not in self.labindex[k]:self.labindex[k].append(ref)

    def get(self,system,code):return self.refs.get((system,code))

    def find(self,names,lab=False):
        found=[]
        for n in names:
            for r in (self.labindex.get(lab_norm(n),[]) if lab else self.index.get(norm(n),[])):
                if r not in found:found.append(r)
        found.sort(key=lambda r:(r['semantic_kind']!='test_procedure',r['system']!=SCT,r['system']!=NCIT,r['code']))
        return [{**r,'relationship':'concept_anchor_not_exact_order_code'} for r in found[:4]]

    def source_exact(self,raw,lab=False):
        index=self.labindex if lab else self.index
        k=lab_norm(raw) if lab else norm(raw)
        if len(k)<3:return None
        refs=index.get(k,[])
        # Prefer actual procedures, require a unique preferred concept per system.
        for system in [SCT,NCIT]:
            rr=[r for r in refs if r['system']==system and r['semantic_kind']=='test_procedure']
            unique={r['code']:r for r in rr}
            if len(unique)==1:return next(iter(unique.values()))
        return None

    def reference(self,system,code,relationship='broader_concept_anchor'):
        ref=self.get(system,code)
        return [{**ref,'relationship':relationship}] if ref else []

    def loinc_examples(self,key):
        return [dict(self.refs[(LOINC,c)],relationship='example_LOINC_result_or_panel_code_NOT_assigned_to_source') for c in LOINC_EXAMPLES.get(key,[]) if (LOINC,c) in self.refs]
