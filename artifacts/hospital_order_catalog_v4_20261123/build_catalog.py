"""Build a parameterized hospital-order research catalog from every source mention.

No source report is edited. These are reported-test labels, not documented orders
or judgments that a test was indicated. Run with Python from any directory.
"""
from __future__ import annotations
import csv, hashlib, json, re, sys
from collections import Counter,defaultdict
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from order_specs import LAB,EXAMS,STAINS,IHC_MARKERS,PUBLIC_SOURCES
from extended_specs import PATHOGENS
from terminology import Terminology,norm,lab_norm,SCT,NCIT,MESH,LOINC,ROOT,V1,V2
from source_rules import parameters,regions,ANATOMY_DICT,IMAGING_MODALITIES

OUT=Path(__file__).resolve().parent
V3=ROOT/'artifacts/test_name_standardization_14995_v3_20261123'
SOURCE=ROOT/'OSCE_Output/run15k/gpt-5.6-terra/profiles.parquet'
ORDER_ROLES={'order','panel','pathology_add_on'}
REGISTRY={};TERM=None

def digest(x,n=16):return hashlib.sha256(x.encode()).hexdigest()[:n]
def j(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))
def write_json(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write_jsonl(path,rows):
    with open(path,'w',encoding='utf-8',newline='') as f:
        for r in rows:f.write(j(r)+'\n')
def write_csv(path,rows,fields=None):
    rows=list(rows)
    if fields is None:fields=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore');w.writeheader()
        for r in rows:w.writerow({k:j(v) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def slug(s):return re.sub(r'[^a-z0-9]+','_',norm(s)).strip('_')

def register(key,name,l1,l2,role='order',required=(),references=(),tier='structured_rule',fixed=None,parents=()):
    oid='TMORD.'+digest(key)
    record=dict(L1_id='L1.'+slug(l1),L1=l1,L2_id='L2.'+slug(l1)+'.'+slug(l2),L2=l2,L3_id=oid,L3_name=name,
        concept_key=key,action_role=role,catalog_tier=tier,required_parameters=sorted(set(required)),fixed_parameters=fixed or {},
        parent_concept_keys=list(parents),references=list(references),exact_order_code='',exact_loinc_assay_code='',
        local_formulary_approved=False,clinically_adjudicated=False,
        selector_candidate=role in ORDER_ROLES and tier=='structured_rule',
        code_assignment_status='local research order intent; external codes are concept anchors')
    if oid in REGISTRY:
        old=REGISTRY[oid]
        assert (old['L3_name'],old['L1'],old['L2'],old['action_role'])==(name,l1,l2,role),(key,name,old)
    else:REGISTRY[oid]=record
    return oid

def lab_register(s,specimen=None):
    fixed={};name=s['name'];key='lab.'+s['key'];required=list(s['required'])
    # Fluid-specific chemistry is a separate clinical order intent. Serum vs plasma
    # remains a required/observed specimen parameter, never a defaulted LOINC axis.
    if specimen and specimen not in ['Blood','Whole blood','Serum','Plasma'] and s['key'] not in SPECIMEN_INTRINSIC:
        name+=' — '+specimen;key+='.'+slug(specimen);fixed['specimen']=specimen
        required=[p for p in required if p!='specimen']
    refs=TERM.find([s['name']]+s['aliases'],lab=True)
    if not specimen or specimen in ['Blood','Whole blood','Serum','Plasma']:refs+=TERM.loinc_examples(s['key'])
    return register(key,name,s['L1'],s['L2'],s['role'],required,refs,parents=['lab.'+p for p in s['parent_keys']],fixed=fixed)

SPECIMEN_INTRINSIC={'urinalysis','urine_microscopy','urine_protein','urine_pcr','urine_acr','upep','spep','csf_analysis','body_fluid_count','oligoclonal','stool_ova_parasites','fobt','fit','blood_smear','cbc','cbc_diff','cbc_no_diff','bacterial_culture','fungal_culture','mycobacterial_culture','afb_smear','gram_stain'}
SPECIMEN_INTRINSIC|={'csf_protein','csf_glucose','csf_culture','urine_culture','urine_dipstick','urine_drug_screen','blood_culture','sputum_culture'}
LAB_BY_KEY={s['key']:s for s in LAB}
LAB_ALIASES=defaultdict(set)
for s in LAB:
    for a in [s['name']]+s['aliases']:
        LAB_ALIASES[norm(a)].add(s['key'])
        LAB_ALIASES[lab_norm(a)].add(s['key'])

# Lab structural synonyms whose meaning is independent of case diagnosis.
LAB_EXTRA={
 'blood count':'cbc','hemogram complete':'cbc','complete blood picture':'cbc',
 'white cell':'wbc','white blood cells':'wbc','white blood cell counts':'wbc','leukocytes count':'wbc',
 'platelet counts':'platelet','platelets count':'platelet',
 'rbc indices':'cbc_indices','red cell indices':'cbc_indices',
 'renal function':'renal_panel','kidney function':'renal_panel','liver function':'hepatic_panel',
 'thyroid function':'thyroid_panel','liver enzymes':'liver_enzymes','hepatic enzymes':'liver_enzymes',
 'inflammatory markers':'inflammation_panel','inflammation markers':'inflammation_panel',
 'vitamin d':'vitamin_d','cholesterol':'cholesterol','blood gas':'blood_gas',
 'arterial blood gas':'abg','arterial blood gases':'abg','abg':'abg','venous blood gas':'vbg',
 'coagulation function':'coag_panel','coagulation study':'coag_panel','coagulation studies':'coag_panel',
 'iron profile':'iron_panel','iron studies':'iron_panel','iron panel':'iron_panel',
 'blood smear':'blood_smear','blood film review':'blood_smear','peripheral smear examination':'blood_smear',
 'immunohistochemistry':'ihc_unspecified',
}

def add_lab(key,name,l2,aliases=(),role='order',required=('specimen',),parents=()):
    if key in LAB_BY_KEY:return
    s=dict(key=key,name=name,L1='Laboratory',L2=l2,aliases=list(aliases),role=role,required=list(required),parent_keys=list(parents))
    LAB_BY_KEY[key]=s
    for a in [name]+list(aliases):LAB_ALIASES[norm(a)].add(key);LAB_ALIASES[lab_norm(a)].add(key)

for key,name,l2,req in [
 ('cbc_indices','Red-cell indices','Hematology',()),
 ('liver_enzymes','Liver enzymes — analytes unspecified','Liver and protein chemistry',('analytes',)),
 ('inflammation_panel','Inflammation tests — analytes unspecified','Inflammation and infection markers',('analytes',)),
 ('vitamin_d','Vitamin D — metabolite unspecified','Nutrition and trace elements',('metabolite','specimen')),
 ('cholesterol','Cholesterol — fraction unspecified','Lipids',('fraction','specimen')),
 ('blood_gas','Blood-gas analysis — arterial or venous unspecified','Blood gases',('specimen','panel_definition')),
 ('iron_panel','Iron studies — composition unspecified','Nutrition and trace elements',('panel_definition',))]:
    add_lab(key,name,l2,role='result_component' if key=='cbc_indices' else 'partial_order',required=req,parents=('cbc_no_diff','cbc_diff') if key=='cbc_indices' else ())
add_lab('abg','Arterial blood-gas analysis','Blood gases',('ABG','Arterial blood gas','Arterial blood gas analysis'),required=('panel_definition',))
add_lab('vbg','Venous blood-gas analysis','Blood gases',('VBG','Venous blood gas','Venous blood gas analysis'),required=('panel_definition',))
for a,k in LAB_EXTRA.items():
    if k in LAB_BY_KEY:LAB_ALIASES[norm(a)].add(k);LAB_ALIASES[lab_norm(a)].add(k)

def action(oid,params,rule,matched='',extra_required=(),review=False):
    s=REGISTRY[oid];pp=dict(s['fixed_parameters']);pp.update(params)
    required=sorted(set(s['required_parameters'])|set(extra_required))
    missing=[p for p in required if p not in pp or pp[p] in ['',None,'unknown']]
    return dict(L3_id=oid,L3_name=s['L3_name'],L1=s['L1'],L2=s['L2'],action_role=s['action_role'],
        parameters=pp,missing_parameters=missing,mapping_rule=rule,matched_text=matched,
        mapping_requires_review=review or s['catalog_tier']!='structured_rule',
        intent_label_eligible=s['selector_candidate'] and not review,
        order_instance_complete=not missing and s['selector_candidate'] and not review,
        clinical_order_verified=False)

def dedupe(actions):
    seen=set();out=[]
    for a in actions:
        k=(a['L3_id'],j(a['parameters']))
        if k not in seen:out.append(a);seen.add(k)
    return out

def tidy_lab(s):
    t=norm(s)
    # Remove abbreviation parentheses only when they duplicate a full alias.
    t=re.sub(r'\b(on admission|at admission|at presentation|on presentation|at baseline)\b',' ',t)
    t=re.sub(r'\b(patient|case|subject)\s*\d+\b',' ',t)
    t=re.sub(r'\b(serum levels of|plasma levels of|blood levels of|level of|levels of)\b',' ',t)
    t=re.sub(r'\b(laboratory|biochemical) (measurement|test|analysis) of\b',' ',t)
    t=re.sub(r'\b(serum|plasma)\b',' ',t) if 'protein electrophoresis' not in t else t
    t=re.sub(r'\b(24 hour|24 h|spot|fasting|random|morning)\b',' ',t)
    t=re.sub(r'\b(on room air|on ambient air|on oxygen|at rest)\b',' ',t)
    t=re.sub(r'\s+',' ',t).strip()
    return t

def local_lab_core(s):
    t=lab_norm(tidy_lab(s))
    # This normalization is only for curated assay aliases. Specimen is retained
    # independently and creates a fluid-specific intent where appropriate.
    t=re.sub(r'^(?:peripheral blood|whole blood|blood|urinary|urine|cerebrospinal fluid|csf|sputum|stool|fecal|pleural fluid|ascitic fluid|synovial fluid|saliva|salivary)\s+','',t)
    t=re.sub(r'\s+(?:in|of) (?:serum|plasma|blood|urine|csf)$','',t)
    return t.strip()

def direct_lab_keys(text):
    candidates=[norm(text),tidy_lab(text),lab_norm(text),lab_norm(tidy_lab(text)),local_lab_core(text)]
    # Retain a fully specified name over the version stripped of specimen words.
    for t in candidates:
        if len(t)<2:continue
        ks=LAB_ALIASES.get(t,set())
        if len(ks)==1:return list(ks)
        if ks:
            # Collisions after specimen stripping are not an invitation to guess.
            full=[k for k in ks if norm(text) in {norm(a) for a in LAB_BY_KEY[k]['aliases']}]
            if len(full)==1:return full
    # "Hemoglobin (Hb)" duplicates a concept; the abbreviation is not a new test.
    for m in re.finditer(r'\(([^()]+)\)',text):
        left=re.sub(r'\([^()]*\)','',text).strip();lk=direct_lab_keys_no_parens(left);rk=direct_lab_keys_no_parens(m.group(1))
        if lk and lk==rk:return lk
    return []

def direct_lab_keys_no_parens(text):
    for t in [norm(text),tidy_lab(text),lab_norm(text),lab_norm(tidy_lab(text)),local_lab_core(text)]:
        if len(t)<2:continue
        ks=LAB_ALIASES.get(t,set())
        if len(ks)==1:return list(ks)
    return []

def curated_lab(row,text=None):
    text=row['raw_test_name'] if text is None else text
    keys=direct_lab_keys(text)
    if not keys:return []
    pp=parameters(row,text)
    if re.search(r'\b(room air|ambient air)\b',norm(text)):pp['inspired_oxygen']='room air'
    out=[]
    for k in keys:
        s=LAB_BY_KEY[k]
        # Cellular urine/CSF observations are not blood-count orders.
        if k in ['wbc','rbc_count','hemoglobin'] and pp.get('specimen') in ['Urine','CSF','Pleural fluid','Ascitic / peritoneal fluid']:
            oid=register('component.'+k+'.'+slug(pp['specimen']),s['name']+' — '+pp['specimen'],'Laboratory','Urine studies' if pp['specimen']=='Urine' else 'CSF and other body fluids','result_component',(),TERM.find([s['name']],lab=True),parents=('lab.urinalysis',) if pp['specimen']=='Urine' else ('lab.body_fluid_count',))
            out.append(action(oid,pp,'fluid_result_component',text));continue
        if k=='abg':pp['specimen']='Arterial blood'
        if k=='vbg':pp['specimen']='Venous blood'
        if k in ['cbc','cbc_diff','cbc_no_diff']:pp['specimen']='Whole blood' # defining specimen of this panel
        if k in ['cbc_diff','cbc_no_diff']:pp['differential']='included' if k=='cbc_diff' else 'not included'
        if k in ['urine_microscopy','urine_protein','urine_pcr','urine_acr','urinalysis','upep']:pp['specimen']='Urine'
        if k=='spep':pp['specimen']='Serum'
        if k in ['csf_protein','csf_glucose','csf_culture']:pp['specimen']='CSF'
        if k=='urine_culture' or k=='urine_dipstick' or k=='urine_drug_screen':pp['specimen']='Urine'
        if k=='blood_culture':pp['specimen']='Blood'
        if k=='sputum_culture' and 'sputum' in norm(text):pp['specimen']='Sputum'
        if k in ['csf_analysis','oligoclonal'] and re.search(r'\b(csf|cerebrospinal)',norm(text)):pp['specimen']='CSF'
        if k in ['stool_ova_parasites','fobt','fit']:pp['specimen']='Stool'
        oid=lab_register(s,pp.get('specimen'))
        aa=action(oid,pp,'curated_lab_alias',text)
        if k in ['hematocrit','wbc','rbc_count','platelet','cbc','cbc_diff','cbc_no_diff'] and parameters(row,text).get('specimen') in ['Serum','Plasma']:
            aa['mapping_requires_review']=True;aa['intent_label_eligible']=False;aa['order_instance_complete']=False
            aa['source_conflict']='Reported cellular-count specimen is serum/plasma; confirm the original source.'
        out.append(aa)
    return out

def infectious_test(row):
    raw=row['raw_test_name'];t=norm(raw);pp=parameters(row)
    found=[x for x in PATHOGENS if re.search(x[2],t)]
    if not found:return []
    # A multi-organism screen does not assert every type of assay for each target.
    if len(found)>1 and not re.search(r'\b(serolog|antibod|antigen|pcr|rna|dna|culture|screen|test|panel)',t):return []
    if any(x in t for x in ['immunohistochemistry','immunostain']):return []
    if re.search(r'\b(nucleic|pcr|rna|dna|viral load|naat)\b',t):
        subtype='RNA' if re.search(r'\brna\b',t) else 'DNA' if re.search(r'\bdna\b',t) else 'nucleic acid'
        method=subtype+' testing';role='order';req=['specimen','method','qualitative_or_quantitative']
        if subtype=='nucleic acid':req.append('nucleic_acid_target')
    elif re.search(r'\b(antibod\w*|igg|igm|iga|anti)\b',t):
        isotypes=re.findall(r'\b(igg|igm|iga)\b',t)
        method=('/'.join(sorted(set(x.upper().replace('IG','Ig') for x in isotypes)))+' ' if isotypes else '')+'antibody testing'
        role='order';req=['specimen','method']+([] if isotypes else ['antibody_isotype'])
    elif re.search(r'\bantigen\b',t):method='antigen testing';role='order';req=['specimen','antigen_target']
    elif re.search(r'\bcultur',t):method='culture';role='order';req=['specimen']
    elif re.search(r'\bserolog',t):method='serology — marker unspecified';role='partial_order';req=['antibody_or_antigen_marker','specimen']
    elif re.search(r'\b(test|testing|screen|screening|assay)\b',t):method='testing — assay unspecified';role='partial_order';req=['assay','specimen']
    else:return []
    # Preserve screening/confirmation and subtype detail without assuming it.
    if 'western blot' in t:pp['method']='Western blot'
    if 'confirm' in t:pp['purpose']='confirmation'
    out=[]
    for key,name,pattern,l2 in found:
        target=next(re.finditer(pattern,t)).group(0)
        # Specific epitope names must remain visible; never map HBsAg to generic
        # HBV serology or EBV nuclear antibody to an undifferentiated EBV IgG.
        marker=re.search(r'\b(surface|core|nuclear|capsid|early|envelope|e antigen|p24|hbeag|hbsag|hbv dna|ebna|vca)\b',t)
        markertext=marker.group(0) if marker else ''
        title=name+(' '+markertext if markertext else '')+' '+method
        oid=register('infection.'+key+'.'+slug(markertext)+'.'+slug(method),title,'Laboratory',l2,role,req,TERM.find([title],lab=True))
        out.append(action(oid,dict(pp),'explicit_pathogen_and_assay_class',raw))
    return out

def laboratory_cytology(row):
    t=norm(row['raw_test_name'])
    if row['L1']!='Laboratory' or not re.search(r'\b(cytolog|cytopath)',t):return []
    rr=dict(row,L1='Pathology')
    return pathology_map(rr)

def guided_sampling(row):
    raw=row['raw_test_name'];t=norm(raw)
    if row['L1']=='Pathology' or not re.search(r'\b(biopsy|aspiration|sampling)\b',t):return []
    if not re.search(r'\b(guided|guidance)\b',t):return []
    modality='CT' if re.search(r'\bct\b|\bcomputed tomography',t) else 'Ultrasound' if re.search(r'\bultrasound|\bultrasonogra|\bsonogra',t) else 'MRI' if re.search(r'\bmri|\bmagnetic resonance',t) else 'Imaging'
    rr=regions(raw,True);pp=parameters(row)
    if rr:pp['target_site']=[ANATOMY_DICT[k] for k in rr]
    method='aspiration' if 'aspiration' in t else 'biopsy'
    name=modality+'-guided '+method+(' — '+' / '.join(ANATOMY_DICT[k] for k in rr) if rr else '')
    oid=register('procedure.guided.'+slug(name),name,'Diagnostic procedures','Image-guided sampling','order',('target_site','sampling_technique','specimen_tests'),TERM.find([modality+' guided biopsy']))
    return [action(oid,pp,'image_guided_sampling_not_scan',raw)]

def lab_compound(row):
    raw=row['raw_test_name']
    # Full named panels / ratios have already had first refusal.
    raw=re.sub(r'\b(with|plus)\b',' and ',raw,flags=re.I)
    parts=re.split(r'\s+(?:and|&)\s+|\s*;\s*|,(?!\d)\s*|\s*\+\s*',raw,flags=re.I)
    if len(parts)<=1:return []
    out=[]
    for part in parts:
        if not part.strip():continue
        aa=curated_lab(row,part)
        if not aa:return []
        for a in aa:a['mapping_rule']='explicit_compound_all_clauses_resolved'
        out.extend(aa)
    return dedupe(out)

def complete_compound(row):
    """Resolve every test-bearing clause; retain incomplete compounds for review."""
    raw=row['raw_test_name'];t=norm(raw)
    # These are lexicalized tests or one combined modality, not separate orders.
    if re.search(r'\b(with and without|without and with|pre and post)\b',t):return []
    if re.search(r'\bpet ct\b|positron emission tomography.{0,35}computed tomography',t):return []
    if row['L1']=='Pathology':return []
    if re.search(r'\b(gene|genetic|mutation|variant|sequencing)\b',t) and genetics(row):return []
    parts=re.split(r'\s+(?:and|&)\s+|\s*;\s*|,(?!\d)\s*',raw,flags=re.I)
    if len(parts)<2:return []
    aa=[];unresolved=[]
    for part in parts:
        if not part.strip():continue
        sub=dict(row,raw_test_name=part,modality='',explicit_hints={})
        mapped=map_name(sub,allow_compounds=False)
        if mapped['actions']:
            aa+=mapped['actions']
        else:unresolved.append(part)
    if not aa:return []
    if unresolved:
        # Regions/views/temporal adjuncts belong to the entire examination.
        testbearing=any(re.search(r'\b(test|testing|assay|analysis|measurement|study|studies|scan|culture|endoscop\w*|antibod\w*|serolog\w*|mapping|assessment|electro\w*|function)\b',norm(p)) for p in unresolved)
        if not testbearing:return []
        for a in aa:
            a['mapping_requires_review']=True;a['intent_label_eligible']=False;a['order_instance_complete']=False
            a['unresolved_compound_clauses']=unresolved
    for a in aa:a['mapping_rule']='complete_compound' if not unresolved else 'partially_resolved_compound_excluded'
    return dedupe(aa)

GENES=['BCR::ABL1','JAK2','CALR','MPL','BRAF','EGFR','ALK','ROS1','RET','KRAS','NRAS','HRAS','KIT','PDGFRA','PDGFRB','NTRK1','NTRK2','NTRK3','IDH1','IDH2','FLT3','NPM1','CEBPA','TP53','BRCA1','BRCA2','APC','MLH1','MSH2','MSH6','PMS2','PTEN','VHL','NF1','NF2','TSC1','TSC2','FBN1','COL1A1','COL1A2','COL2A1','COL3A1','COL4A3','COL4A4','COL4A5','FGFR1','FGFR2','FGFR3','CFTR','DMD','SMN1','SMN2','MECP2','FMR1','HTT','ATP7B','HFE','GBA','GLA','GAA','SERPINA1','SLC12A3','SLC12A1','SLC26A4','GJB2','PAX6','SOX9','SLC2A1','ABCD1','ABCA4','USH2A','DMPK','HBB','HBA1','HBA2','BTK','IKBKG','WAS','ADA','IL2RG','STAT3','FOXP3','SCN1A','SCN2A','SCN5A','KCNQ1','KCNH2','RYR2','RYR1','F8','F9','F5','F2','NOTCH3','PRNP','MAPT','PSEN1','APP','APOE','EWSR1','SS18','PML::RARA','RUNX1::RUNX1T1','CBFB::MYH11']
GENES+=['CYP2D6','CYP2C19','DPYD','TPMT','NUDT15','ERBB2']

def genetics(row):
    text=row['raw_test_name'];t=norm(text);pp=parameters(row)
    if not re.search(r'\b(gene|genetic|genomic|mutation|variant|sequencing|fish|hybridization|fusion|deletion|duplication|molecular|pcr|karyotyp)',t):return []
    if re.search(r'\bimmunohisto|\bimmunostain',t):return []
    found=[]
    for gene in GENES:
        q=norm(gene)
        pat=r'\b'+re.escape(q).replace(r'\ ',r'\s*')+r'\b'
        if gene=='BCR::ABL1':pat=r'\bbcr\s*abl1?\b'
        if gene=='KIT' and not re.search(r'\bKIT\b',text):continue
        if re.search(pat,t):found.append(gene)
    if not found:return []
    if re.search(r'\bfip1l1\s*pdgfra\b',t):found=['FIP1L1::PDGFRA' if g=='PDGFRA' else g for g in found]
    assay='FISH' if re.search(r'\bfish\b|\bfluorescen\w* in situ hybrid',t) else 'variant testing'
    if re.search(r'\bfusion|\btranslocation',t) and assay!='FISH':assay='fusion testing'
    if re.search(r'\bsequenc',t):assay='sequencing'
    # A multigene panel is one procedure with an explicit list, not individual orders.
    panel=bool(re.search(r'\bpanel\b',t))
    labels=[found] if panel else [[g] for g in found]
    out=[]
    for gs in labels:
        name=', '.join(gs)+' '+assay+(' panel' if panel else '')
        oid=register('genetic.'+slug(name),name,'Laboratory','Molecular genetics','order',('specimen','germline_or_somatic','method'),TERM.find([name],lab=True))
        pp['targets']=gs
        if assay=='FISH':pp['method']='FISH'
        if assay=='sequencing':pp['method']='sequencing'
        if 'somatic' in t:pp['germline_or_somatic']='somatic'
        elif 'germline' in t:pp['germline_or_somatic']='germline'
        out.append(action(oid,dict(pp),'explicit_gene_and_assay',text))
    return out

def exam_map(row):
    t=norm(row['raw_test_name']);pp=parameters(row)
    found=[s for s in EXAMS if re.search(s['pattern'],t)]
    if 'virtual' in t and re.search(r'\bbronchoscop|\bcolonoscop',t):return []
    if re.search(r'\bgross (assessment|examin)',t):return []
    if 'blood pressure' in t:
        found=[s for s in found if s['key']!='ambulatory_ecg']
        if 'holter' in t and not any(s['key']=='abpm' for s in found):found+=[s for s in EXAMS if s['key']=='abpm']
    if not found:return []
    # Histology of an endoscopic biopsy does not imply ordering the scope here.
    if row['L1']=='Pathology' and re.search(r'\b(histolog|histopath|immunohisto|cytolog|patholog)',t):return []
    groups=[['tee','stress_echo','tte','echo'],['emg_ncs','single_fiber_emg','emg'],['eeg_video','eeg'],['ecg_12lead','stress_ecg','ambulatory_ecg','ecg'],['spirometry_bd','spirometry'],['visual_field_kinetic','visual_field_static','visual_field'],['pure_tone','speech_audio','audiometry'],['right_heart_cath','cardiac_cath'],['bronchoscopy_bal','bronchoscopy'],['snsb','general_neuropsych']]
    keys={s['key'] for s in found}
    drop=set()
    for group in groups:
        matched=[k for k in group if k in keys]
        if len(matched)>1:drop.add(group[-1])
    if 'emg_ncs' in keys:drop|={'emg','ncs','single_fiber_emg'}
    if keys&{'spirometry','spirometry_bd','dlco','lung_volumes'}:drop.add('pft')
    if 'ecg_12lead' in keys and keys&{'stress_ecg','ambulatory_ecg'}:drop.add('ecg_12lead')
    if 'drug_ecg' in keys:drop|={'ecg_12lead','ecg'}
    out=[]
    for s in found:
        if s['key'] in drop:continue
        pp1=dict(pp)
        if s['key']=='ecg_12lead':pp1['lead_configuration']='12 lead'
        if s['key']=='ambulatory_ecg' and 'holter' in t:pp1['monitor_type']='Holter'
        if s['key']=='eeg' and 'routine' in t:pp1['routine_or_prolonged']='routine'
        if s['key']=='tee':pp1['approach']='transesophageal'
        if s['key']=='tte':pp1['approach']='transthoracic'
        if s['key']=='stress_echo' and 'dobutamine' in t:pp1['stress_agent_or_exercise']='dobutamine'
        if s['key']=='visual_acuity':
            if 'best corrected' in t:pp1['correction']='best corrected'
            elif 'uncorrected' in t:pp1['correction']='uncorrected'
        rr=regions(row['raw_test_name'])
        if rr:pp1['anatomic_region']=[ANATOMY_DICT[k] for k in rr]
        refs=TERM.find([s['name']]+list(s.get('queries',())))
        oid=register('exam.'+s['key'],s['name'],s['L1'],s['L2'],s['role'],s['required'],refs)
        out.append(action(oid,pp1,'curated_examination',row['raw_test_name']))
    return out

def imaging_map(row):
    raw=row['raw_test_name'];t=norm(raw);pp=parameters(row)
    # An OCT subtype must not become CT; modality metadata is only fallback.
    modalities=list(IMAGING_MODALITIES)
    modalities.sort(key=lambda x:0 if x[0]=='cbct' else 1)
    matched=[m for m in modalities if re.search(m[3],t)]
    if re.search(r'\bvirtual bronchoscop',t):
        matched=[('virtual_bronch','CT virtual bronchoscopy','Computed tomography',r'',('protocol',))]
    elif re.search(r'\bvirtual colonoscop|\bct colonogra',t):
        matched=[('ct_colonography','CT colonography','Computed tomography',r'',('preparation','contrast'))]
    if not matched:
        mod=norm(row.get('modality',''))
        fallback={'mri':'mri','ct':'ct','xray':'xray','ultrasound':'ultrasound','pet':'pet','angiography':'angiography','mammography':'mammography','oct':'oct'}
        if mod in fallback:matched=[m for m in modalities if m[0]==fallback[mod]]
    if not matched:return []
    m=matched[0];key,label,l2,pat,req=m
    if row['L1']=='Pathology' and re.search(r'\b(histopath|histolog|immunohisto|patholog)',t):return []
    rr=regions(raw)
    if key in ['mra','mrv','cta','ctv','angiography'] and 'brain' in rr:rr[rr.index('brain')]='cerebral_vessels'
    if key=='mrcp':rr=['biliary']
    if key in ['mr_enterography','ct_enterography']:rr=['small_bowel']
    if key=='ct_urography':rr=['urinary_tract']
    if key in ['oct','octa','fluorescein','icg','fundus_photo','fundus_af','ophthalmic_us']:rr=['eye']
    if key=='panoramic':rr=['jaw']
    if key=='mammography':rr=['breast']
    if key=='dermoscopy':rr=['skin']
    if key=='virtual_bronch':rr=['chest']
    if key=='ct_colonography':rr=['colon']
    # Standard combined examinations stay single intents.
    combined={'abdomen','pelvis'} <= set(rr) or {'chest','abdomen','pelvis'}<=set(rr)
    name=label+(' — '+' / '.join(ANATOMY_DICT[k] for k in rr) if rr else ' — region unspecified')
    idkey='imaging.'+key+'.'+'.'.join(sorted(rr or ['unspecified']))
    required=list(req)
    role='order' if rr else 'partial_order'
    if not rr:required.append('anatomic_region')
    if rr:pp['anatomic_region']=[ANATOMY_DICT[k] for k in rr]
    if key in ['duplex','angiography','mra','mrv','cta','ctv'] and rr:pp['vascular_target']=[ANATOMY_DICT[k] for k in rr]
    if key=='doppler':
        if re.search(r'\b(colou?r) doppler',t):pp['doppler_mode']='color'
        elif 'spectral doppler' in t:pp['doppler_mode']='spectral'
        elif 'power doppler' in t:pp['doppler_mode']='power'
    if key in ['ct','mri','xray','ultrasound','dxa'] and set(rr)&{'orbit','breast','shoulder','humerus','elbow','forearm','wrist','hand','hip','femur','knee','lower_leg','ankle','foot','upper_limb','lower_limb'}:required.append('laterality')
    if key=='xray' and pp.get('acquisition_views'):pp['views']=pp['acquisition_views']
    if key in ['pet','pet_ct','pet_mri','spect','spect_ct','scintigraphy']:
        for tracer,rx in [('FDG; radionuclide not stated',r'\b(fdg|fluorodeoxyglucose)\b'),('DOTATATE; radionuclide not stated',r'\bdotatate\b'),('MDP; radionuclide not stated',r'\bmdp\b'),('Sestamibi; radionuclide not stated',r'\b(mibi|sestamibi)\b'),('18F-FDG',r'\b18 ?f.{0,15}(fdg|fluorodeoxyglucose)|\bf ?18.{0,10}fdg'),('68Ga-DOTATATE',r'\b68 ?ga.{0,15}dotatate'),('64Cu-DOTATATE',r'\b64 ?cu.{0,15}dotatate'),('123I-MIBG',r'\b123.?i.{0,10}mibg'),('131I-MIBG',r'\b131.?i.{0,10}mibg')]:
            if re.search(rx,t):pp['radiopharmaceutical']=tracer
    queries=[]
    if len(rr)==1:
        an=ANATOMY_DICT[rr[0]].split(' / ')[0].lower()
        queries=[f'{label} of {an}',f'{label} of the {an}',f'{an} {label}']
        if key=='xray':queries+=['Radiographic imaging of '+an,'X-ray of '+an]
        if key=='ct':queries+=['Computed tomography of '+an]
        if key=='ultrasound':queries+=['Ultrasonography of '+an]
    refs=TERM.find(queries)
    if not refs:refs=TERM.find([label])
    oid=register(idkey,name,'Imaging',l2,role,required,refs)
    return [action(oid,pp,'modality_anatomy_order_template',raw,review=len(rr)>3)]

def pathology_map(row):
    raw=row['raw_test_name'];t=norm(raw);mod=norm(row.get('modality',''));stain=norm(row.get('explicit_hints',{}).get('stain',''))
    text=t+' '+stain;pp=parameters(row);rr=regions(raw,True)
    if rr:pp['specimen_site']=[ANATOMY_DICT[k] for k in rr]
    ispath=row['L1']=='Pathology' or bool(re.search(r'\bhistopath|\bimmunohisto|\bimmunostain',t))
    if not ispath:return []
    # Directly documented routine microscopy/gross inspection are components,
    # never evidence that a separate special-stain or collection order existed.
    if re.search(r'\b(gross patholog|gross examin|gross specimen|macroscopic|gross photograph)',t) or mod=='gross pathology':
        oid=register('component.gross_pathology','Gross specimen examination','Pathology','Routine pathology components','result_component',(),TERM.reference(NCIT,'C90390'),parents=('pathology.histopath.unspecified',))
        return [action(oid,pp,'gross_pathology_component',raw)]
    ihc=bool(re.search(r'\b(immunohistochem\w*|immunocytochem\w*|immunostain\w*|ihc)\b',text+' '+mod))
    if ihc:
        immunocytology='immunocytochem' in text+' '+mod
        immuno_name='Immunocytochemistry' if immunocytology else 'Immunohistochemistry'
        immuno_key='icc' if immunocytology else 'ihc'
        markers=[name for name,pat in IHC_MARKERS.items() if re.search(pat,text)]
        if any(n=='Pan-cytokeratin' or n.startswith('Cytokeratin ') for n in markers):markers=[n for n in markers if n!='Cytokeratin']
        if 'Cytokeratin 5/6' in markers:markers=[n for n in markers if n not in ['Cytokeratin 5','Cytokeratin 6']]
        if 'Cytokeratin 8/18' in markers:markers=[n for n in markers if n!='Cytokeratin 18']
        if markers:
            out=[]
            unknown_cd=set(re.findall(r'\bcd\s*([0-9]+a?)\b',text))-{norm(x).replace('cd','').replace(' ','') for x in markers}
            for marker in markers:
                oid=register(immuno_key+'.'+slug(marker),immuno_name+' — '+marker,'Pathology',immuno_name,'pathology_add_on',('existing_specimen','specimen_site'),TERM.find([marker+' '+immuno_name,marker+' staining']))
                out.append(action(oid,pp,'explicit_ihc_marker',raw,review=bool(unknown_cd)))
            if re.search(r'\bhistopath|\bhistolog',t) and re.search(r'\band\b|\bwith\b|;',raw):out+=histopath(row,pp,rr)
            return out
        oid=register(immuno_key+'.unspecified',immuno_name+' — marker / panel unspecified','Pathology',immuno_name,'partial_order',('marker_or_panel','existing_specimen'),TERM.find([immuno_name]))
        return [action(oid,pp,'ihc_marker_missing',raw)]
    if re.search(r'\b(immunofluorescen\w*)\b',text+' '+mod):
        method='Direct' if 'direct immunofluorescen' in text else 'Indirect' if 'indirect immunofluorescen' in text else ''
        name=(method+' tissue immunofluorescence').strip().capitalize()
        oid=register('pathology.if.'+(method.lower() or 'unspecified'),name,'Pathology','Immunofluorescence','pathology_add_on' if method else 'partial_order',('existing_specimen','specimen_site','antibody_panel')+(() if method else ('direct_or_indirect',)),TERM.find(['Immunofluorescence']))
        return [action(oid,pp,'pathology_immunofluorescence',raw)]
    if re.search(r'\belectron microscop',text+' '+mod):
        name='Diagnostic electron microscopy'+(' — '+' / '.join(ANATOMY_DICT[k] for k in rr) if rr else '')
        oid=register('pathology.em.'+'.'.join(sorted(rr or ['unspecified'])),name,'Pathology','Electron microscopy','pathology_add_on',('existing_specimen','specimen_site'),TERM.find(['Electron microscopy']))
        return [action(oid,pp,'diagnostic_electron_microscopy',raw)]
    specials=[(k,n) for k,(n,p) in STAINS.items() if re.search(p,text)]
    if specials:
        out=[]
        for k,n in specials:
            oid=register('pathology.stain.'+k,n,'Pathology','Special stains','pathology_add_on',('existing_specimen','specimen_site'),TERM.find([n]))
            out.append(action(oid,pp,'explicit_special_stain',raw))
        # Explicit histopathology plus special stain means both requested intents
        # were mentioned; a stain in metadata alone does not erase histopathology.
        if re.search(r'\bhistopath|\bhistolog',t):out.extend(histopath(row,pp,rr))
        return out
    if re.search(r'\b(bone marrow|marrow)\b',text):
        if re.search(r'\b(aspirat|smear|myelogram|cytolog)',text):
            oid=register('pathology.marrow_aspirate','Bone marrow aspirate examination','Pathology','Hematopathology','order',('specimen','ancillary_tests'),TERM.find(['Bone marrow examination','Bone marrow aspirate examination']))
        elif re.search(r'\b(biopsy|trephine|histolog|histopath)',text):
            oid=register('pathology.marrow_core','Bone marrow core / trephine histopathology','Pathology','Hematopathology','order',('specimen','ancillary_tests'),TERM.find(['Histopathology of bone marrow']))
        else:
            oid=register('pathology.marrow_unspecified','Bone marrow examination — preparation unspecified','Pathology','Hematopathology','partial_order',('aspirate_or_core','ancillary_tests'),TERM.find(['Bone marrow examination']))
        return [action(oid,pp,'bone_marrow_preparation',raw)]
    if re.search(r'\b(cytolog|cytopath|fnac|fine needle aspirat|pap smear|papanicolaou)',text+' '+mod):
        label='Cytopathologic examination'
        if re.search(r'\b(fine needle|fnac)',text):label='Fine-needle aspiration cytology'
        if re.search(r'\b(pap smear|papanicolaou|cervical smear)',text):label='Cervical cytology';rr=['uterus'];pp['specimen_site']=['Cervix']
        name=label+(' — '+' / '.join(ANATOMY_DICT[k] for k in rr) if rr else '')
        oid=register('pathology.cyto.'+slug(label)+'.'+'.'.join(sorted(rr or ['unspecified'])),name,'Pathology','Cytopathology','order',('specimen','specimen_site','collection_method'),TERM.find([label,'Cytopathology']))
        return [action(oid,pp,'cytopathology_preparation_and_site',raw)]
    if re.search(r'\bbiopsy|\bbiopsies',text) and not re.search(r'\bhistopath|\bhistolog|\bcytolog|\bhematoxylin|\bhaematoxylin|\bh e\b',text+' '+mod):
        oid=register('pathology.biopsy_unspecified','Biopsy-associated examination — preparation unspecified','Pathology','Surgical pathology','partial_order',('specimen_site','histology_or_cytology'),TERM.reference(SCT,'252416005'))
        return [action(oid,pp,'biopsy_examination_not_specified',raw)]
    if re.search(r'\b(histopath|histolog|patholog|tissue examin|h e stain|hematoxylin|haematoxylin|light microscop)',text+' '+mod):
        return histopath(row,pp,rr)
    if re.search(r'\b(fish|in situ hybrid|molecular|sequenc)',text+' '+mod):
        genetic=genetics(row)
        if genetic:return genetic
        oid=register('pathology.molecular_unspecified','Molecular pathology — assay / target unspecified','Pathology','Molecular pathology','partial_order',('target','method','existing_specimen'),TERM.find(['Molecular Pathology Procedure']))
        return [action(oid,pp,'molecular_pathology_target_missing',raw)]
    if re.search(r'\bfrozen.{0,10}section',text):
        oid=register('pathology.frozen_section','Intraoperative frozen-section examination','Pathology','Intraoperative pathology','order',('specimen_site','clinical_question','procedure_context'),TERM.find(['Frozen section procedure','Frozen section examination']))
        return [action(oid,pp,'frozen_section',raw)]
    if re.search(r'\b(mitotic count|labeling index|labelling index)\b',text):
        oid=register('component.pathology_index','Pathology proliferation / mitotic index','Pathology','Routine pathology components','result_component')
        return [action(oid,pp,'pathology_derived_result',raw)]
    return []

def histopath(row,pp,rr):
    name='Histopathologic examination'+(' — '+' / '.join(ANATOMY_DICT[k] for k in rr) if rr else ' — site unspecified')
    oid=register('pathology.histopath.'+'.'.join(sorted(rr or ['unspecified'])),name,'Pathology','Surgical pathology','order',('specimen_site','specimen_collection'),TERM.reference(SCT,'252416005'))
    return [action(oid,pp,'histopathology_with_specimen_site',row['raw_test_name'],review=len(rr)>3)]

GENERIC_PATTERNS=r'^(laboratory|clinical laboratory|laboratory procedure|clinical chemistry|biochemistry|biochemical|blood|blood tests|routine blood|routine|test|testing|diagnostic|diagnostic test|diagnostic procedure|investigation|investigations|screening|screening test|metabolic|serology|serological|hematological|hematology|immunological|immunology|autoimmune|infection|infectious|genetic|genetics|molecular genetic|tumor marker|tumor markers|microbiological|microbiology|histology|pathology|imaging|radiology|microscopy|staining|function|functional|respiratory|endocrine|endocrinological)(?: tests?| testing| studies| study| analysis| analyses| examination| examinations| evaluation| evaluations| workup| work up| parameters| profile| panel| assessment| screen| investigation| investigations)?$'

def generic_fallback(row):
    raw=row['raw_test_name'];t=norm(raw)
    generic_t=re.sub(r'\b(routine|other|standard|initial|baseline|general|serum|blood|plasma|comprehensive|common)\b',' ',t)
    generic_t=re.sub(r'\s+',' ',generic_t).strip()
    if re.fullmatch(GENERIC_PATTERNS,t) or re.fullmatch(GENERIC_PATTERNS,generic_t) or t in ['blood chemistry','blood biochemistry','laboratory values','laboratory data','laboratory results','serum chemistry','serum biochemistry','blood chemistries','chemistry panel','viral serology','viral markers','infectious serology','other blood tests'] or re.search(r'^(abdominal|thoracic|cardiac|chest|follow up|radiological|initial cardiac) (imaging|examination|investigations)$',t):
        return [],'category_only','Generic category has no identifiable orderable test.'
    if re.search(r'\b(pedigree|family tree|clinical photograph|schematic|illustration|diagram|clinical image|surgical photograph|intraoperative photograph|operative photograph|intraoperative findings|operative findings|surgical findings|kaplan meier|transgenic mouse|mechanical ventilation|icd programming)\b',t):
        return [],'non_orderable','Document, pedigree, or operative observation; not a diagnostic-test order.'
    if re.search(r'\b(physical examination|neurological examination|neurologic examination|clinical assessment|clinical examination|phenotypic assessment)\b',t):
        return [],'clinical_assessment_unspecified','Clinical assessment without a specified instrument or orderable examination.'
    if not raw.strip():return [],'missing_name','Original test name missing; modality alone does not supply a complete order.'
    # Only exact terminology matches are considered for the long tail. No fuzzy
    # method, specimen, route, or panel expansion is permitted here.
    ref=TERM.source_exact(raw,lab=row['L1']=='Laboratory')
    if not ref and row['L1']=='Laboratory':ref=TERM.source_exact(local_lab_core(raw),lab=True)
    if ref:
        rt=norm(ref['display'])
        if re.fullmatch(GENERIC_PATTERNS,rt):return [],'category_only','Terminology match is an abstract diagnostic category.'
        l1=row['L1'];l2=row.get('legacy_L2') or 'Other specified tests'
        l2={'Clinical chemistry':'Other chemistry assays','Microbiology & infectious serology':'Other infectious-disease assays','Immunology & autoimmune serology':'Immunology and autoantibodies','Molecular genetics & cytogenetics':'Molecular genetics','Metabolic & biochemical genetics':'Biochemical genetics','Flow cytometry / immunophenotyping':'Flow cytometry and immunophenotyping','Urinalysis & body fluids':'CSF and other body fluids','General / unspecified laboratory':'Other specified laboratory assays','Unmapped':'Other specified tests'}.get(l2,l2)
        if not re.search(r'\b(measurement|test|assay|analysis|determination|detection|sequencing|cytometry|electrophoresis|culture|microscopy|staining|study|examination|monitoring|assessment|evaluation|biopsy|scopy|graphy|metry)\b',rt) and row['L1']=='Laboratory':
            return [],'unresolved','Exact term does not establish an orderable procedure.'
        refkey='reference.'+ref['system']+'.'+ref['code']
        existing=REGISTRY.get('TMORD.'+digest(refkey))
        if existing:l1,l2=existing['L1'],existing['L2']
        oid=register(refkey,ref['display'],l1,l2,'order',('specimen',) if l1 in ['Laboratory','Pathology'] else ('local_order_definition',),[{**ref,'relationship':'source_term_equivalence_orderability_unverified'}],tier='terminology_matched_provisional')
        return [action(oid,parameters(row),'exact_terminology_provisional',raw,review=True)],'provisional_order','Source term matched a procedure; institutional orderability remains unverified.'
    return [],'unresolved','Source is retained; no defensible concrete order identity established by current rules.'

def multi_examination(row):
    if row['L1'] not in ['Imaging','Physiologic']:return []
    raw=row['raw_test_name']
    if re.search(r'\bpet ct\b|positron emission tomography.{0,35}computed tomography',norm(raw)):return []
    parts=re.split(r'\s+(?:and|&)\s+|\s*;\s*|,\s*',raw,flags=re.I)
    if len(parts)<2:return []
    out=[]
    for p in parts:
        if not p.strip():continue
        sub=dict(row,raw_test_name=p,modality='')
        # A second view or body region is not a separate examination.
        if not any(re.search(m[3],norm(p)) for m in IMAGING_MODALITIES) and not any(re.search(s['pattern'],norm(p)) for s in EXAMS):return []
        aa=guided_sampling(sub) or exam_map(sub) or imaging_map(sub)
        if not aa:return []
        for a in aa:a['mapping_rule']='explicit_multiple_examinations'
        out.extend(aa)
    return dedupe(out) if len(out)>1 else []

def map_name(row,allow_compounds=True):
    raw=row['raw_test_name'];t=norm(raw);aa=[];disposition='';note=''
    if not raw.strip():aa,disposition,note=generic_fallback(row)
    elif re.search(r'\b(pedigree|schematic|illustration|clinical photograph|surgical photograph|operative photograph|clinical image|family tree)\b',t):aa,disposition,note=generic_fallback(row)
    else:
        if allow_compounds:
            if row['L1']=='Laboratory':aa=curated_lab(row)
            if not aa:aa=complete_compound(row)
            if not aa:aa=multi_examination(row)
        # Pathology method governs target semantics: CD20 IHC is not serum CD20.
        pathfirst=row['L1']=='Pathology' or re.search(r'\b(immunohisto|immunostain|histopath)',t)
        if pathfirst and not aa:
            if re.search(r'\b(peripheral blood|blood film|blood smear|peripheral smear)',t):aa=curated_lab(row)
            if not aa:aa=pathology_map(row)
        if not aa and row['L1']=='Laboratory':
            aa=curated_lab(row) or lab_compound(row) or infectious_test(row) or laboratory_cytology(row) or genetics(row)
        if not aa:aa=guided_sampling(row)
        if not aa:aa=exam_map(row)
        if not aa and row['L1']!='Laboratory':aa=imaging_map(row)
        if not aa:aa=genetics(row)
        if not aa:aa=curated_lab(row)
        if not aa:aa,disposition,note=generic_fallback(row)
    aa=dedupe(aa)
    if re.search(r'\b(mother|father|sibling|sister|brother|parent|maternal|paternal|family member|daughter|son)\b',t):
        for a in aa:
            a['parameters']['subject_scope']='relative or family member mentioned'
            a['intent_label_eligible']=False;a['order_instance_complete']=False;a['mapping_requires_review']=True
        note='Source mentions a relative. Do not treat as a positive order label for the index patient without subject resolution.'
    if aa and not disposition:
        roles={a['action_role'] for a in aa}
        if roles<= {'result_component'}:disposition='result_component'
        elif roles<= {'partial_order'}:disposition='partial_order'
        elif roles<= {'assessment'}:disposition='standardized_assessment'
        elif any(a['mapping_requires_review'] for a in aa):disposition='mapped_needs_review'
        else:disposition='mapped_order_intent'
    ids=sorted({a['L3_id'] for a in aa})
    usable=[a for a in aa if a['intent_label_eligible']]
    return dict(name_id=row['name_id'],raw_test_name=raw,source_L1=row['L1'],source_L2=row.get('legacy_L2',''),source_L3=row.get('legacy_L3',''),
        source_modality=row.get('modality',''),source_hints=row.get('explicit_hints',{}),n_mentions=row['n_mentions'],n_cases=row['n_cases'],
        previous_standardized_name=row.get('standardized_test_name',''),previous_canonical_id=row.get('canonical_name_id',''),
        disposition=disposition,mapping_note=note,L3_ids=ids,L3_names=[REGISTRY[x]['L3_name'] for x in ids],
        revised_L1=sorted({a['L1'] for a in aa}),revised_L2=sorted({a['L2'] for a in aa}),actions=aa,
        eligible_L3_ids=sorted({a['L3_id'] for a in usable}),
        excluded_from_positive_order_labels=not usable,
        requires_review=disposition in ['unresolved','partial_order','category_only','missing_name','provisional_order','mapped_needs_review'] or any(a['mapping_requires_review'] for a in aa),
        missing_parameter_names=sorted({p for a in aa for p in a['missing_parameters']}),
        label_evidence='reported_test_or_result_in_case_report',clinical_order_verified=False,clinically_adjudicated=False)

def main():
    global TERM
    print('Loading pinned terminology snapshots...',flush=True);TERM=Terminology()
    source_rows=[json.loads(l) for l in open(V3/'all_test_names_standardized.jsonl',encoding='utf-8')]
    # Always include curated alternate choices, even if this corpus omitted them.
    for s in LAB_BY_KEY.values():lab_register(s)
    for s in EXAMS:register('exam.'+s['key'],s['name'],s['L1'],s['L2'],s['role'],s['required'],TERM.find([s['name']]+list(s.get('queries',()))))
    mapped=[]
    for i,r in enumerate(source_rows):
        mapped.append(map_name(r))
        if (i+1)%10000==0:print('Mapped',i+1,flush=True)
    print('Writing mappings and occurrence tables...',flush=True)
    byname={r['name_id']:r for r in mapped}
    occurrences=[];case_sets=defaultdict(lambda:dict(ids=set(),partial=set(),components=set(),names=set(),mentions=0,review=0))
    action_cases=defaultdict(set);action_counts=Counter();action_phase=defaultdict(Counter)
    for line in open(V1/'all_test_mentions.jsonl',encoding='utf-8'):
        m=json.loads(line);r=byname[m['name_id']]
        occ={**m,'source_L1':r['source_L1'],'source_L2':r['source_L2'],'disposition':r['disposition'],
            'L3_ids':r['L3_ids'],'eligible_L3_ids':r['eligible_L3_ids'],'requires_review':r['requires_review'],
            'missing_parameter_names':r['missing_parameter_names'],'actions_json':j(r['actions']),
            'clinical_order_verified':False,'label_evidence':r['label_evidence']}
        occurrences.append(occ)
        g=case_sets[(m['case_id'],m['case_row'],m['phase'])];g['names'].add(r['name_id']);g['mentions']+=1;g['review']+=int(r['requires_review'])
        for a in r['actions']:
            oid=a['L3_id'];action_cases[oid].add(m['case_id']);action_counts[oid]+=1;action_phase[oid][m['phase']]+=1
            if a['intent_label_eligible']:g['ids'].add(oid)
            elif a['action_role']=='partial_order':g['partial'].add(oid)
            elif a['action_role']=='result_component':g['components'].add(oid)
    # Resolve component links only to known parent intents. These are candidates,
    # never additional inferred positive training labels.
    keyid={r['concept_key']:r['L3_id'] for r in REGISTRY.values()}
    for r in REGISTRY.values():
        r['possible_parent_L3_ids']=[keyid[k] for k in r['parent_concept_keys'] if k in keyid]
        r['source_occurrences']=action_counts[r['L3_id']];r['source_cases']=len(action_cases[r['L3_id']]);r['phase_counts']=dict(action_phase[r['L3_id']])
        if not r['references']:
            queries=['Immunohistochemistry'] if r['L2']=='Immunohistochemistry' else ['Genetic testing','Molecular genetic procedure'] if r['L2']=='Molecular genetics' else ['Histopathology test'] if r['L1']=='Pathology' else []
            broad=TERM.find(queries)
            if not broad:
                broad=TERM.reference(NCIT,'C25294' if r['L1']=='Laboratory' else 'C17369' if r['L1']=='Imaging' else 'C18020')
            r['references']=[dict(x,relationship='broader_anchor_for_local_order_template_NOT_equivalence') for x in broad]
        r['standardization_level']='local_order_intent_with_explicit_external_reference_relationships'
    catalog=sorted(REGISTRY.values(),key=lambda r:(r['L1'],r['L2'],r['L3_name']))
    write_jsonl(OUT/'L1_L2_L3_order_catalog.jsonl',catalog)
    write_csv(OUT/'L1_L2_L3_order_catalog.csv',catalog)
    write_csv(OUT/'L1_L2_L3_selectable_orders.csv',[r for r in catalog if r['selector_candidate']],['L1_id','L1','L2_id','L2','L3_id','L3_name','action_role','required_parameters','fixed_parameters','source_cases','source_occurrences','references','local_formulary_approved'])
    write_jsonl(OUT/'test_name_to_order_mapping.jsonl',mapped)
    flat_fields=['name_id','raw_test_name','source_L1','source_L2','source_L3','source_modality','n_mentions','n_cases','disposition','revised_L1','revised_L2','L3_ids','L3_names','eligible_L3_ids','missing_parameter_names','requires_review','mapping_note','previous_standardized_name']
    write_csv(OUT/'test_name_to_order_mapping.csv',mapped,flat_fields)
    pq.write_table(pa.Table.from_pylist(occurrences),OUT/'case_order_map.parquet',compression='zstd')
    casephase=[]
    for (cid,crow,phase),g in sorted(case_sets.items()):
        casephase.append(dict(case_id=cid,case_row=crow,phase=phase,eligible_intent_ids=sorted(g['ids']),partial_intent_ids=sorted(g['partial']),result_component_ids=sorted(g['components']),source_name_ids=sorted(g['names']),source_mentions=g['mentions'],review_mentions=g['review'],actual_order_set_verified=False,chronology_within_phase_known=False))
    pq.write_table(pa.Table.from_pylist(casephase),OUT/'case_phase_reported_test_sets.parquet',compression='zstd')
    write_jsonl(OUT/'case_phase_reported_test_sets.jsonl',casephase)
    raw_groups=defaultdict(list)
    for r in mapped:raw_groups[r['raw_test_name']].append(r)
    write_csv(OUT/'raw_name_to_order_mapping.csv',[dict(raw_test_name=name,n_contexts=len(rr),n_mentions=sum(r['n_mentions'] for r in rr),L3_ids=sorted({x for r in rr for x in r['L3_ids']}),L3_names=sorted({x for r in rr for x in r['L3_names']}),dispositions=sorted({r['disposition'] for r in rr}),context_dependent=len({tuple(r['L3_ids']) for r in rr})>1) for name,rr in sorted(raw_groups.items()) if name.strip()])
    write_csv(OUT/'result_components_and_possible_parents.csv',[r for r in catalog if r['action_role']=='result_component'])
    write_csv(OUT/'partial_orders_requiring_clarification.csv',[r for r in mapped if r['disposition']=='partial_order'],flat_fields)
    write_csv(OUT/'mapping_review_queue.csv',sorted([r for r in mapped if r['requires_review']],key=lambda r:-r['n_mentions']),flat_fields)
    write_csv(OUT/'unresolved_names.csv',sorted([r for r in mapped if not r['actions']],key=lambda r:-r['n_mentions']),flat_fields)
    cross=defaultdict(lambda:dict(n_mentions=0,n_names=0))
    for r in mapped:
        for a in r['actions']:
            key=(r['source_L1'],r['source_L2'],a['L1'],a['L2']);cross[key]['n_mentions']+=r['n_mentions'];cross[key]['n_names']+=1
    write_csv(OUT/'legacy_to_revised_hierarchy.csv',[dict(zip(['source_L1','source_L2','revised_L1','revised_L2'],k),**v) for k,v in sorted(cross.items())])
    candidates=defaultdict(list);extensions=defaultdict(list)
    for r in catalog:
        if r['selector_candidate']:candidates[r['L2_id']].append(r['L3_id'])
        elif r['catalog_tier']=='terminology_matched_provisional':extensions[r['L2_id']].append(r['L3_id'])
    write_json(OUT/'candidate_sets.json',dict(schema_version='4.0',candidate_sets=dict(candidates),provisional_excluded=dict(extensions),rule='Select only IDs in the selected revised L1/L2; complete required parameters; pathology add-ons also require an existing specimen. No test/not enough information are application decisions, not fake LOINC tests.'))
    groupstats=[]
    for lid,ids in candidates.items():
        first=REGISTRY[ids[0]];counts=[REGISTRY[x]['source_cases'] for x in ids]
        groupstats.append(dict(L1=first['L1'],L2=first['L2'],L2_id=lid,candidate_L3_count=len(ids),observed_candidates=sum(c>0 for c in counts),candidates_with_20_cases=sum(c>=20 for c in counts),candidates_with_5_cases=sum(c>=5 for c in counts)))
    write_csv(OUT/'L1_L2_candidate_counts.csv',sorted(groupstats,key=lambda r:-r['candidate_L3_count']))
    refs={j(ref):ref for r in catalog for ref in r['references']}
    write_jsonl(OUT/'reference_evidence.jsonl',refs.values())
    summary=dict(source_cases=14995,cases_with_test_mentions=len({m['case_id'] for m in occurrences}),source_test_occurrences=len(occurrences),source_name_contexts=len(mapped),distinct_nonempty_source_names=len([s for s in raw_groups if s.strip()]),
        catalog_L3_count=len(catalog),selector_candidate_count=sum(r['selector_candidate'] for r in catalog),candidate_L2_count=len(candidates),
        max_candidates_in_one_L2=max(map(len,candidates.values())),
        occurrence_dispositions=dict(Counter({k:sum(r['n_mentions'] for r in mapped if r['disposition']==k) for k in {r['disposition'] for r in mapped}})),
        name_dispositions=dict(Counter(r['disposition'] for r in mapped)),
        occurrences_with_eligible_intent=sum(r['n_mentions'] for r in mapped if r['eligible_L3_ids']),
        occurrences_requiring_mapping_or_identity_review=sum(r['n_mentions'] for r in mapped if r['requires_review']),
        eligible_occurrences_missing_parameters=sum(r['n_mentions'] for r in mapped if r['eligible_L3_ids'] and any(a['intent_label_eligible'] and a['missing_parameters'] for a in r['actions'])),
        catalog_tiers=dict(Counter(r['catalog_tier'] for r in catalog)),
        observed_selector_candidates=sum(r['selector_candidate'] and r['source_occurrences']>0 for r in catalog),
        source_legacy_ids_on_eligible_names=len({r['previous_canonical_id'] for r in mapped if r['eligible_L3_ids']}),
        exact_assay_codes_assigned=0,
        local_formulary_validated=False,clinically_adjudicated=False,model_trained=False,source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest())
    write_json(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
