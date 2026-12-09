"""Explicit anatomy and order parameters. Unknowns are never imputed."""
import re
from terminology import norm

# Each anatomy has one spelling in L3. More specific regions suppress ancestors.
ANATOMY=[
 ('whole_body','Whole body',r'\b(whole body|total body)\b'),
 ('coronary_arteries','Coronary arteries',r'\bcoronary\b'),
 ('carotid_arteries','Carotid arteries',r'\bcarotid\b'),
 ('vertebral_arteries','Vertebral arteries',r'\bvertebral arter'),
 ('renal_vessels','Renal vessels',r'\brenal (arter|vein|vascul)'),
 ('pulmonary_arteries','Pulmonary arteries',r'\bpulmonary (arter|angiogra)'),
 ('aorta','Aorta',r'\baort(?:a|ic|ogra)'),
 ('cerebral_vessels','Cerebral vessels',r'\b(cerebral|intracranial|brain) (arter|vein|vascul|angiogra|venogra)'),
 ('lower_limb_vessels','Lower-limb vessels',r'\b(lower (limb|extremit)|leg|femoral|popliteal|tibial).{0,20}\b(arter|vein|venous|vascular|duplex)|\b(arter|venous|vein).{0,20}\b(lower (limb|extremit)|leg)'),
 ('upper_limb_vessels','Upper-limb vessels',r'\b(upper (limb|extremit)|arm|brachial|subclavian).{0,20}\b(arter|vein|venous|vascular|duplex)'),
 ('pituitary','Pituitary / sella',r'\b(pituitary|sella|sellar|hypophysis)\b'),
 ('temporal_bone','Temporal bone / internal auditory canals',r'\b(temporal bones?|internal auditory|internal acoustic|iac)\b'),
 ('orbit','Orbits',r'\b(orbit|orbital|orbits)\b'),
 ('paranasal_sinuses','Paranasal sinuses',r'\b(paranasal|sinus|sinuses)\b'),
 ('brain','Brain',r'\b(brain|cerebr\w*|cranial|intracranial|head|encephal\w*)\b'),
 ('face','Face / facial bones',r'\b(facial|face|maxillofacial)\b'),
 ('mandible','Mandible',r'\b(mandib\w*)\b'),('maxilla','Maxilla',r'\b(maxill\w*)\b'),
 ('jaw','Jaws / dentition',r'\b(dental|dentition|jaw|jaws|teeth|tooth|panoramic|orthopantomogra)\b'),
 ('tmj','Temporomandibular joints',r'\b(temporomandibular|tmj)\b'),
 ('thyroid','Thyroid',r'\bthyroid\b'),('parathyroid','Parathyroid',r'\bparathyroid\b'),
 ('neck','Neck',r'\bneck\b|\bcervical (lymph|soft tissue|mass)'),
 ('cervical_spine','Cervical spine',r'\bcervical (spine|spinal|vertebr|cord)|\bc spine\b|\bc[1-7]\b'),
 ('thoracic_spine','Thoracic spine',r'\bthoracic (spine|spinal|vertebr|cord)|\bt spine\b|\bt(?:[1-9]|1[0-2])\b'),
 ('lumbar_spine','Lumbar spine',r'\blumbar|\bl spine\b|\bl[1-5]\b'),
 ('lumbosacral_spine','Lumbosacral spine',r'\blumbosacral\b'),
 ('sacrum','Sacrum / coccyx',r'\bsacr(?:um|al)|\bcoccy'),
 ('spine','Spine',r'\b(spine|spinal|vertebral|vertebrae)\b'),
 ('breast','Breast',r'\bbreast|\bmammary\b'),
 ('heart','Heart',r'\b(cardiac|heart|myocardial|myocardium|pericardial)\b'),
 ('chest','Chest',r'\b(chest|thorax|thoracic|lung|lungs|pulmonary|mediastin\w*|pleur\w*)\b'),
 ('liver','Liver',r'\b(liver|hepatic)\b'),('biliary','Biliary tract / gallbladder',r'\b(biliary|gallbladder|gall bladder|bile duct|cholangiogra)\b'),
 ('pancreas','Pancreas',r'\bpancrea\w*'),('spleen','Spleen',r'\b(spleen|splenic)\b'),
 ('adrenal','Adrenal glands',r'\b(adrenal|suprarenal)\b'),('kidneys','Kidneys',r'\b(kidney|kidneys|renal)\b'),
 ('urinary_tract','Urinary tract',r'\b(urogra\w*|urinary tract|kub)\b'),
 ('bladder','Urinary bladder',r'\bbladder\b'),
 ('prostate','Prostate',r'\bprostat\w*'),('testes','Testes / scrotum',r'\b(testis|testes|testicular|scrotal|scrotum)\b'),
 ('penis','Penis',r'\b(penis|penile)\b'),
 ('uterus','Uterus / cervix',r'\b(uterus|uterine|cervix|endometrial|endometrium)\b'),
 ('adnexa','Ovaries / adnexa',r'\b(ovary|ovaries|ovarian|adnexal|adnexa|fallopian)\b'),
 ('pelvis','Pelvis',r'\b(pelvi\w*|transvaginal)\b'),
 ('abdomen','Abdomen',r'\b(abdom\w*|retroperitone\w*|peritone\w*)\b'),
 ('esophagus','Esophagus',r'\besophag\w*'),('stomach','Stomach',r'\b(stomach|gastric)\b'),
 ('duodenum','Duodenum',r'\bduoden\w*'),('small_bowel','Small bowel',r'\b(small (bowel|intestin\w*)|jejun\w*|ileum|ileal|enterogra\w*)\b'),
 ('colon','Colon / rectum',r'\b(colon|colonic|colorectal|rectal|rectum|sigmoid|cecum|caecum)\b'),
 ('shoulder','Shoulder',r'\bshoulder\b'),('humerus','Humerus',r'\bhumer\w*'),
 ('elbow','Elbow',r'\belbow\b'),('forearm','Forearm',r'\b(forearm|radius|ulna|radial|ulnar)\b'),
 ('wrist','Wrist',r'\b(wrist|carpal)\b'),('hand','Hand',r'\b(hand|hands|metacarpal|finger|fingers)\b'),
 ('hip','Hip',r'\b(hip|hips)\b'),('femur','Femur',r'\b(femur|femoral|thigh)\b'),
 ('knee','Knee',r'\bknees?\b'),('lower_leg','Tibia / fibula',r'\b(tibia|tibial|fibula|fibular|lower leg|calf|calves)\b'),
 ('ankle','Ankle',r'\b(ankle|talus)\b'),('foot','Foot',r'\b(foot|feet|toe|toes|calcane\w*|metatars\w*)\b'),
 ('upper_limb','Upper limb',r'\b(upper limb|upper extremit\w*|arm)\b'),
 ('lower_limb','Lower limb',r'\b(lower limb|lower extremit\w*|leg)\b'),
 ('sacroiliac','Sacroiliac joints',r'\bsacroiliac\b'),
 ('bone','Bone / skeleton',r'\b(bone|osseous|skeletal|skeleton)\b'),
 ('skin','Skin',r'\b(skin|cutaneous|dermal|epiderm\w*|scalp)\b'),
 ('lymph_node','Lymph node',r'\blymph node|\bnodal\b'),
 ('bone_marrow','Bone marrow',r'\bbone marrow|\btrephine\b'),
 ('muscle','Skeletal muscle',r'\bmuscle|\bmuscular\b'),
 ('nerve','Peripheral nerve',r'\b(nerve|nerves|neural|sural)\b'),
 ('salivary','Salivary gland',r'\b(salivary|parotid|submandibular)\b'),
 ('eye','Eye',r'\b(eyes?|globe|ocular|retina|retinal|macula|macular|cornea|corneal|fundus)\b'),
]
ANATOMY_DICT={k:n for k,n,p in ANATOMY}
ANCESTORS={
 'pituitary':['brain'],'orbit':['brain','eye'],'temporal_bone':['brain','bone'],'paranasal_sinuses':['brain'],
 'tmj':['jaw'],'mandible':['jaw'],'maxilla':['jaw'],'cervical_spine':['spine','neck'],
 'thoracic_spine':['spine','chest'],'lumbar_spine':['spine'],'lumbosacral_spine':['spine','lumbar_spine','sacrum'],
 'coronary_arteries':['heart'],'pulmonary_arteries':['chest'],'renal_vessels':['kidneys'],
 'cerebral_vessels':['brain'],'carotid_arteries':['neck'],'vertebral_arteries':['spine','neck'],'thyroid':['neck'],'parathyroid':['neck'],
 'heart':['chest'],'breast':['chest'],'liver':['abdomen'],'biliary':['abdomen','bladder'],
 'kidneys':['abdomen'],'adrenal':['abdomen'],'pancreas':['abdomen'],'spleen':['abdomen'],
 'urinary_tract':['kidneys','bladder'],'uterus':['pelvis'],'adnexa':['pelvis'],'prostate':['pelvis'],
 'stomach':['abdomen'],'small_bowel':['abdomen'],'duodenum':['abdomen'],'colon':['abdomen'],
 'bone_marrow':['bone'],'sacroiliac':['sacrum','pelvis'],
 'lower_limb_vessels':['lower_limb','lower_leg','femur'],'upper_limb_vessels':['upper_limb','forearm'],
}
for k in ['shoulder','humerus','elbow','forearm','wrist','hand']:
    ANCESTORS[k]=['upper_limb','bone']
for k in ['hip','femur','knee','lower_leg','ankle','foot']:
    ANCESTORS[k]=['lower_limb','bone']

def regions(text,pathology=False):
    t=norm(text)
    # T1/T2-weighting are sequences, never thoracic vertebral levels.
    t=re.sub(r'\b[t][12](?: w| weighted| flair| tse| se)?\b',' ',t) if not re.search(r'\bvertebr|\bt[12] (level|lesion)',t) else t
    keys=[k for k,n,p in ANATOMY if re.search(p,t)]
    suppressed={a for k in keys for a in ANCESTORS.get(k,[])}
    # Explicitly combined head/brain and orbit examinations keep both regions.
    if re.search(r'\borbits? and (the )?(brain|head)|\b(brain|head) and (the )?orbits?',t):suppressed.discard('brain')
    keys=[k for k in keys if k not in suppressed]
    if 'whole_body' in keys:return ['whole_body']
    if pathology:
        if 'chest' in keys and re.search(r'\blung',t):keys[keys.index('chest')]='lung'
        if 'chest' in keys and re.search(r'\bpleur',t):keys[keys.index('chest')]='pleura'
        # A skin biopsy on a limb samples skin, not the underlying long bone.
        if 'skin' in keys:keys=['skin']
        elif 'lymph_node' in keys:keys=['lymph_node']
        elif 'muscle' in keys:keys=['muscle']
        elif 'nerve' in keys:keys=['nerve']
    return keys
ANATOMY_DICT.update(lung='Lung',pleura='Pleura')

SPECIMENS=[
 ('CSF',r'\b(csf|cerebrospinal fluid)\b'),('Urine',r'\b(urine|urinary)\b'),
 ('Serum',r'\bserum\b'),('Plasma',r'\bplasma\b'),('Whole blood',r'\bwhole blood\b'),
 ('Blood',r'\b(blood|hemoculture)\b'),('Stool',r'\b(stool|fecal|faecal|feces|faeces)\b'),
 ('Sputum',r'\bsputum\b'),('Bronchoalveolar lavage',r'\b(bronchoalveolar|bal fluid|bal sample)\b'),
 ('Pleural fluid',r'\bpleural (fluid|effusion|aspirat)'),('Ascitic / peritoneal fluid',r'\b(ascitic fluid|ascites|peritoneal fluid)\b'),
 ('Synovial fluid',r'\bsynovial fluid\b'),('Pericardial fluid',r'\bpericardial fluid\b'),
 ('Saliva',r'\b(saliva|salivary)\b'),('Bone marrow aspirate',r'\bmarrow aspirat'),
 ('Tissue',r'\b(tissue|biopsy|resected|resection)\b'),('Swab',r'\bswab\b'),
]

def parameters(row,text=None):
    raw=row.get('raw_test_name','') if text is None else text;t=norm(raw);h=row.get('explicit_hints',{})
    out={};evidence={}
    sp=[n for n,p in SPECIMENS if re.search(p,t)]
    if 'Blood' in sp and len(sp)>1 and re.search(r'\b(white blood cell|red blood cell|blood urea nitrogen)',t):sp.remove('Blood')
    if len(sp)>1 and 'Blood' in sp and any(v in sp for v in ['Whole blood','Serum','Plasma']):sp.remove('Blood')
    # "blood urea nitrogen" names the analyte and does not prove specimen type.
    if 'Blood' in sp and re.search(r'\bblood urea nitrogen\b',t) and not re.search(r'\b(whole blood|blood sample)\b',t):sp.remove('Blood')
    if len(sp)==1:out['specimen']=sp[0];evidence['specimen']='explicit source name'
    elif len(sp)>1:out['specimen_mentions']=sp
    if re.search(r'\bbilateral|\bboth (eyes|ears|knees|hands|feet|sides)',t):out['laterality']='bilateral'
    elif re.search(r'\bleft\b',t) and not re.search(r'\bright\b',t):out['laterality']='left'
    elif re.search(r'\bright\b',t) and not re.search(r'\bleft\b',t):out['laterality']='right'
    elif re.search(r'\bleft\b',t) and re.search(r'\bright\b',t):out['laterality']='both mentioned; combination not inferred'
    if re.search(r'\b(with and without|without and with|pre and post|before and after)\b.{0,16}\b(contrast|gadolinium)',t):out['contrast']='without_and_with'
    elif re.search(r'\b(non ?contrast|unenhanced|without (iv |intravenous |gadolinium )?contrast)\b',t):out['contrast']='without'
    elif re.search(r'\b(contrast enhanced|contrast enhancement|post contrast|post gadolinium|gadolinium enhanced|with gadolinium|with contrast|enhanced ct|enhanced mri|cect)\b',t):out['contrast']='with'
    if re.search(r'\b(intravenous|iv contrast)\b',t):out['contrast_route']='intravenous'
    elif re.search(r'\boral contrast\b',t):out['contrast_route']='oral'
    if re.search(r'\bquantitative|\bviral load\b|\bcopies\b',t):out['qualitative_or_quantitative']='quantitative'
    elif re.search(r'\bqualitative\b',t):out['qualitative_or_quantitative']='qualitative'
    if re.search(r'\b(24 h|24 hour|24hour)\b',t):out['collection_duration']='24 hours'
    elif re.search(r'\bspot\b',t):out['collection_duration']='spot'
    duration=re.search(r'\b(\d+) (hour|minute|day|h|min)s?\b',t)
    if duration:out['duration']=duration.group(0)
    if h.get('duration'):out['duration']=h['duration']
    if re.search(r'\bfasting\b',t):out['timing']='fasting'
    if re.search(r'\b(postprandial|after meal)\b',t):out['timing']='postprandial'
    if re.search(r'\bbiopsy\b',t):out['specimen_collection']='biopsy'
    if re.search(r'\bresection|\bresected|\bexcision|\bexcised',t):out['specimen_collection']='resection / excision'
    if re.search(r'\bfine needle|\bfna\b',t):out['specimen_collection']='fine-needle aspiration'
    if re.search(r'\bcore (needle|biopsy)|\btrephine',t):out['specimen_collection']='core / trephine biopsy'
    view=h.get('view');stain=h.get('stain')
    if view:out['source_view']=view
    if stain:out['source_stain']=stain
    seq=re.findall(r'\b(t1|t2|flair|dwi|adc|swi|stir|diffusion weighted|perfusion weighted)\b',t)
    if seq:out['acquisition_sequences']=sorted(set(seq))
    viewwords=re.findall(r'\b(axial|coronal|sagittal|lateral|anteroposterior|posteroanterior|oblique|ap|pa)\b',t)
    if viewwords:out['acquisition_views']=sorted(set(viewwords))
    for name,pattern in [('PCR',r'\b(pcr|polymerase chain reaction)\b'),('ELISA',r'\b(elisa|enzyme linked immunosorbent)\b'),('Western blot',r'\bwestern blot\b'),('Flow cytometry',r'\bflow cytometr'),('Immunofluorescence',r'\bimmunofluorescen')]:
        if re.search(pattern,t):out['method']=name
    if re.search(r'\bhigh sensitivity|\bhigh sensitive|\bhs (troponin|ctn)',t):out['sensitivity_class']='high sensitivity'
    return out

IMAGING_MODALITIES=[
 ('pet_ct','PET/CT','Nuclear medicine',r'\b(pet ct|petct|positron emission tomography.{0,30}computed tomography)\b',('radiopharmaceutical',)),
 ('pet_mri','PET/MRI','Nuclear medicine',r'\b(pet mri|pet mr)\b',('radiopharmaceutical',)),
 ('spect_ct','SPECT/CT','Nuclear medicine',r'\bspect ct\b',('radiopharmaceutical',)),
 ('mrcp','MR cholangiopancreatography','Magnetic resonance imaging',r'\b(mrcp|magnetic resonance cholangiopancreatogra)',()),
 ('mra','MR angiography','MR angiography and venography',r'\b(mra|mr angiogra|magnetic resonance angiogra)',('contrast',)),
 ('mrv','MR venography','MR angiography and venography',r'\b(mrv|mr venogra|magnetic resonance venogra)',('contrast',)),
 ('mr_enterography','MR enterography','Magnetic resonance imaging',r'\b(mr|magnetic resonance) enterogra',('contrast',)),
 ('fmri','Functional MRI','Magnetic resonance imaging',r'\b(fmri|functional mri|functional magnetic resonance)',('task_protocol',)),
 ('mrs','MR spectroscopy','Magnetic resonance imaging',r'\b(mrs|mr spectroscop|magnetic resonance spectroscop)',('anatomic_region',)),
 ('cta','CT angiography','CT angiography and venography',r'\b(cta|ct angiogra|computed tomograph\w* angiogra)',('contrast',)),
 ('ctv','CT venography','CT angiography and venography',r'\b(ctv|ct venogra|computed tomograph\w* venogra)',('contrast',)),
 ('ct_perfusion','CT perfusion','Computed tomography',r'\b(ct perfusion|perfusion ct)',('contrast',)),
 ('hrct','High-resolution CT','Computed tomography',r'\b(hrct|high resolution (ct|computed))',('contrast',)),
 ('ct_enterography','CT enterography','Computed tomography',r'\b(ct|computed tomograph\w*) enterogra',('contrast',)),
 ('ct_urography','CT urography','Computed tomography',r'\b(ct|computed tomograph\w*) urogr',('contrast',)),
 ('ct','CT','Computed tomography',r'\b(ct\b|cect\b|computed tomogra|computerized tomogra)',('contrast',)),
 ('mri','MRI','Magnetic resonance imaging',r'\b(mri|mr|magnetic resonance|nmr)\b',('contrast',)),
 ('octa','Optical coherence tomography angiography','Ophthalmic imaging',r'\b(octa|optical coherence tomograph\w* angiogra)',('laterality',)),
 ('oct','Optical coherence tomography','Ophthalmic imaging',r'\b(oct|optical coherence tomogra)',('laterality','scan_protocol')),
 ('fluorescein','Fundus fluorescein angiography','Ophthalmic imaging',r'\b(fluorescein angiogra\w*|fundus fluorescein|ffa)\b',('laterality',)),
 ('icg','Indocyanine-green angiography','Ophthalmic imaging',r'\b(indocyanine green|icg angiogra)',('laterality',)),
 ('fundus_photo','Fundus photography','Ophthalmic imaging',r'\bfundus (photo|image)|\bretinal photo',('laterality',)),
 ('fundus_af','Fundus autofluorescence imaging','Ophthalmic imaging',r'\b(fundus autofluorescen|autofluorescence imag)',('laterality',)),
 ('ophthalmic_us','Ophthalmic ultrasound','Ophthalmic imaging',r'\b(b scan|a scan|ultrasound biomicroscop|ocular ultraso|ophthalmic ultraso)',('laterality','scan_protocol')),
 ('duplex','Vascular duplex ultrasound','Doppler and vascular ultrasonography',r'\bduplex\b',('vascular_target','laterality')),
 ('doppler','Doppler ultrasound','Doppler and vascular ultrasonography',r'\bdoppler\b',('anatomic_region','doppler_mode')),
 ('ultrasound','Ultrasound','Ultrasonography',r'\b(ultraso\w*|sonogra\w*|echogra\w*|usg|us)\b',('extent_or_protocol',)),
 ('mammography','Mammography','Mammography',r'\bmammogra',('laterality','screening_or_diagnostic')),
 ('cbct','Cone-beam CT','Dental and maxillofacial imaging',r'\b(cone beam|cbct)',()),
 ('panoramic','Panoramic dental radiography','Dental and maxillofacial imaging',r'\b(panoramic|orthopantomo\w*|opg)\b',()),
 ('pet','PET','Nuclear medicine',r'\b(pet\b|positron emission tomogra)',('radiopharmaceutical',)),
 ('spect','SPECT','Nuclear medicine',r'\b(spect\b|single photon emission)',('radiopharmaceutical',)),
 ('scintigraphy','Scintigraphy','Nuclear medicine',r'\b(scintigra\w*|radionuclide|nuclear medicine|bone scan|isotope scan|radioisotope|mibi scan)\b',('radiopharmaceutical','protocol')),
 ('dxa','DXA bone densitometry','Bone densitometry',r'\b(dexa|dxa|dual energy x ray absorptio|bone densitometr)',('anatomic_region',)),
 ('angiography','Catheter angiography','Catheter angiography',r'\b(angiogra\w*|arteriogra\w*|digital subtraction angiogra|dsa)\b',('vascular_target',)),
 ('fluoroscopy','Fluoroscopic examination','Fluoroscopy',r'\b(fluoroscop\w*|barium|contrast swallow|esophagogram|esophagography|hysterosalpingogra\w*|cystogra\w*|urethrogra\w*|fistulogra\w*|sialogra\w*|intravenous urography|intravenous pyelogra\w*|ivp)\b',('protocol',)),
 ('xray','Radiography','Radiography',r'\b(x rays?|xrays?|radiogra\w*|roentgen\w*|plain film|skeletal survey|bone survey)\b',('views',)),
 ('dermoscopy','Dermoscopy','Dermatologic imaging',r'\b(dermoscop\w*|dermatoscop\w*|trichoscop\w*)\b',('target_site',)),
]
