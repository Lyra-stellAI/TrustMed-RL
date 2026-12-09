"""Additional explicit clinical order names and conservative unspecified families."""
from order_specs import LAB,EXAMS,IHC_MARKERS,lab,exam

EXTRA_ALIASES={
 'cbc':'Complete blood cell count|Complete hemogram|Complete haemogram|Blood counts|Blood cell counts|Full blood examination|Full blood picture',
 'wbc':'Total leukocyte count|Total leucocyte count|Total white blood cell count|Total white cell count|Peripheral white blood cell count|Peripheral leukocyte count|White blood cells|Total leukocytes|TLC',
 'differential':'Differential leukocyte count|Differential white blood cell count|Leukocyte differential count|Differential count of leukocytes|Differential blood count',
 'ana':'Anti nuclear antibody|Anti nuclear antibodies|Antinuclear factor',
 'hepatic_panel':'Hepatic function tests|Hepatic function|Liver function testing|Liver function test',
 'ggt':'Gamma glutamyl transferase|Gamma glutamyl transpeptidase|Gamma GT',
 'ldl':'Low density lipoprotein cholesterol|Low density lipoprotein',
 'hdl':'High density lipoprotein cholesterol|High density lipoprotein',
 'vdrl':'Venereal Disease Research Laboratory test|Venereal Disease Research Laboratory',
 'urinalysis':'Urine examination|Urine analysis|Routine urine analysis|Routine urinalysis|Routine urine|Urine routine microscopy|Routine urine tests',
 'urine_protein':'24 hour urine protein excretion|Urine protein excretion',
 'blood_smear':'Peripheral blood smear examination|Peripheral blood morphology|Peripheral smear examination',
 'hcv_serology':'Hepatitis C virus serology','hbv_serology':'Hepatitis B virus serology',
 'hcv_unspecified':'Hepatitis C virus test|Hepatitis C virus testing','hbv_unspecified':'Hepatitis B virus test|Hepatitis B virus testing',
 'hiv_unspecified':'HIV screening|Human immunodeficiency virus screening',
 'hbsag':'Hepatitis B virus surface antigen','anti_tpo':'Anti thyroid peroxidase antibodies|Anti thyroid peroxidase antibody',
 'afb_smear':'Acid fast bacilli smear|Acid fast bacilli staining',
 'folate':'Folic acid','tsh':'Thyroid stimulating hormone assay',
 'tuberculin':'Tuberculin test|Mantoux|PPD',
 'ck_mb':'Creatine kinase MB fraction|Creatine phosphokinase MB|CK MB isoenzyme',
 'nt_probnp':'N terminal pro brain natriuretic peptide|N terminal pro B type natriuretic peptide',
}
for s in LAB:
    if s['key'] in EXTRA_ALIASES:s['aliases']+=EXTRA_ALIASES[s['key']].split('|')
    if s['key']=='bacterial_culture':s['aliases']=['Bacterial culture']
    if s['key']=='protein':s['aliases']+=['Serum protein','Plasma protein']
    if s['key']=='troponin_i':s['required']+=['sensitivity_class']
    if s['key']=='troponin_t':s['required']+=['sensitivity_class']
    if s['key']=='hcg':s['required']+=['qualitative_or_quantitative']
    if s['key']=='renin':s['required']+=['activity_or_concentration']
    if s['key']=='testosterone':s['required']+=['free_or_total']
    if s['key']=='ck_mb':s['required']+=['mass_or_activity']
    if s['key']=='differential':s['aliases']+=['Differential','White blood cell differential count']
    if s['key']=='cbc':s['aliases']+=['Blood cell count','Routine hemogram','Routine haemogram']
    if s['key']=='urine_pcr':s['aliases']+=['Urine protein to creatinine ratio','Spot urine protein to creatinine ratio']
    if s['key']=='urinalysis':s['aliases']+=['Urine routine examination']
    if s['key']=='vitamin_d_25oh':s['aliases']+=['25 hydroxy vitamin D']
    if s['key']=='ana':s['aliases']+=['Antinuclear antibody titer']
    if s['key']=='dsdna':s['aliases']+=['Double stranded DNA antibody']
    if s['key']=='hepatic_panel':s['aliases']+=['Liver tests','Liver biochemical tests']
    if s['key']=='cmp':s['aliases']+=['Complete metabolic panel']
    if s['key']=='hiv_ag_ab':s['aliases']+=['HIV antigen and antibody','HIV 1 2 antigen and antibody']
    if s['key']=='ige':s['aliases']+=['Total immunoglobulin E','Total IgE']

for s in EXAMS:
    if s['key']=='ecg_12lead':s['name']='12-lead electrocardiogram'
    if s['key']=='upper_endo':s['pattern']+=r'|\b(gastric endoscop|upper digestive tract endoscop)'
    if s['key']=='colonoscopy':s['pattern']+=r'|\bcolonic endoscop'
    if s['key']=='bronchoscopy':s['pattern']+=r'|\b(bronchofibroscop|fibrobronchoscop)'
    if s['key']=='laryngoscopy':s['pattern']+=r'|\b(laryngeal endoscop|nasopharyngolaryngoscop)'
    if s['key']=='pft':s['pattern']+=r'|\blung function test'
    if s['key']=='emg_ncs':s['pattern']+=r'|\belectromyogra.{0,30}neurogra'

lab('hla_b27','HLA-B27 typing','HLA and transplantation testing','HLA B27|HLA B 27','order',('specimen','method'))
lab('semen','Semen analysis','Reproductive laboratory studies','Semen analysis','panel',('collection_parameters',))
lab('scc_antigen','Squamous-cell carcinoma antigen','Tumor markers','Squamous cell carcinoma antigen|SCC antigen')
lab('organic_acids','Urine organic-acid analysis','Biochemical genetics','Urine organic acids|Urinary organic acids|Urine organic acid analysis')
lab('anti_sm','Anti-Smith antibody','Immunology and autoantibodies','Anti Sm antibody|Anti Smith antibody|Smith antibody')
lab('dheas','Dehydroepiandrosterone sulfate','Endocrinology','Dehydroepiandrosterone sulfate|DHEAS|DHEA S')
lab('stool_exam','Stool examination — components unspecified','Stool studies','Stool examination|Stool analysis|Routine stool examination','partial_order',('test_components',))
lab('fish_unspecified','Fluorescence in situ hybridization — target unspecified','Cytogenetics','Fluorescence in situ hybridization|FISH','partial_order',('target','specimen'))
lab('urine_output','Urine-output observation','Bedside observations','Urine output|Urine output monitoring','result_component',())
lab('csf_appearance','CSF appearance','CSF and other body fluids','Cerebrospinal fluid appearance|CSF appearance','result_component',(),('csf_analysis',))

exam('csf_opening_pressure','CSF opening-pressure measurement','Diagnostic procedures','Diagnostic sampling',r'\b(csf|cerebrospinal fluid) opening pressure',('patient_position','lumbar_puncture_context'))
exam('petrosal_sampling','Inferior petrosal sinus sampling','Diagnostic procedures','Diagnostic sampling',r'\bpetrosal sinus sampl',('stimulation_protocol','laterality'))
exam('lower_endo','Lower gastrointestinal endoscopy — extent unspecified','Diagnostic procedures','Gastrointestinal endoscopy',r'\blower (gastrointestinal|gi) endoscop',('extent',),'partial_order')
exam('gi_endo','Gastrointestinal endoscopy — extent unspecified','Diagnostic procedures','Gastrointestinal endoscopy',r'^gastrointestinal endoscop',('extent',),'partial_order')
exam('enteroscopy','Enteroscopy','Diagnostic procedures','Gastrointestinal endoscopy',r'\b(enteroscop|double balloon endoscop|single balloon endoscop)',('approach','device'))
exam('esophagoscopy','Esophagoscopy','Diagnostic procedures','Gastrointestinal endoscopy',r'\besophageal endoscop|\besophagoscop')
exam('upper_gi_fluoro','Upper gastrointestinal contrast fluoroscopy','Imaging','Fluoroscopy',r'\bupper (gastrointestinal|gi) (contrast|series)|\bbarium meal',('contrast_agent',))
exam('small_bowel_follow','Small-bowel follow-through','Imaging','Fluoroscopy',r'\bsmall bowel (follow through|series)',('contrast_agent',))
exam('confocal_cornea','In-vivo corneal confocal microscopy','Imaging','Ophthalmic imaging',r'\bcorneal confocal|\bconfocal.{0,30}cornea',('laterality',))
exam('fundoscopy','Funduscopic examination','Clinical assessments','Ophthalmic assessments',r'\bfundus (examin|biomicroscop)|\bfundoscop',('laterality','dilation'),'assessment')
exam('blink_reflex','Blink-reflex study','Physiologic','Neurophysiology',r'\bblink reflex',('laterality',))
exam('f_wave','F-wave study','Physiologic','Neurophysiology',r'\bf wave study',('nerve','laterality'))
exam('abi','Ankle-brachial pressure index','Physiologic','Vascular function',r'\bankle brachial',('laterality','rest_or_exercise'))
exam('caloric','Vestibular caloric test','Physiologic','Vestibular testing',r'\bcaloric test',('laterality',))
exam('ishihara','Ishihara color-vision test','Physiologic','Ophthalmic function',r'\bishihara',('laterality',))
exam('microperimetry','Microperimetry','Physiologic','Ophthalmic function',r'\bmicroperimetr',('laterality',))
exam('drug_ecg','Electrocardiographic drug-provocation test','Physiologic','Cardiac electrophysiology',r'\b(ecg|electrocardiogram).{0,30}drug challenge|\b(epinephrine|ajmaline|flecainide) provocation',('agent','protocol','monitoring'))
exam('general_neuropsych','Neuropsychological testing — battery unspecified','Clinical assessments','Standardized assessment instruments',r'\bneuropsycholog|\bneuropsychometric',('test_battery',),'partial_order')
exam('snsb','Seoul Neuropsychological Screening Battery','Clinical assessments','Standardized assessment instruments',r'\bseoul neuropsychological',('instrument_version',),'assessment')

IHC_MARKERS.update({'GCDFP-15':r'\b(gcdfp ?15|gross cystic disease fluid protein ?15)\b','IgA':r'\b(iga|immunoglobulin a)\b','IgM':r'\b(igm|immunoglobulin m)\b'})
IHC_MARKERS['IgG']=r'\b(igg|immunoglobulin g)\b'

for key,name,l2,aliases in [
 ('ace','Angiotensin-converting enzyme','Enzymes and metabolic chemistry','Angiotensin converting enzyme|ACE|ACE level'),
 ('s_il2r','Soluble interleukin-2 receptor','Immunology and autoantibodies','Soluble interleukin 2 receptor|sIL2R|Soluble IL 2 receptor'),
 ('haptoglobin','Haptoglobin','Hematology','Haptoglobin'),
 ('aldolase','Aldolase','Enzymes and metabolic chemistry','Aldolase'),
 ('homocysteine','Homocysteine','Nutrition and trace elements','Homocysteine|Total homocysteine'),
 ('nse','Neuron-specific enolase','Tumor markers','Neuron specific enolase|NSE'),
 ('chromogranin','Chromogranin A','Tumor markers','Chromogranin A'),
 ('calcitonin','Calcitonin','Endocrinology','Calcitonin'),
 ('ada','Adenosine deaminase','Enzymes and metabolic chemistry','Adenosine deaminase|ADA'),
 ('aso','Antistreptolysin O antibody','Bacteriology','Antistreptolysin O titer|Antistreptolysin O|ASO titer|ASOT'),
 ('bilirubin_indirect','Indirect bilirubin','Liver and protein chemistry','Indirect bilirubin|Unconjugated bilirubin'),
 ('globulin','Globulin','Liver and protein chemistry','Globulin'),
 ('total_testosterone','Total testosterone','Endocrinology','Total testosterone'),
 ('free_testosterone','Free testosterone','Endocrinology','Free testosterone'),
 ('renin_activity','Renin activity','Endocrinology','Renin activity|Plasma renin activity|PRA'),
 ('renin_concentration','Direct renin concentration','Endocrinology','Direct renin concentration|Renin concentration'),
 ('fdp','Fibrin degradation products','Coagulation','Fibrin degradation products|Fibrinogen degradation products|FDP'),
 ('dat','Direct antiglobulin test','Transfusion testing','Direct Coombs test|Direct antiglobulin test|DAT'),
 ('iat','Indirect antiglobulin test','Transfusion testing','Indirect Coombs test|Indirect antiglobulin test|IAT'),
 ('blood_group','ABO/Rh blood typing','Transfusion testing','ABO Rh blood group|ABO and Rh blood group|Blood group and Rh type'),
 ('antibody_screen','Red-cell antibody screen','Transfusion testing','Red cell antibody screen|Blood antibody screen'),
 ('hemoglobin_electrophoresis','Hemoglobin electrophoresis','Hemoglobinopathy testing','Hemoglobin electrophoresis|Haemoglobin electrophoresis'),
 ('creatinine_clearance','Creatinine clearance','Renal chemistry','Creatinine clearance|Creatinine clearance rate'),
 ('urine_dipstick','Urine dipstick','Urine studies','Urine dipstick|Urinalysis dipstick'),
 ('bleeding_time','Bleeding time','Coagulation','Bleeding time'),
 ('widal','Widal test','Bacteriology','Widal test|Widal'),
 ('lupus_anticoagulant','Lupus anticoagulant testing','Coagulation','Lupus anticoagulant|Lupus anticoagulant testing'),
 ('anticardiolipin','Anticardiolipin antibody','Immunology and autoantibodies','Anticardiolipin antibody|Anticardiolipin antibodies|Anti cardiolipin antibody'),
 ('anti_b2gp','Beta-2-glycoprotein I antibody','Immunology and autoantibodies','Anti beta 2 glycoprotein I antibody|Beta 2 glycoprotein I antibody'),
 ('protein_c','Protein C testing','Coagulation','Protein C'),('protein_s','Protein S testing','Coagulation','Protein S'),
 ('antithrombin','Antithrombin testing','Coagulation','Antithrombin|Antithrombin III'),
 ('urine_drug_screen','Urine drug screen','Toxicology and drug monitoring','Urine drug screen|Urine toxicology screen|Urinary toxicology'),
 ('galactomannan','Aspergillus galactomannan antigen','Mycology','Galactomannan|Aspergillus galactomannan|Galactomannan antigen'),
 ('beta_d_glucan','Beta-D-glucan','Mycology','Beta D glucan|1 3 beta D glucan'),
 ('cryptococcal_antigen','Cryptococcal antigen','Mycology','Cryptococcal antigen|Cryptococcus antigen'),
 ('csf_protein','CSF protein measurement','CSF and other body fluids','Cerebrospinal fluid protein|CSF protein|CSF total protein'),
 ('csf_glucose','CSF glucose measurement','CSF and other body fluids','Cerebrospinal fluid glucose|CSF glucose'),
 ('urine_culture','Urine culture','Bacteriology','Urine culture|Urine cultures|Urinary culture'),
 ('blood_culture','Blood culture','Bacteriology','Blood culture|Blood cultures|Hemoculture'),
 ('sputum_culture','Respiratory / sputum culture','Bacteriology','Sputum culture|Sputum cultures|Respiratory culture'),
 ('csf_culture','CSF culture','Bacteriology','CSF culture|CSF cultures|Cerebrospinal fluid culture'),
]:lab(key,name,l2,aliases)

for key,name,l2,aliases,required in [
 ('culture_unspecified','Culture — organism group unspecified','Microbiology methods','Culture|Cultures|Microbial culture',('specimen','organism_group')),
 ('coombs_unspecified','Antiglobulin testing — direct or indirect unspecified','Transfusion testing','Coombs test|Antiglobulin test',('direct_or_indirect',)),
 ('complement_panel','Complement testing — components unspecified','Immunology and autoantibodies','Complement levels|Complement|Complement profile',('test_components',)),
 ('antiphospholipid_panel','Antiphospholipid antibody testing — markers unspecified','Immunology and autoantibodies','Antiphospholipid antibodies|Antiphospholipid antibody',('markers','isotypes')),
 ('thyroxine_unspecified','Thyroxine — free or total unspecified','Endocrinology','Thyroxine|T4',('free_or_total',)),
 ('t3_unspecified','Triiodothyronine — free or total unspecified','Endocrinology','Triiodothyronine|T3',('free_or_total',)),
 ('thyroid_hormones','Thyroid hormones — analytes unspecified','Endocrinology','Thyroid hormone levels|Thyroid hormones',('analytes',)),
 ('gfr','Glomerular filtration assessment — method unspecified','Renal chemistry','Glomerular filtration rate|GFR',('measured_or_estimated','method')),
 ('protein_electrophoresis','Protein electrophoresis — specimen unspecified','Immunoglobulins and protein studies','Protein electrophoresis|Electrophoresis',('specimen',)),
 ('cardiac_enzyme_panel','Cardiac enzyme / biomarker panel — analytes unspecified','Cardiac and muscle markers','Cardiac enzymes|Cardiac enzyme profile|Cardiac markers|Cardiac biomarkers',('analytes',)),
 ('transaminases','Aminotransferases — analytes unspecified','Liver and protein chemistry','Transaminases|Aminotransferases',('analytes',)),
 ('hepatitis_panel','Hepatitis panel — viruses / markers unspecified','Virology','Hepatitis panel|Hepatitis serology|Hepatitis viral markers|Viral hepatitis markers',('viruses','markers')),
 ('autoantibody_panel','Autoantibody panel — markers unspecified','Immunology and autoantibodies','Autoantibodies|Autoantibody testing|Autoimmune serology|Autoimmune profile|Autoimmune screen',('markers',)),
 ('pleural_analysis','Pleural-fluid analysis — components unspecified','CSF and other body fluids','Pleural fluid analysis|Pleural fluid examination',('test_components',)),
 ('ascitic_analysis','Ascitic-fluid analysis — components unspecified','CSF and other body fluids','Ascitic fluid analysis|Ascitic fluid examination',('test_components',)),
 ('sputum_afb','Mycobacterial testing — method unspecified','Mycobacteriology','Sputum acid fast bacilli testing|Acid fast bacilli testing',('method','specimen')),
 ('flow_unspecified','Flow cytometry — panel unspecified','Flow cytometry and immunophenotyping','Flow cytometry|Bone marrow flow cytometry|Peripheral blood flow cytometry|Immunophenotyping',('panel','specimen')),
 ('malaria_unspecified','Malaria testing — method unspecified','Parasitology','Malaria test|Malaria testing|Malaria screen',('method','specimen')),
]:lab(key,name,l2,aliases,'partial_order',required)

for key,name,aliases,parents in [
 ('transferrin_sat','Transferrin saturation','Transferrin saturation',('iron','tibc')),
 ('anion_gap','Anion gap','Anion gap',('electrolyte_panel',)),
 ('corrected_ca','Albumin-adjusted calcium','Corrected calcium|Corrected serum calcium|Adjusted calcium',('calcium_total','albumin')),
 ('fev1','Forced expiratory volume in one second','FEV1|Forced expiratory volume in 1 second|Forced expiratory volume in one second',()),
 ('fvc','Forced vital capacity','FVC|Forced vital capacity',()),
]:lab(key,name,'Calculated and derived results',aliases,'result_component',(),parents)

# Exact marker isoforms must not be collapsed into the unsuffixed CD family.
for marker in ['CD1','CD79']:IHC_MARKERS[marker]=r'\b'+marker.lower()+r'\b'
IHC_MARKERS['CD1a']=r'\bcd ?1a\b';IHC_MARKERS['CD79a']=r'\bcd ?79a\b';IHC_MARKERS['CD79b']=r'\bcd ?79b\b'
IHC_MARKERS.update({
 'WT1':r'\bwt ?1\b','ERG':r'\berg\b','Calretinin':r'\bcalretinin\b','CAIX':r'\b(ca ?ix|carbonic anhydrase ?9)\b',
 'HBME-1':r'\bhbme ?1\b','HHV8':r'\b(hhv ?8|human herpesvirus ?8)\b','NUT':r'\bnut\b',
 'IgG':r'\bigg\b','IgG4':r'\bigg ?4\b','Kappa light chain':r'\bkappa\b','Lambda light chain':r'\blambda\b',
 'SF1':r'\bsf ?1\b','Cytokeratin 5/6':r'\b(ck ?5 ?6|cytokeratin ?5 ?6)\b',
 'Cytokeratin 8/18':r'\b(ck ?8 ?18|cytokeratin ?8 ?18)\b','Cytokeratin 19':r'\b(ck ?19|cytokeratin ?19)\b',
 'Cytokeratin 18':r'\b(ck ?18|cytokeratin ?18)\b','Cytokeratin 5':r'\b(ck ?5|cytokeratin ?5)\b',
 'Cytokeratin 6':r'\b(ck ?6|cytokeratin ?6)\b',
})

exam('pulse_ox','Pulse oximetry','Physiologic','Bedside physiologic monitoring',r'\bpulse oximetr|\boxygen saturation measurement',queries=('Pulse oximetry',))
exam('right_heart_cath','Right-heart catheterization','Diagnostic procedures','Invasive hemodynamics',r'\bright heart catheter',queries=('Catheterization of right heart',))
exam('cardiac_cath','Cardiac catheterization — chambers / procedure unspecified','Diagnostic procedures','Invasive hemodynamics',r'\bcardiac catheter|\bheart catheter',('procedure_scope',),'partial_order',('Cardiac catheterization',))
exam('nasal_endoscopy','Nasal endoscopy','Diagnostic procedures','Airway endoscopy',r'\bnasal endoscop|\bnasoendoscop',queries=('Endoscopy of nose',))
exam('laparoscopy','Diagnostic laparoscopy','Diagnostic procedures','Surgical diagnostic procedures',r'\b(diagnostic )?laparoscop',('diagnostic_or_interventional',),queries=('Laparoscopy',))
exam('endoscopy_unspecified','Endoscopy — route / organ unspecified','Diagnostic procedures','Unspecified endoscopy',r'^endoscop\w*$',('route','organ'),'partial_order',('Endoscopy',))
exam('cardiac_monitor','Cardiac rhythm monitoring','Physiologic','Cardiac rhythm testing',r'\bcardiac (rhythm )?monitor|\btelemetry\b',('monitor_type','duration'))
exam('bronchoscopy_bal','Bronchoscopy with bronchoalveolar lavage','Diagnostic procedures','Airway endoscopy',r'\bbronchoalveolar lavage\b',('lavage_site','specimen_tests'))
exam('bone_age','Radiographic bone-age assessment','Imaging','Radiography',r'\bbone age|\bskeletal maturity',('anatomic_region','laterality'),queries=('Skeletal maturity survey',))

PATHOGENS=[
 ('htlv1','HTLV-1',r'\b(htlv i|htlv 1|human t cell lymphotropic virus 1)\b','Virology'),
 ('htlv2','HTLV-2',r'\b(htlv ii|htlv 2|human t cell lymphotropic virus 2)\b','Virology'),
 ('hav','Hepatitis A virus',r'\b(hav|hepatitis a)\b','Virology'),
 ('hiv','HIV',r'\bhiv\b|\bhuman immunodeficiency virus','Virology'),
 ('hbv','Hepatitis B virus',r'\b(hbv|hepatitis b)\b','Virology'),
 ('hcv','Hepatitis C virus',r'\b(hcv|hepatitis c)\b','Virology'),
 ('cmv','Cytomegalovirus',r'\b(cmv|cytomegalovirus)\b','Virology'),
 ('ebv','Epstein–Barr virus',r'\b(ebv|epstein barr)\b','Virology'),
 ('hsv','Herpes simplex virus',r'\b(hsv|herpes simplex)\b','Virology'),
 ('vzv','Varicella-zoster virus',r'\b(vzv|varicella zoster)\b','Virology'),
 ('sarscov2','SARS-CoV-2',r'\b(sars cov 2|covid 19)\b','Virology'),
 ('influenza','Influenza virus',r'\binfluenza\b','Virology'),
 ('tb','Mycobacterium tuberculosis complex',r'\b(mycobacterium tuberculosis|mtb|tuberculosis)\b','Mycobacteriology'),
 ('hpylori','Helicobacter pylori',r'\b(helicobacter pylori|h pylori)\b','Bacteriology'),
 ('brucella','Brucella',r'\b(brucella\w*|brucellosis)\b','Bacteriology'),
 ('borrelia','Borrelia burgdorferi',r'\b(borrelia burgdorferi|lyme)\b','Bacteriology'),
 ('treponema','Treponema pallidum',r'\b(treponema pallidum|syphilis)\b','Bacteriology'),
 ('leptospira','Leptospira',r'\b(leptospira\w*|leptospirosis)\b','Bacteriology'),
 ('mycoplasma','Mycoplasma pneumoniae',r'\bmycoplasma pneumoniae\b','Bacteriology'),
 ('chlamydia_trachomatis','Chlamydia trachomatis',r'\bchlamydia trachomatis\b','Bacteriology'),
 ('gonorrhoeae','Neisseria gonorrhoeae',r'\b(neisseria gonorrhoeae|gonorrhea|gonorrhoea)\b','Bacteriology'),
 ('toxoplasma','Toxoplasma gondii',r'\b(toxoplasma\w*|toxoplasmosis)\b','Parasitology'),
 ('echinococcus','Echinococcus',r'\b(echinococc\w*|hydatid)\b','Parasitology'),
 ('aspergillus','Aspergillus',r'\baspergill\w*','Mycology'),
 ('cryptococcus','Cryptococcus',r'\bcryptococc\w*','Mycology'),
 ('candida','Candida',r'\bcandida\w*','Mycology'),
 ('rubella','Rubella virus',r'\brubella\b','Virology'),
 ('parvovirus','Parvovirus B19',r'\bparvovirus b19\b','Virology'),
 ('hhv6','Human herpesvirus 6',r'\b(hhv 6|hhv6|human herpesvirus 6)\b','Virology'),
 ('hiv8','Human herpesvirus 8',r'\b(hhv 8|hhv8|human herpesvirus 8)\b','Virology'),
 ('adenovirus','Adenovirus',r'\badenovirus\b','Virology'),
 ('enterovirus','Enterovirus',r'\benterovirus\b','Virology'),
]
