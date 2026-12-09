"""Curated order intents. Local IDs are not LOINC/SNOMED identifiers.

An order intent may require parameters before submission. No institutional
specimen/protocol defaults are inferred from a case's missing details.
"""
from __future__ import annotations

LAB=[]
def lab(key,name,l2,aliases='',role='order',required=('specimen',),parents=()):
    LAB.append(dict(key=key,name=name,L1='Laboratory',L2=l2,aliases=[x.strip() for x in aliases.split('|') if x.strip()],role=role,required=list(required),parent_keys=list(parents)))

lab('cbc','Complete blood count — differential unspecified','Hematology','CBC|FBC|Full blood count|Complete blood count|Hemogram|Haemogram','partial_order',('differential',),('cbc_no_diff','cbc_diff'))
lab('cbc_no_diff','Complete blood count without differential','Hematology','CBC without differential|CBC no differential|Complete blood count without differential','panel',())
lab('cbc_diff','Complete blood count with differential','Hematology','CBC with differential|CBC and differential|Complete blood count with differential|Full blood count and differential|CBC diff','panel',())
lab('blood_smear','Peripheral blood smear review','Hematology','Peripheral blood smear|Peripheral smear|Peripheral blood film|Blood film|Peripheral blood picture|Blood smear microscopy|Peripheral blood smear microscopy|Peripheral blood smear interpretation','order',('specimen',))
lab('manual_diff','Manual leukocyte differential','Hematology','Manual differential|Manual white blood cell differential|Manual leukocyte differential|Manual differential count')
lab('differential','Leukocyte differential — method unspecified','Hematology','White blood cell differential|Leukocyte differential|Differential count|Differential white blood cell count|Peripheral blood differential','partial_order',('method',),('manual_diff','cbc_diff'))
lab('hemoglobin','Hemoglobin measurement','Hematology','Hemoglobin|Haemoglobin|Hb|Hgb|Hemoglobin concentration|Hemoglobin level estimation')
lab('hematocrit','Hematocrit measurement','Hematology','Hematocrit|Haematocrit|Packed cell volume|PCV')
lab('wbc','White blood cell count','Hematology','WBC|White blood cell count|White cell count|Leukocyte count|Leucocyte count')
lab('platelet','Platelet count','Hematology','Platelet count|Platelets|Thrombocyte count|PLT')
lab('reticulocyte','Reticulocyte count','Hematology','Reticulocytes|Reticulocyte count|Reticulocyte percentage')
for key,name,aliases in [
 ('mcv','Mean corpuscular volume','MCV|Mean corpuscular volume|Mean cell volume'),
 ('mch','Mean corpuscular hemoglobin','MCH|Mean corpuscular hemoglobin'),
 ('mchc','Mean corpuscular hemoglobin concentration','MCHC|Mean corpuscular hemoglobin concentration'),
 ('rdw','Red-cell distribution width','RDW|Red cell distribution width'),
 ('rbc_count','Red blood cell count','RBC|RBC count|Red blood cell count|Erythrocyte count'),
 ('mpv','Mean platelet volume','MPV|Mean platelet volume')]:
    lab(key,name,'Hematology',aliases,'result_component',(),('cbc_no_diff','cbc_diff'))
for cell in ['neutrophil','lymphocyte','monocyte','eosinophil','basophil']:
    lab(cell+'_pct',cell.capitalize()+' percentage','Hematology',f'{cell} percentage|{cell}s percentage|{cell} percent|{cell} percent differential count','result_component',(),('cbc_diff','manual_diff'))
    lab(cell+'_count','Absolute '+cell+' count','Hematology',f'Absolute {cell} count|{cell} count|Absolute {cell}s','result_component',(),('cbc_diff','manual_diff'))
lab('esr','Erythrocyte sedimentation rate','Inflammation and infection markers','ESR|Erythrocyte sedimentation rate|Blood sedimentation rate|Blood sedimentation')
lab('crp','C-reactive protein','Inflammation and infection markers','CRP|C reactive protein|C-reactive protein')
lab('hs_crp','High-sensitivity C-reactive protein','Inflammation and infection markers','hsCRP|hs-CRP|High sensitivity C reactive protein|Hypersensitive C reactive protein|Hypersensitivity C reactive protein')
lab('procalcitonin','Procalcitonin','Inflammation and infection markers','Procalcitonin|Procalcitonin measurement')

for key,name,aliases in [
 ('pt','Prothrombin time','PT|Prothrombin time'),('aptt','Activated partial thromboplastin time','aPTT|Activated partial thromboplastin time'),
 ('ptt','Partial thromboplastin time','PTT|Partial thromboplastin time'),('tt','Thrombin time','TT|Thrombin time'),
 ('fibrinogen','Fibrinogen','Fibrinogen'),('d_dimer','D-dimer','D dimer|D-dimer'),
 ('anti_xa','Anti-factor Xa activity','Anti Xa|Anti-factor Xa activity|Anti factor Xa'),
 ('vwf_ag','von Willebrand factor antigen','von Willebrand factor antigen|vWF antigen'),
 ('vwf_activity','von Willebrand factor activity','von Willebrand factor activity|Ristocetin cofactor activity')]:lab(key,name,'Coagulation',aliases)
lab('inr','International normalized ratio','Coagulation','INR|International normalized ratio|International normalized ratio of prothrombin time','result_component',(),('pt',))
lab('coag_panel','Coagulation panel — components unspecified','Coagulation','Coagulation profile|Coagulation panel|Coagulation tests|Coagulation parameters|Clotting screen','partial_order',('panel_definition',))
for factor in ['II','V','VII','VIII','IX','X','XI','XII','XIII']:
    lab('factor_'+factor.lower(),'Coagulation factor '+factor+' activity','Coagulation',f'Factor {factor} activity|Factor {factor} assay|Coagulation factor {factor}')

for key,name,aliases in [
 ('sodium','Sodium','Sodium|Na'),('potassium','Potassium','Potassium|K'),('chloride','Chloride','Chloride'),
 ('bicarbonate','Bicarbonate / total carbon dioxide','Bicarbonate|Total carbon dioxide|Total CO2'),
 ('calcium_total','Total calcium','Total calcium'),('calcium_ionized','Ionized calcium','Ionized calcium|Ionised calcium|Free calcium'),
 ('magnesium','Magnesium','Magnesium'),('phosphate','Inorganic phosphate','Phosphate|Phosphorus|Inorganic phosphate'),
 ('osmolality','Osmolality','Osmolality|Osmolarity')]:lab(key,name,'Electrolytes and minerals',aliases)
lab('calcium','Calcium — fraction unspecified','Electrolytes and minerals','Calcium','partial_order',('specimen','calcium_fraction'),('calcium_total','calcium_ionized'))
for key,name,aliases in [
 ('creatinine','Creatinine','Creatinine'),('urea','Urea','Urea'),('bun','Blood urea nitrogen','BUN|Blood urea nitrogen|Urea nitrogen'),
 ('cystatin_c','Cystatin C','Cystatin C'),('uric_acid','Uric acid','Uric acid|Urate')]:lab(key,name,'Renal chemistry',aliases)
lab('egfr','Estimated glomerular filtration rate','Renal chemistry','eGFR|Estimated glomerular filtration rate|Glomerular filtration rate estimated','result_component',(),('creatinine','cystatin_c'))
lab('renal_panel','Renal function panel — composition unspecified','Renal chemistry','Renal function tests|Renal function panel|Renal profile|Kidney function tests|Renal parameters','partial_order',('panel_definition',))
for key,name,aliases in [
 ('alt','Alanine aminotransferase','ALT|Alanine aminotransferase|Alanine transaminase|SGPT|Serum glutamic pyruvic transaminase'),
 ('ast','Aspartate aminotransferase','AST|Aspartate aminotransferase|Aspartate transaminase|SGOT|Serum glutamic oxaloacetic transaminase'),
 ('alp','Alkaline phosphatase','ALP|Alkaline phosphatase'),('ggt','Gamma-glutamyltransferase','GGT|Gamma glutamyltransferase|Gamma glutamyl transpeptidase'),
 ('bilirubin_total','Total bilirubin','Total bilirubin'),('bilirubin_direct','Direct bilirubin','Direct bilirubin|Conjugated bilirubin'),
 ('albumin','Albumin','Albumin'),('protein_total','Total protein','Total protein'),('ammonia','Ammonia','Ammonia')]:lab(key,name,'Liver and protein chemistry',aliases)
lab('bilirubin','Bilirubin — fraction unspecified','Liver and protein chemistry','Bilirubin','partial_order',('bilirubin_fraction','specimen'),('bilirubin_total','bilirubin_direct'))
lab('hepatic_panel','Hepatic function panel','Liver and protein chemistry','Liver function tests|Liver function panel|Liver panel|Liver profile|Hepatic function panel|Hepatic profile|Liver biochemistry','panel',('panel_definition',))
lab('protein','Protein measurement — fraction unspecified','Liver and protein chemistry','Protein|Proteins|Serum proteins','partial_order',('specimen','protein_fraction'),('protein_total','albumin'))
for key,name,aliases in [('glucose','Glucose','Glucose|Blood glucose|Blood sugar'),('hba1c','Hemoglobin A1c','HbA1c|Glycated hemoglobin|Glycosylated hemoglobin|Hemoglobin A1c'),('fructosamine','Fructosamine','Fructosamine'),('ketones','Ketones','Ketones|Ketone bodies'),('beta_hydroxybutyrate','Beta-hydroxybutyrate','Beta hydroxybutyrate')]:lab(key,name,'Glucose and metabolic chemistry',aliases)
lab('ogtt','Oral glucose tolerance test','Glucose and metabolic chemistry','OGTT|Oral glucose tolerance test|Glucose tolerance test','order',('glucose_load','sampling_schedule'))
for key,name,aliases in [('cholesterol_total','Total cholesterol','Total cholesterol'),('hdl','HDL cholesterol','HDL|HDL cholesterol'),('ldl','LDL cholesterol','LDL|LDL cholesterol'),('triglycerides','Triglycerides','Triglyceride|Triglycerides'),('apob','Apolipoprotein B','ApoB|Apolipoprotein B'),('lpa','Lipoprotein(a)','Lipoprotein a|Lipoprotein(a)|Lp(a)')]:lab(key,name,'Lipids',aliases)
lab('lipid_panel','Lipid panel','Lipids','Lipid profile|Lipid panel','panel',())
for key,name,aliases in [('ck_total','Creatine kinase, total','CK|CPK|Creatine kinase|Creatine phosphokinase|Total creatine kinase|Total CK'),('ck_mb','Creatine kinase MB isoenzyme','CK-MB|CK MB|Creatine kinase MB|Creatine kinase MB isoenzyme'),('troponin_i','Troponin I','Troponin I|Cardiac troponin I|cTnI'),('troponin_t','Troponin T','Troponin T|Cardiac troponin T|cTnT'),('hs_troponin_i','High-sensitivity troponin I','High sensitivity troponin I|hs troponin I|hs cTnI'),('hs_troponin_t','High-sensitivity troponin T','High sensitivity troponin T|hs troponin T|hs cTnT'),('bnp','B-type natriuretic peptide','BNP|B type natriuretic peptide|Brain natriuretic peptide'),('nt_probnp','NT-proBNP','NT proBNP|N terminal pro B type natriuretic peptide'),('myoglobin','Myoglobin','Myoglobin')]:lab(key,name,'Cardiac and muscle markers',aliases)
lab('troponin','Troponin — analyte unspecified','Cardiac and muscle markers','Troponin|Cardiac troponin','partial_order',('analyte','sensitivity_class'),('troponin_i','troponin_t','hs_troponin_i','hs_troponin_t'))
for key,name,aliases in [('ldh','Lactate dehydrogenase','LDH|Lactate dehydrogenase|Lactic dehydrogenase'),('amylase','Amylase','Amylase'),('lipase','Lipase','Lipase'),('lactate','Lactate','Lactate|Lactic acid')]:lab(key,name,'Enzymes and metabolic chemistry',aliases)
lab('bmp','Basic metabolic panel','Electrolytes and minerals','BMP|Basic metabolic panel','panel',('panel_definition',))
lab('cmp','Comprehensive metabolic panel','Liver and protein chemistry','CMP|Comprehensive metabolic panel','panel',('panel_definition',))
lab('electrolyte_panel','Electrolyte panel','Electrolytes and minerals','Electrolytes|Serum electrolytes|Electrolyte panel','panel',('panel_definition',))

for key,name,aliases in [
 ('tsh','Thyroid-stimulating hormone','TSH|Thyroid stimulating hormone|Thyrotropin'),('free_t4','Free thyroxine','Free T4|FT4|Free thyroxine'),('total_t4','Total thyroxine','Total T4|Total thyroxine'),('free_t3','Free triiodothyronine','Free T3|FT3|Free triiodothyronine'),('total_t3','Total triiodothyronine','Total T3|Total triiodothyronine'),
 ('thyroglobulin','Thyroglobulin','Thyroglobulin'),('pth_intact','Intact parathyroid hormone','Intact parathyroid hormone|Intact PTH|iPTH'),('pth','Parathyroid hormone','Parathyroid hormone|PTH'),
 ('cortisol','Cortisol','Cortisol'),('acth','Adrenocorticotropic hormone','ACTH|Adrenocorticotropic hormone|Corticotropin'),('aldosterone','Aldosterone','Aldosterone'),('renin','Renin','Renin'),
 ('prolactin','Prolactin','Prolactin'),('fsh','Follicle-stimulating hormone','FSH|Follicle stimulating hormone'),('lh','Luteinizing hormone','LH|Luteinizing hormone'),('testosterone','Testosterone','Testosterone'),('estradiol','Estradiol','Estradiol|Oestradiol'),('progesterone','Progesterone','Progesterone'),('insulin','Insulin','Insulin'),('c_peptide','C-peptide','C peptide'),('growth_hormone','Growth hormone','Growth hormone|GH'),('igf1','Insulin-like growth factor 1','IGF1|IGF 1|Insulin like growth factor 1'),('hcg','Human chorionic gonadotropin','hCG|Human chorionic gonadotropin|Beta hCG|Beta human chorionic gonadotropin')]:lab(key,name,'Endocrinology',aliases)
lab('thyroid_panel','Thyroid function panel — composition unspecified','Endocrinology','Thyroid profile|Thyroid function tests|Thyroid function panel','partial_order',('panel_definition',))
for key,name,aliases in [('ferritin','Ferritin','Ferritin'),('iron','Iron','Iron'),('transferrin','Transferrin','Transferrin'),('tibc','Total iron-binding capacity','TIBC|Total iron binding capacity'),('b12','Vitamin B12','Vitamin B12|Cobalamin|B12'),('folate','Folate','Folate|Folic acid'),('vitamin_d_25oh','25-hydroxyvitamin D','25 hydroxyvitamin D|25 OH vitamin D|25 OH D'),('vitamin_d_1_25','1,25-dihydroxyvitamin D','1 25 dihydroxyvitamin D|1 25 OH2 vitamin D'),('ceruloplasmin','Ceruloplasmin','Ceruloplasmin|Caeruloplasmin'),('copper','Copper','Copper'),('zinc','Zinc','Zinc')]:lab(key,name,'Nutrition and trace elements',aliases)
for key,name,aliases in [('ana','Antinuclear antibody testing','ANA|Antinuclear antibody|Antinuclear antibodies'),('dsdna','Anti-double-stranded DNA antibody','Anti dsDNA|Anti ds DNA|Anti double stranded DNA antibody|Anti DNA antibody'),('rf','Rheumatoid factor','RF|Rheumatoid factor'),('anti_ccp','Anti-cyclic citrullinated peptide antibody','Anti CCP|Anti cyclic citrullinated peptide antibody'),('anca','Antineutrophil cytoplasmic antibody testing','ANCA|Antineutrophil cytoplasmic antibodies|Anti neutrophil cytoplasmic antibody'),('anti_mpo','Myeloperoxidase antibody','MPO antibody|Anti MPO|Myeloperoxidase antibody'),('anti_pr3','Proteinase 3 antibody','PR3 antibody|Anti PR3|Proteinase 3 antibody'),('anti_tpo','Thyroid peroxidase antibody','Anti TPO|Thyroid peroxidase antibody|Antithyroid peroxidase antibody'),('anti_tg','Thyroglobulin antibody','Anti thyroglobulin antibody|Antithyroglobulin antibody'),('ama','Antimitochondrial antibody','AMA|Anti mitochondrial antibody|Antimitochondrial antibody'),('asmo','Smooth muscle antibody','Smooth muscle antibody|Anti smooth muscle antibody'),('anti_ssa','Anti-SSA/Ro antibody','Anti SSA|Anti Ro|Anti SSA Ro'),('anti_ssb','Anti-SSB/La antibody','Anti SSB|Anti La|Anti SSB La'),('ena','Extractable nuclear antigen antibody panel','ENA|ENA panel|Extractable nuclear antigen antibodies'),('c3','Complement C3','Complement C3|C3|Complement component 3'),('c4','Complement C4','Complement C4|C4|Complement component 4'),('ch50','Total complement activity','CH50|Total complement activity'),('cryoglobulin','Cryoglobulin testing','Cryoglobulins|Cryoglobulin')]:lab(key,name,'Immunology and autoantibodies',aliases)
for isotype in ['G','A','M','E','D']:
    lab('ig'+isotype.lower(),'Immunoglobulin '+isotype,'Immunoglobulins and protein studies',f'Ig{isotype}|Immunoglobulin {isotype}')
for n in range(1,5):lab(f'igg{n}',f'Immunoglobulin G subclass {n}','Immunoglobulins and protein studies',f'IgG{n}|Immunoglobulin G{n}|Immunoglobulin G subclass {n}')
for key,name,aliases in [('immunoglob_panel','Quantitative immunoglobulin panel','Immunoglobulins|Immunoglobulin levels|Serum immunoglobulins|Immunoglobulin panel'),('spep','Serum protein electrophoresis','SPEP|Serum protein electrophoresis'),('upep','Urine protein electrophoresis','UPEP|Urine protein electrophoresis'),('immunofixation','Immunofixation electrophoresis','Immunofixation|Immunofixation electrophoresis'),('free_light_chains','Free light chains','Free light chains|Serum free light chains|Free kappa lambda light chains')]:lab(key,name,'Immunoglobulins and protein studies',aliases,'panel' if key=='immunoglob_panel' else 'order')
for key,name,aliases in [('afp','Alpha-fetoprotein','AFP|Alpha fetoprotein'),('cea','Carcinoembryonic antigen','CEA|Carcinoembryonic antigen'),('ca125','Cancer antigen 125','CA125|CA 125|Cancer antigen 125'),('ca199','Cancer antigen 19-9','CA19 9|CA 19 9|Carbohydrate antigen 19 9|Cancer antigen 19 9'),('ca153','Cancer antigen 15-3','CA15 3|CA 15 3'),('psa_total','Total prostate-specific antigen','Total PSA|Prostate specific antigen|PSA'),('psa_free','Free prostate-specific antigen','Free PSA|Free prostate specific antigen'),('beta2_microglobulin','Beta-2 microglobulin','Beta 2 microglobulin')]:lab(key,name,'Tumor markers',aliases)

lab('hiv_unspecified','HIV testing — assay unspecified','Virology','HIV|HIV test|HIV testing|Human immunodeficiency virus test','partial_order',('assay_target',),('hiv_ab','hiv_ag_ab','hiv_rna'))
lab('hiv_ab','HIV antibody testing','Virology','HIV serology|HIV antibody|HIV antibodies|HIV ELISA|HIV enzyme linked immunosorbent assay|Human immunodeficiency virus serology')
lab('hiv_ag_ab','HIV antigen/antibody combination assay','Virology','HIV antigen antibody|HIV Ag Ab|HIV 1 2 antigen antibody|HIV fourth generation|HIV 4th generation')
lab('hiv_rna','HIV RNA testing','Virology','HIV RNA|HIV RNA PCR|HIV viral load','order',('specimen','qualitative_or_quantitative'))
lab('hiv_dna','HIV DNA testing','Virology','HIV DNA|HIV DNA PCR')
for virus,prefix in [('HBV','Hepatitis B'),('HCV','Hepatitis C'),('CMV','Cytomegalovirus'),('EBV','Epstein–Barr virus')]:
    key=virus.lower()
    lab(key+'_unspecified',prefix+' testing — assay unspecified','Virology',f'{virus} test|{virus} testing|{prefix} testing','partial_order',('assay_target',))
    lab(key+'_serology',prefix+' serology — markers unspecified','Virology',f'{virus} serology|{prefix} serology','partial_order',('antibody_or_antigen_marker',))
for key,name,aliases in [('hbsag','Hepatitis B surface antigen','HBsAg|Hepatitis B surface antigen'),('anti_hbs','Hepatitis B surface antibody','Anti HBs|HBsAb|Hepatitis B surface antibody'),('anti_hbc','Hepatitis B core antibody','Anti HBc|HBcAb|Hepatitis B core antibody'),('hbeag','Hepatitis B e antigen','HBeAg|Hepatitis B e antigen'),('hcv_ab','Hepatitis C antibody','HCV antibody|Anti HCV|Anti HCV antibody|Hepatitis C virus antibody|Anti hepatitis C virus antibody|Hepatitis C antibody')]:lab(key,name,'Virology',aliases)
lab('hbv_dna','Hepatitis B DNA testing','Virology','HBV DNA|Hepatitis B DNA|HBV PCR|HBV viral load','order',('specimen','qualitative_or_quantitative'))
lab('hcv_rna','Hepatitis C RNA testing','Virology','HCV RNA|Hepatitis C RNA|HCV PCR|HCV viral load','order',('specimen','qualitative_or_quantitative'))
for pathogen in ['Cytomegalovirus','Epstein–Barr virus','Toxoplasma gondii','Rubella virus','Herpes simplex virus','Varicella-zoster virus']:
    short={'Cytomegalovirus':'CMV','Epstein–Barr virus':'EBV','Herpes simplex virus':'HSV','Varicella-zoster virus':'VZV'}.get(pathogen,pathogen)
    for antibody in ['IgG','IgM']:
        lab((short+'_'+antibody).lower().replace(' ','_'),pathogen+' '+antibody+' antibody','Virology' if 'virus' in pathogen.lower() else 'Parasitology',f'{pathogen} {antibody}|{short} {antibody}|{pathogen} {antibody} antibody')
lab('syphilis','Syphilis testing — assay unspecified','Bacteriology','Syphilis test|Syphilis testing|Syphilis serology','partial_order',('assay',),('rpr','vdrl','tppa'))
for k,n,a in [('rpr','Rapid plasma reagin','RPR|Rapid plasma reagin'),('vdrl','VDRL test','VDRL|VDRL test'),('tppa','Treponema pallidum particle agglutination','TPPA|TPHA|Treponema pallidum antibody')]:lab(k,n,'Bacteriology',a)
lab('tuberculin','Tuberculin skin test','Mycobacteriology','Tuberculin skin test|PPD skin test|PPD test|Mantoux test|Purified protein derivative test|Purified protein derivative skin test','order',())
lab('igra','Interferon-gamma release assay','Mycobacteriology','IGRA|Interferon gamma release assay|QuantiFERON|QuantiFERON TB|T SPOT TB')
lab('afb_smear','Acid-fast bacillus smear','Mycobacteriology','AFB smear|Acid fast bacilli smear|Acid fast bacillus smear|Acid fast stain|Acid fast bacilli stain')
lab('mycobacterial_culture','Mycobacterial culture','Mycobacteriology','Mycobacterial culture|Tuberculosis culture|AFB culture')
lab('tb_naat','Mycobacterium tuberculosis nucleic-acid test','Mycobacteriology','Tuberculosis PCR|MTB PCR|Mycobacterium tuberculosis PCR|TB PCR|Xpert MTB RIF|GeneXpert MTB RIF')
lab('bacterial_culture','Bacterial culture','Bacteriology','Bacterial culture|Microbial culture|Culture|Blood culture|Blood cultures|Urine culture|Sputum culture|CSF culture')
lab('fungal_culture','Fungal culture','Mycology','Fungal culture|Fungus culture')
lab('gram_stain','Gram stain','Bacteriology','Gram stain|Gram staining')
lab('urinalysis','Urinalysis','Urine studies','Urinalysis|Urine routine|Routine urine examination','order',('microscopy_included',))
lab('urine_microscopy','Urine microscopy','Urine studies','Urine microscopy|Urine sediment examination|Urine microscopic examination')
lab('urine_protein','Urine protein quantification','Urine studies','Urine protein|Urinary protein|Urinary protein excretion|24 hour urine protein|24 hour urinary protein excretion','order',('collection_duration',))
lab('urine_pcr','Urine protein/creatinine ratio','Urine studies','Urine protein creatinine ratio|Protein creatinine ratio|Spot urine protein creatinine ratio|Urinary protein to creatinine ratio','order',())
lab('urine_acr','Urine albumin/creatinine ratio','Urine studies','Urine albumin creatinine ratio|Albumin creatinine ratio|UACR|Urine ACR','order',())
lab('csf_analysis','Cerebrospinal-fluid analysis — components unspecified','CSF and other body fluids','CSF analysis|Cerebrospinal fluid analysis|Cerebrospinal fluid examination','partial_order',('panel_definition',))
lab('body_fluid_count','Body-fluid cell count and differential','CSF and other body fluids','Body fluid cell count|CSF cell count|Cerebrospinal fluid cell count','order',('specimen','differential_included'))
lab('oligoclonal','Oligoclonal band testing','CSF and other body fluids','Oligoclonal bands|CSF oligoclonal bands|Cerebrospinal fluid oligoclonal bands','order',('paired_serum',))
lab('fobt','Fecal occult-blood test — method unspecified','Stool studies','Fecal occult blood|Faecal occult blood|Stool occult blood|Stool occult blood test|FOBT','order',('method',))
lab('fit','Fecal immunochemical test','Stool studies','FIT|Fecal immunochemical test|Faecal immunochemical test','order',())
lab('stool_ova_parasites','Stool ova and parasite examination','Parasitology','Stool ova and parasites|Ova and parasites|Ova and parasite examination')
lab('cd4','CD4 lymphocyte count','Flow cytometry and immunophenotyping','CD4 count|CD4 T cell count|CD4 cell count|CD4 lymphocyte count')
lab('cd4_cd8','Lymphocyte subsets: CD4/CD8','Flow cytometry and immunophenotyping','CD4 CD8 ratio|CD4 CD8 count|CD4 and CD8 counts','panel')
lab('karyotype','Constitutional karyotype','Cytogenetics','Karyotype|Karyotyping|Chromosome analysis','order',('specimen','clinical_context'))
lab('chromosomal_microarray','Chromosomal microarray','Cytogenetics','Chromosomal microarray|Array CGH|Chromosomal microarray analysis|Comparative genomic hybridization array')
lab('wes','Whole-exome sequencing','Molecular genetics','Whole exome sequencing|Exome sequencing|WES','order',('specimen','proband_or_trio'))
lab('wgs','Whole-genome sequencing','Molecular genetics','Whole genome sequencing|WGS','order',('specimen','proband_or_trio'))

# Modality/examination-level orders. Parameters hold side, region, duration, etc.
EXAMS=[]
def exam(key,name,l1,l2,pattern,required=(),role='order',queries=()):
    EXAMS.append(dict(key=key,name=name,L1=l1,L2=l2,pattern=pattern,required=list(required),role=role,queries=list(queries)))

exam('tee','Transesophageal echocardiography','Imaging','Echocardiography',r'\b(transesophageal|transoesophageal|tee)\b',queries=('Transesophageal echocardiography',))
exam('stress_echo','Stress echocardiography','Imaging','Echocardiography',r'\bstress echocardi|\bdobutamine echo',('stress_agent_or_exercise',))
exam('tte','Transthoracic echocardiography','Imaging','Echocardiography',r'\b(transthoracic|tte)\b',queries=('Transthoracic echocardiography',))
exam('echo','Echocardiography — approach unspecified','Imaging','Echocardiography',r'\bechocardiogra|\bheart ultrasound|\bcardiac ultrasound',('approach',),'partial_order',('Echocardiography',))
exam('upper_endo','Upper gastrointestinal endoscopy','Diagnostic procedures','Gastrointestinal endoscopy',r'\b(egd|ogd|esophagogastroduodenoscop|oesophagogastroduodenoscop|gastroscop)|\bupper (gastrointestinal |gi )?endoscop',('biopsy_or_intervention',),queries=('Esophagogastroduodenoscopy',))
exam('colonoscopy','Colonoscopy','Diagnostic procedures','Gastrointestinal endoscopy',r'\bcolonoscop',('biopsy_or_intervention',),queries=('Colonoscopy',))
exam('sigmoidoscopy','Flexible sigmoidoscopy','Diagnostic procedures','Gastrointestinal endoscopy',r'\bsigmoidoscop',('biopsy_or_intervention',),queries=('Sigmoidoscopy',))
exam('capsule_endo','Video capsule endoscopy','Diagnostic procedures','Gastrointestinal endoscopy',r'\b(capsule endoscop|video capsule)',queries=('Capsule Endoscopy',))
exam('ercp','Endoscopic retrograde cholangiopancreatography','Diagnostic procedures','Gastrointestinal endoscopy',r'\b(ercp|endoscopic retrograde cholangiopancreatogra)',('intervention',),queries=('Endoscopic retrograde cholangiopancreatography',))
exam('eus','Endoscopic ultrasonography','Diagnostic procedures','Gastrointestinal endoscopy',r'\b(endoscopic ultraso|endoscopic sonogra|eus)\w*',('target_site','sampling'),queries=('Endoscopic ultrasound',))
exam('bronchoscopy','Bronchoscopy','Diagnostic procedures','Airway endoscopy',r'\bbronchoscop',('sampling',),queries=('Bronchoscopy',))
exam('laryngoscopy','Laryngoscopy','Diagnostic procedures','Airway endoscopy',r'\blaryngoscop|\bnasendoscop',queries=('Laryngoscopy',))
exam('cystoscopy','Cystoscopy','Diagnostic procedures','Urologic endoscopy',r'\bcystoscop',queries=('Cystoscopy',))
exam('hysteroscopy','Hysteroscopy','Diagnostic procedures','Gynecologic endoscopy',r'\bhysteroscop',queries=('Hysteroscopy',))
exam('lumbar_puncture','Lumbar puncture','Diagnostic procedures','Diagnostic sampling',r'\blumbar puncture\b',('specimen_tests',),queries=('Lumbar puncture',))
exam('ambulatory_ecg','Ambulatory electrocardiographic monitoring','Physiologic','Cardiac rhythm testing',r'\b(holter|ambulatory (ecg|electrocardio)|event monitor|loop recorder)',('monitor_type','duration'),queries=('Holter Monitoring',))
exam('stress_ecg','Exercise electrocardiographic stress test','Physiologic','Cardiac stress testing',r'\b(treadmill|exercise (ecg|electrocardio|stress)|bruce protocol)',queries=('Exercise electrocardiography',))
exam('ecg_12lead','Resting 12-lead electrocardiogram','Physiologic','Cardiac rhythm testing',r'\b(12 lead|twelve lead)\b',queries=('12 lead ECG',))
exam('ecg','Electrocardiogram — lead configuration unspecified','Physiologic','Cardiac rhythm testing',r'\b(ecg|ekg|electrocardiogra)\w*',('lead_configuration',),'partial_order',('Electrocardiography',))
exam('cardiac_ep','Invasive cardiac electrophysiology study','Physiologic','Cardiac electrophysiology',r'\b(intracardiac electrophysiolog|cardiac electrophysiolog|electrophysiolog.{0,20}heart)',queries=('Cardiac electrophysiology study',))
exam('eeg_video','Video electroencephalography','Physiologic','Neurophysiology',r'\bvideo.{0,10}(eeg|electroencephalo)',('duration',),queries=('Video electroencephalography',))
exam('eeg','Electroencephalography','Physiologic','Neurophysiology',r'\b(eeg|electroencephalo)\w*',('routine_or_prolonged',),queries=('Electroencephalography',))
exam('single_fiber_emg','Single-fiber electromyography','Physiologic','Neurophysiology',r'\bsingle fi(?:b|br)er.{0,10}(emg|electromyo)',('anatomic_region','laterality'))
exam('rns','Repetitive nerve stimulation','Physiologic','Neurophysiology',r'\brepetitive nerve stimulation|\brns\b',('anatomic_region','laterality'))
exam('emg_ncs','Electromyography with nerve-conduction studies','Physiologic','Neurophysiology',r'\b(emg|electromyogra).{0,40}\b(nerve conduction|ncs)\b|\bnerve conduction.{0,40}\b(emg|electromyogra)',('anatomic_region','laterality'))
exam('ncs','Nerve-conduction study','Physiologic','Neurophysiology',r'\bnerve conduction|\bncs\b',('anatomic_region','laterality'),queries=('Nerve conduction study',))
exam('emg','Electromyography','Physiologic','Neurophysiology',r'\b(emg|electromyogra|needle electrodiagnos)\w*',('anatomic_region','laterality'),queries=('Electromyography',))
exam('vep','Visual evoked potentials','Physiologic','Neurophysiology',r'\bvisual evoked|\bvep\b',queries=('Visual evoked potential study',))
exam('ssep','Somatosensory evoked potentials','Physiologic','Neurophysiology',r'\bsomatosensory evoked|\bssep\b',('anatomic_region',))
exam('mep','Motor evoked potentials','Physiologic','Neurophysiology',r'\bmotor evoked',('anatomic_region',))
exam('methacholine','Methacholine bronchoprovocation test','Physiologic','Respiratory function',r'\bmethacholine',queries=('Methacholine challenge test',))
exam('spirometry_bd','Spirometry with bronchodilator response','Physiologic','Respiratory function',r'\bbronchodilator.{0,30}(response|reversib|spirometr)|\bspirometr.{0,30}bronchodilator',queries=('Spirometry with bronchodilator',))
exam('spirometry','Spirometry','Physiologic','Respiratory function',r'\bspirometr',queries=('Spirometry',))
exam('dlco','Pulmonary diffusing capacity','Physiologic','Respiratory function',r'\b(dlco|diffus(?:ing|ion) capacity)',queries=('Carbon monoxide diffusing capacity procedure',))
exam('lung_volumes','Lung-volume measurement','Physiologic','Respiratory function',r'\b(lung volume|body plethysmogra)',queries=('Lung volume measurement',))
exam('pft','Pulmonary function testing — components unspecified','Physiologic','Respiratory function',r'\b(pulmonary|respiratory) function test',('test_components',),'partial_order',('Respiratory Function Tests',))
exam('cpet','Cardiopulmonary exercise testing','Physiologic','Exercise capacity',r'\b(cpet|cardiopulmonary exercise)',queries=('Cardiopulmonary exercise test',))
exam('six_min_walk','Six-minute walk test','Physiologic','Exercise capacity',r'\b(6 minute walk|six minute walk|6mwt)',queries=('Six minute walk test',))
exam('polysomnography','Polysomnography','Physiologic','Sleep testing',r'\bpolysomno',('diagnostic_or_titration',),queries=('Polysomnography',))
exam('home_sleep','Home sleep-apnea test','Physiologic','Sleep testing',r'\b(home sleep|home apnea|home apnoea|hsat)',queries=('Home sleep apnea test',))
exam('abpm','Ambulatory blood-pressure monitoring','Physiologic','Cardiovascular monitoring',r'\bambulatory blood pressure|\b24 hour blood pressure',('duration',),queries=('Ambulatory blood pressure recording',))
exam('tilt','Head-up tilt-table test','Physiologic','Autonomic testing',r'\btilt( table)? test',queries=('Tilt table test',))
exam('pure_tone','Pure-tone audiometry','Physiologic','Audiology',r'\bpure tone|\btonal audiometr',('laterality',),queries=('Pure tone audiometry',))
exam('speech_audio','Speech audiometry','Physiologic','Audiology',r'\bspeech audiometr|\bspeech discrimination',('laterality',))
exam('tympanometry','Tympanometry','Physiologic','Audiology',r'\btympanometr',('laterality',),queries=('Tympanometry',))
exam('abr','Auditory brainstem response','Physiologic','Audiology',r'\b(auditory brainstem|brainstem auditory|abr|baer)\b',('laterality',))
exam('assr','Auditory steady-state response','Physiologic','Audiology',r'\bauditory steady state|\bassr\b',('laterality',))
exam('otoacoustic','Otoacoustic emissions','Physiologic','Audiology',r'\botoacoustic',('laterality',))
exam('audiometry','Audiometry — protocol unspecified','Physiologic','Audiology',r'\b(audiometr|audiogra|hearing test)',('protocol','laterality'),'partial_order',('Audiometry',))
exam('visual_field_kinetic','Kinetic visual-field testing','Physiologic','Ophthalmic function',r'\b(goldmann|kinetic perimetr)',('laterality',))
exam('visual_field_static','Automated static perimetry','Physiologic','Ophthalmic function',r'\b(humphrey|automated perimetr|static perimetr|automated visual field)',('laterality','field_protocol'))
exam('visual_field','Visual-field testing — protocol unspecified','Physiologic','Ophthalmic function',r'\b(visual field|perimetr)',('laterality','protocol'),'partial_order',('Visual field study',))
exam('erg','Electroretinography','Physiologic','Ophthalmic function',r'\b(electroretino|erg)\w*',('laterality','protocol'),queries=('Electroretinography',))
exam('eog','Electrooculography','Physiologic','Ophthalmic function',r'\b(electrooculo|eog)\w*',('laterality',))
exam('tonometry','Tonometry','Physiologic','Ophthalmic function',r'\b(tonometr|intraocular pressure|ocular pressure)',('laterality',),queries=('Tonometry',))
exam('visual_acuity','Visual-acuity assessment','Clinical assessments','Ophthalmic assessments',r'\b(visual acuity|snellen)',('laterality','correction'),'assessment',('Visual acuity test',))
exam('schirmer','Schirmer tear-production test','Physiologic','Ophthalmic function',r'\bschirmer',('laterality',))
exam('corneal_sensation','Corneal esthesiometry','Physiologic','Ophthalmic function',r'\b(cochet bonnet|corneal sensitiv|corneal esthesio)',('laterality',))
exam('esophageal_manometry','Esophageal manometry','Physiologic','Gastrointestinal function',r'\b(esophageal|oesophageal) manometr')
exam('anorectal_manometry','Anorectal manometry','Physiologic','Gastrointestinal function',r'\banorectal manometr')
exam('esophageal_ph','Esophageal pH / impedance monitoring','Physiologic','Gastrointestinal function',r'\b(esophageal|oesophageal) (ph|impedance)',('duration','impedance_included'))
exam('urodynamics','Urodynamic study','Physiologic','Urodynamics',r'\burodynam',('protocol',),queries=('Urodynamic studies',))
exam('uroflow','Uroflowmetry','Physiologic','Urodynamics',r'\buroflow',queries=('Uroflowmetry',))
for key,name,pattern in [('mmse','Mini-Mental State Examination',r'\b(mmse|mini mental)'),('moca','Montreal Cognitive Assessment',r'\b(moca|montreal cognitive)'),('fab','Frontal Assessment Battery',r'\bfrontal assessment battery'),('hamd','Hamilton Depression Rating Scale',r'\b(hamilton depression|hdrs|ham d)\b'),('hama','Hamilton Anxiety Rating Scale',r'\bhamilton anxiety'),('nihss','NIH Stroke Scale',r'\b(nihss|nih stroke scale)'),('gcs','Glasgow Coma Scale',r'\b(gcs|glasgow coma)'),('updrs','Unified Parkinson Disease Rating Scale',r'\b(unified parkinson|updrs)'),('eds','Expanded Disability Status Scale',r'\b(expanded disability status|edss)'),('bayley','Bayley developmental assessment',r'\bbayley'),('denver','Denver developmental screening',r'\bdenver'),('gross_motor','Gross Motor Function Measure',r'\bgross motor function')]:
    exam(key,name,'Clinical assessments','Standardized assessment instruments',pattern,('instrument_version',),'assessment')

STAINS={
 'congo_red':('Congo red stain',r'\bcongo red\b'),
 'pas':('Periodic acid–Schiff stain',r'\bperiodic acid schiff\b|\bpas stain'),
 'gms':('Grocott methenamine silver stain',r'\b(grocott|gomori methenamine|gms)\b'),
 'trichrome':('Trichrome stain',r'\b(trichrome|masson)\b'),
 'reticulin':('Reticulin stain',r'\breticulin\b'),
 'afb':('Acid-fast stain on tissue',r'\b(acid fast|ziehl neelsen|auramine)\b'),
 'gram':('Gram stain on tissue',r'\bgram stain'),
 'giemsa':('Giemsa stain',r'\bgiemsa\b'),
 'iron':('Iron stain',r'\b(prussian blue|perls|iron stain)\b'),
 'elastic':('Elastic-fiber stain',r'\b(elastic stain|verhoeff|orcein)\b'),
 'alcian_blue':('Alcian blue stain',r'\balcian blue\b'),
 'mucicarmine':('Mucicarmine stain',r'\bmucicarmine\b'),
}

# Common markers are explicit clinical concepts, not arbitrary residual words.
IHC_MARKERS={
 'Ki-67':r'\bki ?67\b|\bmib ?1\b','Vimentin':r'\bvimentin\b','Desmin':r'\bdesmin\b',
 'S100':r'\bs ?100\b','SOX10':r'\bsox ?10\b','SOX11':r'\bsox ?11\b','GFAP':r'\bgfap\b',
 'Synaptophysin':r'\bsynaptophysin\b','Chromogranin A':r'\bchromogranin(?: a)?\b',
 'Smooth-muscle actin':r'\b(smooth muscle actin|sma|alpha smooth muscle actin)\b',
 'Pan-cytokeratin':r'\b(pancytokeratin|pan cytokeratin|ae1 ae3|ae1ae3)\b',
 'Cytokeratin':r'\bcytokeratin\b','Cytokeratin 7':r'\b(ck7|ck 7|cytokeratin 7)\b',
 'Cytokeratin 20':r'\b(ck20|ck 20|cytokeratin 20)\b','EMA':r'\b(ema|epithelial membrane antigen)\b',
 'TTF-1':r'\b(ttf ?1|thyroid transcription factor ?1)\b','Napsin A':r'\bnapsin a\b',
 'PAX8':r'\bpax ?8\b','PAX5':r'\bpax ?5\b','GATA3':r'\bgata ?3\b','CDX2':r'\bcdx ?2\b',
 'p53':r'\bp ?53\b','p63':r'\bp ?63\b','p40':r'\bp ?40\b','p16':r'\bp ?16\b',
 'BCL2':r'\bbcl ?2\b','BCL6':r'\bbcl ?6\b','Cyclin D1':r'\bcyclin d ?1\b',
 'ALK':r'\balk\b','HER2':r'\b(her ?2|c erb ?b ?2)\b','Estrogen receptor':r'\b(estrogen receptor|oestrogen receptor|er)\b',
 'Progesterone receptor':r'\b(progesterone receptor|pr)\b','PD-L1':r'\bpd ?l ?1\b',
 'MLH1':r'\bmlh ?1\b','MSH2':r'\bmsh ?2\b','MSH6':r'\bmsh ?6\b','PMS2':r'\bpms ?2\b',
 'HMB45':r'\bhmb ?45\b','Melan-A':r'\b(melan a|mart ?1)\b','DOG1':r'\bdog ?1\b',
 'Beta-catenin':r'\bbeta catenin\b','STAT6':r'\bstat ?6\b','INI1':r'\b(ini ?1|smarcb1)\b',
 'BRG1':r'\b(brg ?1|smarca4)\b','ATRX':r'\batrx\b','IDH1 R132H':r'\bidh ?1 r ?132 ?h\b',
 'BRAF V600E':r'\bbraf v ?600 ?e\b','Thyroglobulin':r'\bthyroglobulin\b','Calcitonin':r'\bcalcitonin\b',
 'HepPar-1':r'\bhep ?par ?1\b','Arginase-1':r'\barginase ?1\b','Inhibin':r'\binhibin\b',
 'SALL4':r'\bsall ?4\b','OCT3/4':r'\boct ?3 ?4\b','PLAP':r'\bplap\b','D2-40':r'\bd ?2 ?40\b',
 'Myogenin':r'\bmyogenin\b','MyoD1':r'\bmyod ?1\b','Myeloperoxidase':r'\b(myeloperoxidase|mpo)\b',
}
for n in [1,1,2,3,4,5,7,8,10,15,19,20,21,23,30,31,34,38,43,45,56,57,61,68,79,99,117,123,138,163]:
    IHC_MARKERS['CD'+str(n)]=rf'\bcd ?{n}(?:a)?\b'

PUBLIC_SOURCES={
 'loinc_orders':'https://loinc.org/kb/users-guide/evolving-principles-for-naming-collections/collections-as-orders-and-observations',
 'radiology_playbook':'https://loinc.org/kb/radiology/loinc-rsna-radiology-playbook-user-guide',
 'fhir_service_request':'https://hl7.org/fhir/R5/servicerequest.html',
 'mayo_cbc':'https://www.mayocliniclabs.com/test-catalog/overview/9109',
 'arup_order_workflow':'https://www.aruplab.com/help/ARUP_Connect_Help/Content/OrderEntry.htm',
 'hopkins_mri_ordering':'https://www.hopkinsmedicine.org/imaging/provider-information/order-wisely/msk-ordering-guide',
}

# Corrections to ambiguous shorthand: preserve the source's actual specificity.
for s in LAB:
    if s['key']=='hiv_ab':
        s['aliases']=[x for x in s['aliases'] if x not in ['HIV ELISA','HIV enzyme linked immunosorbent assay']]
    if s['key']=='dsdna':s['aliases'].remove('Anti DNA antibody')
    if s['key']=='hcg':s['aliases']=[x for x in s['aliases'] if not x.startswith('Beta')]
    if s['key']=='psa_total':s['aliases']=['Total PSA','Total prostate specific antigen']
    if s['key']=='tppa':s['aliases']=['TPPA','Treponema pallidum particle agglutination']
    if s['key']=='karyotype':s['name']='Karyotype analysis'
    if s['key']=='body_fluid_count':s['name']='Body-fluid cell count'
    if s['key']=='cd4_cd8':s['aliases']=[x for x in s['aliases'] if 'ratio' not in x.lower()]
    if s['key']=='ena':s['role']='panel';s['required']=['panel_definition','specimen']
for s in EXAMS:
    if s['key']=='sigmoidoscopy':s['name']='Sigmoidoscopy';s['required'].append('flexible_or_rigid')
lab('hiv_elisa','HIV immunoassay — target unspecified','Virology','HIV ELISA|HIV enzyme linked immunosorbent assay','partial_order',('assay_target',),('hiv_ab','hiv_ag_ab'))
lab('anti_dna','Anti-DNA antibody — DNA target unspecified','Immunology and autoantibodies','Anti DNA antibody','partial_order',('dna_target',),('dsdna',))
lab('beta_hcg','Beta human chorionic gonadotropin','Endocrinology','Beta hCG|Beta human chorionic gonadotropin','order',('specimen','free_or_total_beta','qualitative_or_quantitative'))
lab('psa','Prostate-specific antigen — fraction unspecified','Tumor markers','PSA|Prostate specific antigen','partial_order',('psa_fraction',),('psa_total','psa_free'))
lab('tpha','Treponema pallidum hemagglutination assay','Bacteriology','TPHA|Treponema pallidum hemagglutination')
lab('treponemal_antibody','Treponema pallidum antibody testing','Bacteriology','Treponema pallidum antibody|Treponemal antibody','order',('method','specimen'))
lab('cd4_cd8_ratio','CD4/CD8 ratio','Flow cytometry and immunophenotyping','CD4 CD8 ratio','result_component',(),('cd4_cd8',))
for cell in ['neutrophil','lymphocyte','monocyte','eosinophil','basophil']:
    lab(cell+'_unspecified',cell.capitalize()+' differential result — count or proportion unspecified','Hematology',cell+'|'+cell+'s','result_component',(),('cbc_diff','manual_diff'))
