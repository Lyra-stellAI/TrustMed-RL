"""Semantic regression checks for consequential normalization errors."""
import json
import build_catalog as b

def run():
    b.TERM=b.Terminology()
    checks=[]
    def m(text,l1='Laboratory',modality='',hints=None):
        return b.map_name(dict(name_id='probe',raw_test_name=text,L1=l1,modality=modality,explicit_hints=hints or {},n_mentions=1,n_cases=1))
    def check(name,ok,detail=''):
        checks.append(dict(check=name,passed=bool(ok),detail=detail))
    def names(r):return ' | '.join(r['L3_names'])
    a=m('Blood tests');check('Generic blood tests cannot become CSF analysis',not a['L3_ids'],names(a))
    a=m('Mean corpuscular volume');check('MCV is a result component, not an independent default action',a['disposition']=='result_component' and not a['eligible_L3_ids'],names(a))
    a=m('White blood cell count');c=m('Complete blood count');check('WBC count and CBC remain distinct',a['L3_ids']!=c['L3_ids'] and 'White blood cell' in names(a),names(a)+' / '+names(c))
    a=m('CK-MB');c=m('Total creatine kinase');check('CK-MB and total CK remain distinct',a['L3_ids']!=c['L3_ids'] and 'MB' in names(a),names(a)+' / '+names(c))
    a=m('Serum IgG4');c=m('Serum IgG');check('IgG4 and total IgG remain distinct',a['L3_ids']!=c['L3_ids'] and 'subclass 4' in names(a),names(a)+' / '+names(c))
    a=m('Troponin I');c=m('Troponin T');check('Troponin I and T remain distinct',a['L3_ids']!=c['L3_ids'],names(a)+' / '+names(c))
    a=m('Brain MRI','Imaging');c=m('Axial T2-weighted brain MRI','Imaging');check('MRI views and sequences do not create another L3',a['L3_ids']==c['L3_ids'] and bool(c['L3_ids']),names(c))
    check('Unstated contrast is not defaulted',a['actions'] and 'contrast' not in a['actions'][0]['parameters'],str(a['actions']))
    c=m('Brain MRI with and without contrast','Imaging');check('Explicit contrast protocol preserved',c['actions'] and c['actions'][0]['parameters'].get('contrast')=='without_and_with',str(c['actions']))
    a=m('HIV test');check('Generic HIV testing does not become RNA or 4th-generation assay',a['disposition']=='partial_order' and not a['eligible_L3_ids'] and 'RNA' not in names(a),names(a))
    a=m('HTLV-II antibody and HIV antibody');check('Both infectious-test clauses are preserved',len(a['L3_ids'])==2 and 'HTLV-2' in names(a) and 'HIV' in names(a),names(a))
    a=m('CT-guided pulmonary needle biopsy','Imaging');check('Image-guided biopsy is sampling, not a CT examination',a['actions'] and all(x['L1']=='Diagnostic procedures' for x in a['actions']),names(a))
    a=m('Bilateral inferior petrosal sinus sampling','Physiologic');check('Petrosal sampling is not PET',a['actions'] and 'petrosal' in names(a) and 'PET' not in names(a),names(a))
    a=m('Virtual bronchoscopy','Imaging');check('Virtual bronchoscopy is CT, not invasive bronchoscopy',a['actions'] and all(x['L1']=='Imaging' for x in a['actions']) and 'CT virtual' in names(a),names(a))
    a=m('Holter blood pressure monitoring','Physiologic');check('Blood-pressure Holter is not ECG Holter',a['actions'] and 'blood-pressure' in names(a) and 'electrocardio' not in names(a),names(a))
    a=m('CYP2D6 allelic variant testing by xTAG CYP2D6 Kit v3');check('Kit does not become the KIT gene',a['actions'] and 'CYP2D6' in names(a) and 'KIT variant' not in names(a),names(a))
    a=m('CD1a immunohistochemistry','Pathology');c=m('CD1 immunohistochemistry','Pathology');check('CD1a is not collapsed into CD1',a['L3_ids']!=c['L3_ids'] and 'CD1a' in names(a),names(a)+' / '+names(c))
    a=m('Urine white blood cells');check('Urine WBC is a fluid result component',a['disposition']=='result_component' and not a['eligible_L3_ids'],names(a))
    a=m('Sputum acid-fast bacilli smear');check('Sputum AFB smear is not a blood film',a['actions'] and 'Acid-fast' in names(a) and 'Peripheral blood' not in names(a),names(a))
    a=m('Serum hematocrit');check('Incompatible cellular-count specimen is flagged',a['requires_review'] and not a['eligible_L3_ids'],names(a))
    a=m('12-lead electrocardiogram with drug challenge','Physiologic');check('Drug challenge is not reduced to a routine ECG',a['actions'] and 'drug-provocation' in names(a) and len(a['L3_ids'])==1,names(a))
    a=m('Spirometry and blood gas measurement','Physiologic');check('Spirometry plus blood gas preserves both intents',len(a['L3_ids'])==2 and 'Blood-gas' in names(a),names(a))
    a=m('Cytomegalovirus PCR and Epstein-Barr virus serology');check('PCR method is not propagated to a different serology clause',len(a['L3_ids'])==2 and 'Epstein' in names(a) and any('serology' in x for x in a['L3_names']),names(a))
    a=m("Mother's APC gene molecular testing");check('Relative testing is excluded from index-patient positive labels',a['actions'] and not a['eligible_L3_ids'],names(a))
    a=m('PET/CT','Imaging');check('Combined PET/CT stays one examination',len(a['L3_ids'])==1 and 'PET/CT' in names(a),names(a))
    a=m('Color Doppler ultrasound of kidney','Imaging');check('Doppler does not imply a duplex protocol',a['actions'] and 'Doppler ultrasound' in names(a) and 'duplex' not in names(a),names(a))
    a=m('CD20 immunocytochemistry','Pathology');check('Immunocytochemistry remains distinct from tissue IHC',a['actions'] and 'Immunocytochemistry' in names(a),names(a))
    b.write_json(b.OUT/'semantic_rule_checks.json',dict(passed=sum(x['passed'] for x in checks),total=len(checks),checks=checks,scope='Normalization regression checks, not clinical accuracy validation.'))
    for x in checks:
        if not x['passed']:print('FAIL',x)
    print(sum(x['passed'] for x in checks),'/',len(checks),'passed')
    return all(x['passed'] for x in checks)

if __name__=='__main__':raise SystemExit(0 if run() else 1)
