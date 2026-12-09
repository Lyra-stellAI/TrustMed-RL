"""Validate the saved deliverables and write the review/usage documentation."""
import csv,hashlib,json,random
from collections import Counter,defaultdict
from pathlib import Path
import pyarrow.parquet as pq
import build_catalog as b
from validate_selection import validate

P=b.OUT
def read_jsonl(path):return [json.loads(l) for l in open(path,encoding='utf-8')]
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    mapped=read_jsonl(P/'test_name_to_order_mapping.jsonl');catalog=read_jsonl(P/'L1_L2_L3_order_catalog.jsonl')
    original=read_jsonl(b.V3/'all_test_names_standardized.jsonl')
    summary=json.loads((P/'summary.json').read_text(encoding='utf-8'))
    byid={r['L3_id']:r for r in catalog};bykey={r['concept_key']:r for r in catalog};byname={r['name_id']:r for r in mapped}
    masks=json.loads((P/'candidate_sets.json').read_text(encoding='utf-8'))['candidate_sets']
    occurrences=pq.read_table(P/'case_order_map.parquet').to_pylist()
    original_mentions=read_jsonl(b.V1/'all_test_mentions.jsonl')
    phase_sets=pq.read_table(P/'case_phase_reported_test_sets.parquet').to_pylist()
    checks=[]
    def check(name,ok,detail=None):checks.append(dict(check=name,passed=bool(ok),detail=detail))
    check('All 56,072 source name/context IDs preserved',len(mapped)==56072 and set(byname)=={r['name_id'] for r in original})
    check('All 164,323 original occurrences preserved in original order',len(occurrences)==164323 and all(all(x[k]==y[k] for k in ['case_id','case_row','section','phase','source_index','name_id','raw_test_name','modality']) for x,y in zip(occurrences,original_mentions)))
    check('Occurrence totals agree with weighted name map',sum(r['n_mentions'] for r in mapped)==len(occurrences))
    check('Source corpus hash unchanged',sha(b.SOURCE)=='e02c9cc7ead9fe5807eb5c61aae50721d694c944fab1b04ac14494603305284c')
    check('Original corpus contains 14,995 cases',pq.ParquetFile(b.SOURCE).metadata.num_rows==14995)
    check('14,784 cases with tests retained; 211 have no test mentions',len({r['case_id'] for r in occurrences})==14784)
    check('L3 IDs unique',len(byid)==len(catalog))
    check('Every mapped ID exists',all(x in byid for r in mapped for x in r['L3_ids']))
    check('Every order template has a single primary L1/L2',all(r['L1_id'] and r['L2_id'] for r in catalog))
    check('Candidate masks contain only selectable IDs in that category',all(byid[x]['selector_candidate'] and byid[x]['L2_id']==l2 for l2,ids in masks.items() for x in ids))
    check('Candidate masks cover each selectable ID exactly once',Counter(x for ids in masks.values() for x in ids)==Counter(r['L3_id'] for r in catalog if r['selector_candidate']))
    check('No partial, derived-result, or assessment item enters default mask',all(byid[x]['action_role'] in b.ORDER_ROLES for ids in masks.values() for x in ids))
    check('No unverified exact LOINC/clinical order code assignment',all(not r['exact_loinc_assay_code'] and not r['exact_order_code'] for r in catalog))
    check('All source rows retain clinical-order-unverified status',all(r['clinical_order_verified'] is False for r in mapped))
    check('Every baseline label set is formed only from its own source phase',all(all(byname[nid] for nid in r['source_name_ids']) for r in phase_sets))
    actual_sets=defaultdict(set)
    for r in occurrences:actual_sets[(r['case_id'],r['phase'])].update(r['eligible_L3_ids'])
    check('Deduplicated phase labels exactly match occurrence positives',all(set(r['eligible_intent_ids'])==actual_sets[(r['case_id'],r['phase'])] for r in phase_sets))
    check('Result components are never inferred into parent positive labels',all(all(a['L3_id'] not in r['eligible_L3_ids'] for a in r['actions'] if a['action_role']=='result_component') for r in mapped))
    check('Every source raw name preserved',all(byname[r['name_id']]['raw_test_name']==r['raw_test_name'] for r in original))
    expected=Counter(r['disposition'] for r in occurrences)
    check('Disposition summary reconciles to every occurrence',dict(expected)==summary['occurrence_dispositions'])
    # Validate the references against the actual pinned releases, not string shapes.
    wanted={(x['system'],x['code'],x['version']) for r in catalog for x in r['references']}
    found=set()
    for path in [b.V1/'snomed_reference.jsonl',b.V1/'loinc_reference.jsonl',b.V2/'ncit_reference.jsonl',b.V2/'mesh_reference.jsonl']:
        for line in open(path,encoding='utf-8'):
            r=json.loads(line);key=(r['system'],r['code'],r['version'])
            if key in wanted and r.get('active',True):found.add(key)
    check('All referenced code/version pairs exist and are active in pinned snapshots',wanted<=found,list(wanted-found))
    check('No LOINC Part identifier used as an assay/order code',not any(x['system']==b.LOINC and x['code'].startswith('LP') for r in catalog for x in r['references']))
    # Exercise the actual model-output validator against exported masks.
    ck=bykey['lab.ck_mb'];payload=dict(decision='select_orders',selected_L1_id=ck['L1_id'],selected_L2_id=ck['L2_id'],orders=[dict(L3_id=ck['L3_id'],parameters={})])
    vr=validate(payload,byid);check('Valid masked identity accepted but missing parameters returned',vr['valid_selection'] and not vr['parameters_complete'])
    bad=dict(payload,selected_L2_id='L2.imaging.magnetic_resonance_imaging')
    check('Out-of-category model choice rejected',not validate(bad,byid)['valid_selection'])
    mc=bykey['lab.mcv'];bad=dict(payload,selected_L1_id=mc['L1_id'],selected_L2_id=mc['L2_id'],orders=[dict(L3_id=mc['L3_id'],parameters={})])
    check('Derived result selection rejected',not validate(bad,byid)['valid_selection'])
    bad=dict(payload,orders=[dict(L3_id='LOINC.INVENTED',parameters={})]);check('Invented identifier rejected',not validate(bad,byid)['valid_selection'])
    part=bykey['lab.hiv_unspecified'];bad=dict(payload,selected_L1_id=part['L1_id'],selected_L2_id=part['L2_id'],orders=[dict(L3_id=part['L3_id'],parameters={})])
    check('Unspecified HIV assay cannot be submitted as an exact selectable L3',not validate(bad,byid)['valid_selection'])
    ihc=bykey['ihc.ki_67'];bad=dict(payload,selected_L1_id=ihc['L1_id'],selected_L2_id=ihc['L2_id'],orders=[dict(L3_id=ihc['L3_id'],parameters=dict(existing_specimen='not-an-existing-specimen',specimen_site='skin'))],available_specimen_ids=[])
    check('Pathology add-on requires a specimen in the available list',not validate(bad,byid)['valid_selection'])
    mr=bykey['imaging.mri.brain'];bad=dict(payload,selected_L1_id=mr['L1_id'],selected_L2_id=mr['L2_id'],orders=[dict(L3_id=mr['L3_id'],parameters=dict(contrast='unspecified fictional protocol'))])
    check('Invalid contrast enum rejected',not validate(bad,byid)['valid_selection'])
    fixed=next(r for r in catalog if r['selector_candidate'] and r['fixed_parameters'])
    fk=next(iter(fixed['fixed_parameters']));bad=dict(payload,selected_L1_id=fixed['L1_id'],selected_L2_id=fixed['L2_id'],orders=[dict(L3_id=fixed['L3_id'],parameters={fk:'different fixed specimen'})])
    check('Fixed template parameter cannot be overridden',not validate(bad,byid)['valid_selection'])
    semantic=json.loads((P/'semantic_rule_checks.json').read_text(encoding='utf-8'))
    check('All normalization regression probes pass',semantic['passed']==semantic['total'],semantic['total'])
    report=dict(passed=sum(x['passed'] for x in checks),total=len(checks),all_passed=all(x['passed'] for x in checks),checks=checks,
        scope='Structural integrity, reference existence, selected semantic regressions, and candidate-mask enforcement. Not clinical accuracy or clinical appropriateness validation.')
    b.write_json(P/'validation_report.json',report)
    # Maintain explicit disposition exports, not just a catch-all review bucket.
    fields=['name_id','raw_test_name','source_L1','source_L2','n_mentions','disposition','L3_ids','L3_names','missing_parameter_names','mapping_note']
    b.write_csv(P/'non_order_labels.csv',[r for r in mapped if r['disposition'] in ['non_orderable','result_component','standardized_assessment']],fields)
    priority=defaultdict(lambda:dict(name_contexts=0,occurrences=0))
    for r in mapped:
        if r['requires_review']:
            k=(r['disposition'],r['source_L1'],r['source_L2']);priority[k]['name_contexts']+=1;priority[k]['occurrences']+=r['n_mentions']
    b.write_csv(P/'review_priority_summary.csv',[dict(zip(['disposition','source_L1','source_L2'],k),**v) for k,v in sorted(priority.items(),key=lambda x:-x[1]['occurrences'])])
    cohort={r['name_id'] for r in original if r.get('coarsened_in_v3')}
    cohort_counts=Counter()
    for r in mapped:
        if r['name_id'] in cohort:cohort_counts[r['disposition']]+=r['n_mentions']
    summary['original_29348_review_cohort_dispositions']=dict(cohort_counts)
    summary['references_by_system']=dict(Counter(x['system'] for r in catalog for x in r['references']))
    summary['selectable_templates_without_coded_reference']=sum(r['selector_candidate'] and not r['references'] for r in catalog)
    summary['validation_passed']=report['all_passed'];summary['semantic_regression_checks']=semantic['total']
    b.write_json(P/'summary.json',summary)
    selected=[]
    for raw in ['CK-MB','Total creatine kinase','Serum IgG4','White blood cell count','Complete blood count','Mean corpuscular volume','Brain MRI','Axial T2-weighted brain MRI','HIV test','CD1a immunohistochemistry','Esophagogastroduodenoscopy','Serum free T4','Urine protein-to-creatinine ratio','Sputum acid-fast bacilli smear','CT-guided pulmonary needle biopsy']:
        matches=[r for r in mapped if r['raw_test_name']==raw]
        if matches:selected.append(max(matches,key=lambda r:r['n_mentions']))
    b.write_csv(P/'mapping_examples.csv',selected,['raw_test_name','source_L1','source_L2','previous_standardized_name','revised_L1','revised_L2','L3_names','L3_ids','disposition','missing_parameter_names','n_mentions'])
    # A reproducible spot-check sheet is a review aid, not an estimated error rate.
    random.seed(20261123)
    spot=[]
    for l1 in ['Laboratory','Imaging','Pathology','Physiologic']:
        rr=[r for r in mapped if r['source_L1']==l1 and r['eligible_L3_ids']]
        spot+=random.sample(rr,min(40,len(rr)))
    b.write_csv(P/'stratified_mapping_review_sample.csv',spot,fields+['actions'])
    parameters=sorted({p for r in catalog if r['selector_candidate'] for p in r['required_parameters']})
    schema={p:dict(type=['string','array'],description='Explicit order detail; resolve against the local formulary. Unknown is not a default.') for p in parameters}
    schema['contrast']=dict(type='string',enum=['without','with','without_and_with'],description='Only an explicit protocol supports this value; gadolinium/iodine route is separate.')
    schema['laterality']=dict(type='string',enum=['left','right','bilateral'],description='Do not infer laterality from diagnosis or an unrelated observation.')
    schema['existing_specimen']=dict(type='string',description='Identifier in available_specimen_ids; required for pathology add-ons.')
    b.write_json(P/'order_parameter_schema.json',dict(version='4.0',parameter_definitions=schema,
        identity='Local L3 ID plus the required order parameters. L3 selection alone is not a complete clinical order.',
        source_metadata=['source_view','source_stain','acquisition_sequences','acquisition_views'],
        exact_LOINC_resolution_requirements=['component','property','timing','system/specimen','scale','method when applicable','panel composition/orderability when applicable'],
        local_formulary_required=True,automatic_defaults=False))
    contract=dict(schema_version='4.0',input_fields=['pre-order_clinical_context','selected_L1_id','selected_L2_id','already_ordered','available_specimen_ids'],
        excluded_input_fields=['future_test_results','post-treatment_findings_not_yet_known','final_diagnosis_not_yet_known'],
        output_decisions=['select_orders','request_clarification','no_test','defer'],output_order_fields=['L3_id','parameters'],
        constraints=['L3 IDs must be in candidate_sets.json for the selected revised L1/L2.','Multiple choices are allowed; never use single-label softmax for a multi-order task.','Complete required parameters before clinical submission.','Do not turn a reported result into an inferred parent panel.','Unmentioned tests are unknown, not verified negative labels.','Deduplicated phase sets are weak labels; they are not documented clinical order sets.'],
        taxonomy_version='hospital_order_catalog_v4_20261123',local_formulary_validated=False)
    b.write_json(P/'selector_contract.json',contract)
    # A concrete valid ID example, with no fabricated real patient.
    example=dict(decision='select_orders',selected_L1_id=ck['L1_id'],selected_L2_id=ck['L2_id'],orders=[dict(L3_id=ck['L3_id'],parameters=dict(specimen='Serum',mass_or_activity='mass'))])
    b.write_json(P/'example_model_selection.json',example)
    b.write_json(P/'example_model_selection_validation.json',validate(example,byid))
    write_readme(summary,report,bykey)
    files=[]
    for path in sorted(P.iterdir()):
        if path.is_file() and path.name!='delivery_manifest.json':files.append(dict(file=path.name,bytes=path.stat().st_size,sha256=sha(path)))
    b.write_json(P/'delivery_manifest.json',dict(source=str(b.SOURCE),source_sha256=summary['source_sha256'],files=files))
    print(json.dumps(dict(validation=report['passed'],total=report['total'],all_passed=report['all_passed'],summary=summary),indent=2))
    if not report['all_passed']:raise SystemExit(1)

def write_readme(s,report,bykey):
    rows=[]
    for k in ['lab.ck_mb','lab.troponin_i','lab.free_t4','lab.igg4','lab.urine_pcr','imaging.mri.brain','ihc.ki_67','exam.upper_endo']:
        r=bykey.get(k)
        if r:rows.append('| '+r['L1']+' | '+r['L2']+' | '+r['L3_name']+' | '+', '.join(r['required_parameters'])+' |')
    dispositions='\n'.join('| '+k+' | '+f'{v:,}'+' |' for k,v in sorted(s['occurrence_dispositions'].items(),key=lambda x:-x[1]))
    sources='\n'.join('- ['+k.replace('_',' ')+']('+url+')' for k,url in b.PUBLIC_SOURCES.items())
    text=f'''# Hospital-style order catalog v4 — 2026-11-23

Start with [L1_L2_L3_selectable_orders.csv](L1_L2_L3_selectable_orders.csv). It contains **{s['selector_candidate_count']:,} selectable L3 order templates** across **{s['candidate_L2_count']} revised L2 categories**. The largest L2 has **{s['max_candidates_in_one_L2']}** choices. The separate full concept catalog also contains partial orders, result components, assessments, and provisional terminology matches; those are **excluded from the default candidate masks**.

All **14,995 source cases**, **164,323 test mentions**, and **56,072 name/context records** were accounted for. There are 41,390 distinct nonempty raw names. The 211 cases without test mentions receive no invented labels. The source Parquet is unchanged.

This is a reproducible research catalog and corrected mapping, **not a clinically validated hospital formulary**. The source material reports tests and results; it does not establish actual physician orders or whether a test was appropriate. No decision model was trained.

## What L3 means

L3 identifies a clinical order intent. Order parameters carry specimen, anatomy where needed, laterality, contrast, method, duration, and local panel definitions. Missing parameters stay missing. A fully specified action is **L3 + parameters**, followed by resolution to an institution's actual order code.

| L1 | L2 | Example L3 | Required details |
|---|---|---|---|
{chr(10).join(rows)}

Meaningful distinctions are retained: CK-MB vs total CK; troponin I vs T and high-sensitivity assays; free vs total thyroid hormones; IgG subclasses; specific IHC markers; antibody vs antigen vs nucleic-acid infectious testing. MRI acquisition planes and ordinary sequence names become attributes of the same examination. Radiograph views remain order parameters. A sampling procedure such as CT-guided biopsy is separate from a CT examination.

MCV, RDW, INR, eGFR and similar components are linked to possible parent orders where known. Those parents are **not inferred positive labels**. Explicit panel composition is not invented from a generic panel name. Unknown CBC differential, HIV assay type, or MRI region remains a partial identity.

Echocardiography has one primary Imaging category. Endoscopy and diagnostic sampling use Diagnostic procedures. Blood smear review uses Laboratory/Hematology. Standardized assessment instruments are represented separately. Original L1/L2/L3 strings remain in the mapping, and [legacy_to_revised_hierarchy.csv](legacy_to_revised_hierarchy.csv) records the crosswalk. Candidate masks use the **revised** category IDs.

## Files

- [L1_L2_L3_selectable_orders.csv](L1_L2_L3_selectable_orders.csv): the default fine-grained action catalog, with references, required parameters and case support.
- [L1_L2_L3_order_catalog.jsonl](L1_L2_L3_order_catalog.jsonl): complete concept registry, including excluded partial/component/provisional concepts. Each concept has one primary L1/L2.
- [test_name_to_order_mapping.csv](test_name_to_order_mapping.csv) / [JSONL](test_name_to_order_mapping.jsonl): all 56,072 raw-name/context mappings. JSONL includes per-action parameters, rule evidence and exclusion reasons. Use **name_id**, not raw text alone: metadata can change the meaning.
- [case_order_map.parquet](case_order_map.parquet): all 164,323 source occurrences, unchanged source identifiers, mapped IDs and action details.
- [raw_name_to_order_mapping.csv](raw_name_to_order_mapping.csv): 41,390 nonempty names, with context-dependent mappings flagged.
- [candidate_sets.json](candidate_sets.json), [selector_contract.json](selector_contract.json), [order_parameter_schema.json](order_parameter_schema.json): model interface, category masks and order details.
- [case_phase_reported_test_sets.parquet](case_phase_reported_test_sets.parquet): deduplicated **reported-test** positives by case and phase. This is not a verified order log or an assertion that every test in the set should be selected together.
- [mapping_examples.csv](mapping_examples.csv): actual source examples, before and after.
- [mapping_review_queue.csv](mapping_review_queue.csv), [unresolved_names.csv](unresolved_names.csv), [review_priority_summary.csv](review_priority_summary.csv): review work sorted by occurrence support.
- [partial_orders_requiring_clarification.csv](partial_orders_requiring_clarification.csv): known families whose specific order identity cannot be recovered.
- [result_components_and_possible_parents.csv](result_components_and_possible_parents.csv), [non_order_labels.csv](non_order_labels.csv): results/assessments/documents excluded from default test choices.
- [stratified_mapping_review_sample.csv](stratified_mapping_review_sample.csv): reproducible review sample. It is not a measured clinical error rate.
- [summary.json](summary.json), [validation_report.json](validation_report.json), [semantic_rule_checks.json](semantic_rule_checks.json), [delivery_manifest.json](delivery_manifest.json): counts, checks and hashes.

## Coverage and remaining uncertainty

**{s['occurrences_with_eligible_intent']:,} occurrences contain at least one default-eligible order intent.** Of these, {s['eligible_occurrences_missing_parameters']:,} still lack at least one required order parameter. Eligibility means a usable weak identity label, not a complete order or a positive clinical-appropriateness label.

| Occurrence disposition | Count |
|---|---:|
{dispositions}

There are **{s['occurrence_dispositions'].get('unresolved',0):,} genuinely unresolved occurrences**. Another **{s['occurrence_dispositions'].get('partial_order',0):,}** identify only a partial order. **{s['occurrences_requiring_mapping_or_identity_review']:,}** occurrences need mapping/identity review in total; this also includes category-only names, missing names, provisional terminology matches, and flagged compounds. Recognized result components and non-test items are separate exclusions, not mapping failures.

The earlier v3 coarse-family acceptance count was not an order-readiness count. V4 deliberately rechecks **all** previously accepted and coarse mappings. Its stricter categories therefore cannot be compared to the old 29,348 review count as if they measured the same thing. `summary.json` also tracks that original cohort separately. Prior standardized names remain available as review context.

The {s['observed_selector_candidates']:,} observed selectable templates have uneven support; inspect `source_cases` and [L1_L2_candidate_counts.csv](L1_L2_candidate_counts.csv). Rare orders do not become learnable merely because their names are standardized. Unknown/unmentioned tests are **not negative labels**. For future model training, split by source case, keep post-treatment/follow-up labels separate, and use only clinical information available before the proposed decision. Subject references to relatives are flagged rather than used as index-patient positives.

## Terminology and orderability

Pinned references: SNOMED CT International **20260601**, LOINC **2.83**, NCIt **26.10d**, MeSH **2026**. All coded references are checked against the active concepts in those local snapshots. L3 IDs (`TMORD.*`) are **local IDs**, not new SNOMED or LOINC codes.

Reference relationships are explicit. A broader SNOMED/NCIt/MeSH anchor is not a claim that the local L3 has an equivalent official code. LOINC examples show relevant result/panel terms; they are **not assigned exact assay or order codes** for incompletely specified source tests. The reference snapshot does not contain the LOINC ORDER_OBS attribute, and the cases often omit specimen/method/property. Consequently v4 makes **zero new exact assay-code assignments**. Existing terminology evidence is preserved for subsequent precise coding.

Hospital ordering requires both the clinical test intent and local order details. For example, Mayo's CBC catalog distinguishes the CBC order from its result components. The LOINC/RSNA Radiology Playbook supplies the modality/anatomy/contrast/view structure; FHIR ServiceRequest separates an order's identity from details and specimen. These sources guide the schema; they do not constitute clinical adjudication of every generated row.

{sources}

## Running the interface and rebuilding

`python validate_selection.py example_model_selection.json` checks IDs against the selected revised L1/L2 and lists missing parameters. It rejects out-of-category IDs, fabricated IDs, excluded result/partial concepts, and pathology add-ons without an available specimen. It never submits an order to a hospital system.

Rebuild in this directory with `python build_catalog.py`, then `python probe_rules.py`, then `python finalize_and_validate.py`. The last successful validation passed **{report['passed']}/{report['total']} export/interface checks** and **{s['semantic_regression_checks']}/{s['semantic_regression_checks']} semantic regression probes**. These checks do not estimate clinical accuracy. Before using this for actual clinical ordering, map templates to the institution's catalog and clinically adjudicate the label definitions and appropriateness targets.
'''
    (P/'README.md').write_text(text,encoding='utf-8')

if __name__=='__main__':main()
