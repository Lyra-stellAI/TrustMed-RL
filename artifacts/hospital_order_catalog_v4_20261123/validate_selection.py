"""Validate model-selected local order intents against the selected L1/L2 mask.

This is a research interface. It never sends orders to a clinical system.
Usage: python validate_selection.py selection.json
"""
import json,sys
from pathlib import Path
BASE=Path(__file__).resolve().parent

def load_catalog():
    return {r['L3_id']:r for r in (json.loads(l) for l in open(BASE/'L1_L2_L3_order_catalog.jsonl',encoding='utf-8'))}

def validate(payload,catalog=None):
    catalog=catalog or load_catalog();errors=[];missing=[]
    decision=payload.get('decision');orders=payload.get('orders',[])
    if decision not in ['select_orders','request_clarification','no_test','defer']:errors.append('Unknown decision.')
    if decision!='select_orders' and orders:errors.append('Non-order decisions must not contain orders.')
    if decision=='select_orders' and not orders:errors.append('select_orders requires at least one order.')
    l1=payload.get('selected_L1_id');l2=payload.get('selected_L2_id')
    if not any(r['selector_candidate'] and r['L1_id']==l1 and r['L2_id']==l2 for r in catalog.values()):errors.append('Unknown or empty selected L1/L2 candidate set.')
    def meaningful(value):
        if isinstance(value,list):return bool(value) and all(meaningful(x) for x in value)
        if isinstance(value,dict):return bool(value) and all(meaningful(x) for x in value.values())
        return value is not None and str(value).strip().lower() not in ['', 'unknown','unspecified','not specified','null']
    seen=set()
    for item in orders:
        oid=item.get('L3_id');entry=catalog.get(oid)
        if not entry:errors.append('Unknown L3 ID: '+str(oid));continue
        if not entry['selector_candidate']:errors.append('L3 is not in the selectable catalog: '+oid)
        if entry['L1_id']!=l1 or entry['L2_id']!=l2:errors.append('L3 is outside selected L1/L2: '+oid)
        params=dict(entry['fixed_parameters']);params.update(item.get('parameters',{}))
        for key,allowed in {'contrast':{'without','with','without_and_with'},'laterality':{'left','right','bilateral'}}.items():
            if key in params and (not isinstance(params[key],str) or params[key] not in allowed):errors.append('Invalid '+key+' value: '+oid)
        for key,value in entry['fixed_parameters'].items():
            if params.get(key)!=value:errors.append('Fixed order parameter was changed: '+oid+' / '+key)
        identity=(oid,json.dumps(params,sort_keys=True))
        if identity in seen:errors.append('Duplicate order with identical parameters: '+oid)
        seen.add(identity)
        for key in entry['required_parameters']:
            value=params.get(key)
            if not meaningful(value):
                missing.append(dict(L3_id=oid,parameter=key))
        if entry['action_role']=='pathology_add_on':
            specimen=params.get('existing_specimen')
            if specimen and specimen not in payload.get('available_specimen_ids',[]):errors.append('Pathology add-on specimen is not in available_specimen_ids: '+oid)
    return dict(valid_selection=not errors,parameters_complete=not missing,errors=errors,missing_parameters=missing,
        clinical_order_authorized=False,local_formulary_validated=False)

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Usage: python validate_selection.py selection.json')
    payload=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    result=validate(payload);print(json.dumps(result,ensure_ascii=False,indent=2))
    raise SystemExit(0 if result['valid_selection'] else 1)
