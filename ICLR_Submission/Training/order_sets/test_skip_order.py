import numpy as np

from context_inputs import ClinicalText, state_events
from skip_order_data import LedgerMapper, SKIP, SOURCE, read, revised
from skip_order_model import calibrated_scores, decode, ledger_mask, serving_state


IHC = "Pathology/Immunohistochemistry"
STAIN = "Pathology/Special stains"
CBC = "Laboratory/Hematology"


def reference(intent,complete=True):
    return {"row_id":"example","pmcid":"case","turn":18,"origin":{},"prior_history":[],
            "prior_workup":[],"reasoning":"Current plan","decision_quote":"","target":intent,"complete":complete}


def test_remove_only_confirmed_repeats_and_preserve_unknowns():
    before = ([{"turn":14,"actions":[IHC,STAIN]}],{IHC,STAIN},{CBC})
    repeat = revised(reference([IHC,STAIN]),before)
    assert repeat["target"]==[SKIP] and repeat["kind"]=="repeat_only"
    mri = "Imaging/Magnetic resonance imaging"
    mixed = revised(reference([IHC,mri]),before)
    assert mixed["target"]==[mri] and mixed["kind"]=="mixed"
    for partial in (revised(reference([IHC],False),before), revised(reference([IHC,CBC]),before)):
        assert not partial["complete"] and partial["target"]==[]
    assert revised(reference([]),before)["kind"]=="no_order"


def test_ledger_counts_unavailable_but_excludes_unexecuted_and_future_orders():
    menu = read(SOURCE/"tool_catalog.json")
    mapper = LedgerMapper(menu)
    raw_stain = "Pathology/Special Stains and Histochemistry"
    history = [
        {"turn":13,"verb":"order_tests","noop":True,"payload":[CBC],"observation":CBC+": not available"},
        {"turn":14,"verb":"order_tests","payload":[IHC,raw_stain],
         "observation":IHC+": Not available in record.\n"+raw_stain+": Not available in record."},
        {"turn":15,"verb":"order_tests","payload":["Laboratory/Microbiology"],"think":"More data are needed.",
         "observation":"Laboratory/Microbiology: Not available in record."},
        {"turn":18,"verb":"order_tests","payload":[CBC],"observation":CBC+": Not available in record."}]
    snapshots = mapper.ledger(history,{14,18})
    assert not snapshots[14][1] and snapshots[18][1]=={IHC,STAIN}
    assert "Laboratory/Bacteriology" in snapshots[18][2]
    row, _ = serving_state({"turn":18,"reasoning":"Request stains.","prior_turns":history},menu,mapper)
    assert ledger_mask([row],[IHC,STAIN,CBC]).tolist()==[[True,True,False]]


def test_omit_current_turn_with_empty_ledger_keeps_provided_history():
    row,_ = serving_state({"reasoning":"Order a CBC.","prior_orders":[],
                           "prior_history":[{"turn":9,"answer":"persistent fatigue"}]},[],None)
    assert state_events(row,ClinicalText([CBC]))[1]==[(0,"persistent fatigue")]


def test_decoder_supports_multiple_new_categories_and_exclusive_skip():
    m = np.array([[9.,2.,3.,-2.],[2.,2.,3.,4.],[-3.,-3.,-3.,-1.]],np.float32)
    seen = np.array([[True,False,False],[False,False,True],[False,False,False]])
    p = calibrated_scores(m,seen,{"affine":{"slope":[1.]*4,"intercept":[0.]*4}})
    assert np.all(p[:,:-1][seen]==0.)
    pred = decode(p,{"skip":.6,"medical":[.5]*3})
    assert pred.tolist()==[[False,True,True],[False,False,False],[False,False,False]]
