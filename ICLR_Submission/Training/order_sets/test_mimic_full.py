import numpy as np
import pyarrow as pa
import torch
from torch.nn import functional as F

from mimic_full_events import RAW_WIDTH, diagnostic
from mimic_note_supervision import NoteLabels
from mimic_pretrain_corpus import day_column
from mimic_rare_studies import verified
from train_mimic_full import catalogue_examples, grouped_loss


def test_note_labels_keep_findings_and_exclude_plan_and_deferred_exam():
    parser=NoteLabels()
    text=("Family History: Father underwent colonoscopy.\nPhysical Exam:\nEyes: PERRL.\nRectal: deferred.\n"
          "Neck: supple.\nPertinent Results:\nChest x-ray showed no new opacity.\nConsider MRI tomorrow.\n"
          "Brief Hospital Course:\nPatient underwent bronchoscopy today.\nDischarge Instructions:\nObtain EMG.\n")
    hits, scope=parser.extract(text)
    names={parser.actions[i] for i in hits}
    assert names=={"Physical examination/eyes","Physical examination/neck","Imaging/Radiography","Diagnostic procedures/Airway endoscopy"}
    assert scope=={"tests","exams"}
    start,end=hits[parser.actions.index("Physical examination/neck")]
    assert "supple" in text[start:end]


def test_other_system_needs_explicit_documentation():
    parser=NoteLabels()
    text="Physical Exam:\nHEENT: normal.\nPertinent Results:\nNo testing was performed."
    hits,_=parser.extract(text)
    assert not hits
    hits,_=parser.extract("Physical Exam:\nOther physical examination: focused bedside assessment completed.")
    assert parser.index["Physical examination/other"] in hits
    assert not list(verified("Physical Exam:\nThere were no other physical examination findings."))


def test_fractional_icu_timestamp_uses_the_same_day_as_second_precision_entries():
    ms=pa.array(["2180-07-23 23:50:49.983",None]).cast(pa.timestamp("us"))
    sec=pa.array(["2180-07-23 23:50:49",None]).cast(pa.timestamp("s"))
    np.testing.assert_array_equal(day_column(ms),day_column(sec))
    assert day_column(ms).tolist()==[int(np.datetime64("2180-07-23","D").astype(int)),-1]


def test_procedure_record_and_all_catalog_terms():
    assert diagnostic("Excision of Liver, Percutaneous Approach, Diagnostic")==("Diagnostic procedures/Diagnostic sampling",True)
    assert diagnostic("Lumbar puncture")==("Diagnostic procedures/Diagnostic sampling",True)
    assert diagnostic("Insertion of coronary stent")==(None,False)
    parser=NoteLabels()
    _,y,counts=catalogue_examples(parser.actions,"cpu")
    assert len(counts)==103 and y.sum(0).min()>0
    days=np.array([-123456789,123456789],dtype=np.int64)
    raw=days*RAW_WIDTH+1700
    np.testing.assert_array_equal(raw//RAW_WIDTH,days)
    assert (raw%RAW_WIDTH==1700).all()


def test_exact_grouped_objective_preserves_gradients_for_raw_codes():
    z=torch.tensor([[.6,-.8]],requires_grad=True)
    y=torch.tensor([[1.,0.],[0.,1.],[1.,0.]])
    full=(F.binary_cross_entropy_with_logits(z.expand_as(y),y,reduction="sum")+.5*(z.sigmoid()-y).square().sum())
    grouped=grouped_loss(z,y.sum(0),torch.ones(2)*3)
    torch.testing.assert_close(grouped,full)
    torch.testing.assert_close(torch.autograd.grad(grouped,z)[0],torch.autograd.grad(full,z)[0])
