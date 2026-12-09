"""Building the hospital catalogue: the order list as it is read, and which of its orders return which record.

Offline — a small order list, a stand-in for the catalogue's rule module, synthetic phase-tree profiles.
The tests at the end read the real rule module and the shipped catalogue; they are skipped where those are absent.
Run from Eval/code:  python -m pytest tests/test_hospital_catalog_build.py -q
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pytest                                 # noqa: E402

import hospital_catalog as H                 # noqa: E402
import sp_consult as S                       # noqa: E402
import staged_consult as G                   # noqa: E402
from test_staged_consult import _Doctor, _Patient, _act, cfg, image_case, order, phase_row, study      # noqa: E402

LAB, IMG, PATH, PHYS, PROC = "Laboratory", "Imaging", "Pathology", "Physiologic", "Diagnostic procedures"
HEM, ELEC, LIVER, RENAL = "Hematology", "Electrolytes and minerals", "Liver and protein chemistry", "Renal chemistry"
COAG, CARD, FLUID, GAS, VIR = ("Coagulation", "Cardiac and muscle markers", "CSF and other body fluids", "Blood gases",
                               "Virology")
CT, MRI, ECHO, RHYTHM = "Computed tomography", "Magnetic resonance imaging", "Echocardiography", "Cardiac rhythm testing"
SURG, IHC, GUIDED = "Surgical pathology", "Immunohistochemistry", "Image-guided sampling"

LIST = [  # (L1, L2, L3) in file order
    (LAB, HEM, "Complete blood count with differential"), (LAB, HEM, "Complete blood count without differential"),
    (LAB, HEM, "Hemoglobin measurement"), (LAB, HEM, "White blood cell count"),
    (LAB, HEM, "Manual leukocyte differential"),
    (LAB, ELEC, "Basic metabolic panel"), (LAB, ELEC, "Electrolyte panel"), (LAB, ELEC, "Electrolyte panel — Urine"),
    (LAB, ELEC, "Sodium"), (LAB, ELEC, "Sodium — Urine"), (LAB, ELEC, "Potassium"),
    (LAB, LIVER, "Comprehensive metabolic panel"), (LAB, LIVER, "Total protein"), (LAB, LIVER, "Total protein — CSF"),
    (LAB, RENAL, "Creatinine"), (LAB, RENAL, "Blood urea nitrogen"), (LAB, RENAL, "Urea"),
    (LAB, COAG, "Prothrombin time"),
    (LAB, CARD, "Troponin I"), (LAB, CARD, "Troponin T"), (LAB, CARD, "Creatine kinase, total"),
    (LAB, FLUID, "CSF protein measurement"),
    (LAB, GAS, "Arterial blood-gas analysis"), (LAB, GAS, "Arterial blood-gas analysis — Arterial blood"),
    (LAB, VIR, "HIV antibody testing"), (LAB, VIR, "HIV RNA testing"), (LAB, VIR, "HIV nucleic acid testing"),
    (LAB, VIR, "Hepatitis C antibody"), (LAB, VIR, "Hepatitis C virus antibody testing"),
    (IMG, CT, "CT — Chest"), (IMG, CT, "CT — Abdomen"), (IMG, CT, "CT — Chest / Abdomen / Pelvis"),
    (IMG, CT, "CT — Liver (multiphasic liver protocol)"), (IMG, CT, "CT — Orbits / Brain"),
    (IMG, CT, "CT — Soft tissue (specified region)"), (IMG, CT, "High-resolution CT — Chest (lung parenchyma)"),
    (IMG, MRI, "MRI — Brain"),
    (IMG, ECHO, "Transthoracic echocardiography"), (IMG, ECHO, "Transesophageal echocardiography"),
    (PHYS, RHYTHM, "12-lead electrocardiogram"),
    (PATH, SURG, "Histopathologic examination — Skin"), (PATH, SURG, "Histopathologic examination — Liver"),
    (PATH, SURG, "Histopathologic examination — site unspecified"),
    (PATH, IHC, "Immunohistochemistry — CD3"), (PATH, IHC, "Immunohistochemistry — CD30"),
    (PATH, IHC, "Immunohistochemistry — S100"),
    (PROC, GUIDED, "CT-guided biopsy"), (PROC, GUIDED, "CT-guided biopsy — Chest"),
]


def label(l1: str, l2: str, name: str) -> str:
    return f"{l1}/{l2}: {name}"


CBC_DIFF, CBC_NO, HGB, WBC, MANUAL = (label(LAB, HEM, n) for _, l2, n in LIST[:5])
BMP, ELECS, ELECS_URINE, SODIUM, SODIUM_URINE, POTASSIUM = (label(LAB, ELEC, n) for _, _, n in LIST[5:11])
CMP, PROTEIN, PROTEIN_CSF = (label(LAB, LIVER, n) for _, _, n in LIST[11:14])
CREATININE, BUN, UREA = (label(LAB, RENAL, n) for _, _, n in LIST[14:17])
PT = label(LAB, COAG, "Prothrombin time")
TROP_I, TROP_T = label(LAB, CARD, "Troponin I"), label(LAB, CARD, "Troponin T")
CSF_PROTEIN = label(LAB, FLUID, "CSF protein measurement")
ABG, ABG_ARTERIAL = (label(LAB, GAS, n) for _, _, n in LIST[22:24])
HIV_AB, HIV_RNA, HIV_NA, HCV_AB, HCV_AB_TESTING = (label(LAB, VIR, n) for _, _, n in LIST[24:29])
CT_CHEST, CT_ABDOMEN, CT_CAP, CT_LIVER, CT_HEAD, CT_SOFT, HRCT = (label(IMG, CT, n) for _, _, n in LIST[29:36])
MRI_BRAIN = label(IMG, MRI, "MRI — Brain")
TTE, TEE = label(IMG, ECHO, "Transthoracic echocardiography"), label(IMG, ECHO, "Transesophageal echocardiography")
ECG12 = label(PHYS, RHYTHM, "12-lead electrocardiogram")
HISTO_SKIN, HISTO_LIVER, HISTO_ANY = (label(PATH, SURG, n) for _, _, n in LIST[40:43])
IHC_CD3, IHC_CD30, IHC_S100 = (label(PATH, IHC, n) for _, _, n in LIST[43:46])
BIOPSY, BIOPSY_CHEST = (label(PROC, GUIDED, n) for _, _, n in LIST[46:48])


def other(l1: str, l2: str) -> str:
    return label(l1, l2, H.OTHER)


def list_file(tmp_path: Path, rows=LIST) -> Path:
    """The list as a csv; a row of four says in its last cell which records its order returns."""
    path = tmp_path / "names.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["L1", "L2", "L3"] + (["returns"] if any(len(row) > 3 for row in rows) else []))
        w.writerows(rows)
    return path


# --------------------------------------------------------------------------- #
# a stand-in for the catalogue's rule module: what it reads each name as
# --------------------------------------------------------------------------- #

def _c(key, name, l2, role="order", parents=(), l1=LAB) -> H.Concept:
    return H.Concept(key, name, l1, l2, role, tuple(parents))


CONCEPTS = {c.key: c for c in [
    _c("lab.hemoglobin", "Hemoglobin measurement", HEM), _c("lab.wbc", "White blood cell count", HEM),
    _c("lab.cbc_no_diff", "Complete blood count without differential", HEM, "panel"),
    _c("lab.cbc_diff", "Complete blood count with differential", HEM, "panel"),
    _c("lab.cbc", "Complete blood count — differential unspecified", HEM, "partial_order",
       ("lab.cbc_no_diff", "lab.cbc_diff")),
    _c("lab.manual_diff", "Manual leukocyte differential", HEM),
    _c("lab.differential", "Leukocyte differential — method unspecified", HEM, "partial_order",
       ("lab.manual_diff", "lab.cbc_diff")),
    _c("lab.mcv", "Mean corpuscular volume", HEM, "result_component", ("lab.cbc_no_diff", "lab.cbc_diff")),
    _c("lab.sodium", "Sodium", ELEC), _c("lab.potassium", "Potassium", ELEC), _c("lab.chloride", "Chloride", ELEC),
    _c("lab.electrolyte_panel", "Electrolyte panel", ELEC, "panel"), _c("lab.bmp", "Basic metabolic panel", ELEC, "panel"),
    _c("lab.cmp", "Comprehensive metabolic panel", LIVER, "panel"), _c("lab.protein_total", "Total protein", LIVER),
    _c("lab.creatinine", "Creatinine", RENAL), _c("lab.bun", "Blood urea nitrogen", RENAL), _c("lab.urea", "Urea", RENAL),
    _c("lab.renal_panel", "Renal function panel — composition unspecified", RENAL, "partial_order"),
    _c("lab.pt", "Prothrombin time", COAG), _c("lab.inr", "International normalized ratio", COAG, "result_component",
                                               ("lab.pt",)),
    _c("lab.troponin_i", "Troponin I", CARD), _c("lab.troponin_t", "Troponin T", CARD),
    _c("lab.troponin", "Troponin — analyte unspecified", CARD, "partial_order", ("lab.troponin_i", "lab.troponin_t")),
    _c("lab.csf_protein", "CSF protein measurement", FLUID), _c("lab.abg", "Arterial blood-gas analysis", GAS),
    _c("lab.urinalysis", "Urinalysis", "Urine studies", "panel"),
    _c("lab.hcv_ab", "Hepatitis C antibody", VIR), _c("lab.crag", "Cryptococcal antigen", "Mycology"),
    _c("infection.hiv..nucleic_acid_testing", "HIV nucleic acid testing", VIR),
    _c("infection.hiv..testing_assay_unspecified", "HIV testing — assay unspecified", VIR, "partial_order"),
    _c("imaging.ct.chest", "CT — Chest", CT, l1=IMG), _c("imaging.ct.liver", "CT — Liver", CT, l1=IMG),
    _c("imaging.ct.abdomen.chest", "CT — Chest / Abdomen", CT, l1=IMG), _c("imaging.ct.brain", "CT — Brain", CT, l1=IMG),
    _c("imaging.ct.foot", "CT — Foot", CT, l1=IMG), _c("imaging.hrct.chest", "High-resolution CT — Chest", CT, l1=IMG),
    _c("imaging.ct.unspecified", "CT — region unspecified", CT, "partial_order", l1=IMG),
    _c("imaging.mri.brain", "MRI — Brain", MRI, l1=IMG),
    _c("exam.tte", "Transthoracic echocardiography", ECHO, l1=IMG),
    _c("exam.tee", "Transesophageal echocardiography", ECHO, l1=IMG),
    _c("exam.echo", "Echocardiography — approach unspecified", ECHO, "partial_order", l1=IMG),
    _c("exam.ecg_12lead", "12-lead electrocardiogram", RHYTHM, l1=PHYS),
    _c("exam.ecg", "Electrocardiogram — lead configuration unspecified", RHYTHM, "partial_order", l1=PHYS),
    _c("pathology.histopath.liver", "Histopathologic examination — Liver", SURG, l1=PATH),
    _c("pathology.histopath.unspecified", "Histopathologic examination — site unspecified", SURG, l1=PATH),
    _c("pathology.biopsy_unspecified", "Biopsy-associated examination — preparation unspecified", SURG,
       "partial_order", l1=PATH),
    _c("component.gross_pathology", "Gross specimen examination", "Routine pathology components", "result_component",
       ("pathology.histopath.unspecified",), l1=PATH),
    _c("ihc.cd3", "Immunohistochemistry — CD3", IHC, "pathology_add_on", l1=PATH),
    _c("ihc.cla", "Immunohistochemistry — Cutaneous lymphocyte antigen", IHC, "pathology_add_on", l1=PATH),
    _c("ihc.unspecified", "Immunohistochemistry — marker / panel unspecified", IHC, "partial_order", l1=PATH),
    _c("procedure.guided.ct_guided_biopsy_liver", "CT-guided biopsy — Liver", GUIDED, l1=PROC),
    _c("procedure.guided.ct_guided_biopsy", "CT-guided biopsy — site unspecified", GUIDED, "partial_order", l1=PROC),
]}

# (section, the name as written[, modality]) -> the concepts it is read as: a key, or (key, variant, specimen)
READS = {
    (LAB, "hemoglobin"): ["lab.hemoglobin"], (LAB, "mcv"): ["lab.mcv"],
    (LAB, "complete blood count"): ["lab.cbc"],
    (LAB, "sodium"): ["lab.sodium"], (LAB, "serum sodium"): [("lab.sodium", "", "Serum")],
    (LAB, "urine sodium"): [("lab.sodium", "Urine", "Urine")], (LAB, "potassium"): ["lab.potassium"],
    (LAB, "urine potassium"): [("lab.potassium", "Urine", "Urine")], (LAB, "chloride"): ["lab.chloride"],
    (LAB, "urine hemoglobin"): [("lab.hemoglobin", "Urine", "Urine")],
    (LAB, "serum electrolytes"): [("lab.electrolyte_panel", "", "Serum")],
    (LAB, "urine electrolytes"): [("lab.electrolyte_panel", "Urine", "Urine")],
    (LAB, "sodium and potassium"): ["lab.sodium", "lab.potassium"],
    (LAB, "renal function tests"): ["lab.renal_panel"], (LAB, "creatinine"): ["lab.creatinine"],
    (LAB, "urea"): ["lab.urea"], (LAB, "inr"): ["lab.inr"], (LAB, "troponin"): ["lab.troponin"],
    (LAB, "protein"): ["lab.protein_total"], (LAB, "csf protein"): [("lab.csf_protein", "", "CSF")],
    (LAB, "cerebrospinal fluid protein"): [("lab.csf_protein", "", "CSF")],
    (LAB, "arterial blood gas"): [("lab.abg", "Arterial blood", "Arterial blood")],
    (LAB, "urinalysis"): [("lab.urinalysis", "", "Urine")],
    (LAB, "anti hcv"): ["lab.hcv_ab"], (LAB, "cryptococcal antigen"): ["lab.crag"],
    (LAB, "hiv viral load"): ["infection.hiv..nucleic_acid_testing"],
    (LAB, "hiv test"): ["infection.hiv..testing_assay_unspecified"],
    (IMG, "chest ct"): ["imaging.ct.chest"], (IMG, "chest", "ct"): ["imaging.ct.chest"],
    (IMG, "ct of chest and abdomen"): ["imaging.ct.abdomen.chest"], (IMG, "ct of the liver"): ["imaging.ct.liver"],
    (IMG, "head ct"): ["imaging.ct.brain"], (IMG, "ct of the foot"): ["imaging.ct.foot"],
    (IMG, "hrct chest"): ["imaging.hrct.chest"], (IMG, "ct"): ["imaging.ct.unspecified"],
    (IMG, "ct and mri of the brain"): ["imaging.ct.brain", "imaging.mri.brain"],
    (IMG, "echocardiogram"): ["exam.echo"], (PHYS, "ecg"): ["exam.ecg"],
    (PATH, "skin biopsy"): ["pathology.biopsy_unspecified"], (PATH, "liver histopathology"): ["pathology.histopath.liver"],
    (PATH, "gross examination"): ["component.gross_pathology"],
    (PATH, "immunohistochemistry"): ["ihc.unspecified"], (PATH, "cd3 immunostain"): ["ihc.cd3"],
    (PATH, "skin immunohistochemistry"): ["ihc.unspecified"], (PATH, "liver cla immunostain"): ["ihc.cla"],
    # the modality of a picture can make the rule module read a study of another field than the record names
    (IMG, "ct of the liver", "pet"): ["imaging.ct.brain"], (IMG, "foot", "ct"): ["imaging.ct.brain"],
    (PATH, "ct guided biopsy of the liver"): ["procedure.guided.ct_guided_biopsy_liver"],
    (PATH, "ct guided biopsy"): ["procedure.guided.ct_guided_biopsy"],
    (PATH, "tissue chloride"): ["lab.chloride"],            # filed with the pathology, read as a laboratory test
}
ANATOMY = [("whole_body", r"\bwhole body\b"), ("orbit", r"\borbit(s|al)?\b"), ("brain", r"\b(brain|head|cerebral)\b"),
           ("heart", r"\b(heart|cardiac)\b"), ("chest", r"\b(chest|thorax|lungs?|pulmonary)\b"),
           ("liver", r"\b(liver|hepatic)\b"), ("abdomen", r"\babdom\w*"), ("pelvis", r"\bpelvi\w*"),
           ("foot", r"\b(foot|feet)\b"), ("skin", r"\b(skin|cutaneous)\b")]
SPECIMENS = [("CSF", r"\b(csf|cerebrospinal fluid)\b"), ("Urine", r"\burine\b"), ("Serum", r"\bserum\b"),
             ("Blood", r"\bblood\b")]


class FakeRules:
    """What `hospital_catalog.V4Rules` gives, over the table above."""

    inside = {"orbit": {"brain"}, "heart": {"chest"}, "liver": {"abdomen"}}

    def read(self, l1, name, modality="", stain=""):
        hits = READS.get((l1, H.canon(name), H.canon(modality))) if modality else READS.get((l1, H.canon(name)))
        out = []
        for hit in hits or ():
            key, variant, specimen = (hit, "", "") if isinstance(hit, str) else hit
            c = CONCEPTS[key]
            out.append(H.Concept(c.key, c.name, c.l1, c.l2, c.role, c.parents, variant, specimen))
        return out

    def concept(self, key):
        return CONCEPTS.get(key)

    def regions(self, text, pathology=False):
        t = H.canon(text)
        keys = [k for k, pattern in ANATOMY if re.search(pattern, t)]
        hidden = {a for k in keys for a in self.inside.get(k, ())}      # the rule module names the narrower region only
        keys = [k for k in keys if k not in hidden]
        return ["whole_body"] if "whole_body" in keys else keys

    def specimen(self, text):
        found = [name for name, pattern in SPECIMENS if re.search(pattern, H.canon(text))]
        return found[0] if len(found) == 1 else ""

    def fixed(self, key):
        """The specimen a concept is of by its nature: None when it is another order in another specimen."""
        if not key.startswith("lab."):
            return "*"
        return {"lab.urinalysis": "Urine", "lab.csf_protein": "CSF", "lab.cbc": "", "lab.cbc_diff": "",
                "lab.cbc_no_diff": ""}.get(key)


@pytest.fixture
def linker(tmp_path):
    return H.Linker(H.read_list(list_file(tmp_path)), FakeRules())


@pytest.fixture(autouse=True)
def _clean():
    G.uninstall()
    yield
    G.uninstall()


# --------------------------------------------------------------------------- #
# the list
# --------------------------------------------------------------------------- #

def test_the_list_is_read_in_file_order_and_every_category_ends_with_the_last_line(tmp_path):
    rows = [(LAB, HEM, "Platelet count"), (IMG, CT, "CT — Chest"), (LAB, HEM, "Hemoglobin measurement"),
            (LAB, HEM, "PLATELET  count"), (LAB, CARD, "Creatine kinase, total")]
    pairs = H.read_list(list_file(tmp_path, rows))
    assert list(pairs) == [f"{LAB}/{HEM}", f"{IMG}/{CT}", f"{LAB}/{CARD}"]
    assert pairs[f"{LAB}/{HEM}"] == ["Platelet count", "Hemoglobin measurement", H.OTHER]     # the second spelling: once
    assert pairs[f"{LAB}/{CARD}"] == ["Creatine kinase, total", H.OTHER]                      # a name's own comma is kept


@pytest.mark.parametrize("row, said", [
    ((LAB, HEM, "Hemoglobin; ferritin"), "Hemoglobin; ferritin"),          # the separator of two categories
    ((LAB, "Hematology: red cells", "Hemoglobin"), "Hematology: red cells"),
    (("Laboratory/Blood", HEM, "Hemoglobin"), "Laboratory/Blood"),
    ((LAB, HEM, H.OTHER), H.OTHER),                                        # the last line is this module's own
])
def test_a_name_the_order_syntax_cannot_carry_is_refused(tmp_path, row, said):
    with pytest.raises(ValueError, match=re.escape(said)):
        H.read_list(list_file(tmp_path, [(LAB, HEM, "Platelet count"), row]))


# --------------------------------------------------------------------------- #
# laboratory records
# --------------------------------------------------------------------------- #

def test_a_record_is_returned_by_the_order_its_name_is_read_as(linker):
    link = linker.link(LAB, "Hemoglobin")
    assert link.cover[0] == HGB and link.specific and link.rule == "same test"
    assert linker.link(LAB, "Serum rhubarb").cover == [] and linker.link(LAB, "Serum rhubarb").extra == []


def test_a_panel_returns_a_record_of_one_of_its_components_and_a_larger_panel_does_too(linker):
    assert linker.link(LAB, "Hemoglobin").cover == [HGB, CBC_NO, CBC_DIFF]
    assert linker.link(LAB, "Sodium").cover == [SODIUM, ELECS, BMP, CMP]
    assert SODIUM not in linker.link(LAB, "Potassium").cover + linker.link(LAB, "Potassium").extra


def test_an_under_specified_name_is_returned_by_each_order_it_may_have_been(linker):
    link = linker.link(LAB, "Troponin")
    assert link.cover == [TROP_I, TROP_T] and not link.specific and link.rule == "candidate"
    assert linker.link(LAB, "Complete blood count").cover == [CBC_NO, CBC_DIFF]


def test_a_result_component_is_returned_by_the_order_that_reports_it(linker):
    assert linker.link(LAB, "INR").cover == [PT]
    assert linker.link(LAB, "MCV").cover == [CBC_NO, CBC_DIFF]


def test_a_panel_record_is_returned_in_part_by_the_orders_of_its_components(linker):
    link = linker.link(LAB, "Serum electrolytes")
    assert link.cover == [ELECS, BMP, CMP] and link.specific
    assert link.extra == [SODIUM, POTASSIUM]
    count = linker.link(LAB, "Complete blood count")
    assert set(count.extra) == {HGB, WBC, MANUAL} and not set(count.extra) & set(count.cover)


def test_a_panel_the_list_does_not_carry_is_returned_by_the_panels_that_hold_all_of_it(linker):
    link = linker.link(LAB, "Renal function tests")                    # creatinine and urea nitrogen
    assert link.cover == [BMP, CMP] and link.rule == "panel" and not link.specific
    assert set(link.extra) == {CREATININE, BUN, UREA}


def test_two_listed_names_of_one_test_are_one_order(linker):
    assert linker.link(LAB, "Urea").cover[:2] == [UREA, BUN]                        # one analyte, two units
    assert linker.link(LAB, "Anti-HCV").cover == [HCV_AB, HCV_AB_TESTING]           # the word "testing", "virus"
    assert linker.link(LAB, "HIV viral load").cover == [HIV_NA, HIV_RNA]            # RNA is the nucleic acid of HIV
    assert linker.link(LAB, "Arterial blood gas").cover == [ABG, ABG_ARTERIAL]      # the specimen said twice
    assert linker.link(LAB, "CSF protein").cover == [CSF_PROTEIN, PROTEIN_CSF]


def test_another_specimen_is_another_order(linker):
    link = linker.link(LAB, "Urine sodium")
    assert link.cover == [SODIUM_URINE, ELECS_URINE] and link.extra == [] and link.specimen == "Urine"
    blood = linker.link(LAB, "Serum sodium")
    assert blood.cover == linker.link(LAB, "Sodium").cover and blood.specimen == ""
    assert linker.link(LAB, "Urine electrolytes").cover == [ELECS_URINE]
    assert linker.link(LAB, "Urine electrolytes").extra == [SODIUM_URINE]


def test_a_name_of_two_tests_is_returned_whole_only_by_an_order_of_both(linker):
    link = linker.link(LAB, "Sodium and potassium")
    assert link.cover == [ELECS, BMP, CMP] and link.extra == [SODIUM, POTASSIUM] and not link.specific


def test_an_assay_left_open_is_returned_by_every_listed_assay_of_that_agent(linker):
    link = linker.link(LAB, "HIV test")
    assert link.cover == [HIV_AB, HIV_RNA, HIV_NA] and link.rule == "candidate"


def test_a_measured_value_is_read_in_the_specimen_of_its_report(linker):
    assert linker.analyte("", "Sodium") == [SODIUM, ELECS, BMP, CMP]
    assert linker.analyte("Urine", "Sodium") == [SODIUM_URINE, ELECS_URINE]
    assert linker.analyte("Urine", "Potassium") == [ELECS_URINE]          # no order of its own in urine: the panel's
    assert linker.analyte("CSF", "Protein") == [CSF_PROTEIN, PROTEIN_CSF]
    assert linker.analyte("Urine", "Serum sodium") == [SODIUM, ELECS, BMP, CMP]      # the value names its own specimen
    assert linker.analyte("Urine", "Hemoglobin") == []                    # never the blood order
    assert linker.analyte("", "Rhubarb") == []


def test_a_blood_value_the_rule_module_does_not_read_is_read_by_its_common_name(linker):
    assert linker.analyte("", "Leukocytes") == [WBC, CBC_NO, CBC_DIFF]
    assert linker.analyte("Urine", "Leukocytes") == []


# --------------------------------------------------------------------------- #
# studies
# --------------------------------------------------------------------------- #

def test_a_study_is_returned_by_the_orders_whose_field_contains_it(linker):
    link = linker.link(IMG, "Chest CT")
    assert link.cover == [CT_CHEST, CT_CAP] and link.extra == [] and link.rule == "same test"
    assert linker.link(IMG, "Chest", modality="CT").cover == [CT_CHEST, CT_CAP]        # a picture's own modality


def test_an_order_that_covers_part_of_a_study_returns_it_as_the_other_class(linker):
    link = linker.link(IMG, "CT of chest and abdomen")
    assert link.cover == [CT_CAP] and link.rule == "field"
    assert link.extra == [CT_CHEST, CT_ABDOMEN, CT_LIVER]                # each shows a part; the liver lies in the abdomen


def test_the_same_field_in_other_words_is_the_same_order(linker):
    link = linker.link(IMG, "CT of the liver")
    assert link.cover == [CT_LIVER, CT_ABDOMEN, CT_CAP]                  # the field itself first, then what contains it
    assert linker.link(IMG, "HRCT chest").cover == [HRCT]
    assert HRCT not in linker.link(IMG, "Chest CT").cover + linker.link(IMG, "Chest CT").extra    # another examination


def test_a_listed_field_is_read_region_by_region(linker):
    assert linker.link(IMG, "Head CT").cover == [CT_HEAD]               # "Orbits / Brain" is both, not the orbits alone


def test_a_study_that_states_no_region_is_placed_by_its_report(linker):
    bare = linker.link(IMG, "CT")
    assert bare.open and bare.cover == [] and bare.rule == "any of the examination"
    assert bare.extra == [CT_CHEST, CT_ABDOMEN, CT_CAP, CT_LIVER, CT_HEAD, CT_SOFT]
    placed = linker.link(IMG, "CT", findings="A 3 cm mass in the right lobe of the liver.")
    assert placed.cover == [CT_LIVER, CT_ABDOMEN, CT_CAP] and placed.extra == [] and placed.by_report
    assert placed.rule == "report"
    assert not linker.link(IMG, "Chest CT", findings="The liver is normal.").by_report       # the name said where


def test_a_report_that_names_no_listed_field_places_nothing(linker):
    foot = linker.link(IMG, "CT", findings="Fracture of the left foot.")               # the list has no CT of the foot
    assert not foot.by_report and foot.rule == "any of the examination"
    assert (foot.cover, foot.extra) == ([], linker.link(IMG, "CT").extra)


def test_a_study_of_no_stated_region_is_not_counted_as_placed_because_a_whole_body_order_holds_any(tmp_path):
    whole, chest = label(IMG, CT, "CT — Whole body"), label(IMG, CT, "CT — Chest")
    linker = H.Linker(H.read_list(list_file(tmp_path, [(IMG, CT, "CT — Chest"), (IMG, CT, "CT — Whole body")])),
                      FakeRules())
    bare = linker.link(IMG, "CT")
    assert (bare.cover, bare.extra, bare.rule) == ([whole], [chest], "any of the examination")
    assert linker.link(IMG, "Chest CT").rule == "same test" and linker.link(IMG, "Head CT").rule == "field"


def test_a_marker_stain_is_returned_by_the_orders_of_the_markers_it_names(linker):
    assert linker.link(PATH, "CD3 immunostain").cover == [IHC_CD3]
    report = linker.link(PATH, "Immunohistochemistry", findings="Positive for CD30 and S-100; negative for CD20.")
    assert report.cover == [] and report.extra == [IHC_CD30, IHC_S100] and report.by_report      # CD30 is not CD3
    assert linker.link(PATH, "Immunohistochemistry").extra == [IHC_CD3, IHC_CD30, IHC_S100]


def test_orders_told_apart_by_a_marker_are_never_sited_by_anatomy(tmp_path):
    cd3, cd30, cla = (label(PATH, IHC, f"Immunohistochemistry — {m}") for m in ("CD3", "CD30",
                                                                                "Cutaneous lymphocyte antigen"))
    rows = [(PATH, IHC, x.split(": ", 1)[1]) for x in (cd3, cd30, cla)]
    linker = H.Linker(H.read_list(list_file(tmp_path, rows)), FakeRules())
    # the site a record names is where the tissue came from, not which marker was stained ...
    bare = linker.link(PATH, "Skin immunohistochemistry")
    assert bare.open and (bare.cover, bare.extra) == ([], [cd3, cd30, cla])
    told = linker.link(PATH, "Skin immunohistochemistry", findings="The infiltrate is positive for CD30.")
    assert told.by_report and (told.cover, told.extra) == ([], [cd30])
    # ... and a marker whose name holds an anatomic word is still that marker
    named = linker.link(PATH, "Immunohistochemistry", findings="Cutaneous lymphocyte antigen is expressed.")
    assert named.extra == [cla]
    assert linker.link(PATH, "Liver CLA immunostain").cover == [cla]          # ... on tissue of another site


def test_a_reading_of_another_field_than_the_name_states_is_not_the_record_s(linker):
    """The modality or stain of a picture can make the rule module read a study of another field — a Papanicolaou
    stain reads as cervical cytology, on a pancreatic aspirate. The record's name says where: it is read alone."""
    plain = linker.link(IMG, "CT of the liver")
    assert plain.cover[0] == CT_LIVER and CT_HEAD not in plain.cover
    hinted = linker.link(IMG, "CT of the liver", "pet")                       # read as a CT of the brain
    assert (hinted.cover, hinted.extra) == (plain.cover, plain.extra)
    nothing = linker.link(IMG, "Foot", "ct")                                  # the same, and the name alone reads as nothing
    assert (nothing.cover, nothing.extra) == ([], [])


def test_a_biopsy_is_the_histopathology_of_its_site(linker):
    assert linker.link(PATH, "Skin biopsy").cover == [HISTO_SKIN, HISTO_ANY]
    assert linker.link(PATH, "Liver histopathology").cover == [HISTO_LIVER, HISTO_ANY]
    gross = linker.link(PATH, "Gross examination", findings="The liver specimen weighed 1,200 g.")
    assert gross.cover == [HISTO_LIVER, HISTO_ANY]


def test_an_examination_left_open_is_returned_by_each_way_of_doing_it(linker):
    assert linker.link(PHYS, "ECG").cover == [ECG12]
    assert linker.link(IMG, "Echocardiogram").cover == [TTE, TEE]


def test_a_procedure_is_returned_by_its_order_whatever_the_site(linker):
    link = linker.link(PATH, "CT-guided biopsy of the liver")
    assert link.cover == [BIOPSY] and link.extra == []                  # the chest order: another site
    bare = linker.link(PATH, "CT-guided biopsy")                        # no site said: the order without one is its own
    assert (bare.cover, bare.extra, bare.rule) == ([BIOPSY], [BIOPSY_CHEST], "generic order")


def test_a_report_of_two_examinations_is_returned_in_part_by_each(linker):
    link = linker.link(IMG, "CT and MRI of the brain")
    assert link.cover == [] and link.extra == [CT_HEAD, MRI_BRAIN]


def test_a_study_no_order_contains_names_its_category(linker):
    link = linker.link(IMG, "CT of the foot")
    assert (link.cover, link.extra, link.home) == ([], [], f"{IMG}/{CT}")


def test_names_read_as_one_order_are_listed_once(tmp_path):
    rows = [(LAB, "Mycology", "Cryptococcal antigen"), (LAB, "Mycology", "Cryptococcus antigen testing"),
            (LAB, VIR, "Hepatitis C antibody"), (LAB, VIR, "Hepatitis C virus antibody testing"),
            (LAB, VIR, "HIV antibody testing")]
    linker = H.Linker(H.read_list(list_file(tmp_path, rows)), FakeRules())
    assert linker.alike_names() == [
        [f"{LAB}/Mycology: Cryptococcal antigen", f"{LAB}/Mycology: Cryptococcus antigen testing"],
        [HCV_AB, HCV_AB_TESTING]]


def test_a_list_that_carries_one_of_two_names_of_a_test_returns_a_record_read_as_the_other(tmp_path):
    rows = [(LAB, "Mycology", "Cryptococcus antigen testing"), (LAB, VIR, "HIV antibody testing")]
    linker = H.Linker(H.read_list(list_file(tmp_path, rows)), FakeRules(), panels={}, alternatives={}, same=(),
                      generic={}, aliases={})
    assert linker.link(LAB, "Cryptococcal antigen").cover == [f"{LAB}/Mycology: Cryptococcus antigen testing"]
    assert linker.alike_names() == [] and linker.check() is None            # a list need not carry both names


def test_the_tables_name_only_what_the_rule_module_knows(linker):
    with pytest.raises(ValueError, match="lab.hematocrit"):             # the stand-in knows a handful of concepts
        linker.check()
    assert H.Linker(linker.pairs, FakeRules(), panels={"lab.bmp": ("lab.sodium",)}, alternatives={}, same=(),
                    generic={}, aliases={}).check() is None
    with pytest.raises(ValueError, match="No such order"):
        H.Linker(linker.pairs, FakeRules(), panels={}, alternatives={"exam.ecg": (f"{PHYS}/{RHYTHM}: No such order",)},
                 same=(), generic={}, aliases={}).check()


# --------------------------------------------------------------------------- #
# the catalogue as built
# --------------------------------------------------------------------------- #

def lab(name: str, finding: str, *results: tuple[str, str], **more) -> dict:
    return study(name, finding, Results=[{"Analyte": a, "Value": v} for a, v in results], **more)


def built_row() -> dict:
    """`phase_row` (a blood count with a leukocyte value, a chest CT) plus what the rules above have to place."""
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Lab_Initial"] += [
        lab("Serum electrolytes", "Hyponatremia.", ("Sodium", "128"), ("Potassium", "3.1"), ("Chloride", "90")),
        lab("24-hour urine collection", "Low urinary sodium.", ("Sodium", "12"), ("Potassium", "20")),
        lab("Routine laboratory tests", "Unremarkable.", ("Sodium", "140"), ("Potassium", "4.0"), ("Rhubarb", "1")),
        study("Anti-X antibody", "Positive at 1:320.", Test_type="Hematology"),
        study("Serum rhubarb", "Raised.", Test_type="Clinical Chemistry"),
        study("Renal function tests", "Normal.", Test_type="Clinical Chemistry"),
        study("Urinalysis", "Bland sediment.")]
    case["2_Initial_Dx"]["Imaging_Initial"] += [study("CT", "A 3 cm mass in the right lobe of the liver."),
                                                study("CT", "No abnormality."),
                                                study("CT of the foot", "Normal.")]
    case["2_Initial_Dx"]["Physiologic_Test_Initial"] = [study("ECG", "Sinus rhythm."),
                                                        study("Tilt test", "Negative.")]
    return row


@pytest.fixture
def built(tmp_path):
    data, audit = H.build(list_file(tmp_path), [built_row()], FakeRules())
    return H.Catalog(data), audit


def test_build_keeps_the_list_and_writes_an_entry_for_every_record(built):
    cat, audit = built
    assert cat.data["schema"] == H.SCHEMA and cat.pairs[0] == f"{LAB}/{HEM}"
    assert cat.tests(f"{LAB}/{HEM}")[-1] == H.OTHER and cat.tests(f"{IMG}/{CT}")[0] == "CT — Chest"
    flat = G.adapt_row(built_row(), {}, lines=True)
    for section, (l1, _, _) in S.TEST_SECTIONS.items():
        for it in flat[section]:
            assert cat.orders(l1, it["test_name"], it.get("modality"), it.get("stain"), it["findings"]), it["test_name"]
    assert audit["records"]["studies"] == sum(len(flat[s]) for s in S.TEST_SECTIONS)
    assert audit["records"]["without an order"] == 0


def test_build_reads_each_value_of_the_profiles_in_the_specimen_of_its_report(built):
    cat, _ = built
    assert cat.line_orders(LAB, "Serum electrolytes", "Sodium") == [ELECS, BMP, CMP, SODIUM]    # a panel's own report
    assert cat.line_orders(LAB, "24-hour urine collection", "Sodium") == [SODIUM_URINE, ELECS_URINE]
    assert cat.line_orders(LAB, "Complete blood count", "Leukocytes") == [WBC, CBC_NO, CBC_DIFF]
    assert cat.entry(LAB, "24-hour urine collection")["specimen"] == "Urine"
    assert "specimen" not in cat.entry(LAB, "Serum electrolytes")


def test_build_places_a_study_by_its_own_report_and_keeps_the_name_for_the_others(built):
    cat, _ = built
    mass, clear = [it["findings"] for it in G.adapt_row(built_row(), {}, lines=True)["Imaging_Results"]
                   if it["test_name"] == "CT"]
    assert "liver" in mass and cat.orders(IMG, "CT", findings=mass) == [CT_LIVER, CT_ABDOMEN, CT_CAP]
    assert CT_CHEST in cat.orders(IMG, "CT", findings=clear)                             # nothing stated: any CT order
    assert cat.orders(IMG, "CT", findings=clear) == cat.orders(IMG, "CT")


def test_what_no_order_names_is_returned_by_the_last_line_of_its_category(built):
    cat, audit = built
    assert cat.orders(IMG, "CT of the foot") == [other(IMG, CT)]                  # the category its name is read into
    assert cat.orders(LAB, "Routine laboratory tests") == [other(LAB, ELEC)]      # where its measured values are
    assert cat.line_orders(LAB, "Routine laboratory tests", "Sodium") == [SODIUM, ELECS, BMP, CMP]
    assert cat.line_orders(LAB, "Routine laboratory tests", "Rhubarb") == [other(LAB, ELEC)]
    assert cat.orders(LAB, "Anti-X antibody") == [other(LAB, HEM)]                # the profile's own test type
    assert cat.orders(LAB, "Serum rhubarb") == [other(LAB, ELEC)]                 # where records of its test type are
    assert cat.orders(PHYS, "Tilt test") == [other(PHYS, RHYTHM)]                 # its section has one category
    # nothing says where: a name read into a category the list lacks, no value, no test type — any category of
    # its section, the one most of the section's records are ordered in first
    anywhere = cat.orders(LAB, "Urinalysis")
    assert anywhere[:2] == [other(LAB, HEM), other(LAB, ELEC)]
    assert anywhere[2:] == [other(LAB, l2) for l2 in (LIVER, RENAL, COAG, CARD, FLUID, GAS, VIR)]
    last = audit["records"]["last line"]
    assert audit["records"]["by rule"]["last line of a category"] == 7 == sum(last["by"].values())
    assert last["by"] == {"where its measured values are ordered": 2, "any category of its section": 2,
                          "the category its name is read into": 1, "the profile's own test type": 1,
                          "where records of its test type are": 1}
    assert last["categories per record"] == {"1": 6, "9": 1}
    assert last["measured values"] == {"all with an order of their own": 1, "some": 1, "none": 0,
                                       "no measured value": 5}


def typed_row() -> dict:
    """Twenty-one chemistry records the list has an order for — thirteen electrolytes, seven renal, one of the
    blood count — and one it has none for."""
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Lab_Initial"] = (
        [study("Sodium", "Normal.", Test_type="Clinical Chemistry") for _ in range(13)]
        + [study("Creatinine", "Normal.", Test_type="Clinical Chemistry") for _ in range(7)]
        + [study("Hemoglobin", "Normal.", Test_type="Clinical Chemistry"),
           study("Serum rhubarb", "Raised.", Test_type="Clinical Chemistry")])
    return row


def test_a_record_of_a_test_type_is_returned_by_the_last_line_of_each_category_that_type_is_ordered_in(tmp_path):
    cat = H.Catalog(H.build(list_file(tmp_path), [typed_row()], FakeRules())[0])
    # 13 and 7 of 21 — the one blood count in twenty-one (under H.TYPE_SHARE) is not where a chemistry test is sought
    assert H.TYPE_SHARE == 0.05
    assert cat.orders(LAB, "Serum rhubarb") == [other(LAB, ELEC), other(LAB, RENAL)]


def urine_row() -> dict:
    row = phase_row()
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Lab_Initial"] += [
        study("Sodium", "Normal.", Test_type="Clinical Chemistry"),         # where a chemistry test is ordered
        study("Serum custard", "Raised.", Test_type="Clinical Chemistry"),
        study("Urine mercury", "Raised."),                                  # nothing but its name says where
        study("Urine rhubarb", "Raised.", Test_type="Hematology"),          # its test type names a category
        study("Urine custard", "Raised.", Test_type="Clinical Chemistry")]  # its test type only suggests one
    return row


def test_a_record_of_a_specimen_the_list_has_a_category_for_is_returned_by_that_category_s_last_line(tmp_path):
    urine = "Urine studies"
    data, audit = H.build(list_file(tmp_path, [*LIST, (LAB, urine, "Urine dipstick")]), [urine_row()], FakeRules())
    cat = H.Catalog(data)
    assert H.SPECIMEN_HOME["Urine"] == f"{LAB}/{urine}"
    assert cat.orders(LAB, "Urine mercury") == [other(LAB, urine)]                      # and not any category at all
    assert cat.orders(LAB, "Urine rhubarb") == [other(LAB, urine), other(LAB, HEM)]     # beside its test type's own
    assert cat.orders(LAB, "Serum custard") == [other(LAB, ELEC)]                       # where chemistry tests are
    assert cat.orders(LAB, "Urine custard") == [other(LAB, urine)]                      # ... which a urine test is not
    last = audit["records"]["last line"]
    assert last["by"] == {"the specimen its name states": 2, "the profile's own test type": 1,
                          "where records of its test type are": 1}
    assert last["under the category of their specimen"] == 3


def test_an_order_that_names_a_group_returns_every_record_of_its_section_whose_name_it_finds(tmp_path):
    rows = [*LIST, (LAB, HEM, "Antibody testing", r"\bantibody\b|\bchest\b"), (IMG, CT, "Chest imaging", r"\bCHEST\b")]
    antibodies, chest = label(LAB, HEM, "Antibody testing"), label(IMG, CT, "Chest imaging")
    data, audit = H.build(list_file(tmp_path, rows), [built_row()], FakeRules())
    cat = H.Catalog(data)
    assert cat.tests(f"{LAB}/{HEM}")[-2:] == ["Antibody testing", H.OTHER]              # listed like any order
    assert cat.orders(LAB, "Anti-X antibody") == [antibodies]                           # no longer the last line's
    assert cat.orders(IMG, "Chest CT") == [CT_CHEST, CT_CAP, chest]                     # beside the record's own orders
    assert cat.orders(IMG, "CT of the foot") == [other(IMG, CT)]                        # a name it does not find
    returned = audit["records"]["returned"]
    assert returned == {"whole by a listed order": 9, "only in part by a listed order": 1,
                        "only by an order that names a group": 1, "only by the last line of a category": 6,
                        "as a finding of the physical examination": 0}
    assert audit["records"]["by rule"]["order that names a group"] == 1
    assert antibodies not in audit["list"]["orders no record is returned by"]


def test_an_order_that_names_a_group_returns_a_record_of_another_section_that_is_read_into_its_own(tmp_path):
    row = phase_row()
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Pathology_Initial"] = [
        study("Tissue chloride", "High."), study("Chloride-rich deposit", "Seen.")]
    halides = label(LAB, ELEC, "Halide testing")
    data, _ = H.build(list_file(tmp_path, [*LIST, (LAB, ELEC, "Halide testing", "chloride")]), [row], FakeRules())
    cat = H.Catalog(data)
    assert halides in cat.orders(PATH, "Tissue chloride")               # the rule module reads a laboratory test
    assert halides not in cat.orders(PATH, "Chloride-rich deposit")     # a pathology record of that word is none


def test_what_a_listed_order_returns_is_a_regular_expression(tmp_path):
    rows = [(LAB, HEM, "Platelet count", ""), (LAB, HEM, "Antibody testing", "(antibody")]
    with pytest.raises(ValueError, match=r"line 3: .*regular expression.*\(antibody"):
        H.read_list(list_file(tmp_path, rows))


# --------------------------------------------------------------------------- #
# what was read by hand: a name as a listed order, as a finding of the physical examination, into one category
# --------------------------------------------------------------------------- #

def reading(section: str, name: str, **what: str) -> dict:
    """One row of the readings: a record name, and the order, the examination or the category it was read as."""
    return {"section": section, "record name": name, **what}


def read_by_hand(tmp_path, *rows: dict):
    data, audit = H.build(list_file(tmp_path), [built_row()], FakeRules(), readings=rows)
    return H.Catalog(data), audit


def test_a_name_read_by_hand_as_a_listed_order_is_returned_by_that_order(tmp_path):
    cat, audit = read_by_hand(tmp_path, reading(LAB, "anti-x  ANTIBODY", order=HIV_AB))     # case and spacing apart
    assert cat.orders(LAB, "Anti-X antibody") == [HIV_AB]                               # no longer the last line's
    returned = audit["records"]["returned"]
    assert (returned["whole by a listed order"], returned["only by the last line of a category"]) == (10, 6)
    assert audit["records"]["by rule"]["read by hand"] == 1
    assert sum(audit["records"]["by rule"].values()) == audit["records"]["studies"]
    assert HIV_AB not in audit["list"]["orders no record is returned by"]


def test_a_report_read_by_hand_as_a_listed_order_is_returned_by_it_line_by_line(tmp_path):
    cat, _ = read_by_hand(tmp_path, reading(LAB, "Routine laboratory tests", order=BMP))
    assert cat.orders(LAB, "Routine laboratory tests") == [BMP]
    assert cat.line_orders(LAB, "Routine laboratory tests", "Rhubarb") == [BMP]         # a value no order names
    assert cat.line_orders(LAB, "Routine laboratory tests", "Sodium") == [BMP, SODIUM, ELECS, CMP]


def test_a_reading_of_an_order_the_list_does_not_carry_is_left_out_and_named(tmp_path):
    gone = label(LAB, VIR, "Rhubarb antibody testing")
    cat, audit = read_by_hand(tmp_path, reading(LAB, "Anti-X antibody", order=gone),
                              reading(LAB, "No such record", order=HIV_AB))
    assert cat.orders(LAB, "Anti-X antibody") == [other(LAB, HEM)]                      # as without the reading
    assert audit["readings"] == {"rows": 2, "used": {"order": 0, "examination": 0, "category": 0},
                                 "not on the list": [f"{LAB} | Anti-X antibody -> {gone}"],
                                 "names no record carries": 1}


def test_a_name_read_as_a_finding_of_the_physical_examination_is_returned_by_that_examination(tmp_path):
    cat, audit = read_by_hand(tmp_path, reading(PHYS, "Tilt test", examination="cardiovascular"))
    assert cat.orders(PHYS, "Tilt test") == ["Physical Examination/cardiovascular"]     # and by no order of the list
    returned = audit["records"]["returned"]
    assert returned["as a finding of the physical examination"] == 1
    assert returned["only by the last line of a category"] == 6 and sum(returned.values()) == 17
    assert audit["records"]["by rule"]["physical examination"] == 1
    assert audit["records"]["returned by an order of another section"] == {}
    assert audit["readings"]["used"] == {"order": 0, "examination": 1, "category": 0}


def test_a_finding_of_two_examinations_is_returned_by_either(tmp_path):
    cat, _ = read_by_hand(tmp_path, reading(PHYS, "Tilt test", examination="cardiovascular; Neurologic"))
    assert cat.orders(PHYS, "Tilt test") == ["Physical Examination/cardiovascular", "Physical Examination/neurologic"]


def test_a_reading_names_an_examination_the_doctor_can_ask_for(tmp_path):
    with pytest.raises(ValueError, match=r"Tilt test.*'tilting' is no physical examination"):
        read_by_hand(tmp_path, reading(PHYS, "Tilt test", examination="tilting"))


def test_a_finding_of_the_physical_examination_does_not_say_where_tests_of_its_type_are_ordered(tmp_path):
    row = typed_row()                   # thirteen electrolytes, seven renal: where a chemistry test is looked for
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Lab_Initial"] += [
        study("Bedside rhubarb", "Seen.", Test_type="Clinical Chemistry") for _ in range(9)]
    data, _ = H.build(list_file(tmp_path), [row], FakeRules(),
                      readings=[reading(LAB, "Bedside rhubarb", examination="general")])
    assert H.Catalog(data).orders(LAB, "Serum rhubarb") == [other(LAB, ELEC), other(LAB, RENAL)]


def test_an_episode_returns_such_a_finding_with_the_examination_and_with_no_order(tmp_path):
    cat, _ = read_by_hand(tmp_path, reading(PHYS, "Tilt test", examination="cardiovascular"))
    path = tmp_path / "hospital.json"
    path.write_text(json.dumps(cat.data, ensure_ascii=False), encoding="utf-8")
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="hospital", catalog=path)
    c = cfg(tmp_path)
    ep = S.parse_profile(built_row(), c)
    env = S.Env(c, ep)
    assert ep.unlinked == []
    text, _, _ = order(env, "order_tests", ECG12, other(PHYS, RHYTHM))
    assert f"{ECG12} — ECG: Sinus rhythm." in text and "Tilt test" not in text
    text, _, _ = order(env, "physical_examination", "cardiovascular")
    assert "cardiovascular — Tilt test: Negative." in text


def photographed_case(tmp_path, readings=()):
    """(row, config) of a case whose one imaging record is a clinical photograph; the environment is installed on the
    catalogue built with `readings`."""
    row, index = image_case(tmp_path)
    case = row["profile"]["Case_Profile"]
    case["5_Etiology_Dx"][0]["Imaging_Etiology"] = []
    case["2_Initial_Dx"]["Imaging_Initial"] = [study(
        "Clinical photograph of the rash", "FIG1A shows a rash.",
        media_evidence=[{"image_id": "PMC1_img_1", "panel_id": "FIG1A", "modality": "clinical_photo"}])]
    data, _ = H.build(list_file(tmp_path), [row], FakeRules(), readings=readings)
    path = tmp_path / ("read.json" if readings else "unread.json")      # a catalogue is loaded once per path
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    G.uninstall()
    G.install(image_index=index, order_level="hospital", catalog=path)
    return row, cfg(tmp_path)


def photographed(tmp_path, readings=()):
    row, c = photographed_case(tmp_path, readings)
    return S.Env(c, S.parse_profile(row, c))


def test_a_photograph_the_examination_returned_is_checked_and_read_like_any_picture(tmp_path):
    """The integrity check follows the examination that brought the picture, and is told what was asked for; the
    photograph's written reading is released by the department that reads photographs."""
    row, c = photographed_case(tmp_path, [reading(IMG, "Clinical photograph of the rash", examination="skin")])
    doctor = _Doctor([_act("begin_workup"), _act("physical_examination: skin"), _act("gate_verdict: pass"),
                      _act("consult_specialist: dermatology"), _act("final_diagnosis: lung abscess")])
    rec = S.run_episode(c, row, doctor, _Patient(), [])
    assert [t["verb"] for t in rec["turns"]] == ["begin_workup", "physical_examination", "gate_verdict",
                                                 "consult_specialist", "final_diagnosis"]
    examined, gate, consult = rec["turns"][1:4]
    assert examined["images"] == 1 and "skin — Clinical photograph of the rash: [image IMG-1 attached" in examined[
        "observation"]
    assert "rash." not in examined["observation"]                       # the reading waits for the check and the consult
    assert gate["gate"]["verdict"] == "pass" and gate["gate"]["gt_mismatch"] is False
    check = next(p for p in doctor.prompts if p.startswith("EVIDENCE INTEGRITY CHECK"))
    assert "\nYou ordered: skin\n" in check and "Returned: IMG-1 (Clinical photograph of the rash)" in check
    assert "IMG-1 shows a rash." in consult["observation"] and "FIG" not in consult["observation"]


def test_a_photograph_read_as_a_finding_comes_with_the_examination_picture_and_all(tmp_path):
    env = photographed(tmp_path, [reading(IMG, "Clinical photograph of the rash", examination="skin")])
    text, parts, extras = order(env, "physical_examination", "skin")
    assert "skin — Clinical photograph of the rash: [image IMG-1 attached" in text
    assert len(parts) == 1 and extras["images"] == 1
    # ... and without that reading the examination shows no photograph: it waits on the last line of a category
    text, parts, extras = order(photographed(tmp_path), "physical_examination", "skin")
    assert "photograph" not in text and not parts and not extras.get("images")


def test_a_name_read_by_hand_into_a_category_is_returned_by_that_category_s_last_line_alone(tmp_path):
    cat, audit = read_by_hand(tmp_path, reading(LAB, "Urinalysis", category=f"{LAB}/{RENAL}"),
                              reading(LAB, "Serum electrolytes", category=f"{LAB}/{RENAL}"))
    assert cat.orders(LAB, "Urinalysis") == [other(LAB, RENAL)]                 # of nine categories without it
    assert other(LAB, RENAL) not in cat.orders(LAB, "Serum electrolytes")       # an order returns it: nothing to place
    last = audit["records"]["last line"]
    assert last["by"]["read by hand"] == 1 and last["categories per record"] == {"1": 7}
    assert audit["readings"]["used"] == {"order": 0, "examination": 0, "category": 1}


def test_a_reading_into_a_category_the_list_lacks_is_left_out_and_named(tmp_path):
    cat, audit = read_by_hand(tmp_path, reading(LAB, "Urinalysis", category=f"{LAB}/Urine studies"))
    assert len(cat.orders(LAB, "Urinalysis")) == 9
    assert audit["readings"]["not on the list"] == [f"{LAB} | Urinalysis -> {LAB}/Urine studies"]


def readings_file(tmp_path: Path, *rows: tuple) -> Path:
    path = tmp_path / "readings.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "record name", "order", "examination", "category", "basis"])
        w.writerows(rows)
    return path


def test_the_readings_are_a_csv_of_names_each_read_as_one_thing(tmp_path):
    path = readings_file(tmp_path, (LAB, "Anti-X antibody", HIV_AB, "", "", "read by hand"),
                         (PHYS, "Tilt test", "", "cardiovascular", "", ""), ("", "", "", "", "", ""),
                         (LAB, "Urinalysis", "", "", f"{LAB}/{RENAL}", ""))
    data, audit = H.build(list_file(tmp_path), [built_row()], FakeRules(), readings=path)
    cat = H.Catalog(data)
    assert cat.orders(LAB, "Anti-X antibody") == [HIV_AB] and cat.orders(LAB, "Urinalysis") == [other(LAB, RENAL)]
    assert audit["readings"]["used"] == {"order": 1, "examination": 1, "category": 1}
    assert audit["sources"]["readings"]["sha256"] and audit["readings"]["rows"] == 3


@pytest.mark.parametrize("rows, said", [
    ([(LAB, "Urinalysis", HIV_AB, "", f"{LAB}/{RENAL}", "")], r"line 2: .*Urinalysis.* one of order, examination, category"),
    ([(LAB, "Urinalysis", "", "", "", "")], r"line 2: .*Urinalysis.* one of order, examination, category"),
    ([(LAB, "Urinalysis", HIV_AB, "", "", ""), (LAB, "urinalysis", HIV_AB, "", "", "")], r"line 3: .*read twice"),
    ([("", "Urinalysis", HIV_AB, "", "", "")], r"line 2: .*section"),
])
def test_a_row_of_the_readings_that_says_two_things_or_none_is_refused(tmp_path, rows, said):
    with pytest.raises(ValueError, match=said):
        H.build(list_file(tmp_path), [built_row()], FakeRules(), readings=readings_file(tmp_path, *rows))


def test_without_readings_nothing_is_read_by_hand(built):
    _, audit = built
    assert audit["readings"] == {"rows": 0, "used": {"order": 0, "examination": 0, "category": 0},
                                 "not on the list": [], "names no record carries": 0}
    assert "readings" not in audit["sources"]


def pictured_row() -> dict:
    row = phase_row()
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Imaging_Initial"] = [study(
        "Chest", "FIG1A shows a mass; FIG2A shows uptake.", media_evidence=[
            {"image_id": "PMC1_img_1", "panel_id": "FIG1A", "modality": "CT"},
            {"image_id": "PMC1_img_2", "panel_id": "FIG2A", "modality": "PET"}])]
    return row


def test_a_later_picture_of_a_study_has_an_order_of_its_own(tmp_path):
    data, audit = H.build(list_file(tmp_path), [pictured_row()], FakeRules())
    cat = H.Catalog(data)
    assert cat.orders(IMG, "Chest", "CT") == [CT_CHEST, CT_CAP]
    assert cat.orders(IMG, "Chest", "PET") == [other(IMG, CT), other(IMG, MRI), other(IMG, ECHO)]   # read as nothing
    assert audit["records"]["entries"] == len(data["records"]) and audit["records"]["without an order"] == 0


def test_build_keeps_the_name_for_a_report_that_names_no_listed_field(tmp_path):
    row = phase_row()
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Imaging_Initial"] = [study("CT", "Fracture of the left foot.")]
    data, audit = H.build(list_file(tmp_path), [row], FakeRules())
    cat = H.Catalog(data)
    assert not [key for key in data["records"] if "#" in key]
    assert cat.orders(IMG, "CT", findings="Fracture of the left foot.") == cat.orders(IMG, "CT") != []
    assert audit["records"]["without an order"] == 0 and audit["records"]["placed by their report"] == 0


def test_the_audit_counts_how_each_record_was_linked(built):
    _, audit = built
    by = audit["records"]["by rule"]
    assert by["same test"] == 3            # two chest CTs and a panel named as listed
    assert by["candidate"] == 4            # three blood counts, the ECG
    assert by["panel"] == 1 and by["report"] == 1 and by["any of the examination"] == 1
    assert sum(by.values()) == audit["records"]["studies"]
    assert audit["values"] == {"measured": 9, "with an order of their own": 8}
    assert audit["list"]["orders"] == len(LIST) and audit["list"]["categories"] == 16
    assert f"{LAB}/{VIR}: HIV antibody testing" in audit["list"]["orders no record is returned by"]
    assert CT_CHEST not in audit["list"]["orders no record is returned by"]


def test_the_audit_says_how_much_of_a_record_a_listed_order_returns(built):
    _, audit = built
    assert audit["records"]["returned"] == {"whole by a listed order": 9, "only in part by a listed order": 1,
                                            "only by an order that names a group": 0,
                                            "only by the last line of a category": 7,
                                            "as a finding of the physical examination": 0}
    assert audit["records"]["returned by an order of another section"] == {}


def test_the_audit_counts_the_records_an_order_of_another_section_returns(tmp_path):
    row = phase_row()
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Pathology_Initial"] = [
        study("CT-guided biopsy of the liver", "Hepatocellular carcinoma.")]
    _, audit = H.build(list_file(tmp_path), [row], FakeRules())
    assert audit["records"]["returned by an order of another section"] == {f"{PATH} -> {PROC}": 1}


def test_an_episode_runs_on_a_built_catalogue(tmp_path, built):
    path = tmp_path / "hospital.json"
    path.write_text(json.dumps(built[0].data, ensure_ascii=False), encoding="utf-8")
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="hospital", catalog=path)
    c = cfg(tmp_path)
    ep = S.parse_profile(built_row(), c)
    env = S.Env(c, ep)
    assert ep.unlinked == []
    text, _, _ = order(env, "order_tests", SODIUM, CT_ABDOMEN, ECG12)
    assert f"{SODIUM} — Serum electrolytes: Sodium 128." in text                  # a single test: its own value
    assert f"{SODIUM} — Routine laboratory tests: Sodium 140." in text
    assert "Sodium 12." not in text and "Potassium" not in text                   # the urine sodium: another order
    assert f"{CT_ABDOMEN} — CT: A 3 cm mass in the right lobe of the liver." in text
    assert f"{ECG12} — ECG: Sinus rhythm." in text
    text, _, _ = order(env, "order_tests", BMP)
    assert f"{BMP} — Serum electrolytes: Hyponatremia. Results: Sodium 128; Potassium 3.1; Chloride 90." in text
    assert f"{BMP} — Renal function tests: Normal." in text


def test_main_builds_shows_and_explains(tmp_path, monkeypatch, capsys):
    names, out = list_file(tmp_path), tmp_path / "out" / "hospital.json"
    profiles = tmp_path / "rows.jsonl"
    profiles.write_text(json.dumps(built_row()) + "\n", encoding="utf-8")
    out.parent.mkdir()
    monkeypatch.setattr(sys, "argv", ["hospital_catalog.py", "--list", str(names), "--profiles", str(profiles),
                                      "--out", str(out)])
    H.main(rules=FakeRules())
    said = capsys.readouterr().out
    cat = H.load(out)
    assert f"16 categories, {len(LIST)} orders" in said and cat.sha in said
    audit = json.loads(out.with_suffix(".audit.json").read_text(encoding="utf-8"))
    assert audit["catalog"] == cat.sha and audit["records"]["without an order"] == 0
    assert audit["sources"]["list"]["sha256"] and audit["sources"]["profiles"]["rows"] == 1

    monkeypatch.setattr(sys, "argv", ["hospital_catalog.py", "--out", str(out), "--show"])
    H.main(rules=FakeRules())
    assert f"\n{LAB}/{HEM}  (6)\n  - Complete blood count with differential\n" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["hospital_catalog.py", "--list", str(names), "--explain", "Serum electrolytes"])
    H.main(rules=FakeRules())
    said = capsys.readouterr().out
    assert "Electrolyte panel [panel]" in said and f"returned whole by: {ELECS}" in said
    assert f"returned in part by: {SODIUM}" in said


# --------------------------------------------------------------------------- #
# the real rule module and the shipped catalogue (skipped where they are not on this machine)
# --------------------------------------------------------------------------- #

needs_rules = pytest.mark.skipif(not (H.DEFAULT_RULES / "build_catalog.py").is_file(),
                                 reason="the hospital order catalogue's rule module is not on this machine")
needs_shipped = pytest.mark.skipif(not H.DEFAULT_PATH.is_file(), reason="hospital_catalog.json has not been built")


@pytest.fixture(scope="module")
def v4():
    return H.V4Rules()


@needs_rules
def test_the_rule_module_is_read_and_nothing_is_written_beside_it():
    before = sorted(p.relative_to(H.DEFAULT_RULES).as_posix() for p in H.DEFAULT_RULES.rglob("*"))
    rules = H.V4Rules()
    urine = rules.read(LAB, "Urine sodium")
    assert [(c.key, c.name, c.l2, c.variant) for c in urine] == [("lab.sodium", "Sodium", ELEC, "Urine")]
    inr = rules.read(LAB, "INR")[0]
    assert (inr.role, inr.parents) == ("result_component", ("lab.pt",))
    assert rules.concept("lab.pt").name == "Prothrombin time" and rules.concept("lab.nonsense") is None
    assert rules.read(LAB, "Routine laboratory tests") == []
    assert [c.name for c in rules.read(IMG, "Chest", modality="CT")] == ["CT — Chest"]
    assert rules.regions("Chest / Abdomen") == ["chest", "abdomen"] and rules.specimen("24-hour urine collection") == "Urine"
    assert (rules.fixed("lab.urinalysis"), rules.fixed("lab.sodium"), rules.fixed("lab.cbc_diff"),
            rules.fixed("lab.gram_stain"), rules.fixed("exam.ecg")) == ("Urine", None, "", "*", "*")
    assert "urinary_tract" in rules.inside["kidneys"] and "bladder" not in rules.inside.get("biliary", ())
    assert sorted(p.relative_to(H.DEFAULT_RULES).as_posix() for p in H.DEFAULT_RULES.rglob("*")) == before


@needs_rules
def test_every_key_of_the_tables_is_one_the_rule_module_knows(v4):
    linker = H.Linker(H.read_list(H.DEFAULT_LIST), v4)
    assert linker.check() is None
    names = [name for listed in linker.pairs.values() for name in listed]
    assert len(linker.pairs) == 82                              # 1,821 rows, 15 written twice in their category
    assert (len(names), names.count(H.OTHER)) == (1806 + 82, 82)


@needs_rules
@pytest.mark.parametrize("l1, name, first, also, never", [
    (LAB, "Serum sodium", "Laboratory/Electrolytes and minerals: Sodium",
     ["Laboratory/Electrolytes and minerals: Basic metabolic panel",
      "Laboratory/Liver and protein chemistry: Comprehensive metabolic panel"],
     ["Laboratory/Electrolytes and minerals: Potassium", "Laboratory/Electrolytes and minerals: Sodium — Urine"]),
    (LAB, "Urine sodium", "Laboratory/Electrolytes and minerals: Sodium — Urine",
     ["Laboratory/Electrolytes and minerals: Electrolyte panel — Urine"],
     ["Laboratory/Electrolytes and minerals: Sodium", "Laboratory/Electrolytes and minerals: Basic metabolic panel"]),
    (LAB, "Complete blood count", "Laboratory/Hematology: Complete blood count without differential",
     ["Laboratory/Hematology: Complete blood count with differential", "Laboratory/Hematology: Hemoglobin measurement"],
     ["Laboratory/Hematology: Reticulocyte count"]),
    (LAB, "INR", "Laboratory/Coagulation: Prothrombin time", [], ["Laboratory/Coagulation: D-dimer"]),
    (IMG, "CT of the chest, abdomen and pelvis", "Imaging/Computed tomography: CT — Chest / Abdomen / Pelvis",
     ["Imaging/Computed tomography: CT — Whole body", "Imaging/Computed tomography: CT — Chest"],
     ["Imaging/Computed tomography: CT — Brain", "Imaging/Magnetic resonance imaging: MRI — Abdomen"]),
    (IMG, "Echocardiogram", "Imaging/Echocardiography: Transthoracic echocardiography",
     ["Imaging/Echocardiography: Transesophageal echocardiography"], ["Imaging/Echocardiography: Stress echocardiography"]),
    (PHYS, "ECG", "Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram", [], []),
    (PATH, "Skin biopsy", "Pathology/Surgical pathology: Histopathologic examination — Skin",
     ["Pathology/Surgical pathology: Histopathologic examination — site unspecified"],
     ["Pathology/Surgical pathology: Histopathologic examination — Liver"]),
])
def test_the_real_list_returns_what_a_hospital_would(v4, l1, name, first, also, never):
    pairs = H.read_list(H.DEFAULT_LIST)
    listed = {f"{pair}{H.ITEM_SEP}{test}" for pair, tests in pairs.items() for test in tests}
    assert not {first, *also, *never} - listed                  # an order this test names is one the list carries
    link = H.Linker(pairs, v4).link(l1, name)
    orders = link.cover + link.extra
    assert link.cover[0] == first and not set(also) - set(orders) and not set(never) & set(orders)


@needs_rules
def test_skeletal_muscle_is_a_muscle_and_no_bone(v4):
    assert v4.regions("Lower limb / Skeletal muscle") == ["lower_limb", "muscle"]
    assert v4.regions("Skeletal survey") == ["bone"]


@needs_rules
def test_the_real_list_returns_no_study_by_an_order_of_another_field(v4):
    linker = H.Linker(H.read_list(H.DEFAULT_LIST), v4)
    pap = linker.link(PATH, "Pancreatic cyst aspirate liquid-based cytology", "cytology", "Papanicolaou")
    assert pap.cover[0].endswith(": Cytopathologic examination — Pancreas")
    assert not [x for x in pap.cover + pap.extra if "Cervical cytology" in x]
    oct_ = linker.link(IMG, "Coronary optical coherence tomography", "oct")      # no order of the list is for it
    assert (oct_.cover, oct_.extra) == ([], [])
    muscle = linker.link(IMG, "Lower-limb muscle MRI", "mri")
    assert not [x for x in muscle.cover + muscle.extra if "Shoulder" in x or "Temporal bone" in x]
    assert [x for x in muscle.extra if x.endswith(": MRI — Femur")]


@needs_shipped
def test_the_shipped_catalogue_is_the_list_and_its_own_example_parses():
    cat = H.load()
    if H.DEFAULT_LIST.is_file():
        assert {pair: cat.tests(pair) for pair in cat.pairs} == H.read_list(H.DEFAULT_LIST)
    for pair in cat.pairs:
        tests = cat.tests(pair)
        assert tests[-1] == H.OTHER and len({H.canon(t) for t in tests}) == len(tests), pair
    G.install(order_level="hospital")
    pa = S.parse_doctor_ex(_act(f"order_tests: {cat.example}"), 3, menu=2)
    assert pa.error is None and not pa.dropped and len(pa.payload) == 3


@needs_shipped
def test_the_shipped_catalogue_is_the_build_of_the_names_read_by_hand_as_they_stand():
    """hospital_readings.csv is edited by hand: the catalogue is rebuilt after it (python hospital_catalog.py), and
    every row of it names an order or a category of the list and a record of the profiles."""
    audit_path = H.DEFAULT_PATH.with_suffix(".audit.json")
    if not (H.DEFAULT_READINGS.is_file() and audit_path.is_file()):
        pytest.skip("the names read by hand, or the audit of the shipped catalogue, are not on this machine")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["catalog"] != H.load().sha:
        pytest.skip("the audit beside the shipped catalogue is not of it")
    assert audit["sources"]["readings"]["sha256"] == H._sha256(H.DEFAULT_READINGS)
    said = audit["readings"]
    assert said["rows"] == len(H.read_readings(H.DEFAULT_READINGS)) > 0
    assert said["not on the list"] == [] and said["names no record carries"] == 0


@needs_shipped
def test_every_record_of_the_staged_profiles_is_returned_by_some_order(tmp_path):
    if not H.DEFAULT_PROFILES.is_file():
        pytest.skip("the staged profiles are not on this machine")
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="hospital")
    c = cfg(tmp_path)
    with H.DEFAULT_PROFILES.open(encoding="utf-8") as f:
        rows = [json.loads(line) for _, line in zip(range(60), f)]
    for row in rows:
        ep = S.parse_profile(row, c)
        assert ep.unlinked == [], (row.get("case_id"), [ep.records[rid].name for rid in ep.unlinked])
