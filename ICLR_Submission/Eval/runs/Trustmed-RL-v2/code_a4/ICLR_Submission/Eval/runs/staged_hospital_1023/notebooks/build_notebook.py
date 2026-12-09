"""build_notebook.py — writes doctor_turn_by_turn.ipynb beside this file.

    .venv/Scripts/python.exe build_notebook.py [--out NAME.ipynb] [--force]

The frozen prompt texts are read from the live code (through stepper.setup), so every "frozen" cell is exactly what
the code under Eval/code sends; the wording of the order of a test is written here. After the notebook exists it is
the place to edit: this script is only for making a fresh copy (it refuses to overwrite without --force).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stepper as st                                                          # noqa: E402

CASE = "PMC3717428"
MAX_CATEGORIES, MAX_TESTS = 2, 3          # an order: at most 2 categories, at most 3 tests in each (the first cell)

# --------------------------------------------------------------------------------------------------------------------
# the fixed wording of the order of a test: one notebook cell each
# --------------------------------------------------------------------------------------------------------------------
ORDER_TESTS_LINE = (
    '<action>order_tests: 1-{max_categories} test categories as L1/L2 pairs, e.g. order_tests: Laboratory/Hematology, '
    'Imaging/Computed tomography</action> — this action names categories and by itself runs nothing. For each '
    'category you name you are then shown, at no cost, the list of tests that category holds — one category at a '
    'time — and you choose up to {max_tests} tests from that list, each copied exactly as listed, or none; only the '
    'tests you choose are run. An order takes at most {max_categories} categories: one named beyond that is not asked '
    'about and not ordered — name it in a later turn; a category can be named again in a later turn for its other '
    'tests. A test whose exact listed name you already have — from an earlier order in the workup so far, or from '
    '"Later results on record" — can be ordered directly as L1/L2: test name. Choose EXACT pairs from this list '
    '(each line: the pair to write — what its list of tests holds):')

RESULT_RULE = (
    'results come only from the case record, and the record holds only what was obtained for this patient: an order '
    'returns what that order reports — a panel the results of its components, a single test its own value, an '
    'imaging or pathology order the studies of the region or site it names — under the name the record gives the '
    'result; "Not available in record." is final for that order — and, after a panel, for every single value the '
    'panel is made of, so do not order those — while the other tests of its category can still be ordered when your '
    'differential needs one, not merely to get some result;')

AUX_TESTS_RULES = """AUXILIARY TESTS (order in escalating rounds)

An order names at most {max_categories} categories. For each category you
name you are then asked, one category at a time, to choose up to {max_tests}
tests from the list that category holds, by their listed names. Only the
tests you choose are run.

1. Baseline: Laboratory/Hematology and one chemistry category —
   Laboratory/Electrolytes and minerals (basic metabolic panel) or
   Laboratory/Liver and protein chemistry (comprehensive metabolic panel)
   — in one action; Laboratory/Urine studies, when relevant, in the next.
2. Targeted laboratory, as the differential requires:
   Laboratory/Cardiac and muscle markers, Laboratory/Coagulation,
   Laboratory/Endocrinology, Laboratory/Inflammation and infection markers,
   Laboratory/Bacteriology, Laboratory/Virology,
   Laboratory/Immunology and autoantibodies, Laboratory/Tumor markers,
   Laboratory/Molecular genetics.
3. Physiologic, as indicated: Physiologic/Cardiac rhythm testing (the
   electrocardiogram) for cardiac or systemic disease,
   Physiologic/Respiratory function, Physiologic/Neurophysiology.
4. Imaging: Imaging/Radiography or Imaging/Ultrasonography first
   (Imaging/Echocardiography for the heart), then
   Imaging/Computed tomography or Imaging/Magnetic resonance imaging of the
   region of interest; angiography or Imaging/Nuclear medicine when specific.
5. Pathology, when a tissue diagnosis would change management:
   Pathology/Surgical pathology (histology of a biopsy),
   Pathology/Cytopathology, Pathology/Immunohistochemistry."""

# the 82 test categories as tools: one line per tool, its exact name and one sentence on what its list holds
TOOLS_TEXT = """
  Diagnostic procedures/Airway endoscopy — Bronchoscopy (with or without bronchoalveolar lavage), laryngoscopy and nasal endoscopy.
  Diagnostic procedures/Diagnostic sampling — Lumbar puncture, CSF opening pressure and inferior petrosal sinus sampling.
  Diagnostic procedures/Gastrointestinal endoscopy — Upper endoscopy, colonoscopy, sigmoidoscopy, enteroscopy, capsule endoscopy, ERCP and endoscopic ultrasound.
  Diagnostic procedures/Gynecologic endoscopy — Hysteroscopy.
  Diagnostic procedures/Image-guided sampling — CT-, ultrasound- or other image-guided biopsy and aspiration.
  Diagnostic procedures/Invasive hemodynamics — Right-heart catheterization.
  Diagnostic procedures/Surgical diagnostic procedures — Diagnostic laparoscopy.
  Diagnostic procedures/Urologic endoscopy — Cystoscopy.
  Imaging/Bone densitometry — DXA bone-density scan of the spine, skeleton or whole body.
  Imaging/Catheter angiography — Invasive catheter angiography by vessel or region: coronary, cerebral, pulmonary, renal, abdominal, lower limb.
  Imaging/Computed tomography — CT by region (brain, spine, neck, chest, abdomen, pelvis, limbs, whole body), including high-resolution chest CT and CT urography.
  Imaging/CT angiography and venography — CT angiography by vessel (brain, neck, pulmonary, coronary, aorta, renal, mesenteric, lower limb) and CT venography.
  Imaging/Dental and maxillofacial imaging — Panoramic dental radiograph and cone-beam CT of the jaws and facial bones.
  Imaging/Dermatologic imaging — Dermoscopy of the skin.
  Imaging/Doppler and vascular ultrasonography — Doppler ultrasound of vessels and organs: carotid and intracranial arteries, limb vessels, liver, kidneys, scrotum.
  Imaging/Echocardiography — Transthoracic, transesophageal, stress, fetal and intracardiac echocardiography.
  Imaging/Fluoroscopy — Fluoroscopic and contrast studies: barium swallow, meal and enema, small-bowel follow-through, myelography, hysterosalpingography, voiding cystourethrography.
  Imaging/Magnetic resonance imaging — MRI by region (brain, pituitary, spine, heart, abdomen, pelvis, joints, limbs, whole body), including MRCP and MR enterography.
  Imaging/Mammography — Mammography, breast tomosynthesis, breast MRI and stereotactic breast biopsy.
  Imaging/MR angiography and venography — MR angiography of the brain, neck, chest, heart or abdomen, and MR venography.
  Imaging/Nuclear medicine — PET, PET/CT, SPECT and scintigraphy: bone scan, lung ventilation-perfusion, thyroid, parathyroid, hepatobiliary (HIDA), heart, kidneys.
  Imaging/Ophthalmic imaging — Eye imaging: fundus photography, fluorescein angiography, optical coherence tomography, corneal topography, ophthalmic and orbital ultrasound.
  Imaging/Radiography — Plain X-ray by region: chest, abdomen, spine, pelvis, limbs and joints, facial bones; bone-age assessment.
  Imaging/Ultrasonography — Ultrasound by organ or region: abdomen, gallbladder, liver, kidneys, bladder, pelvis, uterus and ovaries, thyroid, breast, scrotum, lymph nodes, limbs.
  Laboratory/Bacteriology — Bacterial cultures (blood, urine, sputum, CSF), Gram stain, and tests for syphilis, Lyme disease (Borrelia), H. pylori, Mycoplasma, Brucella, Leptospira, gonorrhea and chlamydia.
  Laboratory/Biochemical genetics — Urine organic-acid analysis.
  Laboratory/Blood gases — Arterial and venous blood-gas analysis.
  Laboratory/Cardiac and muscle markers — Troponin I and T (also high-sensitivity), BNP and NT-proBNP, creatine kinase and CK-MB, myoglobin.
  Laboratory/Coagulation — Prothrombin time, aPTT, D-dimer, fibrinogen, thrombin time, clotting factors, protein C and S, antithrombin, lupus anticoagulant, von Willebrand factor.
  Laboratory/CSF and other body fluids — CSF glucose and protein, oligoclonal bands, and the cell count of CSF or another body fluid.
  Laboratory/Cytogenetics — Karyotype, FISH and chromosomal microarray.
  Laboratory/Electrolytes and minerals — Basic metabolic panel, electrolyte panel, sodium, potassium, chloride, bicarbonate, calcium, magnesium, phosphate and osmolality, in blood or urine.
  Laboratory/Endocrinology — Hormones: TSH and thyroid hormones, cortisol and ACTH, aldosterone and renin, parathyroid hormone, prolactin, growth hormone, sex hormones, hCG, insulin and C-peptide.
  Laboratory/Enzymes and metabolic chemistry — Lactate, lactate dehydrogenase, amylase, lipase, aldolase, adenosine deaminase and angiotensin-converting enzyme, in blood or a body fluid.
  Laboratory/Flow cytometry and immunophenotyping — CD4 count and CD4/CD8 lymphocyte subsets.
  Laboratory/Glucose and metabolic chemistry — Glucose, hemoglobin A1c, oral glucose tolerance test, ketones, beta-hydroxybutyrate and fructosamine.
  Laboratory/Hematology — Complete blood count (with or without differential), hemoglobin, hematocrit, white-cell and platelet counts, reticulocytes, haptoglobin and blood smear.
  Laboratory/Hemoglobinopathy testing — Hemoglobin electrophoresis.
  Laboratory/HLA and transplantation testing — HLA-B27 typing.
  Laboratory/Immunoglobulins and protein studies — Immunoglobulins (IgG and its subclasses, IgA, IgM, IgE, IgD), serum and urine protein electrophoresis, immunofixation and free light chains.
  Laboratory/Immunology and autoantibodies — Autoantibodies (ANA, anti-dsDNA, ENA panel, ANCA, rheumatoid factor, anti-CCP, anticardiolipin, thyroid antibodies), complement C3 and C4, cryoglobulins.
  Laboratory/Inflammation and infection markers — C-reactive protein (also high-sensitivity), erythrocyte sedimentation rate and procalcitonin.
  Laboratory/Lipids — Lipid panel, total, LDL and HDL cholesterol, triglycerides, apolipoprotein B and lipoprotein(a).
  Laboratory/Liver and protein chemistry — Comprehensive metabolic panel, hepatic function panel, ALT, AST, alkaline phosphatase, GGT, bilirubin, albumin, total protein and ammonia.
  Laboratory/Molecular genetics — Gene sequencing and mutation testing, gene panels, fusion or rearrangement testing, whole-exome and whole-genome sequencing.
  Laboratory/Mycobacteriology — Tuberculosis tests: acid-fast smear, mycobacterial culture, nucleic acid test, interferon-gamma release assay and tuberculin skin test.
  Laboratory/Mycology — Fungal culture, beta-D-glucan, cryptococcal antigen, and Aspergillus antigen and antibody tests.
  Laboratory/Nutrition and trace elements — Iron, ferritin, transferrin and iron-binding capacity, vitamin B12, folate, vitamin D, copper and ceruloplasmin, zinc, homocysteine.
  Laboratory/Parasitology — Stool ova and parasite examination, and Toxoplasma and Echinococcus tests.
  Laboratory/Renal chemistry — Creatinine, urea nitrogen, creatinine clearance, cystatin C and uric acid.
  Laboratory/Reproductive laboratory studies — Semen analysis.
  Laboratory/Stool studies — Fecal occult-blood test and fecal immunochemical test.
  Laboratory/Toxicology and drug monitoring — Urine drug screen.
  Laboratory/Transfusion testing — ABO/Rh blood typing, direct and indirect antiglobulin (Coombs) tests and red-cell antibody screen.
  Laboratory/Tumor markers — Tumor markers: AFP, CEA, CA 125, CA 19-9, CA 15-3, PSA, neuron-specific enolase, chromogranin A, beta-2 microglobulin.
  Laboratory/Urine studies — Urinalysis, urine dipstick and microscopy, urine protein, albumin/creatinine and protein/creatinine ratios.
  Laboratory/Virology — Viral antibody, antigen and nucleic acid tests: hepatitis A, B and C, HIV, EBV, CMV, herpes simplex, varicella-zoster, influenza, parvovirus B19, rubella and other viruses.
  Pathology/Cytopathology — Cytology: fine-needle aspiration by site (thyroid, lymph node, breast, pancreas), cytology of other specimens by site, cervical cytology.
  Pathology/Electron microscopy — Diagnostic electron microscopy of tissue, such as kidney or skeletal muscle.
  Pathology/Hematopathology — Bone marrow aspirate and trephine biopsy examination.
  Pathology/Immunocytochemistry — Immunocytochemistry on a cytology specimen.
  Pathology/Immunofluorescence — Direct immunofluorescence on tissue.
  Pathology/Immunohistochemistry — Immunohistochemistry on tissue, one test per marker: CD markers, cytokeratins, Ki-67, S100, hormone receptors, HER2, PD-L1, TTF-1 and others.
  Pathology/Intraoperative pathology — Intraoperative frozen-section examination.
  Pathology/Special stains — Special stains on tissue: Congo red, PAS, Grocott silver, acid-fast, Giemsa, iron, trichrome, reticulin.
  Pathology/Surgical pathology — Histopathologic examination of a biopsy or resection, by site: skin, lymph node, liver, kidney, lung, bowel, bone, brain and others.
  Physiologic/Audiology — Hearing tests: pure-tone and speech audiometry, tympanometry, otoacoustic emissions and auditory brainstem response.
  Physiologic/Autonomic testing — Head-up tilt-table test.
  Physiologic/Bedside physiologic monitoring — Pulse oximetry.
  Physiologic/Cardiac electrophysiology — Invasive cardiac electrophysiology study and electrocardiographic drug-provocation test.
  Physiologic/Cardiac rhythm testing — 12-lead electrocardiogram (ECG), ambulatory (Holter) ECG monitoring and cardiac rhythm monitoring.
  Physiologic/Cardiac stress testing — Exercise electrocardiographic stress test.
  Physiologic/Cardiovascular monitoring — Ambulatory blood-pressure monitoring.
  Physiologic/Exercise capacity — Cardiopulmonary exercise testing and six-minute walk test.
  Physiologic/Gastrointestinal function — Esophageal manometry, esophageal pH/impedance monitoring and anorectal manometry.
  Physiologic/Neurophysiology — Electroencephalography (EEG), electromyography and nerve-conduction studies, evoked potentials and repetitive nerve stimulation.
  Physiologic/Ophthalmic function — Eye function tests: visual-field perimetry, tonometry, electroretinography, color-vision test and Schirmer test.
  Physiologic/Respiratory function — Spirometry (with or without bronchodilator), lung volumes, diffusing capacity and methacholine challenge.
  Physiologic/Sleep testing — Polysomnography and home sleep-apnea test.
  Physiologic/Urodynamics — Urodynamic study and uroflowmetry.
  Physiologic/Vascular function — Ankle-brachial pressure index.
  Physiologic/Vestibular testing — Vestibular caloric test.
""".strip("\n")

TOOLS_CELL = 'TOOLS = """\n' + TOOLS_TEXT + '\n"""'

CHOICE_CELL = r'''TEST_CHOICE_PROMPT = """You are an expert doctor in the diagnostic workup phase of a clinical consultation. In this turn you ordered tests by category. You now choose the tests of one of the categories you named.

{# ------ 1. the previous context: what the workup prompt of this turn showed, then the order just made ------ #}
Patient history:
{{ history_facts }}

Workup so far (your actions and the returned results):
{{ workup_log }}

Already used (inadmissible, never repeat): {{ used_line }}

Your order in this turn: {{ named|join(", ") }}
Your reasoning for it: {{ reasoning if reasoning else "(none given)" }}
{% if over_limit %}
Not part of this order — an order takes at most {{ max_categories }} categories: {{ over_limit|join(", ") }}. Name {{ "it" if over_limit|length == 1 else "them" }} in a later turn.
{% endif %}
{% if not_recognised %}
Not recognised in your order — not a category of the menu: {{ not_recognised|join(", ") }}.
{% endif %}

{# ------ 2. the options: the tests of the current category ------ #}
The category to choose from now: {{ category }}
Tests that can be ordered under it. The list is the same for every patient: it does not say what this patient's record holds.
{% for test in tests %}
  - {{ test.name }}{{ " (" ~ test.mark ~ ")" if test.mark else "" }}
{% endfor %}

{# ------ 3. how many to choose, and how to answer ------ #}
Choose at most {{ max_tests }} {{ "test" if max_tests == 1 else "tests" }} from this list:
- Write each test exactly as it stands in the list: the whole name, no abbreviation, no other wording. A name that is not in the list is not ordered.
- Choose a test only if its result would change your assessment. If no test of this list would, order none.
{% if typed %}
- In your order you wrote {{ typed|join(", ") }} under this category: the list holds no test of that name. If it holds the test you meant, choose it by its listed name.
{% endif %}
{% if written %}
- Your order already names {{ written|join(", ") }} from this list: do not write {{ "it" if written|length == 1 else "them" }} again.
{% endif %}
{% if marks %}
- Marked tests: (already used) returns nothing more; (a later result is on record) can be ordered again and returns the next result in time.
{% endif %}
{% if category == "Laboratory/Hematology" %}
- A complete blood count returns the hemoglobin, the hematocrit, the white blood cell count and the platelet count: do not order one of those beside it.
{% endif %}
{% if category == "Laboratory/Electrolytes and minerals" %}
- An electrolyte panel returns sodium, potassium, chloride and bicarbonate; a basic metabolic panel returns those four and total calcium, urea nitrogen, creatinine and glucose: do not order one of those beside its panel.
{% endif %}
{% if category == "Laboratory/Liver and protein chemistry" %}
- A comprehensive metabolic panel returns all of a basic metabolic panel and albumin, total protein, alkaline phosphatase, both aminotransferases and total bilirubin: do not order one of those beside it.
{% endif %}
- A test you want that this list does not hold is filed under another category: do not write it here — name that category in a later turn.
{% if other_line %}
- The last line of the list, "{{ other_line }}", is an order like the others: it returns what the record holds in this category under none of the listed names.
{% endif %}
{% if others %}
- The tests of {{ others|join(", ") }} are chosen separately, at the same time: do not write them here.
{% endif %}

Answer in exactly this shape — your reasoning first, then one action, each [ ... ] replaced by a test of the list:
<reasoning>[which tests of this list you choose and why]</reasoning>
<action>order_tests: {{ category }}: [test from the list]{{ ", [test from the list]" if max_tests > 1 else "" }}</action>
To order nothing from this category, the action is: <action>order_tests: {{ category }}: none</action>"""'''

RECAP_CELL = r'''TEST_CHOICE_RECAP = """For each category you named you were then shown its list of tests and chose from it, one category at a time ({% for c in categories %}{{ c.name }}: {{ c.n_tests }} tests listed{{ "; " if not loop.last else "" }}{% endfor %}). Your choices, written as one order, are your next message.
{% if over_limit %}
Not asked about — an order takes at most {{ max_categories }} categories: {{ over_limit|join(", ") }}.
{% endif %}
{% if not_recognised %}
Not recognised — not a category of the menu, or not a test of the category it was written under: {{ not_recognised|join(", ") }}.
{% endif %}"""'''

REJECT_CELL = r'''import re

REJECT_TAIL = "Output your <reasoning> and one corrected <action> only."
REJECT_NO_REASONING = ("Rejected: your answer had no <reasoning> </reasoning> block, so nothing was done. Answer again in "
                       "two parts: first <reasoning>[your reasoning]</reasoning>, then the same single <action>.")
REJECT_HINTS = [   # an action of the turn was refused: (words in the refusal, what the doctor is told to do about it)
    ("no test chosen", "No test was chosen under a category you named, so that category ordered nothing. If none of "
                       "its tests would change your assessment, do not name it again in this turn: take another action."),
    ("not on the list", "A test must be written exactly as the list of its category shows it."),
    ("not on the menu", "A category must be one of the L1/L2 pairs of the menu; the name of a test is not a category."),
    ("already ordered", "A test that is already used returns nothing new: do not repeat it."),
    ("already examined", "An examination category that is already used returns nothing new: do not repeat it."),
]
CHOICE_HINTS = [   # the choice of one category's tests was refused; {category} is that category
    ("not on the list", "Copy each test from the list above exactly as it stands: the whole name, no abbreviation. A test "
                        "the list does not hold is filed under another category: leave it out here."),
    ("no test chosen", "Write the tests after the category — order_tests: {category}: test, test."),
    ("not a test of", "This step orders tests of {category} only; another category is named in a later turn."),
    ("already ordered", "A test marked (already used) returns nothing more: choose another."),
    ("this step chooses", "No other action can be taken in this step."),
]
CHOICE_TAIL = ("Answer again with your <reasoning> and one <action>: order_tests: {category}: [test from the list] — or, "
               "to order nothing from this category, order_tests: {category}: none.")


def rejection_message(err, category=None):
    """What a refused answer is told (the frozen loop says: "Rejected: {err}. Output your <reasoning> and one
    corrected <action> only."). `err` is the environment's own reason; it is kept, and a line on what to do follows.
    `category` is set when the refused answer was the choice of that category's tests (TEST_CHOICE_PROMPT)."""
    if "missing <reasoning>" in err:
        return REJECT_NO_REASONING
    err = re.sub(r"choose 1-(\d+) tests of each category from its list",
                 r"for each category you keep, choose 1-\1 tests from its list", err)
    head = f"Rejected: {err}." + (" Nothing was ordered." if "nothing to execute" in err else "")
    if category:
        return " ".join([head] + [hint for words, hint in CHOICE_HINTS if words in err] + [CHOICE_TAIL]).replace(
            "{category}", category)
    return " ".join([head] + [hint for words, hint in REJECT_HINTS if words in err] + [REJECT_TAIL])'''

REWRITES_CELL = r'''REWRITES = [   # (regular expression, replacement), applied to every message sent to the doctor, last of all
    # the line under "Already used": frozen wording "Later results on record (order again for the next): ..."
    (r"Later results on record \(order again for the next\): ",
     "Later results on record — not read yet; to read the next one, order the same item again exactly as written here: "),
]'''

# how an order runs here — shown above the cells of 1.1
ORDER_EXAMPLE = """\
```
the doctor      order_tests: Laboratory/Hematology, Physiologic/Cardiac rhythm testing
                -- asked at the same time, each prompt with the context of the turn first --
prompt 1 of 2   the tests of Laboratory/Hematology                answer   order_tests: Laboratory/Hematology: Complete blood count with differential
prompt 2 of 2   the tests of Physiologic/Cardiac rhythm testing   answer   order_tests: Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram
run as one      order_tests: Laboratory/Hematology: Complete blood count with differential; Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram
```"""

# what was wrong, and which cell answers it — counts from the two recorded hospital-level episodes of PMC3717428
EVIDENCE = """\
| Seen in the two recorded episodes of this case (60 + 67 doctor answers; frozen wording, at most 3 categories per order, the lists of all of them in one message) | Count | What was changed | Cell |
|---|---|---|---|
| The choice of tests answered with an `<action>` and no `<reasoning>` — refused, asked again | 13 of 30 refusals | The test-choice prompt ends with the two-part shape, reasoning first; the refusal says what was missing | `TEST_CHOICE_PROMPT`, `rejection_message` |
| A test written in words its list does not hold (`TSH`, `PT/INR`, `Chest x-ray`, a troponin under the wrong category) | 21 items | "write each test exactly as it stands in the list"; "a test this list does not hold is filed under another category"; every category of the menu is a tool with one sentence on what its list holds | `TEST_CHOICE_PROMPT`, `TOOLS`, `rejection_message` |
| Named as a category and not recognised: a category that is not on this menu, or a test written as a category (`Laboratory/Imaging/Electrocardiography`, `Imaging/Transesophageal echocardiography`) | 18 items | The rules name this menu's categories (the frozen rules name `Laboratory/Clinical Chemistry`, `Laboratory/Urinalysis`, "cardiovascular testing (ECG)" — none exists here) | `AUX_TESTS_RULES`, `TOOLS` |
| The example at the end of the list message copied as the order: both blood counts of the example ordered together | 2 of 2 first orders | The answer shape is written for the one category at hand, with `[test from the list]` slots instead of test names | `TEST_CHOICE_PROMPT` |
| More categories named than an order takes, the rest dropped | 13 items | The limit is said in the order line and in the rules; each test-choice prompt says which category was left out and that it can be named in a later turn | `ORDER_TESTS_LINE`, `AUX_TESTS_RULES`, `TEST_CHOICE_PROMPT` |
| A category named again with no test chosen after its list was shown | 2 items + 9 refusal reasons | Each category is asked about by itself, and `none` is an answer | `TEST_CHOICE_PROMPT`, `rejection_message` |
| After that refusal, a test picked from every named category to fill the form (Cortisol, Urine organic-acid analysis) | 1 turn | "choose a test only if its result would change your assessment; if no test of this list would, order none" | `TEST_CHOICE_PROMPT`, `rejection_message` |
| A test ordered, in a later turn, in a category that had already answered "Not available in record." | 12 of the 38 tests that came back "Not available"; 1 more such order returned something | What that answer covers, and what it leaves open | `RESULT_RULE` |
| Of those 12: single values of a blood count that had itself come back "Not available" (hemoglobin, platelet count, white blood cell count). The order list makes that outcome certain: a panel returns every value it is made of | 3 tests | Said where the choice is made, and in the rule | the panel lines of `TEST_CHOICE_PROMPT`, `RESULT_RULE` |
| The later electrocardiograms (where this case's diagnosis is) never ordered again, though "Later results on record" named them from turn 12 on | 0 of 3 later results read, both episodes | The line says the result is unread and how to order it; the order line allows ordering a known test directly | `REWRITES`, `ORDER_TESTS_LINE` |
| The last line of every list, "Other test in this category": no prompt says what it returns, and it was never ordered. Over the 1,023 cases, 1,003 of the 10,895 test records are returned by such a line only | 0 orders | One sentence under the list | `TEST_CHOICE_PROMPT` |

Two things wording does not change. A reasonable test that the case report never mentions comes back "Not available" under any prompt: in these episodes the blood count, the thyroid tests, the coagulation tests and the chest CT are simply not in this case's record. And `Laboratory/Imaging/Electrocardiography` was read by the environment as `Imaging/Echocardiography` — a wrong nearest-name match in the frozen parser, not a prompt matter."""

MESSAGES = """\
The doctor is never sent a cell by itself, with one exception. The code keeps its wording as separate texts and puts them together into a message at every turn — the full rules on the first workup turn only — and this notebook swaps those same texts, one cell each. That is why they are separate here. The exception is the prompt for the tests of a category, which is one cell from its first line to its last. Which cells make which message:

| Message the doctor is sent | When | Made of, in reading order |
|---|---|---|
| Interview turn | every interview turn | `HISTORY_TEMPLATE`, holding `HISTORY_MENU` (= `HISTORY_ASK_LINE`, `FINAL_DX_LINE`, `FINAL_DX_NOTE_HISTORY`, `BEGIN_WORKUP_LINE`) |
| Workup turn | every workup turn | `WORKUP_TEMPLATE`, holding the rules (`WORKUP_RULES_FULL` with `AUX_TESTS_RULES` on the first workup turn, `WORKUP_RULES_BRIEF` afterwards), `INTEGRITY_LINE`, and `WORKUP_MENU` (= `ORDER_TESTS_LINE`, the categories as tools (`TOOLS`),`ABSTENTION_LINES`, `FINAL_DX_LINE`, `RESULT_RULE`, `BRACKET_NOTE`, `ABSTENTION_GUIDANCE`) |
| Test-choice prompt — the tests of one category | the same turn, once the doctor has named categories: one prompt per category, all sent at the same time, each a conversation of its own | `TEST_CHOICE_PROMPT`: one cell, the whole message |
| Refusal | the same conversation, after an answer the environment refuses | `rejection_message`: one line of advice per kind of refusal |
| Integrity check | when an order returns a picture | `GATE_TEMPLATE` |
| Conclusion | the last turn | `CONCLUDE_TEMPLATE`, holding `CONCLUDE_MENU` (= `ABSTENTION_LINES`, `FINAL_DX_LINE`, `BRACKET_NOTE`, `ABSTENTION_GUIDANCE`) |

`REWRITES` is applied to every one of them, last of all. To read a message whole, as the doctor gets it: section 2 prints the first workup turn (`st.preview("workup")`; also `"history"`, `"workup_later"`, `"gate"`, `"conclude"`) and the test-choice prompts of an order (`st.preview_order(...)`); `ses.prompt_at(k)` and `ses.choice_prompts(k)` print those of a real turn."""

CHOICE_ABOUT = """\
**`TEST_CHOICE_PROMPT`** — the prompt for the tests of ONE category: the whole message, top to bottom, as one text. Once the doctor has named categories it is filled in once per category, and the prompts of an order are sent at the same time, each a conversation of its own — so a prompt carries everything its answer needs. It reads in three parts, marked in the text:

1. **the previous context** — the patient history, the workup so far and what is already used, as the workup prompt of this turn showed them; then the order just made and the doctor's reasoning for it;
2. **the options** — the tests of the current category;
3. **how many to choose** (at most `max_tests`) **and how to answer**.

The syntax is Jinja, the one of chat templates: `{{ ... }}` is filled in; the lines between `{% if ... %}` and `{% endif %}` are sent only when the condition holds; `{% for ... %}` repeats its lines; `{# ... #}` is a note to you, never sent. Keep each `{% ... %}` or `{# ... #}` tag that stands for whole lines on a line of its own: such a line leaves no blank line behind. The cell after this one prints the prompt filled in.

| Filled in | |
|---|---|
| `history_facts`, `workup_log`, `used_line` | the previous context: what the workup prompt of this turn showed under "Patient history", "Workup so far" and "Already used". Also there, under the names `WORKUP_TEMPLATE` (1.2) gives them: `awaiting_line`, `remaining_workup_turns`, `rules_module`, `action_menu`, `integrity_module` |
| `named` | the categories of the order that are asked about — at most `max_categories` |
| `reasoning` | the doctor's `<reasoning>` for the order |
| `over_limit` | categories named beyond the limit: not asked about, not ordered |
| `not_recognised` | what was named and is no category of the menu |
| `category` | the category this prompt is about |
| `tests` | its tests, in the order of the list; each has `.name` and `.mark` (`already used`, `a later result is on record`, or nothing) |
| `others` | the other categories of the order, asked about at the same time |
| `typed` | names the order wrote under this category that its list does not hold |
| `written` | tests of this list the order already names: they are ordered as written |
| `marks` | whether a listed test carries a mark |
| `other_line` | "Other test in this category", when the list ends with that line |
| `max_categories`, `max_tests` | the limits of the first cell |

The three panel lines say what the order list guarantees (checked on its record-to-order table: every record a single value returns, its panel returns too). A misspelt field or an unclosed `{% if %}` stops *apply* (section 2) before any model is called: the text is filled in there for every category of the menu."""

RECAP_ABOUT = """\
**`TEST_CHOICE_RECAP`** — a short note, same syntax. The test-choice prompts are conversations of their own; the conversation of the turn keeps this note in their place, followed by the choices written as one order. The doctor reads it only when the environment then refuses that order — for instance, `none` was the answer for every category — and it has to take another action in the same turn. Filled in: `categories` (each has `.name` and `.n_tests`), `named`, `over_limit`, `not_recognised` (here also a test written under a category that does not list it), `max_categories`, `max_tests`."""

DESCRIBE = {
    "HISTORY_TEMPLATE": "The frame of every interview turn. `{action_menu}` is `HISTORY_MENU`; the other fields are the case's facts so far.",
    "HISTORY_MENU": "The interview's action menu: `{ask_line}` = `HISTORY_ASK_LINE`, `{final_line}` = `FINAL_DX_LINE`, `{final_note}` = `FINAL_DX_NOTE_HISTORY`, `{begin_line}` = `BEGIN_WORKUP_LINE`.",
    "HISTORY_ASK_LINE": "The `ask` action.",
    "FINAL_DX_LINE": "The `final_diagnosis` action (interview, workup and conclusion).",
    "FINAL_DX_NOTE_HISTORY": "The note under `final_diagnosis` during the interview.",
    "BEGIN_WORKUP_LINE": "The `begin_workup` action.",
    "WORKUP_TEMPLATE": "The frame of every workup turn. `{rules_module}` = `WORKUP_RULES_FULL` on the first workup turn and `WORKUP_RULES_BRIEF` afterwards, each followed by `INTEGRITY_LINE`; `{action_menu}` = `WORKUP_MENU`; `{used_line}` also carries the \"Later results on record\" line. What the code fills into these fields at a turn is what `TEST_CHOICE_PROMPT` (1.1) can show as its context, under the same names.",
    "WORKUP_RULES_FULL": "The rules, shown once, on the first workup turn. `{aux_tests_rules}` is the cell `AUX_TESTS_RULES` of section 1.1.",
    "WORKUP_RULES_BRIEF": "The rules from the second workup turn on.",
    "INTEGRITY_LINE": "One line after the rules, every workup turn.",
    "WORKUP_MENU": "The workup's action menu, every workup turn. `{order_tests_line}`, `{test_menu}` (the text of `TOOLS`) and `{result_rule}` are the cells of section 1.1; the code fills the rest: `{pe_menu}` the examination systems, `{dept_menu}` the specialists, `{defer_line}` = `ABSTENTION_LINES`, `{final_line}` = `FINAL_DX_LINE`, `{trailer}` = `BRACKET_NOTE` + `ABSTENTION_GUIDANCE`, `{search_module}` empty (search is off).",
    "ABSTENTION_LINES": "The two abstention actions.",
    "BRACKET_NOTE": "The slot rule under the menu.",
    "ABSTENTION_GUIDANCE": "When to abstain.",
    "GATE_TEMPLATE": "The integrity check: sent with the pictures when an order returns an image, before anything else.",
    "CONCLUDE_TEMPLATE": "The last turn, once the workup budget is spent. `{action_menu}` = `CONCLUDE_MENU`.",
    "CONCLUDE_MENU": "The conclusion's action menu.",
    "PATIENT_PROMPT": "The simulated patient's system prompt (gpt-6-luna). Its user message is built by the code from the case's facts, the conversation and the doctor's question: `ses.show(1, prompt=True)` prints one.",
}
OTHER_DOCTOR = ("HISTORY_TEMPLATE", "HISTORY_MENU", "HISTORY_ASK_LINE", "FINAL_DX_LINE", "FINAL_DX_NOTE_HISTORY",
                "BEGIN_WORKUP_LINE", "WORKUP_TEMPLATE", "WORKUP_RULES_FULL", "WORKUP_RULES_BRIEF", "INTEGRITY_LINE",
                "WORKUP_MENU", "ABSTENTION_LINES", "BRACKET_NOTE", "ABSTENTION_GUIDANCE", "GATE_TEMPLATE",
                "CONCLUDE_TEMPLATE", "CONCLUDE_MENU")


def lit(name: str, text: str) -> str:
    """`NAME = \"\"\"text\"\"\"`, checked to evaluate to exactly `text`."""
    src = f"{name} = {text!r}"
    for q in ('"""', "'''"):
        if q not in text and "\\" not in text and not text.endswith(q[0]) and not text.startswith(q[0]):
            src = f"{name} = {q}{text}{q}"
            break
    ns: dict = {}
    exec(src, ns)                                                             # noqa: S102
    assert ns[name] == text, name
    return src


def prompt_cell(src: str):
    return new_code_cell(src, metadata={"tags": ["prompt"]})


def build(out: Path) -> None:
    st.setup(CASE, order_level="hospital", max_categories=MAX_CATEGORIES, max_tests=MAX_TESTS, quiet=True)
    fz = st.frozen()
    cat = st.catalog()
    answers = st._ST["cfg"].policy_retries + 1
    n_tests = sum(len([t for t in cat.tests(p) if t != "Other test in this category"]) for p in cat.pairs)
    cells = []
    md, code = (lambda s: cells.append(new_markdown_cell(s))), (lambda s: cells.append(new_code_cell(s)))

    md(f"""# The doctor, one turn at a time

GiGPO no-coverage 8B (the doctor) · gpt-6-luna (the patient) · staged environment, hospital order list — the coarse list `hospital_catalog_coarse.json` ({cat.sha}): {len(cat.pairs)} categories, {n_tests:,} tests.

1. **Every prompt is a cell** (section 1). Edit a cell, run it, run *apply* (section 2): the next model call uses your wording. Nothing under `Eval/code` is edited — the wording is swapped inside this kernel only.
2. **An episode runs one turn at a time and is kept on disk** (section 3). Every answer of a model is saved the moment it arrives, in `sessions/<name>/tape.jsonl`. Stop a cell, restart the kernel, come back another day: `st.Session.open("<name>")` continues where it stopped and calls no model for what is already there.
3. **Any turn can be run again** (section 4). `rerun(k)` replaces turn k (the old turns go to `branches/`), `try_turn(k, n)` samples it n times without changing the session, `say(k, ...)` plays an answer you write.

Words used below. **Category**: an `L1/L2` pair of the order menu, e.g. `Laboratory/Hematology` — the second level. **Test**: one line of a category's list, e.g. `Complete blood count with differential` — the third level. **An order**: the doctor names at most {MAX_CATEGORIES} categories in one answer; it is then asked once per category, all at the same time, to choose at most {MAX_TESTS} tests from that category's list; the choices are run as one order (1.1 shows one). The two limits are set in the first cell.

Run the cells in order, one at a time. Sections 3 to 5 call the models: the GPU box must be up, and the patient spends OpenAI tokens (about 9,000 a whole episode; none in a session started at the workup, section 3).""")

    code(f"""import sys
from pathlib import Path
HERE = Path(r"{HERE}")
sys.path.insert(0, str(HERE if (HERE / "stepper.py").is_file() else Path.cwd()))
import stepper as st
if getattr(st, "stale", lambda: ["stepper.py"])():       # a kernel keeps the engine it loaded
    raise RuntimeError("the engine (stepper.py) changed on disk after this kernel loaded it: restart the kernel, then run the cells from the top")

CASE = "{CASE}"          # one case per kernel: change it and run this cell again
MAX_CATEGORIES = {MAX_CATEGORIES}             # an order names at most this many categories (L1/L2 pairs)
MAX_TESTS = {MAX_TESTS}                  # at most this many tests are chosen from the list of each category
st.setup(CASE, order_level="hospital", max_categories=MAX_CATEGORIES, max_tests=MAX_TESTS)
FROZEN = st.frozen()         # the wording of the code under Eval/code, unedited, under the same names as the cells of section 1""")

    md_box = """**The GPU box.** The doctor model is served by vLLM on a rented vast.ai machine and reached at `http://127.0.0.1:18000/v1` through an ssh tunnel. `st.box("up")` starts the stopped machine, its model and the tunnel (3–5 minutes; billed per hour while it runs); `st.box("stop")` stops it.

- A stopped machine still bills for its disk (the status line shows the rate), and it only starts when its GPU is free: if someone else has rented that GPU, vast.ai queues the start. `up` waits 3 minutes for it and then cancels the request, so that the machine cannot start, and bill, hours later on its own.
- A new machine: `st.box("offer")` shows what one costs right now and rents nothing; `st.box("new", "yes")` rents it and sets it up — about 15 minutes (the 17.5 GB checkpoint is downloaded again), billed from the moment it runs. In two steps: `st.box("rent", "yes")`, then `st.box("setup")`, which can be run again if it was interrupted.
- In a terminal the same commands are `python scripts/box.py <command>`, run in `runs/staged_hospital_1023` (in PowerShell the word `bash` is not Git Bash, so `bash scripts/box.sh` fails there). Deleting a machine and its disk asks for its id on the keyboard: `python scripts/box.py destroy`."""
    md(md_box)
    code('st.box("status")')

    md(f"""## 1 · The prompts

{MESSAGES}

A text marked *template* has `{{fields}}` the code fills; keep the fields, and write a literal brace as `{{{{` or `}}}}`. `TEST_CHOICE_PROMPT` and `TEST_CHOICE_RECAP` are in another template syntax, explained at their cells.

### 1.1 The order of a test — fixed wording

How an order runs in this notebook, with the limits of the first cell (at most {MAX_CATEGORIES} categories, at most {MAX_TESTS} tests in each):

{ORDER_EXAMPLE}

1. The doctor names the categories: one answer to the workup prompt (`ORDER_TESTS_LINE` is that action's line in it). A category named beyond the limit is left out.
2. For each category named, the doctor is sent `TEST_CHOICE_PROMPT`: the previous context first, then the tests of that one category. The prompts of an order are sent at the same time, each a conversation of its own.
3. Each answer is checked by the environment's own rules for an order. A refused answer is asked again in its own conversation (`rejection_message`), up to {answers} answers; `none` is an answer.
4. The choices are written as one order, and the environment runs it.

Steps 2 to 4 are done by this notebook's engine (`stepper.py`). Nothing under `Eval/code` is edited, so a full pass with `scripts/run_luna.py` still shows the lists of all named categories in one message and takes one answer for all of them; `PROMPTS = "frozen"` in section 2 runs that order here too.

These eight cells are the wording around the third level: how an order is announced, the categories as tools, the prompt for the tests of a category, what a refusal says, what "Not available" means. The frozen wording of each is in `FROZEN["<name>"]`; section 2 prints the differences.

{EVIDENCE}""")

    md("**`ORDER_TESTS_LINE`** — the `order_tests` action in the workup menu, shown on every workup turn. The category menu follows it directly. `{max_categories}` and `{max_tests}` are filled in with the limits of the first cell.")
    cells.append(prompt_cell(lit("ORDER_TESTS_LINE", ORDER_TESTS_LINE)))
    md(f"**`TOOLS`** — the {len(cat.pairs)} categories as tools: one line per tool, its name and one sentence on what its list holds. This text is sent as written, directly under the `order_tests` line, on every workup turn; the doctor chooses tools by name. The name before the dash is what the environment accepts — keep it; the sentence is yours to edit. Section 2 checks that every category has exactly one line. (Frozen: the names only, in five lines.)")
    cells.append(prompt_cell(TOOLS_CELL))
    md(CHOICE_ABOUT)
    cells.append(prompt_cell(CHOICE_CELL))
    code("""# the prompt filled in, with every conditional line on (<...> stands for what the turn fills in):
# two categories asked about, a third over the limit, one name not recognised, one mistyped test, one test already used
print(st.preview_choice("Laboratory/Hematology",
                        named=["Laboratory/Hematology", "Physiologic/Cardiac rhythm testing"],
                        over_limit=["Imaging/Echocardiography"], not_recognised=["Imaging/Transesophageal echocardiography"],
                        typed=["CBC"], marks={"Platelet count": "already used"}, template=TEST_CHOICE_PROMPT))""")
    md(RECAP_ABOUT)
    cells.append(prompt_cell(RECAP_CELL))
    md(f"**`rejection_message`** — what a refused answer is told (the model then answers again, up to {answers} answers). `err` is the environment's own reason. `category` is given when the refused answer was the choice of that category's tests: the reply then ends with that category's answer shape (`CHOICE_HINTS`, `CHOICE_TAIL`); otherwise an action of the turn was refused (`REJECT_HINTS`, `REJECT_TAIL`). 1.4 prints the refusals each of the two can get.")
    cells.append(prompt_cell(REJECT_CELL))
    md("**`RESULT_RULE`** — the clause of the menu's rules line on what an order returns and what \"Not available in record.\" means. It must end with a semicolon: the rules line goes on after it.")
    cells.append(prompt_cell(lit("RESULT_RULE", RESULT_RULE)))
    md("**`AUX_TESTS_RULES`** — the \"AUXILIARY TESTS\" block of the rules shown on the first workup turn. Every `L1/L2` in it must be a category of this menu, written on one line (section 2 checks). `{max_categories}` and `{max_tests}` are filled in with the limits of the first cell.")
    cells.append(prompt_cell(lit("AUX_TESTS_RULES", AUX_TESTS_RULES)))
    md("**`REWRITES`** — for wording that sits inside the frozen loop and has no text of its own.")
    cells.append(prompt_cell(REWRITES_CELL))

    md("### 1.2 The doctor's other prompts — frozen wording\n\nUnchanged from the code. Edit them like the cells above.")
    for name in OTHER_DOCTOR:
        kind = next(k for n, _, _, k in st.TEXTS if n == name)
        md(f"**`{name}`**" + (" *(template)*" if kind == "template" else "") + f" — {DESCRIBE[name]}")
        cells.append(prompt_cell(lit(name, fz[name])))

    md(f"### 1.3 The patient's prompt — frozen wording\n\n**`PATIENT_PROMPT`** — {DESCRIBE['PATIENT_PROMPT']}")
    cells.append(prompt_cell(lit("PATIENT_PROMPT", fz["PATIENT_PROMPT"])))

    md("""### 1.4 What the environment itself says — for reference

These sentences are produced by the frozen code and other code keys on them, so they are shown, not edited. A refusal reaches the doctor through `rejection_message` (1.1); to reword any other sentence on its way to the doctor, add a pair to `REWRITES`.""")
    code("""for name, module in st.READ_ONLY:
    print(f"{name:<24} {getattr(module, name)}")
print()
print("refusals of an action of the turn, as seen in the recorded runs (what rejection_message receives as err):")
for err in st.SAMPLE_REFUSALS:
    print("  -", err)
print()
print('refusals of an answer to a test-choice prompt (err, with category="Laboratory/Hematology"):')
for err in st.choice_refusals("Laboratory/Hematology"):
    print("  -", err)""")

    md("""## 2 · Put the prompts in force

`"fixed"` takes every cell of section 1 as it now stands, and with `TEST_CHOICE_PROMPT` the order of 1.1: one prompt per category. `"frozen"` is the wording of the code under `Eval/code`, unedited, and its order: one list message for all categories named. A record made under any wording other than frozen says so (`meta.notebook`), as every record says the limits of an order (`budgets`); it is not comparable with the paper's tables.""")
    code("""PROMPTS = "fixed"        # "fixed" or "frozen"
st.apply(globals() if PROMPTS == "fixed" else None)
st.check_names();""")
    code("""for name in st.changed():          # what differs from the frozen wording, piece by piece
    print("=" * 40, name)
    st.diff(name, globals())""")
    md("Look before spending: the first workup turn as the doctor gets it (`<...>` stands for what the case fills in), then what it gets once it has named two categories and a third over the limit.")
    code('print(st.preview("workup"))')
    code("""print(st.preview_order(["Laboratory/Hematology", "Physiologic/Cardiac rhythm testing"],
                       over_limit=["Imaging/Echocardiography"]))""")
    md("""The same prompts as one page to read, in the browser: every message whole and in the order the doctor gets it — the category prompt (the prompt of a workup turn), the test-choice prompt of each category named, what a refused answer is told, then the rest of the consult from the patient's opening to the conclusion. Each part carries the name of the cell it comes from, so the page says where to edit. No model is called; the file is `pages/prompts.html`. With a session, `st.page(ses)` shows a real order of the episode in place of the `<...>` (section 4).""")
    code("st.page();")

    md("""## 3 · Run an episode, one turn at a time

A session is a folder under `sessions/`. A new name starts a new episode; an existing name continues it. An episode of this case recorded under the frozen wording is about 30 turns and 8 to 10 minutes of box time; an order now takes one answer per category on top of the answer that names them, asked at the same time.""")
    code("""SESSION = "fixed_1"
ses = st.Session.open(SESSION)""")
    md("""**Or start at the workup**, so that the first thing the model answers is the category prompt. The interview — 8 turns, with the answers the real patient model gave — is taken from the run recorded on 2026-11-29 (`smoke_luna_20261129/hospital_live`); from the first workup turn on the session is live, under the limits and the wording now in force. Such a session calls the doctor model only: the patient model is asked nothing after the interview. Run the cell below instead of the one above — or after it: `ses` is then this session.""")
    code("""SESSION = "workup_1"
ses = st.Session.from_run(st.ROOT / "smoke_luna_20261129" / "hospital_live", SESSION, interview_only=True)""")
    code("ses.step(full=True)        # the next turn, live, the model's answer printed whole (in a session started at the interview, the first one includes the patient's opening statement)")
    md("""**Tune on the turn just played.** Read the model's answer above (`full=True` prints it whole; without it the reasoning is cut after 500 characters). The first cell below opens that turn as a page in the browser: the prompt as it was sent, every part of it under the name of the cell of section 1 that holds it, and the answer. Edit that cell in section 1 and run it. Then run one of the three cells after it — each first puts the cells as they now stand in force, and each can be run again after every edit:

- the first plays the same turn three more times, live, and leaves the session as it is: three answers to the edited wording, to read against the one above;
- the second does the same for the wording of the test choice (`TEST_CHOICE_PROMPT`), in a turn that orders tests: the categories the doctor named in that turn are kept, only the tests are chosen again, so all three samples choose from the same lists;
- the third keeps the new wording: the turn is played again for real, and `ses.step(full=True)` goes on from it.

One answer proves little (section 4): judge an edit on the three.""")
    code("ses.page(ses.last_turn);                                 # the turn just played as a page: the prompt as sent, the cell each part comes from, the answer")
    code("""st.apply(globals() if PROMPTS == "fixed" else None)
ses.try_turn(ses.last_turn, n=3, full=True);             # the turn just played, three more times — the session is not changed""")
    code("""st.apply(globals() if PROMPTS == "fixed" else None)
ses.try_turn(ses.last_turn, n=3, keep_order=True, full=True);   # the same categories as on the tape, the tests chosen again three times""")
    code("""st.apply(globals() if PROMPTS == "fixed" else None)
ses.rerun(ses.last_turn, full=True);                     # the turn again for real (the old one goes to branches/); then ses.step(full=True)""")
    code("ses.step(3)                # the next three")
    code("ses.run()                  # on to the end. Interrupt the cell whenever you like and run it again: it resumes.")
    code("ses.status()               # one line per turn")
    code("""ses.score()                # what was ordered, against what the case record holds
ses.usage();""")

    md("""## 4 · Run a turn again

On any turn `K`. **One re-run does not show what an edit to a prompt did.** The model samples its answer (temperature 0.7); every request carries the same seed, but the seed does not pin the answer. Measured on this model on 2026-12-01, 12 requests of an episode sent again unchanged: sent again by itself, a request gave the same answer every time (12 of 12); the answer it had first given in the episode came back for 7 of the 12; two copies sent at the same moment never agreed (0 of 12) — and the tests of an order are asked at the same moment. So judge an edit on several samples of the turn, before and after it: `ses.try_turn(K, n=5)`, or `compare` in section 5.

`try_turn` leaves the session alone. `rerun` and `say` replace turn `K` and drop what came after it (kept in `branches/`), so the cells below do it on a copy, `alt`, and `ses` stays the episode the model played by itself. To replace a turn of `ses` itself: `ses.rerun(K)`.""")
    code("""orders = [t["turn"] for t in ses.turns if t["verb"] == "order_tests"]
K = orders[0] if orders else ses.last_turn      # here: the first turn that ordered tests
ses.show(K, prompt=True)                        # that turn in full: each message sent, each answer""")
    code("ses.choice_prompts(K);         # the test-choice prompts of turn K as they would be sent now, one per category — no model is called")
    code("ses.page(K);                   # turn K as one page in the browser, from the category prompt to the test-choice prompts: every message whole, each part named by its cell — no model is called")
    code("ses.try_turn(K, n=2);          # turn K twice more, other seeds; the session is not changed (kept in trials/)")
    code("ses.try_turn(K, n=2, keep_order=True);   # the same with the categories of turn K kept as they are on the tape: only the tests are chosen again")
    code("""alt = ses.fork(SESSION + "_alt")   # a copy under another name (run once: afterwards st.Session.open(SESSION + "_alt"))
alt.rerun(K, seed=st.SEED + 1)     # turn K again under another seed: one more sample of it""")
    code('''alt.say(K,                     # turn K with answers you write: the categories, then one answer per category, in the order named
        "<reasoning>The rhythm has to be documented; a blood count would look for anaemia.</reasoning>"
        "<action>order_tests: Physiologic/Cardiac rhythm testing, Laboratory/Hematology</action>",
        "<reasoning>A 12-lead tracing documents the rhythm.</reasoning>"
        "<action>order_tests: Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram</action>",
        "<reasoning>The blood count can wait for the tracing.</reasoning>"
        "<action>order_tests: Laboratory/Hematology: none</action>")''')
    code("alt.prompt_at();               # what the doctor is sent next, under the wording now in force — no model is called")
    code("""alt.run()                      # the model plays on from there to the end
alt.score();""")

    md(f"""## 5 · Frozen against fixed, on the same turns

`compare` re-samples chosen turns of a session under each wording — same history, same earlier results, same seeds — and leaves the session as it was. `"frozen"` is the unedited wording with its own order (one list message for all categories named, one answer), under the limits of the first cell; `"fixed"` is this notebook's. Four turns, two wordings, two samples each: 16 samples of a turn. Two samples of one wording can differ from each other as much as two wordings do (section 4), so with `n=2` only a large difference shows: raise `n` for a smaller one.

The two runs recorded on 2026-11-29 (`smoke_luna_20261129/`) took at most 3 categories per order. Section 6 reads them as they are. To step through one of them as a session, set the environment up with their limits first — `st.setup(CASE, order_level="hospital", max_categories=3, max_tests=3)` — then `st.Session.from_run(st.ROOT / "smoke_luna_20261129" / "hospital_live", "recorded_live")`.""")
    code("""TURNS = [t["turn"] for t in ses.turns if t["verb"] == "order_tests"][:4]       # the first order turns of the session
res = ses.compare(TURNS, {"frozen": None, "fixed": globals()}, n=2)""")

    md("""## 6 · Measured

One column per finished episode of this case that is on disk: the two runs recorded under the frozen wording (`smoke_luna_20261129/`: at most 3 categories per order, one list message), then every session of this notebook that has reached its diagnosis. Computed from the files each time the cell runs — nothing here is typed in. A session under any wording other than frozen is not comparable with the paper's tables.

**As of 2026-12-01 nothing has been measured for the order of 1.1 and its wording.** Offline, every cell loads and names only categories of this menu, and a scripted stand-in for the doctor has played whole episodes through the one-prompt-per-category order (refusals, `none`, an interrupted order resumed). Against the doctor model itself there have been two handover checks. Two scratch episodes played up to their first order with the patient answered by a fixed sentence — three test-choice prompts in all, each answered in the required shape with tests of the list at the first answer. And one session started at the workup (`sessions/workup_example`: the recorded interview, then three workup turns live, the third an order) — two test-choice prompts, both answered in the required shape with tests of the list at the first answer. No whole episode has been played, and none with the real patient answering live. Whether the model orders better this way is what sections 3 and 5 measure.""")
    code("st.measured();")

    md(f"""## Reference

| Call | What it does |
|---|---|
| `st.setup(case, order_level="hospital", max_categories={MAX_CATEGORIES}, max_tests={MAX_TESTS})` | builds the environment through the real launcher path (`staged_consult.main` → `run_baseline.main` → `sp_consult.main`, with its own `--max-categories` and `--max-tests`), stops before the first episode |
| `st.apply(globals())` / `st.apply(None)` | the notebook's wording / the frozen wording |
| `st.preview(phase)`, `st.preview_order(pairs)`, `st.diff(name, globals())`, `st.check_names()` | look at the wording in force |
| `st.preview_choice(category, template=TEST_CHOICE_PROMPT)`, `st.preview_recap(pairs, template=TEST_CHOICE_RECAP)` | a cell of 1.1 filled in, before it is put in force |
| `st.page(ses=None, turn=None, show=True)`, `ses.page(turn)` | the prompts in force as one page in the browser (`pages/`): an order from the category prompt to the test-choice prompts, then the rest of the consult — the latest order of `ses`, or the one of `turn`; without a session, with `<...>` |
| `st.Session.open(name)` | a new session, or the one on disk |
| `st.Session.from_run(out_dir, name, interview_only=True)` | a session that starts at the first workup turn: the interview of a recorded run, then live |
| `ses.step(n)`, `ses.run(until=None)` | the next n turns / on to the end (or to the end of turn `until`) |
| `ses.rerun(k, seed=None, then_run=False)` | turn k again, in the session |
| `ses.try_turn(k, n, seed=None, keep_order=False)` | turn k n times, session untouched; `keep_order=True`: the categories turn k named stay as they are on the tape, only the tests are chosen again |
| `ses.say(k, answer, ..., live=True)` | turn k with your answers — for an order: the categories, then one answer per category in the order named; `live=False`: never call the doctor model |
| `ses.compare(turns, {{name: wording}}, n, keep_order=False)` | the same turns under several wordings |
| `ses.fork(name, k=None)` | a copy under another name: all of it, or the turns before k |
| `ses.cut(k)` | drop turns k.. (to `branches/`) |
| `ses.show(k, prompt=False, full=False)`, `ses.status()`, `ses.prompt_at(k)`, `ses.choice_prompts(k)`, `ses.turns`, `ses.exchanges(k)` | look |
| `ses.score()`, `ses.usage()` | orders against the record; calls, seconds, tokens |
| `st.measured()` | every finished episode of the case on disk, one column each |
| `st.Session.from_run(out_dir, name)` | a recorded run as a session (set up with the limits it was recorded under) |
| `st.box("status" / "up" / "tunnel" / "stop")` | the GPU box |

A session folder: `tape.jsonl` (every answer, in order, with the messages that were sent; one marker per finished turn; an answer to a test-choice prompt is a line of its own, so an order interrupted partway resumes from the answers already there), `meta.json`, `turns.json` (the turns as the environment recorded them), `branches/` (what `rerun`, `say` and `cut` set aside), `trials/` (what `try_turn` and `compare` drew), and, once the episode has ended, `trajectories.jsonl`, `dialogue.jsonl`, `order_audit.jsonl` in the layout of `scripts/run_luna.py` (so `scripts/score_orders.py` and `scripts/show_episode.py` read them). A session belongs to the limits it was started under: opening it under other limits is refused.

If a tape stops replaying ("DIVERGED"), the code under `Eval/code` or the settings changed since those turns were recorded; the turns before the named one are intact and `ses.cut(k)` goes on from there.""")

    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "trustmed-stepper", "display_name": "TrustMed stepper (py3.13)", "language": "python"},
        "language_info": {"name": "python"}})
    nbformat.validate(nb)
    nbformat.write(nb, out)
    # the notebook's own prompt cells, run here: they must load, name only real categories, and reassemble
    ns = st.load_notebook_prompts(out)
    st.apply(ns, quiet=True)
    bad = st.check_names(ns, quiet=True)
    assert not bad, bad
    assert st._ST["choice"], "the notebook's prompt set does not ask the tests one category at a time"
    for name in OTHER_DOCTOR + ("PATIENT_PROMPT",):
        assert ns[name] == fz[name], f"{name}: the frozen cell differs from the code's text"
    for name in ("ORDER_TESTS_LINE", "AUX_TESTS_RULES"):
        assert "{max_categories}" in ns[name] and "{max_tests}" in ns[name], f"{name}: a limit is written as a number"
    print(f"{out.name}: {len(cells)} cells ({sum(c.cell_type == 'code' for c in cells)} code); an order: at most "
          f"{MAX_CATEGORIES} categories, {MAX_TESTS} tests in each; prompt set {st._ST['prompt_sha']}; differs from "
          f"frozen in: {', '.join(st.changed())}")
    st.teardown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="doctor_turn_by_turn.ipynb")
    ap.add_argument("--force", action="store_true", help="overwrite an existing notebook")
    a = ap.parse_args()
    target = HERE / a.out
    if target.exists() and not a.force:
        sys.exit(f"{target.name} exists: it is the place to edit. --force writes a fresh copy over it.")
    build(target)
