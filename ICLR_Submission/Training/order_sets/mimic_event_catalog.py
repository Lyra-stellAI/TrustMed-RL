"""Maps recorded MIMIC events to the native menu; dictionary strings only."""
import csv
import re
from functools import lru_cache

from mimic_iv_intake import alias_index, normalize, table
from tool_catalog import HERE, PE


def menu():
    with (HERE / "tool_descriptions.tsv").open(encoding="utf-8", newline="") as f:
        return [r["action"] for r in csv.DictReader(f, delimiter="\t")]


def rules(spec):
    return [(re.compile(pattern, re.I), category) for pattern, category in spec]


LAB = rules([
    (r"\b(pt|inr|ptt|aptt|fibrinogen|d dimer|antithrombin|plasminogen|thrombin time|factor (?:ii|v|vii|viii|ix|x|xi|xii|xiii)|anti xa|von willebrand)\b", "Coagulation"),
    (r"\b(troponin|creatine kinase|ck mb|bnp|nt probnp|ntpro bnp|myoglobin)\b", "Cardiac and muscle markers"),
    (r"\b(creatinine|urea nitrogen|egfr|cystatin c|urea)\b", "Renal chemistry"),
    (r"\b(sodium|potassium|chloride|bicarbonate|anion gap|calcium|magnesium|phosphorus|phosphate|osmolality)\b", "Electrolytes and minerals"),
    (r"\b(alt|ast|alp|ggt|alanine aminotransferase|aspartate aminotransferase|alkaline phosphatase|bilirubin|albumin|total protein)\b", "Liver and protein chemistry"),
    (r"\b(glucose|hemoglobin a1c|glycohemoglobin|fructosamine|beta hydroxybutyrate)\b", "Glucose and metabolic chemistry"),
    (r"\b(lipase|amylase|lactate dehydrogenase|lactic acid|lactate|ammonia|uric acid)\b", "Enzymes and metabolic chemistry"),
    (r"\b(cholesterol|triglycerides?|hdl|ldl|lipoprotein)\b", "Lipids"),
    (r"\b(tsh|thyroid stimulating hormone|thyroxine|cortisol|thyroid|parathyroid hormone|aldosterone|insulin|prolactin)\b", "Endocrinology"),
    (r"\b(c reactive protein|crp|sedimentation rate|procalcitonin)\b", "Inflammation and infection markers"),
    (r"\b(ferritin|transferrin|iron binding capacity|iron|folate|folic acid|vitamin b12|vitamin d|zinc|copper|selenium)\b", "Nutrition and trace elements"),
    (r"\b(cd\d{1,3}|flow cytometry|immunophenotyp)", "Flow cytometry and immunophenotyping"),
    (r"\b(antinuclear|rheumatoid factor|cardiolipin|anca|autoantibod|complement c[34])", "Immunology and autoantibodies"),
    (r"\b(immunoglobulin|immunofixation|protein electrophoresis|free light chain)\b", "Immunoglobulins and protein studies"),
    (r"\b(acetaminophen|salicylate|ethanol|digoxin|vancomycin|gentamicin|tacrolimus|phenytoin|valproic acid|lithium|cyclosporine|carbamazepine|phenobarbital|toxicology)\b", "Toxicology and drug monitoring"),
    (r"\b(abo|rh type|antibody screen|crossmatch|direct antiglobulin|type and screen)\b", "Transfusion testing"),
    (r"\b(alpha fetoprotein|carcinoembryonic antigen|prostate specific antigen|ca 125|ca 19 9)\b", "Tumor markers"),
    (r"\b(hemoglobin electrophoresis|hemoglobin s|sickle cell)\b", "Hemoglobinopathy testing"),
    (r"\b(hematocrit|hemoglobin|mcv|mch|mchc|rdw|platelet|platelets|leukocytes|white blood cells?|red blood cells?|rbc|wbc|neutrophils?|lymphocytes?|monocytes?|eosinophils?|basophils?|reticulocyte|bands|blasts|granulocytes?)\b", "Hematology"),
])
EXAM = rules([
    (r"^(heart rate|respiratory rate|o2 saturation pulseoxymetry|temperature (?:fahrenheit|celsius)|(?:non invasive |arterial )?blood pressure (?:systolic|diastolic|mean))$", "vital signs"),
    (r"\b(lung sounds|breath sounds|respiratory pattern|respiratory effort|cough effort)\b", "respiratory"),
    (r"\b(heart sounds|capillary refill|pedal pulse|radial pulse|brachial pulse|femoral pulse|popliteal pulse)\b", "cardiovascular"),
    (r"\b(abdominal assessment|bowel sounds|abdomen tender|abdomen disten)", "abdomen"),
    (r"^skin (condition|integrity|color|temperature|turgor)$|^pressure injury location$", "skin"),
    (r"\b(pupil size|pupil response|gcs|gag reflex|follows commands|seizure activity|spontaneous movement|cranial nerves|sensation|strength movement)\b", "neurologic"),
    (r"^(orientation|mental status|level of consciousness|delirium assessment)$", "mental status"),
    (r"^oral cavity$", "mouth and throat"),
    (r"^(peripheral edema|edema (?:location|assessment)|(?:rue|lue|rle|lle) (?:color|temp))$", "extremities"),
    (r"\b(range of motion|joint mobility)\b", "musculoskeletal"),
])
DIAGNOSTIC = rules([
    (r"\b(?:ct angiogra|computed tomographic angiogra|computed tomography angiogra)", "Imaging/CT angiography and venography"),
    (r"\b(?:mr angiogra|magnetic resonance angiogra)", "Imaging/MR angiography and venography"),
    (r"\b(?:computerized tomography|computerised tomography|computed tomography|cat scan|ct scan)\b", "Imaging/Computed tomography"),
    (r"\b(?:magnetic resonance imag|mri\b)", "Imaging/Magnetic resonance imaging"),
    (r"\b(?:echocardiogra|echocardiogram)", "Imaging/Echocardiography"),
    (r"\b(?:doppler ultrasound|vascular ultrasound|duplex scan)", "Imaging/Doppler and vascular ultrasonography"),
    (r"\b(?:diagnostic ultrasound|ultrasonography of|ultrasonographic imaging)", "Imaging/Ultrasonography"),
    (r"\b(?:plain radiograph|routine chest x ray|chest x ray|diagnostic radiography)", "Imaging/Radiography"),
    (r"\bmammogra", "Imaging/Mammography"),
    (r"\b(?:electroencephalogra|electromyogra|nerve conduction)", "Physiologic/Neurophysiology"),
    (r"\b(?:electrocardiogra|holter monitor)", "Physiologic/Cardiac rhythm testing"),
    (r"\b(?:diagnostic bronchoscopy|bronchoscopy with biopsy)\b", "Diagnostic procedures/Airway endoscopy"),
    (r"\b(?:diagnostic colonoscopy|diagnostic gastroscopy|diagnostic esophagogastroduodenoscopy|colonoscopy with biopsy)\b", "Diagnostic procedures/Gastrointestinal endoscopy"),
    (r"\b(?:diagnostic lumbar puncture|bone marrow biopsy)\b", "Diagnostic procedures/Diagnostic sampling"),
])
MICRO = rules([
    (r"\b(?:acid fast|afb|mycobacter|mtb|tuberculo)", "Mycobacteriology"),
    (r"\b(?:fung|yeast|aspergill|cryptococ|candida|dermatophy)", "Mycology"),
    (r"\b(?:parasit|ova|malaria|plasmod|giardia|cryptosporid|worm|babesia)", "Parasitology"),
    (r"\b(?:vir|virus|covid|sars|influenza|hepatitis|hiv|hsv|cmv|ebv|herpes|respiratory syncytial|rotavirus|adenovirus|enterovirus|varicella|norovirus|zoster)", "Virology"),
    (r"\b(?:cultures?|gram stain|mrsa|staph|strep|bacter|neisseria|chlamydia|trepon|syphilis|rapid plasma reagin|shiga|difficile|legionella|bordetella|helicobacter)", "Bacteriology"),
])
POE = {
    ("Radiology", "General Xray"): "Imaging/Radiography", ("Radiology", "CT Scan"): "Imaging/Computed tomography",
    ("Radiology", "MRI"): "Imaging/Magnetic resonance imaging", ("Radiology", "Ultrasound"): "Imaging/Ultrasonography",
    ("Radiology", "Noninvasive Vascular"): "Imaging/Doppler and vascular ultrasonography",
    ("Radiology", "Nuclear Med"): "Imaging/Nuclear medicine", ("Radiology", "Angio"): "Imaging/Catheter angiography",
    ("Cardiology", "ECG"): "Physiologic/Cardiac rhythm testing", ("Cardiology", "Holter Monitor"): "Physiologic/Cardiac rhythm testing",
    ("Cardiology", "Echo"): "Imaging/Echocardiography", ("Cardiology", "Echo - Surface"): "Imaging/Echocardiography",
    ("Cardiology", "ETT (Non-Imaging)"): "Physiologic/Cardiac stress testing", ("Cardiology", "Stress Echo"): "Physiologic/Cardiac stress testing",
    ("Blood Bank", "Blood tests"): "Laboratory/Transfusion testing", ("Neurology", "EEG"): "Physiologic/Neurophysiology",
    ("Respiratory", "Pulmonary Function Test"): "Physiologic/Respiratory function",
    ("General Care", "Telemetry"): "Physiologic/Cardiovascular monitoring",
    ("General Care", "Telemetry: Cardiac, cont SpO2"): "Physiologic/Cardiovascular monitoring",
}


def match(text, patterns):
    return next((action for rx, action in patterns if rx.search(text)), None)


@lru_cache(maxsize=1)
def aliases():
    return alias_index()


def lab(row):
    text, fluid, group = normalize(row["label"]), row["fluid"], row["category"]
    if fluid == "Cerebrospinal Fluid" or fluid in ("Joint Fluid", "Ascites", "Pleural", "Other Body Fluid"):
        return "Laboratory/CSF and other body fluids"
    if fluid == "Urine":
        return "Laboratory/Urine studies"
    if fluid == "Stool":
        return "Laboratory/Stool studies"
    if group == "Blood Gas" and fluid == "Blood":
        return "Laboratory/Blood gases"
    if fluid != "Blood":
        return None
    exact = [a for a in aliases().get(text, ()) if a.startswith("Laboratory/")]
    if len(exact) == 1:
        return exact[0]
    name = match(text, LAB)
    return "Laboratory/" + name if name else None


def exam(row):
    if row["linksto"] != "chartevents" or row["category"] not in {
        "Neurological", "Cardiovascular", "Cardiovascular (Pulses)", "Pulmonary", "Respiratory", "GI/GU",
        "Skin - Assessment", "Routine Vital Signs", "General", "Musculoskeletal", "Hemodynamics"
    }:
        return None
    name = match(normalize(row["label"]), EXAM)
    return PE + name if name else None


def item_map(root, source, mapper, index):
    with table(root, source) as rows:
        return {int(r["itemid"]): index[a] for r in rows if (a := mapper(r)) is not None}
