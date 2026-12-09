"""Ground truth for the three-notation probe, and the matcher that scores against it.

The probe asks one question of one image: **what is this, of what, which side.**

    modality       what kind of picture      -> `modality` in the parquet
    anatomic_site  what body part / specimen -> derived from `test_name` / `findings`
    laterality     left, right, both, or unstated

Where the ground truth comes from
---------------------------------
`profiles.parquet` stores one JSON list per OSCE section, and every item that came
from a figure carries `image_id`, so an item IS the record for one image:

    {"test_name": "Right elbow MRI", "findings": "T1-weighted axial imaging showed
     a complex effusion...", "panel_id": "FIG5", "modality": "mri",
     "source_order": 5, "image_id": "PMC123_img_5"}

`modality` is a literal field -- 743 distinct surface strings across the corpus, so
it is normalised here, not read raw. The other two axes are not fields and are
derived: `anatomic_site` from the same anatomical-region lexicon the OSCE taxonomy
uses (`code/osce_taxonomy/lexicons.py`), and `laterality` from left/right/bilateral
mentions, gated so only real body laterality counts.

Why laterality is gated
-----------------------
"Left ventricular hypertrophy" and "right coronary artery" are cardiac anatomy, not
sides of a patient; "right upper quadrant" is an abdominal region; "left shift" is
a white-cell finding. Counting those as laterality would build an answer key the
model is right to disagree with. So a left/right mention only becomes ground truth
when (a) it survives a non-laterality context filter and (b) a genuinely paired
structure is named in the same text. Anything with both sides mentioned and no
"bilateral" is ambiguous and is dropped from the sample rather than guessed at.

`laterality = not_stated` means THE SOURCE does not state a side -- the image may
still show one. Scoring treats that subset separately: it measures how often the
model asserts a side that its own reference never claimed, which is an over-claim
rate, not an error rate.

Matching
--------
Both sides go through the same normalisers, so the comparison is between canonical
labels rather than strings:

    model "contrast-enhanced CT of the abdomen"  -> ct        + Abdomen (general)
    gold  "ct"  /  "Abdominal CT"                -> ct        + Abdomen (general)

Two grains are reported for each of modality and site, because one number would
hide the interesting half: exact canonical class, and family (is CT-vs-MRI right
even when CT-angiography-vs-CT is not). Anything the deterministic matcher cannot
resolve is handed to an optional LLM adjudication pass rather than being silently
scored wrong -- see `score_notation.py`.
"""

from __future__ import annotations

import re
from typing import Iterable

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _rx(pairs: Iterable[tuple[str, str]]) -> list[tuple[re.Pattern, str]]:
    """Ordered (regex, label) list; FIRST match wins, so order is specificity."""
    return [(re.compile(p, re.I), lab) for p, lab in pairs]


def _first(rules: list[tuple[re.Pattern, str]], *texts: str | None) -> str | None:
    for t in texts:
        if not t:
            continue
        for rx, lab in rules:
            if rx.search(t):
                return lab
    return None


# The parquet spells modalities as snake_case slugs (`pet_ct`, `anterior_segment_oct`)
# and the model answers in prose ("PET/CT", "contrast-enhanced CT"). Underscore is a
# word character, so `\boct\b` does NOT match `anterior_segment_oct` -- flattening
# every separator to a space first is what lets ONE rule set read both sides.
_SEP = re.compile(r"[_\-/,.]+")


def _flat(text: str | None) -> str:
    return _SEP.sub(" ", text or "")


# ---------------------------------------------------------------------------
# 1. modality
# ---------------------------------------------------------------------------

# Canonical modality classes, matched against SEPARATOR-FLATTENED text (see
# `_flat`). Ordered: hybrids and qualified forms must be tested before the plain
# ones, or "CT angiography" scores as catheter angiography and "PET/CT" as CT.
#
# Deliberate routing decisions, since they change what counts as correct:
#   CT/MR angiography  -> ct / mri      (cross-sectional technique, not a catheter study)
#   PET/CT             -> pet           (the salient modality is the tracer image)
#   IVUS, EUS          -> ultrasound
#   plain myelography  -> fluoroscopy   (MR myelography -> mri, above it)
#   bone densitometry  -> xray
# Genuinely unresolvable slugs ("radiology", "multimodal_imaging") match nothing
# on purpose: an image whose modality cannot be pinned has no answer key and is
# dropped from the sample rather than guessed at.
MODALITY = _rx([
    # -- nuclear --------------------------------------------------------------
    (r"\bpet\b|positron|\bfdg\b|dotatate|\bpib\b|tau pet|methionine", "pet"),
    (r"scintigra|\bspect\b|single photon|renogram|radionuclide|octreotide|"
     r"\bmibg\b|sestamibi|thallium|gallium|technetium|iodine 131|radioiodine|"
     r"\bdmsa\b|\bmag3\b|\bhida\b|lymphoscintig|perfusion lung scan|"
     r"gamma (probe|camera)|\bnuclear\b|pentetreotide|metaiodobenzyl|"
     r"bone scan|isotope scan|\bmdp\b", "scintigraphy"),
    # -- ophthalmic (before the generic imaging rules: OCT, FA, fundus) -------
    (r"optical coherence|\boct\b|\bocta\b|scheimpflug|corneal topog|"
     r"corneal tomog|optical frequency domain|specular microscop|"
     r"anterior chamber biometry|optical biometry", "oct"),
    (r"fluorescein|indocyanine|\bicga?\b|ophthalmic angiog", "fluorescein_angiography"),
    (r"fundus|fundoscop|retinal imaging|ophthalmoscop|red free|"
     r"reflectance imaging|infrared reflectance|multicolor|slit lamp|"
     r"scanning laser imaging|ultra widefield|optic nerve head imaging|"
     r"multimodal (ophthalmic|retinal)|ophthalmic (imaging|multimodal)|"
     r"retinoscopy", "fundus_photography"),
    (r"perimetr|visual field|hess chart|goldmann|frequency doubling", "visual_field"),
    (r"dermoscop|trichoscop|reflectance confocal", "dermoscopy"),
    # -- cardiac ultrasound ---------------------------------------------------
    (r"echocardiog|\btte\b|\btee\b|transoesophageal echo|transesophageal echo|"
     r"intracardiac echo|contrast echo|doppler echo", "echocardiography"),
    (r"mammograph|tomosynthesis", "mammography"),
    # -- cross-sectional, including its angiographic variants -----------------
    (r"\b(ct|cts|computed tomograph\w*|cone beam ct|cbct) (angiograph\w*|"
     r"venograph\w*|coronary angiograph\w*)|\bcta\b|\bccta\b|coronary ct\b",
     "ct"),
    (r"\b(mr|mri|magnetic resonance) (angiograph\w*|venograph\w*|"
     r"cholangiopancreatograph\w*|spectroscop\w*|myelograph\w*|perfusion)|"
     r"\bmra\b|\bmrv\b|\bmrcp\b|\bmrs\b", "mri"),
    (r"\bct\b|\bcbct\b|computed tomograph|cone beam|micro ct|\bhrct\b|\bcect\b|"
     r"\btomography\b", "ct"),
    (r"\bmri?\b|magnetic resonance|diffusion (mri|tensor|weighted)|\bdti\b|"
     r"tractograph|4d flow", "mri"),
    (r"x ray|xray|radiograph|roentgen|\bkub\b|xerograph|densitometr|"
     r"\bdexa\b|\bdxa\b|cephalometric|panoramic|periapical|bone mineral|"
     r"mineral density", "xray"),
    (r"fluoroscop|barium|contrast (enema|esophag\w*|radiograph\w*|study)|"
     r"esophagograph|esophagram|urograph|urogram|pyelograph|pyelogram|"
     r"cholangiograph|cholangiogram|sialograph|fistulograph|fistulogram|"
     r"hysterosalpingograph|cystourethrogram|nephrostogram|urethrograph|"
     r"dacryocystograph|pancreatograph|cisternograph|videofluoroscop|"
     r"\bercp\b|myelograph|myelogram|upper gastrointestinal series|"
     r"gastrointestinal contrast", "fluoroscopy"),
    (r"angiograph|angiogram|arteriograph|venograph|phlebograph|aortograph|"
     r"ventriculograph|lymphangiograph|vasograph|digital subtraction|"
     r"cardiac catheter|\bffr\b|adrenal vein sampling", "angiography"),
    (r"ultrasound|ultrasonograph|sonograph|doppler|elastograph|biomicroscop",
     "ultrasound"),
    # -- endoscopy / direct visualisation -------------------------------------
    (r"endoscop|colonoscop|gastroscop|bronchoscop|cystoscop|laryngoscop|"
     r"arthroscop|laparoscop|thoracoscop|enteroscop|otoscop|cholangioscop|"
     r"gonioscop|capsule|endomicroscop", "endoscopy"),
    # -- microscopy / pathology ----------------------------------------------
    (r"immunohistochem|\bihc\b|immunocytochem|immunoperoxidase", "immunohistochemistry"),
    (r"immunofluorescen|\bdif\b", "immunofluorescence"),
    (r"electron microscop|\bsem\b|\btem\b|immunoelectron", "electron_microscopy"),
    (r"blood (smear|film)|smear microscop|peripheral blood|blood film|"
     r"bone marrow (smear|aspirat\w*)|slit skin smear|wet mount|stool microscop|"
     r"urine microscop", "blood_marrow_smear"),
    (r"cytolog|cytopatholog|\bfna\b|papanicolaou", "cytology"),
    # `culture plate` deliberately NOT here: a culture is a microbiology figure,
    # and routing it to gross pathology graded a correct "blood culture plate" wrong.
    (r"gross patholog|\bspecimen\b|macroscop|resected|excised", "gross_pathology"),
    # In-vivo confocal microscopy (usually corneal) is microscopy but not a tissue
    # section -- kept apart so it is not scored as histopathology.
    (r"confocal", "confocal_microscopy"),
    (r"histopatholog|histolog|microscop|histochem|frozen section|"
     r"patholog|ground section|polarized|phase contrast", "histopathology"),
    # -- molecular / lab figures ---------------------------------------------
    (r"karyotyp|\bfish\b|in situ hybrid|chromosom|cytogenet|microarray|"
     r"array cgh|comparative genomic|\bcgh\b|snp array|copy number|"
     r"multicolor banding|\bmlpa\b|ideogram|oligoarray", "cytogenetics"),
    (r"pedigree|genogram", "pedigree"),
    (r"sequenc|chromatogram|electropherogram|pyrosequencing|\bpcr\b|\bqpcr\b|"
     r"genotyp|genomic|genetic|exome|mutation|variant|phylogen|alignment|"
     r"genome browser|gene (diagram|schematic|expression)|fragment analysis|"
     r"\brflp\b|heteroduplex|single strand conformation|"
     r"molecular (test\w*|analysis|diagnostic\w*|pathology|sequence)",
     "sequencing_genetics"),
    (r"blot|electrophoresis|immunofixation|chromatograph|mass spectrometr|"
     r"\bhplc\b|\bgc ms\b", "gel_blot_electrophoresis"),
    (r"flow cytometr|cytometric bead", "flow_cytometry"),
    (r"assay|microbiolog|serolog|gram stain|fungal|culture|enzyme|metabolite|"
     r"protein (structure|domain|modeling|quantification|alignment|sequence)|"
     r"molecular (model|structure|modeling)|respirometry|bioenergetic|"
     r"iron quantification|radiotracer|platelet count|breath test|"
     r"lymphocyte transformation", "lab_assay_figure"),
    # -- physiologic traces ---------------------------------------------------
    (r"\becg\b|\bekg\b|electrocardio|holter|telemetry|icd electrogram|"
     r"intracardiac (ecg|electrogram)|electroanatomic|device interrogation",
     "ecg"),
    (r"\beeg\b|electroencephal|magnetoencephal|\bmeg\b|polysomnograph|"
     r"sleep (study|respiratory)|bispectral|sleep latency", "eeg"),
    (r"\bemg\b|electromyograph|nerve conduction|evoked potential|\berg\b|"
     r"electroretino|\bvep\b|\bssep\b|blink reflex|electrophysiolog|"
     r"patch clamp|voltage clamp|surface emg|\bvemp\b|\beng\b|\becog\b|"
     r"transcranial magnetic|sympathetic skin|neuropsycholog|"
     r"auditory (evoked|brainstem)|laser evoked|motor evoked|somatosensory|"
     r"nasal potential", "neurophysiology"),
    (r"spirometr|manometr|urodynamic|hemodynamic|pressure (tracing|recording)|"
     r"oscillometry|pulmonary function|glucose monitoring|blood pressure|"
     r"tilt table|audiogram|audiometr|caloric test|oculograph|head impulse|"
     r"stabilometry|accelerometry|actimetry|kinematic|gait|vestibulo ocular|"
     r"temperature (monitoring|chart)|exposure monitoring|physiologic|"
     r"esthesiometry|laser flare|corneal esthesio", "physiologic_trace"),
    # -- photography / charts -------------------------------------------------
    (r"clinical (photo\w*|image|other)|intraoperative|laboratory (photo\w*|"
     r"specimen photo)|photograph|\bphoto\b|capillaroscop|thermograph|"
     r"thermal imaging|infrared (absorption|laser)", "clinical_photo"),
    (r"schematic|diagram|illustration|graph|chart|plot|timeline|kaplan meier|"
     r"laborator|lab figure|\bmap\b|image analysis|radiotherapy|"
     r"3d (reconstruction|scan|volume\w*)|volume rendering|reconstruction|"
     r"statistical parametric|cortical (thickness|surface)|experimental model",
     "figure_chart"),
])

# Coarse families. The exact class answers "did it name the technique"; the family
# answers "did it know what kind of picture it was looking at" -- with 30 classes
# over 100 images, only the family rows have enough n to read.
MODALITY_FAMILY = {
    "ct": "cross_sectional_radiology",
    "mri": "cross_sectional_radiology",
    "xray": "projection_radiology",
    "fluoroscopy": "projection_radiology",
    "mammography": "projection_radiology",
    "angiography": "projection_radiology",
    "ultrasound": "ultrasound",
    "echocardiography": "ultrasound",
    "scintigraphy": "nuclear_medicine",
    "pet": "nuclear_medicine",
    "endoscopy": "endoscopy",
    "histopathology": "microscopy_pathology",
    "immunohistochemistry": "microscopy_pathology",
    "immunofluorescence": "microscopy_pathology",
    "electron_microscopy": "microscopy_pathology",
    "confocal_microscopy": "microscopy_pathology",
    "cytology": "microscopy_pathology",
    "blood_marrow_smear": "microscopy_pathology",
    "gross_pathology": "gross_photography",
    "clinical_photo": "gross_photography",
    "dermoscopy": "gross_photography",
    "fundus_photography": "ophthalmic_imaging",
    "fluorescein_angiography": "ophthalmic_imaging",
    "oct": "ophthalmic_imaging",
    "visual_field": "ophthalmic_imaging",
    "ecg": "physiologic_trace",
    "eeg": "physiologic_trace",
    "neurophysiology": "physiologic_trace",
    "physiologic_trace": "physiologic_trace",
    "cytogenetics": "lab_molecular_figure",
    "pedigree": "lab_molecular_figure",
    "sequencing_genetics": "lab_molecular_figure",
    "gel_blot_electrophoresis": "lab_molecular_figure",
    "flow_cytometry": "lab_molecular_figure",
    "lab_assay_figure": "lab_molecular_figure",
    "figure_chart": "lab_molecular_figure",
}


def canon_modality(*texts: str | None) -> str | None:
    """Raw modality slug (or free model text) -> canonical class, or None.

    Texts are tried in order, so pass the most authoritative first: the parquet's
    `modality` field for gold, the model's `modality` string for a prediction.
    """
    return _first(MODALITY, *[_flat(t) for t in texts])


def modality_family(canon: str | None) -> str | None:
    return MODALITY_FAMILY.get(canon or "")


# ---------------------------------------------------------------------------
# 2. anatomic site
# ---------------------------------------------------------------------------

# Adapted from code/osce_taxonomy/lexicons.py ANATOMY so this folder stays
# standalone (it is the answer-key side and must run without the OSCE package).
#
# Boundaries that were added here after auditing what the lexicon actually matched
# on this corpus -- each one silently mislabelled real rows:
#   `anal`   -> `\banal\b`   ("cytogenetic analysis" was scoring as GI tract)
#   `cord`   -> `spinal cord` ("spermatic cord" was scoring as spine)
#   `renal`  -> `\brenal\b`  + Adrenal tested first ("adrenal" was scoring as kidney)
#   `head`   -> guarded      ("femoral head", "head of the pancreas")
#   `parietal` -> `parietal lobe|cortex|bone` ("parietal pleura/peritoneum")
ANATOMY = _rx([
    (r"\bbrain\b|cerebr|cranial|intracranial|skull|pituitar|sella|"
     r"posterior fossa|cerebell|temporal lobe|frontal lobe|occipital lobe|"
     r"parietal (lobe|cortex|bone)|"
     r"basal ganglia|corpus callosum|white matter|hippocamp|"
     r"lateral ventricle|ventriculomegaly|"
     r"neuro(?:imaging|axis)|\bcns\b|meninge|\bdura\b|"
     r"(?<!femoral )(?<!humeral )(?<!radial )\bhead\b(?! of )", "Brain / cranium"),
    (r"\bspine\b|spinal|vertebr|cervical spine|lumbar|thoracic spine|sacr|"
     r"coccy|intervertebral|cauda equina", "Spine / spinal cord"),
    (r"\borbit|\beye\b|\beyes\b|ocular|retina|macula|choroid|optic nerve|"
     r"cornea|anterior segment|vitreous|lacrimal|fundus|conjunctiv|eyelid|"
     r"iris|lens|sclera|uvea|ophthalm", "Orbit / eye"),
    (r"temporal bone|\bear\b|mastoid|cochlea|internal auditory|petrous|tympan",
     "Temporal bone / ear"),
    # NOT bare `\bsinus\b`: "sinus rhythm", "coronary sinus" and "dural venous
    # sinus" are not paranasal sinuses, and the bare word put echocardiograms in
    # the nasopharynx.
    (r"paranasal|sinusitis|(maxillary|frontal|sphenoid|ethmoid) sinus|"
     r"maxillar|ethmoid|sphenoid|nasal cav|nasophar|\bnose\b|nasal",
     "Paranasal sinuses / nasopharynx"),
    (r"\bmandib|\bmaxill|\bdental\b|\bteeth\b|\btooth\b|jaw|temporomandibular|"
     r"periapical|alveolar|odontogenic|\boral\b|gingiv|palate|tongue|buccal",
     "Maxillofacial / dentition"),
    (r"\bneck\b|cervical (region|soft tissue)|thyroid|parathyroid|parotid|"
     r"salivary|submandibular|larynx|laryng|pharyn|carotid|trachea",
     "Neck / head-and-neck soft tissue"),
    (r"\bchest\b|thora(x|cic)(?! spine)|\blung|pulmonar|pleura|mediastin|"
     r"bronch|airway|\bhilar\b|diaphragm", "Chest / lungs"),
    # `echocardiograph` is here on purpose: `\bcardio` cannot match inside
    # "echocardiography" (no word boundary after "echo"), so without it a
    # transesophageal echo fell through to the GI rule via "esophag".
    (r"\bheart\b|cardiac|myocard|pericard|coronary|aortic valve|mitral|"
     r"tricuspid|atri(um|al)|ventricle of the heart|\bcardio|echocardiograph",
     "Heart"),
    (r"\baorta\b|aortic|\bartery\b|arterial|\bvein\b|venous|vascular|vessel|"
     r"pulmonary artery|iliac|femoral artery|popliteal|varic", "Blood vessels"),
    (r"\bliver\b|hepat|biliar|gallbladder|\bbile duct|cholang|portal", "Liver / biliary tract"),
    (r"pancrea", "Pancreas"),
    (r"\bspleen\b|splen", "Spleen"),
    (r"adrenal|suprarenal", "Adrenal glands"),
    (r"\bkidney|\brenal\b|nephro|ureter|urinary tract", "Kidney / urinary tract"),
    (r"\bbladder\b|urethra|prostat", "Bladder / prostate"),
    (r"\bstomach\b|gastric|duoden|\bbowel\b|intestin|jejun|ileum|ileal|"
     r"colon|colonic|rectum|rectal|\bcecum\b|cecal|appendix|appendice|"
     # (?<!trans): a TRANSesophageal echo is a study of the heart, not the
     # oesophagus, and "esophag" alone put every TEE in the GI tract.
     r"(?<!trans)(?<!transo)esophag|\banus\b|\banal\b|gastrointestinal|"
     r"\bgi tract\b|mesenter|omentum", "Gastrointestinal tract"),
    (r"\babdom|peritone|retroperitone|\bflank\b", "Abdomen (general)"),
    (r"\bpelvi|uter|ovar|adnex|cervix|cervical (canal|os)|vagina|vulva|"
     r"endometri|fallopian|\bfetus\b|fetal|placenta|obstetric", "Pelvis / female reproductive"),
    (r"testis|testicul|scrotal|scrotum|penis|penile|epididym|spermatic",
     "Male reproductive"),
    (r"\bbreast|\bnipple|axilla", "Breast / axilla"),
    (r"bone marrow", "Bone marrow"),
    (r"lymph node|lymphaden|lymphatic|nodal", "Lymph nodes"),
    (r"\bskin\b|cutaneous|dermal|dermis|epiderm|subcutaneous|\bscalp\b|\bnail\b|"
     r"\bhair\b", "Skin / soft tissue"),
    (r"\bmuscle|muscular|myopath", "Skeletal muscle"),
    (r"\bjoint|\bknee\b|\bhip\b|\bshoulder|\belbow\b|\bwrist\b|\bankle\b|"
     r"arthro|sacroiliac|\bfoot\b|\bhand\b|\bfinger|\btoe\b|carpal|tarsal|"
     r"\bdigit\b|phalan", "Joints / extremities"),
    (r"\bbone\b|osseous|skelet|\bfemur\b|\btibia\b|\bhumerus\b|\bfibula\b|"
     r"\bradius\b|\bulna\b|\bpelvic bone|\brib\b|\bclavicle\b|\bsternum\b|"
     r"\bcalvari|periost", "Bone / skeleton"),
    (r"\bblood\b|peripheral smear|serum|plasma|leukocyt|lymphocyt|erythrocyt|"
     r"platelet|haematolog|hematolog", "Blood / haematologic"),
    (r"whole body|total body|systemic|full body|generalised|generalized", "Whole body"),
])

# Regions grouped the way a report would group them, for the family score.
ANATOMY_FAMILY = {
    "Brain / cranium": "neuro",
    "Spine / spinal cord": "neuro",
    "Orbit / eye": "head_neck",
    "Temporal bone / ear": "head_neck",
    "Paranasal sinuses / nasopharynx": "head_neck",
    "Maxillofacial / dentition": "head_neck",
    "Neck / head-and-neck soft tissue": "head_neck",
    "Chest / lungs": "thorax",
    "Heart": "thorax",
    "Blood vessels": "vascular",
    "Liver / biliary tract": "abdomen",
    "Pancreas": "abdomen",
    "Spleen": "abdomen",
    "Kidney / urinary tract": "abdomen",
    "Gastrointestinal tract": "abdomen",
    "Abdomen (general)": "abdomen",
    "Adrenal glands": "abdomen",
    "Bladder / prostate": "pelvis",
    "Pelvis / female reproductive": "pelvis",
    "Male reproductive": "pelvis",
    "Breast / axilla": "breast",
    "Bone marrow": "haem_lymph",
    "Lymph nodes": "haem_lymph",
    "Blood / haematologic": "haem_lymph",
    "Skin / soft tissue": "skin",
    "Skeletal muscle": "musculoskeletal",
    "Joints / extremities": "musculoskeletal",
    "Bone / skeleton": "musculoskeletal",
    "Whole body": "whole_body",
}


# Modalities that can only ever look at one organ. The text-derived region is
# overridden for these, because the findings sentence often names a structure
# rather than the organ: "vascular leakage in the temporal periphery" on a
# fluorescein angiogram derived `Blood vessels`, and an FA can only be of an eye.
# Deliberately short -- only where the technique itself fixes the organ.
MODALITY_SITE_PRIOR = {
    "fundus_photography": "Orbit / eye",
    "fluorescein_angiography": "Orbit / eye",
    "oct": "Orbit / eye",
    "visual_field": "Orbit / eye",
    "mammography": "Breast / axilla",
    "echocardiography": "Heart",
    "ecg": "Heart",
    "eeg": "Brain / cranium",
}


def canon_site(*texts: str | None) -> str | None:
    """Free text (gold `test_name`/`findings`, or the model's site) -> region class."""
    return _first(ANATOMY, *[_flat(t) for t in texts])


def gold_site(modality: str | None, *texts: str | None) -> str | None:
    """The answer key's region: the modality prior where one exists, else the text."""
    if modality in MODALITY_SITE_PRIOR:
        return MODALITY_SITE_PRIOR[modality]
    return canon_site(*texts)


def site_family(canon: str | None) -> str | None:
    return ANATOMY_FAMILY.get(canon or "")


# ---------------------------------------------------------------------------
# 3. laterality
# ---------------------------------------------------------------------------

LAT_TOKEN = re.compile(r"\b(bilateral|both|left|right)\b", re.I)

# Left/right that is anatomical nomenclature or a region name, not a side of the
# patient. Stripped BEFORE looking for laterality.
NOT_LATERALITY = re.compile(
    r"\b(left|right)[\s-]*(ventricul\w*|ventricle|ventricles|atri\w*|"
    r"bundle|axis|coronary|main coronary|main stem|circumflex|"
    r"colon|colic|hemicolectomy|hemicolon|"
    r"upper quadrant|lower quadrant|iliac fossa|"
    r"hepatic (lobe|duct)|lobe of the liver|"
    r"heart (border|failure|catheter\w*)|"
    r"shift|to[\s-]left|to[\s-]right|"
    r"portal vein|bundle branch)\b"
    r"|\b(left|right)[\s-]*(sided )?(heart|ventricular)\b"
    r"|\bright[\s-]*to[\s-]*left\b|\bleft[\s-]*to[\s-]*right\b"
    r"|\bleft shift\b|\bshift to the (left|right)\b",
    re.I)

# A side is only meaningful for a structure the body has two of (or a paired
# region). Without this, "left lobe of the thyroid" style phrasing and stray
# directional words in a findings sentence would both become answer-key sides.
PAIRED_STRUCTURE = re.compile(
    r"\b(kidney|kidneys|renal|lung|lungs|pulmonar\w*|pleura\w*|hemithora\w*|"
    r"breast|nipple|eye|eyes|ocular|orbit\w*|retina\w*|macula\w*|fundus|"
    r"choroid\w*|optic (nerve|disc|disk)|cornea\w*|conjunctiv\w*|eyelid|"
    r"ear|ears|mastoid|temporal bone|cochlea\w*|tympan\w*|"
    r"ovar\w*|adnexa\w*|fallopian|testis|testes|testicul\w*|scrot\w*|epididym\w*|"
    r"adrenal|ureter|hemisphere|thalam\w*|cerebell\w*|"
    r"frontal lobe|temporal lobe|parietal lobe|occipital lobe|"
    r"knee|hip|shoulder|elbow|wrist|ankle|foot|feet|hand|arm|forearm|leg|"
    r"thigh|calf|shin|femur|femoral|tibia\w*|fibula\w*|humerus|humeral|"
    r"radius|ulna|clavicle|scapula\w*|rib|ribs|hallux|thumb|finger|toe|digit|"
    r"phalan\w*|carpal|tarsal|metacarpal|metatarsal|patella\w*|"
    r"maxillar\w*|maxilla|mandib\w*|parotid|submandibular|tonsil\w*|"
    r"axilla\w*|groin|inguinal|flank|buttock|cheek|"
    r"nasal (cavity|passage)|nostril|paranasal|ethmoid|sphenoid|"
    r"frontal sinus|maxillary sinus|lacrimal|vocal (cord|fold)|"
    r"carotid|subclavian|jugular|iliac|popliteal|brachial|radial artery|"
    r"neck (mass|swelling)|cervical (lymph|node)|"
    r"lymph node|inguinal node|axillary node|"
    r"labi\w*|hemifac\w*|hemibod\w*|side of the (face|body|neck|chest|abdomen)|"
    r"upper (limb|extremity)|lower (limb|extremity)|limb|extremit\w*|"
    r"salivary gland|thyroid lobe|lobe of the thyroid|"
    r"palm|sole|heel|nail|wrist|shoulder girdle)s?\b",
    re.I)   # trailing `s?`: "both hands" / "both kidneys" must match too


# How close a paired structure has to sit to the side word. Wide enough for
# "the mass in the outer right breast quadrants", narrow enough that a side word
# in one clause plus a paired organ two sentences later is not treated as one
# statement.
LAT_WINDOW = 60

# "both" is laterality only in "both <paired plural>". In "both brothers had renal
# cancer" it is not a side, and a plain proximity test to a paired-organ word
# accepts it -- which put a pedigree figure in the bilateral stratum until this
# was tightened. At most one word may sit between ("both lower limbs", "both the
# eyes").
PAIRED_PLURAL = re.compile(
    r"\bboth\s+(?:\w+\s+)?(eyes|kidneys|lungs|ears|breasts|nipples|hands|feet|"
    r"knees|hips|shoulders|elbows|wrists|ankles|arms|forearms|legs|thighs|"
    r"limbs|extremities|hemispheres|lobes|sides|ovaries|testes|testicles|"
    r"adrenals|adrenal glands|ureters|tonsils|parotids|maxillae|nostrils|"
    r"orbits|retinas|maculae|corneas|eyelids|optic nerves|"
    r"lower limbs|upper limbs|lower extremities|upper extremities|"
    r"salivary glands|femora|tibiae|humeri|clavicles|ribs|"
    r"lung fields|pleural spaces|renal (units|arteries)|"
    r"cerebral hemispheres|frontal lobes|temporal lobes|"
    r"parietal lobes|occipital lobes)\b", re.I)


def _sides_near_paired(text: str) -> set[str]:
    """Side words that actually have a paired structure within LAT_WINDOW chars.

    Proximity is the difference between "the right kidney" and "renal failure ...
    the patient's right hand dominance": both contain `right` and a paired-organ
    word, and only one of them states the laterality of the study.
    """
    out: set[str] = set()
    for m in LAT_TOKEN.finditer(text):
        lo = max(0, m.start() - LAT_WINDOW)
        window = text[lo:m.end() + LAT_WINDOW]
        tok = m.group(0).lower()
        if tok in ("bilateral", "both"):
            if tok == "both" and not PAIRED_PLURAL.match(text[m.start():]):
                continue
            if PAIRED_STRUCTURE.search(window):
                out.add("bilateral")
        elif PAIRED_STRUCTURE.search(window):
            out.add(tok)
    return out


def extract_laterality(test_name: str | None, findings: str | None) -> tuple[str, str]:
    """-> (laterality, source).

    laterality is one of: left, right, bilateral, not_stated, ambiguous.
    `ambiguous` means the text names both sides without saying bilateral -- those
    rows are DROPPED from the sample rather than scored, because there is no single
    right answer to grade against.

    `test_name` is preferred over `findings`: it names the structure the study was
    OF, which is the laterality a report header carries.
    """
    for label, text in (("test_name", test_name), ("findings", findings)):
        if not text:
            continue
        clean = NOT_LATERALITY.sub(" ", text)
        toks = _sides_near_paired(clean)
        if not toks:
            continue
        if "bilateral" in toks:
            return "bilateral", label
        if toks == {"left"}:
            return "left", label
        if toks == {"right"}:
            return "right", label
        return "ambiguous", label
    return "not_stated", "none"


# ---------------------------------------------------------------------------
# 4. what each modality family can be asked
# ---------------------------------------------------------------------------

# An answer key is only fair if the answer is IN THE IMAGE. Two axes are not
# always recoverable from the pixels, whatever the source text says:
#
# * A photomicrograph of the right ovary looks exactly like one of the left. So
#   does an electropherogram, a pedigree, an ECG trace. Laterality is only
#   gradeable where anatomic context is visible.
# * A gel, a karyotype and a pedigree have no anatomic site at all -- the source
#   text names the organ the sample came from, which the image does not show.
#
# Rows outside these sets stay in the sample (they are legitimate images and the
# modality axis is fair) but are excluded from that axis's accuracy, and the
# laterality-unrecoverable ones are scored on a different question: does the model
# correctly decline to name a side.
LATERALITY_RECOVERABLE = frozenset({
    "cross_sectional_radiology", "projection_radiology", "ultrasound",
    "nuclear_medicine", "endoscopy", "gross_photography", "ophthalmic_imaging",
})
SITE_RECOVERABLE = frozenset({
    "cross_sectional_radiology", "projection_radiology", "ultrasound",
    "nuclear_medicine", "endoscopy", "gross_photography", "ophthalmic_imaging",
    "microscopy_pathology",
})


# What the model is allowed to answer, and how each answer folds into the
# four-way ground-truth space. `not_applicable` and `indeterminate` are kept
# distinct in the raw output and only merged for scoring.
MODEL_LATERALITY = ("left", "right", "bilateral", "midline_or_not_applicable",
                    "indeterminate")


def canon_model_laterality(value: str | None) -> str:
    """Model's laterality answer -> the ground-truth vocabulary."""
    v = (value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if v.startswith("left") or v == "l":
        return "left"
    if v.startswith("right") or v == "r":
        return "right"
    if v.startswith("bilat") or v in ("both", "both_sides"):
        return "bilateral"
    if not v:
        return "no_answer"
    # midline / not applicable / indeterminate / unknown / not stated all mean
    # "I am not claiming a side".
    return "no_side_claimed"


__all__ = [
    "canon_modality", "modality_family", "MODALITY_FAMILY",
    "canon_site", "site_family", "ANATOMY_FAMILY",
    "gold_site", "MODALITY_SITE_PRIOR",
    "extract_laterality", "canon_model_laterality", "MODEL_LATERALITY",
    "LATERALITY_RECOVERABLE", "SITE_RECOVERABLE",
]
