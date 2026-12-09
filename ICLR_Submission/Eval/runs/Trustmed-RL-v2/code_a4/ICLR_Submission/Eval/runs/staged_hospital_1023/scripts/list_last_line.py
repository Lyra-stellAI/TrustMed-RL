"""The records no listed order returns: the list, record by record and name by name — offline, no episode run.

Each adapted profile is parsed exactly as an episode parses it at order level "hospital". A record is listed here
when every order that returns it is the last line of a category ("Other test in this category"), with

  * what the catalogue's rule module reads its name as: nothing, or an order the hospital list does not carry;
  * a KIND, by the words of its name (KINDS below: keyword rules, not a clinical review);
  * the listed order that would be the same test, where there is one the linker did not connect: by the culture
    rule (CULTURES: "<specimen> culture" is ordered as the bacterial / fungal / mycobacterial culture of the list)
    or from FITS, a table checked by hand name by name. Both are a reading of mine, not a rule of the list.

    python list_last_line.py   -> ../data/last_line_records.csv (one row per record)
                                  ../data/last_line_names.csv   (one row per distinct name, most frequent first)
"""
import collections
import csv
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / "code"
DATA = HERE.parent / "data"
PROFILES = DATA / "staged_profiles.jsonl"
IMAGES = HERE.parents[3] / "Image"
sys.stdout.reconfigure(encoding="utf-8")
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import hospital_catalog as H    # noqa: E402
import sp_consult as S          # noqa: E402
import staged_consult as G      # noqa: E402

G.install(later_hint=True, order_level="hospital")
catalog = H.load()
linker = H.Linker(H.read_list(H.DEFAULT_LIST), H.V4Rules())
cfg = S.Config(profiles=PROFILES, out=Path(tempfile.mkdtemp(prefix="list_")), prompt_version=3, prompt_contract=3,
               menu_version=2, allow_defer=True, post_baseline=True, rule_violation="noop", refusal_text="terse",
               max_asks=10, max_workup_turns=20, max_searches=3, min_asks=0, min_workup_actions=0, corrupt_rate=0.0,
               panel_assets=IMAGES / "panel_assets.parquet", panel_assets_dir=IMAGES, panel_policy="crops_only")
TEST_L1 = {l1 for l1, _, _ in S.TEST_SECTIONS.values()}
LISTED = {f"{pair.split('/', 1)[1]}: {test}" for pair in catalog.pairs for test in catalog.tests(pair)}

# ---- the kind of a name, by its words ---------------------------------------------------------------------------
GENERIC = set("""routine basic initial general baseline extensive further additional other preoperative admission
    standard comprehensive complete laboratory lab labs blood serum serologic serological biochemical biochemistry
    chemistry chemistries hematologic hematological haematological hematology metabolic tests test testing
    investigations investigation workup work up studies study evaluation parameters findings results analysis analyses
    screen screening panel profile examination examinations and of the on at clinical diagnostic repeat follow serial
    postoperative extended full markers data values indices admission emergency department outpatient unspecified
    specified not including systemic pretreatment staging referral organ function etiologic discharge urine
    haematologic serologies serology microbiological microbiologic microbial broad for""".split())
KINDS = {
    "Laboratory": [
        ("culture / susceptibility", r"cultur|susceptib|antibiogram|sensitivit|minimum inhibitory|\bmic\b"),
        ("gene or molecular test", r"sequenc|variant|mutation|\bgenes?\b|genetic|genotyp|\bpcr\b|\bfish\b|karyotyp|mlpa|"
                                   r"methylation|rearrangement|exome|genom|microarray|western|immunoblot|expression|"
                                   r"transcript|haplotyp|segregation|linkage|\b[cm]?dna\b|\bm?rna\b|molecular|"
                                   r"hybridi[sz]ation|clonality|deletion|duplication|repeat expansion|\bsnp\b|"
                                   r"cytogenetic|chromosom|southern blot|in silico"),
        ("a group of tests under one name (panel, serology, work-up, screen)",
         r"\bpanel\b|\bprofile\b|work-?up|\bscreen(ing|s)?\b|\bevaluation\b|\bstudies\b|\binvestigations?\b|"
         r"\bmarkers?\b|function tests?|\bserolog"),
        ("stimulation / suppression test", r"suppression test|stimulation test|loading test|tolerance test|synacthen|"
                                           r"provocation|challenge|deprivation"),
    ],
    "Imaging": [
        ("photograph or bedside eye / skin examination, not an imaging order",
         r"photograph|photo\b|slit[- ]lamp|pedigree|dermoscop|dermatoscop|capillaroscop|gonioscop|ophthalmoscop|"
         r"biomicroscop|funduscop|fundus exam|inspection|appearance"),
        ("no machine named", None),                     # see _no_machine
    ],
    "Physiologic": [
        ("visual acuity", r"visual acuity|snellen|\bbcva\b|best[- ]corrected"),
        ("rating scale or score", r"scale|score|\bindex\b|mini-mental|\bmoca\b|updrs|rating|questionnaire|inventory|"
                                  r"neuropsycholog|cognitive|\biq\b"),
        ("bedside monitoring or measured pressure", r"monitor|pressure|oximetr|capnograph|end-tidal|oxygen|ventilat|"
                                                    r"hemodynamic|haemodynamic|pao|fio|saturation|heart rate"),
        ("other eye function test", r"refraction|colou?r vision|pupil|ocular|eye|visual|vision|tear|cornea|strabism|"
                                    r"duction|diplopia|stereo|accommodat|keratometr|pachymetr|axial length|biometr"),
        ("vestibular or hearing test", r"vestibul|nystagm|head[- ]impulse|vemp|stapedi|acoustic|audio|hearing|caloric"),
    ],
    "Pathology": [
        ("smear or direct microscopy", r"microscop|smear|india ink|\bkoh\b|wet mount|tzanck|direct exam|scraping"),
        ("in situ hybridisation or other molecular pathology", r"in situ|\bfish\b|\beber\b|molecular|\bpcr\b|sequenc|"
                                                               r"clonality|rearrangement"),
        ("flow cytometry", r"flow cytom|immunophenotyp"),
        ("autopsy or gross examination", r"autopsy|gross|post-?mortem|necropsy|macroscopic"),
    ],
}
MACHINE = re.compile(r"\bct\b|comput|\bmr[ia]?\b|magnetic|ultraso|sonograph|radiograph|x-?ray|\bpet\b|scintigra|spect\b|"
                     r"angiogra|fluorosc|echocardio|doppler|tomograph|mammogra|densitom|\bscan|gram\b|graphy\b|scopy\b|"
                     r"\boct\b|microscop|catheteri[sz]ation|venogra|urogra|radiolog", re.I)


def _vague(name: str) -> bool:
    words = re.findall(r"[a-z]+", name.lower())
    return bool(words) and (all(w in GENERIC for w in words) or "unspecified" in words)


def kind_of(section: str, name: str) -> str:
    if section == "Laboratory" and _vague(name):
        return "Laboratory: names no particular test"
    for kind, pattern in KINDS[section]:
        if pattern is None:
            if not MACHINE.search(name):
                return f"{section}: {kind}"
        elif re.search(pattern, name, re.I):
            return f"{section}: {kind}"
    return f"{section}: another particular test"


# ---- a listed order that is the same test, not connected by the linker -----------------------------------------
NOT_A_PATIENT_CULTURE = re.compile(r"viral|virus|parasit|acanthamoeba|amoeb|leishman|cell culture|fibroblast|lymphocyte|"
                                   r"environment|staff|solution|medium|moisturi[sz]er|donor|isolate|colony|subculture|"
                                   r"susceptib|antibiogram|sensitivit", re.I)
CULTURES = [(r"fung|mycolog|mould|\bmold|yeast|candida|aspergill|dermatophyt", "Mycology: Fungal culture"),
            (r"mycobacter|acid[- ]fast|\bafb\b|tubercul", "Mycobacteriology: Mycobacterial culture"),
            (r"\bblood\b", "Bacteriology: Blood culture"),
            (r"\burine\b|urinary", "Bacteriology: Urine culture"),
            (r"\bcsf\b|cerebrospinal", "Bacteriology: CSF culture"),
            (r"sputum|bronch|trache|respirat|throat|airway", "Bacteriology: Respiratory / sputum culture"),
            (r"", "Bacteriology: Bacterial culture")]
FITS = {            # record name (lower case) -> the listed order that is the same test; each pair read by hand
    "quantiferon-tb gold": "Mycobacteriology: Interferon-gamma release assay",
    "quantiferon gold": "Mycobacteriology: Interferon-gamma release assay",
    "serum free light-chain assay": "Immunoglobulins and protein studies: Free light chains",
    "serum free light chain assay": "Immunoglobulins and protein studies: Free light chains",
    "pretreatment free light chain panel": "Immunoglobulins and protein studies: Free light chains",
    "24-hour urinary free cortisol": "Endocrinology: Cortisol — Urine",
    "urinary free cortisol": "Endocrinology: Cortisol — Urine",
    "midnight cortisol": "Endocrinology: Cortisol",
    "oligoclonal immunoglobulin bands": "CSF and other body fluids: Oligoclonal band testing",
    "corneal specular microscopy": "Ophthalmic imaging: Specular microscopy — Cornea",
    "right heart swan-ganz catheterization": "Invasive hemodynamics: Right-heart catheterization",
    "complete urinalysis": "Urine studies: Urinalysis",
    "urinalysis with microscopy": "Urine studies: Urinalysis",
    "urine sediment microscopy": "Urine studies: Urine microscopy",
    "routine urine microscopy": "Urine studies: Urine microscopy",
    "abo and rh blood typing": "Transfusion testing: ABO/Rh blood typing",
    "lupus anticoagulant activity": "Coagulation: Lupus anticoagulant testing",
    "mantoux tuberculin skin test": "Mycobacteriology: Tuberculin skin test",
    "tuberculin purified protein derivative (ppd) skin test": "Mycobacteriology: Tuberculin skin test",
    "prothrombin time / inr": "Coagulation: Prothrombin time",
    "semen analysis for sperm banking": "Reproductive laboratory studies: Semen analysis",
    "spot urine albumin-to-creatinine ratio": "Urine studies: Urine albumin/creatinine ratio",
    "trio whole-exome sequencing": "Molecular genetics: Whole-exome sequencing",
    "intraoperative intact parathyroid hormone assay": "Endocrinology: Intact parathyroid hormone",
    "quantitative urinary organic acids by gas chromatography–mass spectrometry":
        "Biochemical genetics: Urine organic-acid analysis",
    "serum c-antineutrophil cytoplasmic antibody": "Immunology and autoantibodies: Antineutrophil cytoplasmic antibody testing",
    "fibrinogen/fibrin degradation products": "Coagulation: Fibrin degradation products",
    "anti-citrullinated protein antibodies": "Immunology and autoantibodies: Anti-cyclic citrullinated peptide antibody",
    "antinuclear antibody (ana) profile": "Immunology and autoantibodies: Antinuclear antibody testing",
    "pericardial fluid adenosine deaminase": "Enzymes and metabolic chemistry: Adenosine deaminase",
    "peritoneal pus gram stain": "Bacteriology: Gram stain",
    "gram stain of positive blood culture": "Bacteriology: Gram stain",
    "liver enzyme testing": "Liver and protein chemistry: Hepatic function panel",
    "myelography": "Fluoroscopy: Fluoroscopic examination — Myelography",
    "aortography": "Fluoroscopy: Fluoroscopic examination — Aortography",
    "bone mineral density measurement": "Bone densitometry: DXA bone densitometry — Bone / skeleton",
    "hepatobiliary iminodiacetic acid (hida) scan": "Nuclear medicine: Scintigraphy — Hepatobiliary / HIDA",
    "99m tc dtpa renogram": "Nuclear medicine: Scintigraphy — Kidneys / DTPA",
    "99mtc tetrofosmin parathyroid scan": "Nuclear medicine: Scintigraphy — Parathyroid",
    "fundus examination with photography": "Ophthalmic imaging: Fundus photography — Eye",
    "gastroendoscopy": "Gastrointestinal endoscopy: Upper gastrointestinal endoscopy",
    "color vision testing": "Ophthalmic function: Ishihara color-vision test",
    "sensory evoked potentials": "Neurophysiology: Somatosensory evoked potentials",
    # --- laboratory, second reading ---
    "adrenocorticotrophic hormone": "Endocrinology: Adrenocorticotropic hormone",
    "carbohydrate antigen 125": "Tumor markers: Cancer antigen 125",
    "antistreptolysin o titre": "Bacteriology: Antistreptolysin O antibody",
    "hepatic panel": "Liver and protein chemistry: Hepatic function panel",
    "liver enzyme tests": "Liver and protein chemistry: Hepatic function panel",
    "liver biochemistry panel": "Liver and protein chemistry: Hepatic function panel",
    "liver chemistry panel": "Liver and protein chemistry: Hepatic function panel",
    "electrolyte testing": "Electrolytes and minerals: Electrolyte panel",
    "serum electrolyte monitoring": "Electrolytes and minerals: Electrolyte panel",
    "serum electrolyte reassessment": "Electrolytes and minerals: Electrolyte panel",
    "mantoux skin test": "Mycobacteriology: Tuberculin skin test",
    "absolute cd4 count": "Flow cytometry and immunophenotyping: CD4 lymphocyte count",
    "cd4 and cd8 levels": "Flow cytometry and immunophenotyping: Lymphocyte subsets: CD4/CD8",
    "cd4+/cd8+ t-lymphocyte ratio": "Flow cytometry and immunophenotyping: Lymphocyte subsets: CD4/CD8",
    "lymphocyte subset analysis": "Flow cytometry and immunophenotyping: Lymphocyte subsets: CD4/CD8",
    "t-cell subset analysis": "Flow cytometry and immunophenotyping: Lymphocyte subsets: CD4/CD8",
    "t-cell subset ratio": "Flow cytometry and immunophenotyping: Lymphocyte subsets: CD4/CD8",
    "anticardiolipin igg": "Immunology and autoantibodies: Anticardiolipin antibody",
    "anticardiolipin igg and igm": "Immunology and autoantibodies: Anticardiolipin antibody",
    "antiphospholipid antibody panel": "Immunology and autoantibodies: Anticardiolipin antibody",
    "tb interferon-gamma assay": "Mycobacteriology: Interferon-gamma release assay",
    "mycobacterium tuberculosis elispot": "Mycobacteriology: Interferon-gamma release assay",
    "sputum afb testing": "Mycobacteriology: Acid-fast bacillus smear",
    "sputum testing for acid-fast bacilli": "Mycobacteriology: Acid-fast bacillus smear",
    "acid-fast bacterial stain": "Mycobacteriology: Acid-fast bacillus smear",
    "wound swab acid-fast bacillus examination": "Mycobacteriology: Acid-fast bacillus smear",
    "bronchial specimen microscopy for mycobacteria": "Mycobacteriology: Acid-fast bacillus smear",
    "gram-stained smear": "Bacteriology: Gram stain",
    "quantitative immunoglobulins": "Immunoglobulins and protein studies: Quantitative immunoglobulin panel",
    "serum beta2-microglobulin": "Tumor markers: Beta-2 microglobulin",
    "total creatine phosphokinase": "Cardiac and muscle markers: Creatine kinase, total",
    "pro-bnp measurement": "Cardiac and muscle markers: NT-proBNP",
    "total blood count": "Hematology: Complete blood count without differential",
    "total hemogram": "Hematology: Complete blood count without differential",
    "peripheral blood count": "Hematology: Complete blood count without differential",
    "peripheral blood counts": "Hematology: Complete blood count without differential",
    "serum and urine immunofixation": "Immunoglobulins and protein studies: Immunofixation electrophoresis",
    "serum and urine protein electrophoresis": "Immunoglobulins and protein studies: Serum protein electrophoresis",
    "serum monoclonal protein testing": "Immunoglobulins and protein studies: Serum protein electrophoresis",
    "monoclonal protein quantification": "Immunoglobulins and protein studies: Serum protein electrophoresis",
    "kappa and lambda light chain measurements": "Immunoglobulins and protein studies: Free light chains",
    "hiv enzyme immunoassay": "Virology: HIV antibody testing",
    "hiv-1 and hiv-2 elisa": "Virology: HIV antibody testing",
    "hiv-1/2 enzyme immunoassay": "Virology: HIV antibody testing",
    "borrelia burgdorferi igm and igg serology": "Bacteriology: Borrelia burgdorferi IgG/IgM antibody testing",
    "mycoplasma serology": "Bacteriology: Mycoplasma pneumoniae antibody testing",
    "mycoplasma antibody titres": "Bacteriology: Mycoplasma pneumoniae antibody testing",
    "anti-mycoplasma antibody titer": "Bacteriology: Mycoplasma pneumoniae antibody testing",
    "stool parasite examination": "Parasitology: Stool ova and parasite examination",
    "stool examination for parasite eggs": "Parasitology: Stool ova and parasite examination",
    "stool smear for parasites": "Parasitology: Stool ova and parasite examination",
    "stool studies for parasitic infection": "Parasitology: Stool ova and parasite examination",
    "stool microscopy": "Parasitology: Stool ova and parasite examination",
    "soluble cd25": "Immunology and autoantibodies: Soluble interleukin-2 receptor",
    "interleukin-2 receptor measurement": "Immunology and autoantibodies: Soluble interleukin-2 receptor",
    "repeat blood grouping, typing, and antibody screen": "Transfusion testing: ABO/Rh blood typing",
    "infant blood type and direct antibody test": "Transfusion testing: ABO/Rh blood typing",
    "vwf antigen and activity ratio": "Coagulation: von Willebrand factor antigen",
    "lupus-type inhibitor testing": "Coagulation: Lupus anticoagulant testing",
    "g and gm tests": "Mycology: Beta-D-glucan",
    "mpo-anca": "Immunology and autoantibodies: Myeloperoxidase antibody",
    "pr3-anca and mpo-anca": "Immunology and autoantibodies: Proteinase 3 antibody",
    "c-anca and proteinase 3 antibody testing": "Immunology and autoantibodies: Proteinase 3 antibody",
    "anca serology": "Immunology and autoantibodies: Antineutrophil cytoplasmic antibody testing",
    "anca immunofluorescence": "Immunology and autoantibodies: Antineutrophil cytoplasmic antibody testing",
    "antinuclear and anti-dsdna antibody testing": "Immunology and autoantibodies: Antinuclear antibody testing",
    "thyroid antibody testing": "Immunology and autoantibodies: Thyroid peroxidase antibody",
    "thyroid autoantibody panel": "Immunology and autoantibodies: Thyroid peroxidase antibody",
    "complement c3 and c4 and antistreptolysin o titre": "Immunology and autoantibodies: Complement C3",
    "corrected reticulocyte count": "Hematology: Reticulocyte count",
    "tp53 mutation analysis": "Molecular genetics: TP53 sequencing",
    "vhl gene molecular testing": "Molecular genetics: VHL sequencing",
    "bone marrow cytogenetics": "Cytogenetics: Karyotype analysis",
    "bone marrow cytogenetic analysis": "Cytogenetics: Karyotype analysis",
    "bone marrow chromosomal analysis": "Cytogenetics: Karyotype analysis",
    "chromosomal analysis": "Cytogenetics: Karyotype analysis",
    "array comparative genomic hybridization": "Cytogenetics: Chromosomal microarray",
    "affymetrix genome-wide human snp array 6.0": "Cytogenetics: Chromosomal microarray",
    "sputum mycobacterial pcr": "Mycobacteriology: Mycobacterium tuberculosis nucleic-acid test — Sputum",
    "human herpesvirus type 8 pcr": "Virology: Human herpesvirus 8 DNA testing",
    # --- imaging and procedures ---
    "endoscopic retrograde cholangiography": "Gastrointestinal endoscopy: Endoscopic retrograde cholangiopancreatography",
    "laryngeal videostroboscopy": "Airway endoscopy: Laryngoscopy",
    "complete ileocolonoscopy": "Gastrointestinal endoscopy: Colonoscopy",
    "gastrofibroscopy": "Gastrointestinal endoscopy: Upper gastrointestinal endoscopy",
    "rectosigmoidoscopy": "Gastrointestinal endoscopy: Sigmoidoscopy",
    "flexible nasopharyngoscopy": "Airway endoscopy: Nasal endoscopy",
    "nasofibroscopy": "Airway endoscopy: Nasal endoscopy",
    "nasopharyngoscopy": "Airway endoscopy: Nasal endoscopy",
    "mibg scan": "Nuclear medicine: Scintigraphy — Adrenal glands / MIBG",
    "mibg nuclear scan": "Nuclear medicine: Scintigraphy — Adrenal glands / MIBG",
    "gallium scan": "Nuclear medicine: Scintigraphy — Whole body",
    "gallium-67 scan": "Nuclear medicine: Scintigraphy — Whole body",
    "indium-labeled white blood cell scan": "Nuclear medicine: Scintigraphy — Whole body",
    "iodine-123 thyroid scan": "Nuclear medicine: Scintigraphy — Thyroid",
    "tc-99m pertechnetate thyroid scan": "Nuclear medicine: Scintigraphy — Thyroid",
    "technetium-99m thyroid scan": "Nuclear medicine: Scintigraphy — Thyroid",
    "thyroid scan": "Nuclear medicine: Scintigraphy — Thyroid",
    "parathyroid scan": "Nuclear medicine: Scintigraphy — Parathyroid",
    "sestamibi parathyroid scan": "Nuclear medicine: Scintigraphy — Parathyroid",
    "tc-99m mag3 renal scan": "Nuclear medicine: Scintigraphy — Kidneys / MAG3",
    "ventilation-perfusion scan": "Nuclear medicine: Scintigraphy — Lung / Ventilation-perfusion",
    "ventilation/perfusion lung scan": "Nuclear medicine: Scintigraphy — Lung / Ventilation-perfusion",
    "quantitative lung perfusion scan": "Nuclear medicine: Scintigraphy — Lung / Perfusion",
    "whole-body bone ect scan": "Nuclear medicine: SPECT — Bone / Skeleton",
    "gastric emptying study": "Nuclear medicine: Scintigraphy — Stomach / Gastric emptying",
    "technetium sestamibi (99mtc-mibi) static myocardial perfusion imaging":
        "Nuclear medicine: Scintigraphy — Heart / Myocardial perfusion",
    "left ventriculography": "Fluoroscopy: Fluoroscopic examination — Cardiac catheterization",
    "left ventriculogram": "Fluoroscopy: Fluoroscopic examination — Cardiac catheterization",
    "lymphangiography": "Fluoroscopy: Fluoroscopic examination — Lymphangiography",
    "intravenous urogram": "Fluoroscopy: Fluoroscopic examination — Urinary tract",
    "retrograde pyelogram": "Fluoroscopy: Fluoroscopic examination — Urinary tract",
    "right retrograde pyelography": "Fluoroscopy: Fluoroscopic examination — Urinary tract",
    "antegrade pyelography": "Fluoroscopy: Fluoroscopic examination — Urinary tract",
    "voiding cystoureterography": "Fluoroscopy: Voiding cystourethrography",
    "videofluoroscopic swallowing study": "Fluoroscopy: Barium swallow",
    "video swallow study": "Fluoroscopy: Barium swallow",
    "limited gastrografin swallow": "Fluoroscopy: Fluoroscopic examination — Esophagus",
    "direct transfemoral venography": "Fluoroscopy: Fluoroscopic examination — Venography",
    "right upper-extremity venogram": "Fluoroscopy: Fluoroscopic examination — Venography",
    "orthopantogram": "Dental and maxillofacial imaging: Panoramic dental radiography — Jaws / Dentition",
    # --- physiologic ---
    "electroneuromyography": "Neurophysiology: Electromyography with nerve-conduction studies",
    "sensory and motor nerve studies": "Neurophysiology: Nerve-conduction study",
    "cardiac rhythm assessment": "Cardiac rhythm testing: Cardiac rhythm monitoring",
    "cardiac rhythm recording during resuscitation": "Cardiac rhythm testing: Cardiac rhythm monitoring",
    "peri-ictal oxygen saturation monitoring": "Bedside physiologic monitoring: Pulse oximetry",
    "ice-water caloric irrigation": "Vestibular testing: Vestibular caloric test",
    # --- pathology ---
    "peripheral blood film examination": "Hematology: Peripheral blood smear review",
    "peripheral blood morphologic examination": "Hematology: Peripheral blood smear review",
    "peripheral blood cell examination": "Hematology: Peripheral blood smear review",
    "peripheral blood lymphoid cell morphology": "Hematology: Peripheral blood smear review",
    "bronchial washing examination": "Cytopathology: Cytopathologic examination — Lung",
    "bronchial washing examination for malignancy": "Cytopathology: Cytopathologic examination — Lung",
    "cerebrospinal fluid cell examination": "Cytopathology: Cytopathologic examination",
    "csf cytospin microscopy": "Cytopathology: Cytopathologic examination",
    "pericardial fluid cellular examination": "Cytopathology: Cytopathologic examination",
    "tzanck smear": "Cytopathology: Cytopathologic examination — Skin",
    "microscopic examination of hepatic resection specimen": "Surgical pathology: Histopathologic examination — Liver",
    "microscopic examination of resected splenic tissue": "Surgical pathology: Histopathologic examination — Spleen",
    "microscopic examination of the lung wedge specimen": "Surgical pathology: Histopathologic examination — Lung",
    "microscopic examination of adjacent lymph nodes": "Surgical pathology: Histopathologic examination — Lymph node",
    "microscopic examination of the ileocaecal resection and lead point":
        "Surgical pathology: Histopathologic examination — Small bowel / Colon / rectum",
    "adrenalectomy specimen examination": "Surgical pathology: Histopathologic examination — Adrenal glands",
    "parathyroidectomy specimen examination": "Surgical pathology: Histopathologic examination — Parathyroid",
    "right salpingo-oophorectomy specimen examination": "Surgical pathology: Histopathologic examination — Ovaries / adnexa",
    "left second metacarpal excision specimen examination": "Surgical pathology: Histopathologic examination — Hand",
}
for _target in [*FITS.values(), *(t for _, t in CULTURES)]:
    assert _target in LISTED, f"not on the list: {_target}"


def fits(section: str, name: str) -> tuple[str, str]:
    """(the listed order that is the same test, how it was found) — ("", "") when none is known."""
    low = name.lower()
    if low in FITS:
        return FITS[low], "read by hand"
    if section == "Laboratory" and re.search(r"cultur", low) and not NOT_A_PATIENT_CULTURE.search(low):
        return next(order for pattern, order in CULTURES if re.search(pattern, low)), "culture rule"
    return "", ""


seen: dict = {}
_file = G.file_by_order


def _keep(ep, kept, cat):                       # the (profile item, record) pairs an episode is built from
    seen["kept"] = list(kept)
    return _file(ep, kept, cat)


G.file_by_order = _keep


def squeeze(text: object, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


rows: list[dict] = []
total = 0
for row in G.load_profiles(PROFILES):
    ep = S.parse_profile(row, cfg)
    for item, r in seen["kept"]:
        if r.l1 not in TEST_L1:
            continue
        total += 1
        orders = ep.orders_of.get(r.rid, [])
        if not orders or not all(o.endswith(H.OTHER) for o in orders):
            continue
        name = H._clean(item.get("test_name"))
        link = linker.link(r.l1, item.get("test_name"), item.get("modality"), item.get("stain"), item.get("findings"))
        read = "; ".join(dict.fromkeys(c.name for c in link.concepts))
        categories = list(dict.fromkeys(o.split(H.ITEM_SEP, 1)[0].split("/", 1)[1] for o in orders))
        order, how = fits(r.l1, name)
        rows.append({
            "case": ep.pmcid, "section": r.l1, "record name": name,
            "test type in the profile": H._clean(item.get("test_type")),
            "when": H._clean(item.get("timeline")), "picture": "yes" if r.asset_path else "",
            "kind (by the words of the name)": kind_of(r.l1, name),
            "listed order that is the same test": order, "how that order was found": how,
            "why no listed order returns it": ("the name is read as an order the list does not carry" if read else
                                               "the name is not read as any order"),
            "read as": read,
            "categories whose last line returns it": len(categories),
            "those categories": "; ".join(categories) if len(categories) <= 6 else
                                "; ".join(categories[:6]) + f"; … ({len(categories)} in all)",
            "result": squeeze(item.get("findings"), 220)})
rows.sort(key=lambda x: (x["section"], x["record name"].lower(), x["case"]))
with (DATA / "last_line_records.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

CARRIED = ("section", "record name", "kind (by the words of the name)", "listed order that is the same test",
           "how that order was found", "why no listed order returns it", "read as", "test type in the profile",
           "categories whose last line returns it", "those categories")
names: dict = {}
for x in rows:
    key = (x["section"], x["record name"].lower())
    e = names.setdefault(key, {**{k: x[k] for k in CARRIED[:2]}, "records": 0, "cases": set(), "pictures": 0,
                               **{k: x[k] for k in CARRIED[2:]}})
    e["records"] += 1
    e["cases"].add(x["case"])
    e["pictures"] += bool(x["picture"])
listed = sorted(names.values(), key=lambda e: (-e["records"], e["section"], e["record name"].lower()))
for e in listed:
    e["cases"] = len(e["cases"])
with (DATA / "last_line_names.csv").open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(listed[0]))
    w.writeheader()
    w.writerows(listed)

print(f"test records {total}; returned only by a last line {len(rows)} ({len(rows) / total:.1%}); "
      f"distinct names {len(listed)}; cases {len({x['case'] for x in rows})}")
print("by section:", dict(collections.Counter(x["section"] for x in rows).most_common()))
print("by why:", dict(collections.Counter(x["why no listed order returns it"] for x in rows).most_common()))
print("by number of categories:", dict(sorted(collections.Counter(x["categories whose last line returns it"]
                                                                  for x in rows).items())))
print("pictures:", sum(1 for x in rows if x["picture"]))
print("names by how many records carry them:", dict(sorted(collections.Counter(
    "1" if e["records"] == 1 else "2-4" if e["records"] < 5 else "5-9" if e["records"] < 10 else "10+"
    for e in listed).items())))
print("\nby kind (records, names):")
by_kind = collections.Counter(x["kind (by the words of the name)"] for x in rows)
names_of = collections.Counter(e["kind (by the words of the name)"] for e in listed)
for kind, count in sorted(by_kind.items()):
    some = [e["record name"] for e in listed if e["kind (by the words of the name)"] == kind][:8]
    print(f"  {count:5d} {names_of[kind]:5d}  {kind}\n               e.g. " + " | ".join(some))
fit = [x for x in rows if x["listed order that is the same test"]]
print(f"\na listed order is the same test: {len(fit)} records, "
      f"{len({(x['section'], x['record name'].lower()) for x in fit})} names; by how found:",
      dict(collections.Counter(x["how that order was found"] for x in fit)))
print("  by order:", dict(collections.Counter(x["listed order that is the same test"] for x in fit).most_common(12)))
print("  by kind:", dict(collections.Counter(x["kind (by the words of the name)"] for x in fit).most_common()))
if "--names" in sys.argv:                       # every name of one kind, to read the rules against
    wanted = sys.argv[sys.argv.index("--names") + 1]
    for e in listed:
        if wanted.lower() in e["kind (by the words of the name)"].lower():
            print(f"  {e['records']:3d}  {e['record name']}  | {e['test type in the profile']}"
                  f"  | {e['listed order that is the same test']}")
