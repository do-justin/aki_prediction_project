"""Conservative VitalDB mappings for the two SIM-AKI surgical indicators.

Sim et al., doi:10.1111/joim.70130, defines major abdominal surgery by
intraperitoneal access and organ resection and cancer surgery by confirmed or
suspected malignancy as the operative indication. The VitalDB 1.0.0 clinical
dictionary identifies dx and opname as recorded EMR diagnosis and operation
name. The release does not establish when dx was assigned or provide a
separate pathology-time field. Use documented indications as a proxy.

The phrase rules below were reviewed against outcome-blinded vocabulary
counts. A null value means the recorded fields could not establish the
indicator. Broad operation types, approach alone, and unlisted procedures do
not supply positive or negative labels. Renal failure alone does not establish
a baseline dialysis treatment.
"""

from collections.abc import Mapping
from dataclasses import dataclass
import re
import unicodedata


PROCEDURE_MAPPING_VERSION = "vitaldb-sim-aki-procedures-v2"
PROCEDURE_FIELDS = ("dx", "opname", "optype", "approach", "department")
_WHIPPLE_OPERATIONS = (
    "pancreaticoduodenectomy", "pancreatoduodenectomy",
    "pylorus preserving pancreaticoduodenectomy", "whipple procedure",
)


@dataclass(frozen=True)
class Procedure:
    site: str
    major_abdominal: bool | None
    major_noncardiac: bool | None
    rationale: str


def normalize_procedure_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    text = unicodedata.normalize("NFKC", value).casefold()
    text = re.sub(r"[\W_]+", " ", text).strip()
    return "" if text in {"na", "n a", "nan", "none", "null", "unknown", "not available"} else text


def _procedure_dictionary() -> dict[str, Procedure]:
    # Site-specific review of named procedures. Group synonymous names so the
    # criteria for a group are visible together. Preserve source misspellings.
    abdominal_resections = {
        "colorectal": """
            abdominoperineal resection|anterior resection|cecectomy|colectomy|
            colorectal resection|extended hemicolectomy|hartmann procedure|
            hemicolectomy|ileocecectomy|low anterior resection|segmental resection of colon|
            subtotal colectomy|total colectomy|total proctocolectomy|transverse colectomy|
            ultralow anterior resection
        """,
        "stomach": """
            distal gastrectomy|gastric wedge resection|gastrectomy|
            partial gastrectomy|proximal gastrectomy|pylorus preserving gastrectomy|
            remnant total gastrectomy|subtotal gastrectomy|total gastrectomy|
            total gastrectomy with splenectomy|total gastrectomy and splenectomy
        """,
        "liver": """
            extended hemihepatectomy|hepatectomy|hemihepatectomy|hepatic hilar resection|
            liver sectionectomy|liver segmentectomy|liver transplantation
        """,
        "liver donor": "donor hepatectomy",
        "pancreas and bile duct": "|".join((
            "distal pancreatectomy", "pancreatectomy", "pancreatosplenectomy",
            "partial pancreatectomy", "spleen preserving distal pancreatectomy",
            "total pancreatectomy", *_WHIPPLE_OPERATIONS,
        )),
        "biliary": "extended cholecystectomy",
        "small bowel": "small bowel segmental resection|small bowel resection",
        "gynecology": "total abdominal hysterectomy|abdominal hysterectomy",
        "spleen": "splenectomy",
    }
    other_major = {
        "breast": "simple mastectomy|total mastectomy|mastectomy|breast conserving surgery",
        "lung": """
            bullectomy|lung bilobectomy|lung lobectomy|lung segmentectomy|
            lung sgmentectomy|lung transplantation|lung wedge resection|pneumonectomy|
            sleeve lobectomy|decortication|resection of chest wall with reconstruction
        """,
        "thyroid": """
            completion thyroidectomy|thyroid lobectomy|total thyroidectomy|
            modified radical neck dissection
        """,
        "mediastinum": "thymectomy",
        "prostate": "radical prostatectomy",
        "vascular": """
            aneurysmal repair|aortoiliac bypass|aortorenal bypass|
            endarterectomy|endovascular aneurysmal repair
        """,
    }

    def named_sites(groups, major_abdominal, major_noncardiac, rationale):
        return {
            normalize_procedure_text(name): Procedure(site, major_abdominal, major_noncardiac, rationale)
            for site, names in groups.items()
            for name in names.split("|")
        }

    reviewed = named_sites(abdominal_resections, True, True, "named_intraperitoneal_organ_resection")
    reviewed.update(named_sites(other_major, False, True, "named_major_procedure_outside_abdominal_resection"))
    reviewed.update(named_sites({
        "esophagus": "esophagectomy|ivor lewis operation",
        "gynecology": """
            extended hysterectomy|hysterectomy|radical hysterectomy|
            total hysterectomy|salpingo oophorectomy|cesarean section
        """,
        "bladder": "radical cystectomy",
        "biliary": "segmental resection of bile duct|choledochal cyst excision",
        "adrenal": "adrenalectomy",
    }, None, True, "intraperitoneal_access_or_resection_extent_unclear"))
    reviewed.update(named_sites({
        "biliary": "cholecystectomy",
        "colorectal": "appendectomy|transanal excision|transanal endoscopic microsurgery|colostomy repair|ileostomy repair",
        "bladder": "transurethral resection of bladder tumor",
        "abdominal wall": "hernia repair|incisional hernia repair",
        "vascular": "ligation and stripping|embolectomy",
        "parathyroid": "parathyroidectomy|subtotal parathyroidectomy",
    }, False, None, "source_major_surgery_status_unclear"))
    # For uncomplicated appendectomy and cholecystectomy, the cited review
    # rarely classified these as major abdominal surgery (10.1002/wjs.12084).
    # Their eligibility as major noncardiac surgery therefore remains unknown.
    reviewed.update(named_sites({
        "vascular": """
            arteriovenous fistula|arteriovenous fistula thrombectomy|
            closure of arteriovenous fistula|revision of arteriovenous fistula
        """,
        "dialysis access": "removal of continuous ambulatory peritoneal dialysis catheter",
    }, False, False, "vascular_or_dialysis_access_procedure"))
    reviewed.update(named_sites({
        "colorectal": "colostomy|ileostomy",
        "stomach": "gastrojejunostomy",
        "vascular": "aortic graft revision",
    }, False, True, "named_major_procedure_without_organ_resection"))
    return reviewed


_PROCEDURES = _procedure_dictionary()
_UNKNOWN_OPERATION = Procedure("", None, None, "operation_unmapped_or_combined")
_APPROACH_PREFIX = re.compile(r"^(laparoscopic|open|robotic(?: assisted)?|robot assisted|videoscopic) ")
_PELVIC_RESECTIONS = {
    "extended hysterectomy", "hysterectomy", "radical hysterectomy",
    "total hysterectomy", "salpingo oophorectomy",
}
_NEPHRECTOMY = re.compile(r"\b(?:nephrectomy|nephroureterectomy)\b")
_KIDNEY_TRANSPLANT = re.compile(r"\b(?:kidney|renal) transplant(?:ation)?\b")
_RENAL_SURGERY_HISTORY = re.compile(
    r"\b(?:history of|prior|previous|status post|post transplant|"
    r"allograft biopsy|biopsy of|transplant (?:surveillance|recipient)|removal of)\b"
)
_DIALYSIS = re.compile(
    r"\b(?:dialysis dependent|dialysis dependence|dependent on (?:renal )?dialysis|"
    r"on (?:maintenance |chronic |peritoneal )?(?:dialysis|hemodialysis|haemodialysis)|"
    r"(?:maintenance|chronic) (?:dialysis|hemodialysis|haemodialysis)|"
    r"continuous ambulatory peritoneal dialysis)\b"
)
_NO_DIALYSIS = re.compile(
    r"\b(?:not (?:currently )?on |without |no (?:current |prior |history of )?)"
    r"(?:current |maintenance |renal |peritoneal )?(?:dialysis|hemodialysis|haemodialysis)\b"
)
_FORMER_DIALYSIS = re.compile(r"\b(?:prior|former|previous|past|history of|discontinued)\b")
_RENAL_DISEASE = re.compile(r"\b(?:end stage|renal failure|ckd|chronic kidney disease|esrd|eskd)\b")
_MALIGNANCY = re.compile(
    r"\b(?:cancer|malignancy|malignant|[a-z]*carcinoma|[a-z]*sarcoma|"
    r"lymphoma|melanoma|mesothelioma|metasta(?:sis|ses|tic)|klatskin tumor|hcc)\b"
)
_NON_ACTIVE_MALIGNANCY = re.compile(
    r"\b(?:history of|prior|previous|remote|rule out|no evidence of|negative for|"
    r"without evidence of|ruled out|non malignant|(?:no|without) (?:current |active )?"
    r"(?:cancer|malignancy))\b"
)
_BENIGN = re.compile(
    r"\b(?:benign|adenoma|myoma|leiomyoma|endometriosis|cholecystitis|gallbladder stone|"
    r"cholelithiasis|choledochal cyst|sialolithiasis|appendicitis|diverticulitis|"
    r"hemorrhoids?|anal fistula|rectal prolapse|pneumothorax|empyema|"
    r"interstitial lung disease|tuberculosis|nontuberculous mycobacterial infection|liver cirrhosis|"
    r"liver donor|kidney donor|varicose vein|aneurysm|atherosclerosis|"
    r"arterial occlusion|arterial stenosis|inguinal hernia|incisional hernia|"
    r"ventral hernia|umbilical hernia|hyperparathyroidism|non functioning adrenal adenoma)\b"
)
_NON_INDICATION = re.compile(
    r"\b(?:hernia repair|ligation and stripping|arteriovenous fistula|colostomy repair|ileostomy repair)\b"
)

# Anatomical corroboration for the malignancy or benign condition. A named
# resection and a malignancy on the same row can be unrelated.
_SITE_WORDS = {
    "adrenal": r"adrenal",
    "abdominal wall": r"hernia",
    "biliary": r"gallbladder|bile duct|biliary|cholangio[a-z]*|chole[a-z]*|klatskin",
    "bladder": r"bladder|vesical",
    "breast": r"breast|mammary",
    "colorectal": (
        r"appendi[a-z]*|cecum|cecal|caecal|colon|colonic|colorectal|rectal|rectum|"
        r"rectosigmoid|sigmoid|anal|anus"
    ),
    "dialysis access": r"dialysis",
    "esophagus": r"esophag[a-z]*|oesophag[a-z]*",
    "gynecology": r"cervical|cervix|endometrial|myoma|uter[a-z]*|ovar[a-z]*|fallopian|adnex[a-z]*",
    "kidney": r"kidney|renal",
    "liver": r"liver|hepatic|hepat[a-z]*|hcc|intrahepatic|perihilar|klatskin",
    "liver donor": r"liver donor",
    "lung": (
        r"lung|pulmonary|bronch[a-z]*|pneumothorax|empyema|pleural|mesothelioma|"
        r"nontuberculous mycobacterial infection"
    ),
    "mediastinum": r"thym[a-z]*|mediastin[a-z]*",
    "pancreas and bile duct": r"pancrea[a-z]*|ampulla[a-z]*|bile duct|biliary|cholangio[a-z]*|klatskin",
    "parathyroid": r"parathyroid|hyperparathyroidism",
    "prostate": r"prostat[a-z]*",
    "small bowel": r"small bowel|small intestin[a-z]*|ileal|ileum|jejunal|jejunum|duoden[a-z]*",
    "spleen": r"splenic|spleen",
    "stomach": r"gastric|stomach",
    "thyroid": r"thyroid",
    "vascular": r"arteri[a-z]*|varicose vein|aneurysm|aort[a-z]*|atherosclerosis",
}
_SITE_MATCH = {site: re.compile(rf"\b(?:{words})\b") for site, words in _SITE_WORDS.items()}
_DUODENAL_MALIGNANCY = re.compile(
    r"\b(?:duodenal (?:cancer|malignancy|malignant (?:neoplasm|tumou?r)|[a-z]*carcinoma)|"
    r"(?:cancer|malignancy|malignant (?:neoplasm|tumou?r)|[a-z]*carcinoma) of (?:the )?duodenum)\b"
)
_NEGATED_METASTASES = re.compile(r"\b(?:non ?metastatic|(?:no|without) metastas(?:is|es))\b")

# Use the exact reviewed indications only after checking for any malignancy.
# The source uses both the joined and separated spellings of "stone without".
_NONMALIGNANT_INDICATIONS = {
    "colorectal": {"familial adenomatous polyposis"},
    "liver": {
        "intrahepatic duct stone with obstruction", "intrahepatic duct stone without obstruction",
        "intrahepatic duct stonewithout obstruction",
    },
    "lung": {
        "bronchiectasis", "fibrothorax", "giant bullae of lung",
        "hamartoma of lung", "hamartoma of lung left", "hamartoma of lung right", "pulmonary hamartoma",
    },
    "pancreas and bile duct": {"chronic pancreatitis"},
    "spleen": {"idiopathic thrombocytopenic purpura"},
}
_NONMALIGNANT_MENTION = re.compile(
    r"\b(?:"
    + "|".join(sorted(re.escape(dx) for group in _NONMALIGNANT_INDICATIONS.values() for dx in group))
    + r")\b"
)


def _find_operation(operation, optype, approach, department):
    prefix = _APPROACH_PREFIX.match(operation)
    name = _APPROACH_PREFIX.sub("", operation)
    if name == "metastasectomy" and department == "thoracic surgery":
        return Procedure("lung", False, True, "thoracic_metastasectomy")
    if name in {"anterior resection", "low anterior resection", "ultralow anterior resection"}:
        if optype and optype != "colorectal":
            return Procedure("", None, None, "anterior_resection_with_conflicting_surgery_type")
    if name in _PELVIC_RESECTIONS:
        explicit_laparoscopy = prefix is not None and prefix[1] == "laparoscopic"
        pelvic_robotics = approach == "robotic" and department == "gynecology"
        if explicit_laparoscopy or pelvic_robotics:
            return Procedure("gynecology", True, True, "named_intraperitoneal_pelvic_organ_resection")
    if _NEPHRECTOMY.search(name) and not _RENAL_SURGERY_HISTORY.search(name):
        return Procedure("kidney", None, None, "named_nephrectomy_exclusion")
    if _KIDNEY_TRANSPLANT.fullmatch(name):
        return Procedure("kidney", None, True, "named_kidney_transplant_exclusion")
    return _PROCEDURES.get(name, _UNKNOWN_OPERATION)


def _cancer_indication(dx, operation, procedure):
    if not dx or not operation:
        return None, "diagnosis_or_operation_missing"
    if not procedure.site:
        return None, "operative_site_unverified"

    corroborated = bool(_SITE_MATCH[procedure.site].search(dx))
    malignant = bool(_MALIGNANCY.search(dx))
    benign = bool(_BENIGN.search(dx))
    thoracic_metastasectomy = procedure.rationale == "thoracic_metastasectomy"
    if thoracic_metastasectomy and not malignant:
        return None, "thoracic_metastasectomy_without_recorded_malignancy"
    if malignant:
        if _NON_ACTIVE_MALIGNANCY.search(dx):
            if benign and corroborated and _NON_INDICATION.search(operation):
                return False, "remote_or_excluded_malignancy_with_named_benign_procedure"
            return None, "malignancy_timing_or_current_status_uncertain"
        if benign:
            return None, "mixed_benign_and_malignant_indications"
        # NCI Dictionary of Cancer Terms. Metastasectomy removes metastases
        # from a primary that can be at a different site. A Whipple resects
        # the duodenum as well as pancreatic tissue.
        if thoracic_metastasectomy:
            if _NEGATED_METASTASES.search(dx) or _NONMALIGNANT_MENTION.search(dx):
                return None, "thoracic_metastasectomy_with_conflicting_indication"
            return True, "thoracic_metastasectomy_with_recorded_malignancy"
        if corroborated and not _NON_INDICATION.search(operation) and procedure.site != "liver donor":
            return True, "active_or_suspected_malignancy_with_matching_procedure"
        if (_APPROACH_PREFIX.sub("", operation) in _WHIPPLE_OPERATIONS
                and _DUODENAL_MALIGNANCY.search(dx) and not _NONMALIGNANT_MENTION.search(dx)):
            return True, "duodenal_malignancy_with_pancreaticoduodenectomy"
        return None, "malignancy_without_matching_operative_indication"
    if corroborated and benign:
        return False, "recorded_benign_indication_with_matching_procedure"
    if dx in _NONMALIGNANT_INDICATIONS.get(procedure.site, ()):
        return False, "recorded_nonmalignant_diagnosis_with_matching_resection_site"
    if procedure.rationale == "vascular_or_dialysis_access_procedure" and _RENAL_DISEASE.search(dx):
        return False, "recorded_renal_disease_with_access_procedure"
    return None, "recorded_indication_unknown_or_unmatched"


def _dialysis_status(dx):
    if _NO_DIALYSIS.search(dx):
        if _DIALYSIS.search(_NO_DIALYSIS.sub("", dx)):
            return None, "conflicting_dialysis_status"
        return False, "dialysis_explicitly_absent"
    if _DIALYSIS.search(dx) and not _FORMER_DIALYSIS.search(dx):
        return True, "ongoing_dialysis_in_recorded_diagnosis"
    return None, "baseline_dialysis_unobservable"


def classify_procedure(row: Mapping[str, object]) -> dict[str, bool | str | None]:
    """Classify one raw procedure using only recorded perioperative fields."""
    dx = normalize_procedure_text(row.get("dx"))
    operation = normalize_procedure_text(row.get("opname"))
    optype = normalize_procedure_text(row.get("optype"))
    approach = normalize_procedure_text(row.get("approach"))
    department = normalize_procedure_text(row.get("department"))
    procedure = _find_operation(operation, optype, approach, department)
    cancer, cancer_reason = _cancer_indication(dx, operation, procedure)
    dialysis, dialysis_reason = _dialysis_status(dx)

    nephrectomy = (
        bool(_NEPHRECTOMY.search(operation) and not _RENAL_SURGERY_HISTORY.search(operation))
        or (False if procedure.site else None)
    )
    transplantation = (
        bool(_KIDNEY_TRANSPLANT.search(operation) and not _RENAL_SURGERY_HISTORY.search(operation))
        or (False if procedure.site else None)
    )
    return {
        "cancer_surgery": cancer,
        "major_abdominal_surgery": procedure.major_abdominal,
        "major_noncardiac": procedure.major_noncardiac,
        "nephrectomy": nephrectomy,
        "kidney_transplant": transplantation,
        "known_dialysis": dialysis,
        "mapping_rationale": f"{procedure.rationale} | {cancer_reason} | {dialysis_reason}",
    }
