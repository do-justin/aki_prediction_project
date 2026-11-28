from collections.abc import Mapping

import pytest

from results_recreation.clinical_procedure_mapping import (
    PROCEDURE_FIELDS,
    classify_procedure,
    normalize_procedure_text,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(" ＯＰＥＮ　Hemi-hepatectomy ", "open hemi hepatectomy"),
     ("N/A", ""), (float("nan"), ""), (None, "")],
)
def test_procedure_normalization(value, expected):
    assert normalize_procedure_text(value) == expected


@pytest.mark.parametrize(
    ("operation", "diagnosis", "cancer", "major_abdominal", "major_noncardiac"),
    [
        ("Laparoscopic hemicolectomy", "Sigmoid colon cancer", True, True, True),
        ("Total gastrectomy WITH splenectomy", "Early gastric cancer", True, True, True),
        ("Hemihepatectomy", "Cholangiocarcinoma, intrahepatic", True, True, True),
        ("Lung segmentectomy", "Explicitly suspected pulmonary malignancy", True, False, True),
        ("Lung wedge resection", "Pneumothorax", False, False, True),
        ("Lung wedge resection", "Solitary pulmonary nodule", None, False, True),
        ("Lung wedge resection", "Colon cancer", None, False, True),
        ("Thyroid lobectomy", "Benign thyroid adenoma", False, False, True),
        ("Thyroid lobectomy", "Thyroid nodule", None, False, True),
        ("Laparoscopic hysterectomy", "Uterine myoma", False, True, True),
        ("Hysterectomy", "Uterine myoma", False, None, True),
        ("Diagnostic laparoscopy", "Pancreatic cancer", None, None, None),
        ("Hernia repair", "Inguinal hernia, history of lung cancer", False, False, None),
        ("Hernia repair", "Inguinal hernia with active lung cancer", None, False, None),
        ("Hemicolectomy", "Colorectal cancer and diverticulitis", None, True, True),
        ("Hemicolectomy", None, None, True, True),
        (None, "Colorectal cancer", None, None, None),
        ("Total gastrectomy and unidentified procedure", "Gastric cancer", None, None, None),
        ("Arteriovenous fistula", "Chronic kidney disease", False, False, False),
        ("Cholecystectomy", "Gallbladder stone", False, False, None),
    ],
)
def test_mapping_keeps_operative_indication_and_extent_distinct(
    operation, diagnosis, cancer, major_abdominal, major_noncardiac
):
    mapped = classify_procedure({"opname": operation, "dx": diagnosis})
    assert mapped["cancer_surgery"] is cancer
    assert mapped["major_abdominal_surgery"] is major_abdominal
    assert mapped["major_noncardiac"] is major_noncardiac
    assert mapped["mapping_rationale"]


def test_context_resolves_relevant_procedure_evidence():
    anterior = {"opname": "Anterior resection", "dx": "Rectal cancer"}
    assert classify_procedure({**anterior, "optype": "Colorectal"})["major_abdominal_surgery"] is True
    conflict = classify_procedure({**anterior, "optype": "Thyroid"})
    assert conflict["major_abdominal_surgery"] is None
    assert conflict["cancer_surgery"] is None

    metastasectomy = {"opname": "Metastasectomy", "dx": "Metastatic cancer to lung"}
    assert classify_procedure(metastasectomy)["cancer_surgery"] is None
    mapped = classify_procedure({**metastasectomy, "department": "Thoracic surgery"})
    assert mapped["cancer_surgery"] is True
    assert mapped["major_abdominal_surgery"] is False

    hysterectomy = {"opname": "Total hysterectomy", "dx": "Endometrial cancer"}
    mapped = classify_procedure({**hysterectomy, "approach": "Robotic", "department": "Gynecology"})
    assert mapped["major_abdominal_surgery"] is True


@pytest.mark.parametrize(
    ("diagnosis", "expected"),
    [
        ("Sigmoid colon cancer", True),
        ("Suspected renal cell carcinoma", True),
        ("History of sigmoid colon cancer", None),
        ("Nonmetastatic sigmoid colon cancer", None),
        ("Nonmetastatic lung cancer", None),
        ("Bronchiectasis and sigmoid colon cancer", None),
        ("Abnormal chest CT, lung nodule", None),
    ],
)
def test_thoracic_metastasectomy_corroborates_a_recorded_primary(diagnosis, expected):
    mapped = classify_procedure({
        "opname": "Metastasectomy", "department": "Thoracic surgery", "dx": diagnosis,
    })
    assert mapped["cancer_surgery"] is expected
    assert mapped["major_abdominal_surgery"] is False


@pytest.mark.parametrize(
    ("operation", "diagnosis", "cancer"),
    [
        ("Whipple procedure", "Duodenal cancer", True),
        ("Pylorus preserving pancreaticoduodenectomy", "Adenocarcinoma of the duodenum", True),
        ("Whipple procedure", "Duodenal ulcer with sigmoid colon cancer", None),
        ("Whipple procedure", "Duodenal mass", None),
        ("Distal pancreatectomy", "Duodenal cancer", None),
        ("Transverse colectomy", "Colon cancer, transverse", True),
        ("Segmental resection of colon", "Sigmoid colon cancer", True),
        ("Total pancreatectomy", "Pancreatic cancer", True),
        ("Pancreatosplenectomy", "Pancreatic cancer", True),
        ("Splenectomy", "Idiopathic thrombocytopenic purpura", False),
        ("Total proctocolectomy", "Familial adenomatous polyposis", False),
        ("Hemihepatectomy", "Intrahepatic duct stonewithout obstruction", False),
        ("Splenectomy", "Bronchiectasis", None),
    ],
)
def test_v2_named_abdominal_resections_and_documented_indications(operation, diagnosis, cancer):
    mapped = classify_procedure({"opname": operation, "dx": diagnosis})
    assert mapped["cancer_surgery"] is cancer
    assert mapped["major_abdominal_surgery"] is True
    assert mapped["major_noncardiac"] is True


def test_lung_resection_with_documented_nonmalignant_indication():
    assert classify_procedure({
        "opname": "Lung lobectomy", "dx": "Bronchiectasis",
    })["cancer_surgery"] is False


@pytest.mark.parametrize(
    ("operation", "diagnosis", "nephrectomy", "transplant", "dialysis"),
    [
        ("Donor nephrectomy", "Kidney donor", True, False, None),
        ("Kidney transplantation", "End stage renal disease", False, True, None),
        ("Renal transplantation", "End stage kidney disease on dialysis", False, True, True),
        ("Kidney allograft biopsy", "Previous dialysis dependence", None, None, None),
        ("Kidney transplant surveillance", "End stage kidney disease", None, None, None),
        ("Hemicolectomy", "Colorectal cancer, no dialysis", False, False, False),
        ("Hemicolectomy", "Colorectal cancer, CKD without current dialysis", False, False, False),
        ("Hemicolectomy", "Colorectal cancer, ESRD not on hemodialysis", False, False, False),
        ("Hemicolectomy", "Colorectal cancer, ESRD on maintenance hemodialysis", False, False, True),
        ("Hemicolectomy", "CKD not on dialysis, also dialysis dependent", False, False, None),
    ],
)
def test_renal_exclusions_require_procedure_or_treatment_evidence(
    operation, diagnosis, nephrectomy, transplant, dialysis
):
    mapped = classify_procedure({"opname": operation, "dx": diagnosis})
    assert mapped["nephrectomy"] is nephrectomy
    assert mapped["kidney_transplant"] is transplant
    assert mapped["known_dialysis"] is dialysis


def test_mapping_projects_only_reviewed_procedure_fields():
    class Input(Mapping):
        data = {"opname": "Hemicolectomy", "dx": "Sigmoid colon cancer", "y_true": 1}

        def __getitem__(self, key):
            assert key in PROCEDURE_FIELDS
            return self.data[key]

        def __iter__(self):
            raise AssertionError("Unexpected read of all input fields")

        def __len__(self):
            return len(self.data)

    assert classify_procedure(Input()) == classify_procedure(
        {"dx": "sigmoid colon cancer", "opname": "HEMICOLECTOMY"},
    )
