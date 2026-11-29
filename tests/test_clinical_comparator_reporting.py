import json

from docx import Document
import pandas as pd
import pytest

from reporting.clinical_comparators import RECORDED_EBL_FILES, write_supplement


@pytest.fixture
def primary_reports(tmp_path):
    estimates = {
        "ap": 0.380, "ap_ci_lower": 0.300, "ap_ci_upper": 0.460,
        "auroc": 0.670, "auroc_ci_lower": 0.600, "auroc_ci_upper": 0.720,
    }
    fixed_metrics = dict(sensitivity=0.500, specificity=0.800, precision=0.400, f1=0.440, accuracy=0.770)
    metrics, deltas, coverage = [], [], []
    for outcome, comparator, policy in (
        ("any_aki", "sas", "sas_le_4"),
        ("icu_admission", "sas", "sas_le_7"),
        ("any_aki", "spark", "spark_ge_40"),
    ):
        panel = dict(cohort_scope="main_shared", outcome=outcome, comparator=comparator)
        coverage.append({
            **panel, "n_operations": 40, "n_patients": 34, "n_events": 6, "n_event_patients": 5,
            "prevalence": 0.15, "source_prevalence": 0.20, "n_source_operations": 50,
            "n_source_patients": 45, "n_source_events": 10, "retained_fraction": 0.80,
        })
        metrics += [
            {**panel, **estimates, **fixed_metrics, "model_type": "clinical_score",
             "feature_set": comparator, "threshold_policy": policy},
            {**panel, **estimates, **fixed_metrics, "model_type": "logistic_regression", "feature_set": "preop_and_all_five",
             "threshold_policy": "fold_specific", "matched_minus_full_ap": 0.030, "matched_minus_full_auroc": -0.040},
        ]
        deltas += [
            {**panel, "model_type": "logistic_regression", "feature_set": "preop_and_all_five",
             "metric": "ap", "delta": 0.060, "ci_lower": -0.020, "ci_upper": 0.140},
            {**panel, "model_type": "logistic_regression", "feature_set": "preop_and_all_five",
             "metric": "auroc", "delta": 0.070, "ci_lower": 0.010, "ci_upper": 0.160},
        ]
    coverage.append({
        "cohort_scope": "icu_waveform_sensitivity", "outcome": "icu_admission", "comparator": "asa",
        "n_source_operations": 100, "n_operations": 0,
    })
    pd.DataFrame(metrics).to_csv(tmp_path / "metrics.csv", index=False)
    pd.DataFrame(deltas).to_csv(tmp_path / "paired_comparisons.csv", index=False)
    pd.DataFrame(coverage).to_csv(tmp_path / "matched_coverage.csv", index=False)
    (tmp_path / "score_manifest.json").write_text(json.dumps({
        "coverage": {"main_shared": {"spark": {"numerical_class_counts": {"A": 3, "B": 25, "C": 8, "D": 4}}}},
    }))

    return metrics, deltas, coverage


def test_report_displays_paired_discrimination_and_only_applicable_operating_points(tmp_path, primary_reports):
    docx_path, manuscript_path = write_supplement(tmp_path)
    supplement = Document(docx_path)
    paragraphs = "\n".join(paragraph.text for paragraph in supplement.paragraphs)
    assert len(supplement.tables) == 7
    assert [table.cell(0, 2).text for table in supplement.tables] == [
        "AP (95% CI)", "Sensitivity", "AP (95% CI)", "Sensitivity", "AP (95% CI)", "Sensitivity", "Points",
    ]
    assert supplement.tables[4].cell(2, 4).text == "+0.060 (-0.020 to 0.140)"
    assert supplement.tables[4].cell(2, 0).text == "LR"
    assert supplement.tables[4].cell(2, 5).text == "+0.070 (0.010 to 0.160)"
    assert supplement.tables[5].cell(1, 2).text == "0.500"
    assert len(supplement.tables[-1].rows) == 12
    assert "Fixed comparator operating point SAS ≤4." in paragraphs
    assert "Fixed comparator operating point SAS ≤7." in paragraphs
    assert "Fixed comparator operating point SPARK ≥40." in paragraphs
    assert "A (<20) 3 (7.5%)" in paragraphs
    assert "Matched minus original-cohort ML estimates" in paragraphs

    manuscript = manuscript_path.read_text()
    assert "Adapted SPARK index (9 components)" in manuscript
    assert "15.0% in the matched subset and 20.0% in the original cohort" in manuscript
    assert "AP +0.030 to +0.030 and AUROC -0.040 to -0.040" in manuscript
    assert "no scorable operations among 100 operations" in manuscript
    assert "creatinine measurements extending to two weeks" in manuscript
    assert "| Preoperative dipstick albuminuria | Unavailable | Omitted |" in manuscript
    assert "C (40–<60) 8 (20.0%)" in manuscript
    assert "Published class risks apply to the original instrument" in manuscript
    assert "10.1111/aas.12965" in manuscript
    assert "SIM-AKI" not in manuscript


def test_supplement_renders_recorded_ebl_sensitivity_and_quantifies_changes(tmp_path, primary_reports):
    metrics, deltas, coverage = primary_reports
    sas_metrics = [
        {**row, "ap": 0.36, "auroc": 0.63}
        for row in metrics if row["comparator"] == "sas" and row["outcome"] == "any_aki"
    ]
    sas_deltas = [
        {**row, "delta": -0.02 if row["metric"] == "ap" else 0.065}
        for row in deltas if row["comparator"] == "sas" and row["outcome"] == "any_aki"
    ]
    sas_coverage = [
        ({**row, "n_operations": 25, "n_patients": 22, "n_events": 5, "prevalence": 0.20}
         if row["outcome"] == "any_aki"
         else {**row, "n_operations": 0, "n_patients": 0, "n_events": 0, "prevalence": None})
        for row in coverage if row["comparator"] == "sas"
    ]
    for name, rows in zip(RECORDED_EBL_FILES, (sas_metrics, sas_deltas, sas_coverage), strict=True):
        pd.DataFrame(rows).to_csv(tmp_path / name, index=False)

    docx, markdown = write_supplement(tmp_path)
    paragraphs = "\n".join(p.text for p in Document(docx).paragraphs)
    for text in (paragraphs, markdown.read_text(encoding="utf-8")):
        assert "Surgical Apgar sensitivity with recorded blood loss" in text
        assert "25 of 40 primary scorable operations" in text
        assert "22 patients and 5 events (20.0%) versus 6 (15.0%)" in text
        assert "15 operations with imputed EBL" in text
        assert "ICU admission in the shared cohort, zero of 40" in text
        assert "ΔAP -0.080 to -0.080 (sign reversals 1/1)" in text
        assert "ΔAUROC -0.005 to -0.005 (sign reversals 0/1)" in text
        assert "recorded intraoperative red-cell transfusion was zero" in text
        assert "blood loss above 100 mL" in text
        assert "remains unverified at Seoul National University Hospital" in text
        assert "10.1097/ALN.0b013e31829ce8fd" in text


def test_supplement_rejects_incomplete_recorded_ebl_artifacts(tmp_path, primary_reports):
    (tmp_path / RECORDED_EBL_FILES[0]).touch()
    with pytest.raises(ValueError, match="requires all three aggregate files"):
        write_supplement(tmp_path)
