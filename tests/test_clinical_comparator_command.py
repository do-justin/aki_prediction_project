import json

import pandas as pd
import pytest
from docx import Document

from data_preparation.artifact_metadata import file_sha256
from reporting.clinical_comparators import write_supplement
from results_recreation import clinical_comparators as command
from results_recreation import clinical_comparator_evaluation as evaluation


def test_score_smoke_resumes_under_frozen_protocol(tmp_path, monkeypatch):
    operations = pd.DataFrame({
        "caseid": [1, 2], "subjectid": [101, 102],
        "in_main_shared": [True, True], "in_icu_waveform_sensitivity": [True, True],
    })
    inputs = command.BlindedInputs(operations, None, {})
    called = []

    def score_case(_, operation):
        called.append(operation["caseid"])
        return [command._score_row(operation, "asa", command.scores.asa_score(3))]

    monkeypatch.setattr(command, "_score_operation", score_case)
    monkeypatch.setattr(command, "_provenance", lambda argv: {"argv": argv})
    command._score(inputs, tmp_path, "frozen", 1, ["score"])
    assert not json.loads((tmp_path / "score_manifest.json").read_text())["complete"]
    command._score(inputs, tmp_path, "frozen", None, ["score"])
    manifest = json.loads((tmp_path / "score_manifest.json").read_text())
    assert manifest["complete"]
    assert manifest["scores_sha256"] == file_sha256(tmp_path / "scores.csv")
    assert called == [1, 2]
    saved = pd.read_csv(tmp_path / "scores.csv")
    assert saved.caseid.tolist() == [1, 2]
    assert saved.positive.tolist() == [1, 1]
    with pytest.raises(ValueError, match="checkpoint differs"):
        command._score(inputs, tmp_path, "changed", None, ["score"])


def test_incomplete_score_extraction_blocks_prediction_reads(tmp_path, monkeypatch):
    def unexpected(*_):
        pytest.fail("A bounded score run must not open model predictions")

    monkeypatch.setattr(evaluation, "load_scope_predictions", unexpected)
    score_manifest = {
        "complete": False,
        "protocol_sha256": "frozen",
        "scores_sha256": "unused",
    }
    (tmp_path / "score_manifest.json").write_text(json.dumps(score_manifest))
    with pytest.raises(ValueError, match="complete score extraction"):
        command._evaluate(None, tmp_path, "frozen", tmp_path, ["evaluate"])


def test_pending_scopes_write_only_status_manifest(tmp_path, monkeypatch):
    score_path = tmp_path / "scores.csv"
    pd.DataFrame(columns=command.SCORE_COLUMNS).to_csv(score_path, index=False)
    score_manifest = {
        "complete": True,
        "protocol_sha256": "frozen",
        "scores_sha256": file_sha256(score_path),
    }
    (tmp_path / "score_manifest.json").write_text(json.dumps(score_manifest))

    def pending(_, scope):
        raise evaluation.ScopeUnavailableError(f"{scope} running")

    monkeypatch.setattr(evaluation, "load_scope_predictions", pending)
    monkeypatch.setattr(command, "_provenance", lambda argv: {"argv": argv})
    assert not command._evaluate(None, tmp_path, "frozen", tmp_path, ["evaluate"])
    stored = json.loads((tmp_path / "evaluation_manifest.json").read_text())
    assert set(stored["scopes"]) == set(command.SCOPES)
    assert all(scope["status"] == "blocked" for scope in stored["scopes"].values())
    assert stored["artifacts"] == {}
    assert not (tmp_path / "metrics.csv").exists()


def test_supplement_renders_matched_and_unavailable_panels(tmp_path):
    panel = {"cohort_scope": "main_shared", "outcome": "any_aki", "comparator": "asa"}
    statistic = {
        "ap": 0.42, "ap_ci_lower": 0.35, "ap_ci_upper": 0.50,
        "auroc": 0.63, "auroc_ci_lower": 0.51, "auroc_ci_upper": 0.70,
        "matched_minus_full_ap": 0.0, "matched_minus_full_auroc": 0.0,
        "sensitivity": .6, "specificity": .8, "precision": .5, "f1": .55, "accuracy": .7,
    }
    pd.DataFrame([
        {**panel, **statistic, "model_type": "clinical_score", "feature_set": "asa",
         "threshold_policy": "asa_ge_3"},
        {**panel, **statistic, "model_type": "lr", "feature_set": "preop_and_all_five",
         "threshold_policy": "saved_fold_local_median"},
    ]).to_csv(tmp_path / "metrics.csv", index=False)
    pd.DataFrame([{
        **panel, "model_type": "lr", "feature_set": "preop_and_all_five",
        "metric": metric, "delta": 0.02, "ci_lower": -0.03, "ci_upper": 0.10,
    } for metric in ("ap", "auroc")]).to_csv(tmp_path / "paired_comparisons.csv", index=False)
    pd.DataFrame([
        {
            **panel, "n_source_operations": 8, "n_operations": 5, "n_patients": 4,
            "n_events": 2, "n_event_patients": 2, "prevalence": 0.4, "source_prevalence": 0.5, "retained_fraction": 0.625,
        },
        {**panel, "comparator": "spark", "n_source_operations": 8, "n_operations": 0},
    ]).to_csv(tmp_path / "matched_coverage.csv", index=False)
    docx, manuscript = write_supplement(tmp_path)
    document = Document(docx)
    assert len(document.tables) == 2
    assert document.tables[0].rows[2].cells[4].text == "+0.020 (-0.030 to 0.100)"
    assert "62.5% coverage" in manuscript.read_text()
    assert "no scorable operations among 8 operations" in manuscript.read_text()


def _operation(**changes):
    return {
        "caseid": 1, "subjectid": 2, "in_main_shared": True, "in_icu_waveform_sensitivity": True,
        "age": 40, "sex": "F", "asa": 3, "opstart": 240, "opend": 7440,
        "emop": 0, "preop_dm": 0, "preop_cr": .7, "preop_hb": 12,
        "preop_alb": 3.5, "preop_na": 135, "intraop_ebl": 120,
        "opname": "Hemicolectomy", "dx": "Colon cancer", "department": "General surgery",
        **changes,
    }


def test_score_registry_uses_one_sas_for_both_outcomes_and_adds_spark(monkeypatch):
    calls = []

    def shared_sas(inventory, row):
        calls.append(row["caseid"])
        return {"score": 5, "risk_score": 5, "positive": True, "status": "available", "reasons": ()}

    monkeypatch.setattr(command.scores, "sas_from_native", shared_sas)
    inputs = command.BlindedInputs(None, None, {})
    rows = command._score_operation(inputs, _operation())
    assert calls == [1]
    assert command.OUTCOME_COMPARATORS == {
        "any_aki": ("asa", "sas", "spark"), "icu_admission": ("asa", "sas"),
    }
    assert [row["comparator"] for row in rows] == ["asa", "sas", "spark"]
    spark = rows[-1]
    assert (spark["full_score_lower"], spark["full_score_upper"], spark["positive"]) == (16, 28, None)
    assert [row["comparator"] for row in command._score_operation(
        inputs, _operation(in_main_shared=False)
    )] == ["asa", "sas"]


def test_feasibility_distinguishes_complete_predictors_from_eligibility():
    operations = [
        _operation(), _operation(caseid=2), _operation(caseid=3, preop_na=None),
        _operation(caseid=4, department="Thoracic surgery"),
    ]
    for operation in operations:
        operation["spark"] = command.spark.spark_score(command._spark_inputs(operation))
    audit = command._spark_feasibility(operations)
    assert audit["all_nine_predictors_available"] == 3
    assert audit["scorable_fraction"] == .5
    assert audit["component_missingness"]["hyponatremia"] == 1
    assert audit["known_ineligibility_reasons"] == {"department_outside_published_scope": 1}
    assert audit["scorable_with_unascertainable_source_criteria"] == 2
    assert audit["operations_in_tied_scores"] == 2
    assert audit["class_40_boundary"]["counts"] == {"definitely_below": 2}
    assert audit["class_40_boundary"]["determinate_fraction"] == 1


def test_named_renal_exclusions_use_existing_patterns_only():
    operation = command._spark_inputs(_operation(
        opname="Donor nephrectomy", dx="Chronic renal failure on maintenance hemodialysis"
    ))
    assert operation["nephrectomy"] is True
    assert operation["known_dialysis"] is True
    assert command.spark.spark_score(operation)["status"] == "ineligible"
