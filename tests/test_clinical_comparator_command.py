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
    }
    pd.DataFrame([
        {**panel, **statistic, "model_type": "clinical_score", "feature_set": "asa"},
        {**panel, **statistic, "model_type": "lr", "feature_set": "preop_and_all_five"},
    ]).to_csv(tmp_path / "metrics.csv", index=False)
    pd.DataFrame([{
        **panel, "model_type": "lr", "feature_set": "preop_and_all_five",
        "metric": "ap", "delta": 0.02, "ci_lower": -0.03, "ci_upper": 0.10,
    }]).to_csv(tmp_path / "paired_comparisons.csv", index=False)
    pd.DataFrame([
        {
            **panel, "n_source_operations": 8, "n_operations": 5, "n_patients": 4,
            "n_events": 2, "n_event_patients": 2, "prevalence": 0.4, "retained_fraction": 0.625,
        },
        {**panel, "comparator": "sim_aki", "n_source_operations": 8, "n_operations": 0},
    ]).to_csv(tmp_path / "matched_coverage.csv", index=False)
    docx, manuscript = write_supplement(tmp_path)
    document = Document(docx)
    assert len(document.tables) == 1
    assert document.tables[0].rows[2].cells[4].text == "+0.020 (-0.030 to 0.100)"
    assert "62.5% coverage" in manuscript.read_text()
    assert "no scorable operations among 8 operations" in manuscript.read_text()


def test_procedure_queue_ranks_annotation_only_cases_and_skips_exclusions():
    def operation(name, status, *reasons):
        return {
            "opname": name, "dx": "unknown", "optype": "others",
            "approach": "open", "department": "general surgery",
            "procedure": {"major_noncardiac": None, "cancer_surgery": None},
            "sim_aki": {"status": status, "reasons": reasons},
        }

    annotation = "cancer_surgery_missing_or_invalid"
    rows = [
        operation("Lung resection", "missing", annotation, "age_missing_or_invalid"),
        operation("lung resection", "missing", annotation, "age_missing_or_invalid"),
        operation("Thyroid resection", "missing", annotation),
        operation("Donor nephrectomy", "ineligible", annotation, "nephrectomy"),
        operation("Colectomy", "missing", "anemia_missing_or_invalid"),
    ]
    queue = command._procedure_queue(rows)
    assert queue["opname"].tolist() == ["thyroid resection", "lung resection"]
    assert queue["operations"].tolist() == [1, 2]
    assert queue["annotation_only_operations"].tolist() == [1, 0]
