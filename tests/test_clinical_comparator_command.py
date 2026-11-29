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


def test_evaluation_writes_and_hashes_recorded_ebl_sensitivity(tmp_path, monkeypatch):
    score_path = tmp_path / "scores.csv"
    pd.DataFrame([command._score_row(
        _operation(), "sas", command.scores.sas_score(120, [(0, 60), (1, 60)], [(0, 60), (1, 60)], (), 0, 300),
    )]).to_csv(score_path, index=False)
    (tmp_path / "score_manifest.json").write_text(json.dumps({
        "complete": True, "protocol_sha256": "frozen", "scores_sha256": file_sha256(score_path),
    }))
    hashes = {"roster": "roster_hash", "confirmation": "confirm_hash", "preflight": "preflight_hash"}
    inputs = command.BlindedInputs(None, None, {
        "scope_roster_hashes": {scope: scope for scope in command.SCOPES},
        "vitaldb_inventory_sha256": "native_hash", "study_input_hashes": hashes,
    })
    calls = []

    def load(_, scope):
        return scope, {
            "selected_case_hash": scope, "native_inventory_sha256": "native_hash",
            "case_audit_sha256": hashes["roster"], "cohort_confirmation_sha256": hashes["confirmation"],
            "split_preflight_sha256": hashes["preflight"],
        }

    def evaluate(scope, rows, predictions, *, recorded_ebl_only=False):
        assert scope == predictions
        assert rows["caseid"].tolist() == [1]
        calls.append((scope, recorded_ebl_only))
        return tuple(pd.DataFrame({"scope": [scope], "recorded_ebl_only": [recorded_ebl_only]}) for _ in range(3))

    monkeypatch.setattr(evaluation, "load_scope_predictions", load)
    monkeypatch.setattr(evaluation, "evaluate_scope", evaluate)
    monkeypatch.setattr("reporting.clinical_comparators.write_supplement", lambda _: ())
    monkeypatch.setattr(command, "_provenance", lambda argv: {"argv": argv})
    assert command._evaluate(inputs, tmp_path, "frozen", tmp_path, ["evaluate"])
    assert calls == [(scope, only) for scope in command.SCOPES for only in (False, True)]
    manifest = json.loads((tmp_path / "evaluation_manifest.json").read_text())
    for name in ("metrics.csv", "paired_comparisons.csv", "matched_coverage.csv"):
        primary = tmp_path / name
        sensitivity = tmp_path / ("sas_recorded_ebl_" + name)
        assert manifest["artifacts"][primary.name] == file_sha256(primary)
        assert manifest["artifacts"][sensitivity.name] == file_sha256(sensitivity)
        assert pd.read_csv(primary)["recorded_ebl_only"].eq(False).all()
        assert pd.read_csv(sensitivity)["recorded_ebl_only"].eq(True).all()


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
        {**panel, **statistic, "model_type": "xgboost", "feature_set": "preop_and_all_five",
         "threshold_policy": "saved_fold_local_median"},
    ]).to_csv(tmp_path / "metrics.csv", index=False)
    pd.DataFrame([{
        **panel, "model_type": "xgboost", "feature_set": "preop_and_all_five",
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
    assert len(document.tables) == 3
    assert document.tables[0].rows[2].cells[0].text == "XGBoost"
    assert document.tables[0].rows[2].cells[4].text == "+0.020 (-0.030 to 0.100)"
    assert "62.5% coverage" in manuscript.read_text()
    assert "no scorable operations among 8 operations" in manuscript.read_text()


def _operation(**changes):
    return {
        "caseid": 1, "subjectid": 2, "in_main_shared": True, "in_icu_waveform_sensitivity": True,
        "age": 40, "sex": "F", "asa": 3, "opstart": 240, "opend": 7440,
        "emop": 0, "preop_dm": 0, "preop_cr": .7, "preop_hb": 12,
        "preop_alb": 3.5, "preop_na": 135, "intraop_ebl": 120, "intraop_rbc": 0,
        "department": "General surgery",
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
    assert (spark["score"], spark["score_class"], spark["positive"]) == (16, "A", 0)
    assert [row["comparator"] for row in command._score_operation(
        inputs, _operation(in_main_shared=False)
    )] == ["asa", "sas"]


def test_feasibility_distinguishes_missing_predictors_from_undefined_scores():
    operations = [
        _operation(), _operation(caseid=2), _operation(caseid=3, preop_na=None),
        _operation(caseid=4, department="Thoracic surgery"),
        _operation(caseid=5, preop_cr=8.0),
    ]
    for operation in operations:
        operation["spark"] = command.spark.spark_score(operation)
    audit = command._spark_feasibility(operations)
    assert audit["all_nine_predictors_available"] == 4
    assert audit["scorable_fraction"] == .6
    assert audit["component_missingness"]["hyponatremia"] == 1
    assert audit["status"] == {"available": 3, "missing": 1, "undefined": 1}
    assert audit["reasons"]["egfr_below_15"] == 1
    assert audit["operations_in_tied_scores"] == 3
    assert audit["operations_by_department_and_score_status"]["Thoracic surgery"] == {"available": 1}
    assert audit["numerical_class_counts"] == {"A": 3, "B": 0, "C": 0, "D": 0}
    assert audit["positive_at_or_above_40"] == 0


def test_spark_command_inputs_exclude_indication_annotation_fields():
    assert {"dx", "opname", "optype", "approach"}.isdisjoint(command.RAW_COLUMNS)


def test_sas_audit_and_artifacts_distinguish_recorded_and_imputed_zero():
    cases = [
        _operation(intraop_ebl="0", intraop_rbc=2),
        _operation(caseid=2, intraop_ebl="", intraop_rbc=0),
        _operation(caseid=3, intraop_ebl="", intraop_rbc=1),
        _operation(caseid=4, intraop_ebl="", intraop_rbc=None),
    ]
    assert "intraop_rbc" in command.RAW_COLUMNS
    assert command._sas_ebl_feasibility(cases) == {
        "recorded_valid": 1, "imputed_zero": 1, "unavailable": 2,
        "available_fraction_before_waveform_qc": .5,
    }
    rows = []
    for case in cases:
        score = command.scores.sas_score(
            case["intraop_ebl"], [(0, 60), (1, 60)], [(0, 60), (1, 60)], (), 0, 300,
            rbc_units=case["intraop_rbc"],
        )
        rows.append(command._score_row(case, "sas", score))
    recorded, imputed, *_ = (json.loads(row["components_json"]) for row in rows)
    assert recorded["ebl_ml"] == recorded["ebl_used_ml"] == 0
    assert recorded["ebl_imputed"] is False
    assert imputed["ebl_ml"] is None and imputed["ebl_used_ml"] == 0
    assert imputed["ebl_imputed"] is True
    assert command._score_coverage(rows, "sas")["available_case_ebl"] == {"recorded": 1, "imputed_zero": 1}
