import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from results_recreation.clinical_comparator_evaluation import (
    ScopeUnavailableError,
    _bootstrap_rank_metrics,
    _expected_keys,
    evaluate_scope,
    load_scope_predictions,
)
from results_recreation.metrics_summary import PredictionSet, _generate_bootstrap_indices


@pytest.fixture
def study_inputs():
    case_ids = [1, 2, 3, 4, 5, 6]
    patients = [100, 100, 101, 102, 103, 104]
    scope = "main_shared"
    predictions = {}
    for key in _expected_keys(scope):
        family, outcome, branch, feature_set = key
        frame = pd.DataFrame({
            "caseid": case_ids,
            "subjectid": patients,
            "y_true": [0, 1, 0, 1, 0, 0] if outcome == "any_aki" else [1, 0, 0, 1, 0, 1],
            "repeat_id": [0] * 6,
            "outer_fold_id": [0, 0, 1, 2, 3, 4],
            "y_prob_calibrated": [0.9, 0.7, 0.8, 0.3, 0.09, 0.1],
            "threshold": [0.8, 0.8, 0.45, 0.25, 0.1, 0.6],
        })
        frame["y_pred_label"] = frame.y_prob_calibrated.ge(frame.threshold).astype(int)
        predictions[key] = PredictionSet(
            Path("test.csv"), frame.sample(frac=1, random_state=5), 0.5, outcome, branch, feature_set,
            family, "catch22", scope, "nested_cv", "definitive",
        )

    rows = []
    values = {
        "asa": [2, 3, 2, 4, 1, 1],
        "spark": [39.999, 41, 40, None, 12, 1],
        "sas": [4, 8, 5, 7, 9, None],
    }
    for comparator, raw_scores in values.items():
        for case, patient, score in zip(case_ids, patients, raw_scores, strict=True):
            risk = 10 - score if comparator == "sas" and score is not None else score
            threshold = 40 if comparator == "spark" else 3
            positive = None if score is None else risk >= threshold
            rows.append({
                "caseid": case, "subjectid": patient, "comparator": comparator,
                "status": "missing" if score is None else "available",
                "reasons": "invalid_x|missing_y" if score is None else None,
                "score": score, "risk_score": risk, "positive": None if positive is None else int(positive),
            })
    return scope, pd.DataFrame(rows).sample(frac=1, random_state=1), predictions


def test_matched_metrics_patient_draws_and_fixed_thresholds(study_inputs):
    scope, scores, predictions = study_inputs
    metrics, deltas, coverage = evaluate_scope(scope, scores, predictions, n_bootstrap=25)
    assert len(metrics) == 50
    assert len(deltas) == 90
    assert len(coverage) == 5
    spark = coverage[(coverage.outcome == "any_aki") & (coverage.comparator == "spark")].iloc[0]
    assert (spark.n_operations, spark.n_patients, spark.n_events, spark.n_event_patients) == (5, 4, 1, 1)
    assert (spark.n_source_operations, spark.n_source_patients, spark.n_source_events, spark.n_source_event_patients) == (6, 5, 2, 2)
    assert spark.retained_fraction == pytest.approx(5 / 6)
    assert json.loads(spark.excluded_reasons) == {"invalid_x": 1, "missing_y": 1}

    clinical = metrics[metrics.model_type.eq("clinical_score")]
    assert spark.prevalence == pytest.approx(1 / 5)
    assert spark.source_prevalence == pytest.approx(2 / 6)
    assert clinical.brier.isna().all()
    assert clinical[["full_ap", "full_auroc", "matched_minus_full_ap", "matched_minus_full_auroc"]].isna().all().all()
    spark_clinical = clinical[clinical.comparator.eq("spark")].iloc[0]
    assert (spark_clinical.threshold, spark_clinical.threshold_policy) == (40, "spark_ge_40")
    assert (spark_clinical.tp, spark_clinical.fp, spark_clinical.tn, spark_clinical.fn) == (1, 1, 3, 0)
    assert spark_clinical.sensitivity == 1.0
    assert spark_clinical.specificity == 0.75
    assert spark_clinical.precision == 0.5
    assert spark_clinical.f1 == pytest.approx(2 / 3)
    assert spark_clinical.accuracy == 0.8
    assert spark_clinical.ap == 1.0
    assert spark_clinical.auroc == 1.0
    sas = clinical[clinical.comparator.eq("sas")].set_index("outcome")
    icu = sas.loc["icu_admission"]
    assert (icu.tp, icu.fp, icu.tn, icu.fn, icu.threshold, icu.threshold_policy) == (2, 1, 2, 0, 7, "sas_le_7")
    aki = sas.loc["any_aki"]
    assert (aki.tp, aki.fp, aki.tn, aki.fn, aki.threshold, aki.threshold_policy) == (0, 1, 2, 2, 4, "sas_le_4")

    same_subset = metrics[(metrics.outcome == "any_aki") & (metrics.comparator == "spark")]
    assert same_subset.bootstrap_draw_sha256.nunique() == 1
    ml = same_subset[same_subset.model_type.eq("xgboost")].iloc[0]
    assert (ml.tp, ml.fp, ml.tn, ml.fn) == (0, 2, 2, 1)
    assert ml.brier > 0
    assert ml.full_ap == pytest.approx((1 / 3 + 2 / 4) / 2)
    assert ml.full_auroc == pytest.approx(0.5)
    assert ml.matched_minus_full_ap == pytest.approx(ml.ap - ml.full_ap)
    assert ml.matched_minus_full_auroc == pytest.approx(ml.auroc - ml.full_auroc)
    delta = deltas[(deltas.outcome == "any_aki") & (deltas.comparator == "spark") & (deltas.metric == "ap")]
    assert delta.n_bootstrap_valid.eq(same_subset.iloc[0].ap_n_bootstrap_valid).all()
    assert delta.bootstrap_draw_sha256.eq(ml.bootstrap_draw_sha256).all()
    spark_ap = same_subset.loc[same_subset.model_type.eq("clinical_score"), "ap"].item()
    np.testing.assert_allclose(delta.delta, ml.ap - spark_ap)
    # SAS can also be supplied with only its shared raw/ranking scores.
    scores.loc[scores.comparator.eq("sas"), "positive"] = None
    regenerated = evaluate_scope(scope, scores.iloc[::-1], dict(reversed(list(predictions.items()))), n_bootstrap=25)
    for actual, expected in zip(regenerated, (metrics, deltas, coverage), strict=True):
        pd.testing.assert_frame_equal(actual, expected)


@pytest.fixture
def sas_ebl_inputs(study_inputs):
    scope, scores, predictions = study_inputs
    observed = {1: (0, 1), 2: (100, 0), 4: (250, 1)}
    available = scores.comparator.eq("sas") & scores.status.eq("available")
    for row in scores.loc[available].itertuples():
        raw, rbc = observed.get(row.caseid, (None, 0))
        scores.loc[row.Index, "components_json"] = json.dumps({
            "ebl_imputed": raw is None,
            "ebl_ml": raw,
            "ebl_used_ml": 0 if raw is None else raw,
            "rbc_units": rbc,
        })
    return scope, scores, predictions


@pytest.mark.parametrize("scope", ["main_shared", "icu_waveform_sensitivity"])
def test_recorded_ebl_keeps_matched_rows_and_operating_points(sas_ebl_inputs, scope):
    primary_scope, scores, predictions = sas_ebl_inputs
    if scope != primary_scope:
        scores = scores.loc[scores.comparator.ne("spark")].copy()
        predictions = {
            key: replace(prediction, cohort_scope=scope)
            for key, prediction in predictions.items()
            if key[1] == "icu_admission"
        }
    original = scores.copy(deep=True)
    main_metrics, _, main_coverage = evaluate_scope(scope, scores, predictions, n_bootstrap=20)
    metrics, deltas, coverage = evaluate_scope(scope, scores, predictions, recorded_ebl_only=True, n_bootstrap=20)

    pd.testing.assert_frame_equal(scores, original)
    expected_outcomes = {"any_aki", "icu_admission"} if scope == primary_scope else {"icu_admission"}
    assert set(coverage.outcome) == expected_outcomes
    assert set(coverage.comparator) == {"sas"}
    assert main_coverage.loc[main_coverage.comparator.eq("sas"), "n_operations"].eq(5).all()
    assert coverage.n_operations.eq(3).all()
    assert coverage.n_source_operations.eq(6).all()
    assert coverage.n_patients.eq(2).all()
    assert coverage.n_events.eq(2).all()
    assert coverage.excluded_statuses.map(json.loads).tolist() == [{"excluded": 2, "missing": 1}] * len(coverage)
    assert coverage.excluded_reasons.map(json.loads).tolist() == [
        {"ebl_imputed": 2, "invalid_x": 1, "missing_y": 1}
    ] * len(coverage)
    for outcome, rows in metrics.groupby("outcome"):
        ref = predictions[next(key for key in predictions if key[1] == outcome)].df.set_index("caseid")
        observed = ref.loc[[1, 2, 4]]
        expected_ap = average_precision_score(observed.y_true, observed.y_prob_calibrated)
        clinical = rows.loc[rows.model_type.eq("clinical_score")].iloc[0]
        ml = rows.loc[rows.model_type.ne("clinical_score")]
        assert clinical.threshold == (4 if outcome == "any_aki" else 7)
        np.testing.assert_allclose(ml.ap, expected_ap)
        assert ml.n_operations.eq(3).all()
        assert rows.bootstrap_draw_sha256.nunique() == 1
        paired = deltas[(deltas.outcome == outcome) & deltas.metric.eq("ap")]
        np.testing.assert_allclose(paired.delta, expected_ap - clinical.ap)
        assert paired.bootstrap_draw_sha256.eq(clinical.bootstrap_draw_sha256).all()
        main = main_metrics[
            (main_metrics.outcome == outcome) & main_metrics.comparator.eq("sas")
            & main_metrics.model_type.eq("clinical_score")
        ].iloc[0]
        assert clinical.matched_case_hash != main.matched_case_hash


def test_recorded_ebl_can_exclude_all_primary_sas_operations(sas_ebl_inputs):
    scope, scores, predictions = sas_ebl_inputs
    scores.loc[scores.comparator.eq("sas") & scores.status.eq("available"), "components_json"] = json.dumps({
        "ebl_imputed": True, "ebl_ml": None, "ebl_used_ml": 0, "rbc_units": 0,
    })
    metrics, deltas, coverage = evaluate_scope(scope, scores, predictions, recorded_ebl_only=True, n_bootstrap=4)
    assert metrics.empty
    assert deltas.empty
    assert coverage.status.tolist() == ["unavailable", "unavailable"]
    assert coverage.n_operations.eq(0).all()


def test_recorded_ebl_rejects_inconsistent_imputation_provenance(sas_ebl_inputs):
    scope, scores, predictions = sas_ebl_inputs
    row = scores.comparator.eq("sas") & scores.caseid.eq(3)
    scores.loc[row, "components_json"] = json.dumps({
        "ebl_imputed": True, "ebl_ml": None, "ebl_used_ml": 0, "rbc_units": 1,
    })
    with pytest.raises(ValueError, match="Inconsistent EBL provenance for SAS case 3"):
        evaluate_scope(scope, scores, predictions, recorded_ebl_only=True, n_bootstrap=4)


def test_bootstrap_rank_matches_sklearn_with_ties_and_cluster_multiplicities():
    truth = np.array([1, 0, 0, 1, 0])
    risk = np.array([0.7, 0.7, 0.1, 0.7, 0.4])
    subjects = pd.DataFrame({"subjectid": [1, 1, 2, 2, 3], "y_true": truth})
    draws = _generate_bootstrap_indices(subjects, 81, stratified=False, seed=0)
    assert any(len(set(sample)) < len(sample) for sample in draws)
    for sample in draws:
        assert np.count_nonzero(sample == 0) == np.count_nonzero(sample == 1)
        assert np.count_nonzero(sample == 2) == np.count_nonzero(sample == 3)
    expected = []
    for rows in draws:
        sampled_truth, sampled_risk = truth[rows], risk[rows]
        ap = average_precision_score(sampled_truth, sampled_risk) if sampled_truth.any() else np.nan
        roc = roc_auc_score(sampled_truth, sampled_risk) if np.unique(sampled_truth).size == 2 else np.nan
        expected.append([ap, roc])
    np.testing.assert_allclose(_bootstrap_rank_metrics(truth, [risk], draws)[0], expected, atol=1e-12)


@pytest.mark.parametrize(
    "change,error",
    [
        ("duplicate", "one score row"),
        ("wrong_patient", "Score patients differ"),
        ("wrong_asa_class", "fixed classification"),
        ("wrong_sas_direction", "Score orientation"),
        ("wrong_spark_class", "fixed classification"),
        ("missing_spark_class", "fixed classification"),
    ],
)
def test_rejects_mismatched_scores(study_inputs, change, error):
    scope, scores, predictions = study_inputs
    if change == "duplicate":
        scores = pd.concat([scores, scores.iloc[[0]]], ignore_index=True)
    elif change == "wrong_patient":
        scores.loc[scores.index[0], "subjectid"] = 201
    elif change == "wrong_asa_class":
        scores.loc[scores.comparator.eq("asa") & scores.score.eq(3), "positive"] = 0
    elif change == "wrong_sas_direction":
        mask = scores.comparator.eq("sas")
        scores.loc[mask, "risk_score"] = scores.loc[mask, "score"]
    else:
        scores.loc[scores.comparator.eq("spark") & scores.score.eq(40), "positive"] = (
            0 if change == "wrong_spark_class" else None
        )
    with pytest.raises(ValueError, match=error):
        evaluate_scope(scope, scores, predictions, n_bootstrap=4)


def test_rejects_saved_predictions_with_fold_disagreement(study_inputs):
    scope, scores, predictions = study_inputs
    key = ("xgboost", "any_aki", "non_windowed", "preop_only")
    frame = predictions[key].df.copy()
    frame.loc[frame.caseid.eq(3), "outer_fold_id"] = 2
    predictions[key] = replace(predictions[key], df=frame)
    with pytest.raises(ValueError, match="labels or folds differ"):
        evaluate_scope(scope, scores, predictions, n_bootstrap=4)

    frame.loc[frame.caseid.eq(1), "outer_fold_id"] = 2
    with pytest.raises(ValueError, match="patients crossing outer folds"):
        evaluate_scope(scope, scores, predictions, n_bootstrap=4)


def test_unavailable_and_single_class_comparators_are_reported(study_inputs):
    scope, scores, predictions = study_inputs
    scores.loc[scores.comparator.eq("sas"), "status"] = "missing"
    scores.loc[scores.comparator.eq("spark") & scores.caseid.isin([2, 4]), "status"] = "missing"
    metrics, deltas, coverage = evaluate_scope(scope, scores, predictions, n_bootstrap=4)
    assert coverage.loc[coverage.comparator.eq("sas"), "status"].tolist() == ["unavailable", "unavailable"]
    assert coverage.loc[coverage.comparator.eq("spark"), "status"].item() == "single_class"
    assert not metrics.comparator.eq("sas").any()
    spark_deltas = deltas[deltas.comparator.eq("spark")]
    assert spark_deltas.delta.isna().all()
    assert spark_deltas.n_bootstrap_valid.eq(0).all()


def test_broader_icu_accepts_only_asa_and_sas(study_inputs):
    _, scores, predictions = study_inputs
    scope = "icu_waveform_sensitivity"
    icu_predictions = {
        key: replace(prediction, cohort_scope=scope)
        for key, prediction in predictions.items() if key[1] == "icu_admission"
    }
    metrics, deltas, coverage = evaluate_scope(
        scope, scores[scores.comparator.ne("spark")], icu_predictions, n_bootstrap=4,
    )
    for result in (metrics, deltas, coverage):
        assert set(result.outcome) == {"icu_admission"}
        assert set(result.comparator) == {"asa", "sas"}
    with pytest.raises(ValueError, match="one score row"):
        evaluate_scope(scope, scores, icu_predictions, n_bootstrap=4)


def test_scope_unavailable_before_loading_any_predictions(tmp_path, monkeypatch):
    from reporting import eeg_study

    monkeypatch.setattr(eeg_study, "_scope_inputs", lambda *args, **kwargs: pytest.fail("Opened an unsealed scope"))
    with pytest.raises(ScopeUnavailableError, match="Missing definitive EEG run manifest"):
        load_scope_predictions(tmp_path, "main_shared")

    root = tmp_path / "results/catch22/experiments/main_shared/nested_cv"
    root.mkdir(parents=True)
    manifest = root / "run_manifest.json"
    manifest.write_text(json.dumps({"status": "running"}))
    with pytest.raises(ScopeUnavailableError, match="is running"):
        load_scope_predictions(tmp_path, "main_shared")

    manifest.write_text(json.dumps({"status": "validated", "study_profile": "eeg", "diagnostic": True}))
    with pytest.raises(ValueError, match="native amplitude-harmonized definitive"):
        load_scope_predictions(tmp_path, "main_shared")


def test_scope_unavailable_while_comparison_inventory_is_pending(tmp_path, monkeypatch):
    from reporting import eeg_study

    monkeypatch.setattr(eeg_study, "_scope_inputs", lambda *args, **kwargs: pytest.fail("Opened an unsealed scope"))
    root = tmp_path / "results/catch22/experiments/main_shared/nested_cv"
    (root / "tables").mkdir(parents=True)
    (root / "run_manifest.json").write_text(json.dumps({
        "status": "validated", "diagnostic": False, "study_profile": "eeg", "cohort_scope": "main_shared",
        "validation_scheme": "nested_cv", "manifest_cohort_id": "eeg_main_shared_amplitude_harmonized_v1",
    }))
    comparison = root / "tables/comparison_inventory.json"
    with pytest.raises(ScopeUnavailableError, match="Missing definitive EEG comparison inventory"):
        load_scope_predictions(tmp_path, "main_shared")
    comparison.write_text(json.dumps({"comparison_status": "partial"}))
    with pytest.raises(ScopeUnavailableError, match="comparisons are incomplete"):
        load_scope_predictions(tmp_path, "main_shared")
    comparison.write_text(json.dumps({"comparison_status": None}))
    with pytest.raises(ValueError, match="Unknown EEG comparison inventory status") as exc:
        load_scope_predictions(tmp_path, "main_shared")
    assert not isinstance(exc.value, ScopeUnavailableError)


def test_scope_load_uses_only_verified_whole_operation_configurations(tmp_path, monkeypatch, study_inputs):
    from data_preparation.artifact_metadata import file_sha256
    from reporting import eeg_study

    def write(relative, data):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
        return path

    scope, _, predictions = study_inputs
    preflight = write("control/eeg_split_preflight.json", {"status": "validated"})
    protocol = {"protocol": "eeg-qc-amplitude-v1"}
    write("pilot/protocol_freeze.json", {
        "protocol": protocol, "sampling_protocol": "harmonized-v1",
        "inventory_sha256": "inventory", "track_catalog_sha256": "tracks",
    })
    write("data/processed/eeg_attrition.json", {"case_audit_sha256": "case-audit"})
    confirmation = {
        "status": "confirmed", "protocol": protocol["protocol"], "sampling_protocol": "harmonized-v1",
        "split_preflight_sha256": file_sha256(preflight), "case_audit_sha256": "case-audit",
        "scopes": {scope: {"selected_case_hash": "roster"}},
        "source_fingerprints": {
            "track_catalog_sha256": "tracks", "source_hashes": {"vitaldb_inventory_sha256": "inventory"},
        },
    }
    write("control/eeg_amplitude_cohort_confirmation.json", confirmation)
    root = "results/catch22/experiments/main_shared/nested_cv"
    write(f"{root}/run_manifest.json", {
        "status": "validated", "diagnostic": False, "study_profile": "eeg", "cohort_scope": scope,
        "validation_scheme": "nested_cv", "manifest_cohort_id": "eeg_main_shared_amplitude_harmonized_v1",
        "eeg_split_preflight_sha256": file_sha256(preflight), "study_identity": {},
        "branch_rosters": {"non_windowed": {"selected_case_hash": "roster"}},
    })
    write(f"{root}/tables/comparison_inventory.json", {"comparison_status": "complete"})

    monkeypatch.setattr(eeg_study, "_saved_waveform_sampling", lambda *args: {
        "protocol": "harmonized-v1", "waveform_source": "physionet-vitaldb-1.0.0-native",
    })
    extra = ("ebm", "any_aki", "windowed", "eeg_only")
    metric_rows = [
        dict(zip(("model_type", "outcome", "branch", "feature_set"), key, strict=True), prediction_content_hash="/".join(key))
        for key in predictions
    ]
    monkeypatch.setattr(eeg_study, "_scope_inputs", lambda *args, **kwargs: {
        "predictions": predictions | {extra: None}, "metrics": pd.DataFrame(metric_rows),
    })
    monkeypatch.setattr(eeg_study, "_attrition_sources", lambda *args: None)
    selected, provenance = load_scope_predictions(tmp_path, scope)
    assert selected.keys() == predictions.keys()
    assert set(provenance["prediction_content_sha256"]) == {"/".join(key) for key in predictions}
    assert provenance["selected_case_hash"] == "roster"
    assert provenance["native_inventory_sha256"] == "inventory"

    confirmation["source_fingerprints"]["source_hashes"]["vitaldb_inventory_sha256"] = "unrelated"
    write("control/eeg_amplitude_cohort_confirmation.json", confirmation)
    monkeypatch.setattr(eeg_study, "_scope_inputs", lambda *args, **kwargs: pytest.fail("Opened a mixed scope"))
    with pytest.raises(ValueError, match="cohort confirmation disagrees"):
        load_scope_predictions(tmp_path, scope)
