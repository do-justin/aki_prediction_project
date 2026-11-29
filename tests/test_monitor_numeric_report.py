from pathlib import Path

from docx import Document
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from data_preparation.artifact_metadata import file_sha256
from experimental.monitor_numeric import report
from experimental.monitor_numeric.extraction import NUMERIC_COLUMNS
from results_recreation.metrics_summary import ValidationError


def _prediction_paths(root: Path, *, cohort_scope="main_shared", outcome="any_aki",
                      model_type="logistic_regression", diagnostic=True) -> dict:
    labels = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    base = pd.DataFrame({
        "caseid": range(1, 9), "subjectid": [100, 100, 101, 102, 103, 104, 105, 106],
        "y_true": labels, "threshold": [.5] * 5 + [.4] * 3,
        "fold": [0, 0, 0, 0, 0, 1, 1, 1] if diagnostic else [0, 0, 1, 1, 2, 3, 4, 4],
        "repeat_id": 0, "is_oof": True, "outcome": outcome, "branch": "non_windowed",
        "model_name": "Logistic regression" if model_type == "logistic_regression" else report.FAMILIES[model_type],
        "model_type": model_type, "pipeline": "step_07_train_evaluate_nested_cv", "cohort_scope": cohort_scope,
        "validation_scheme": "nested_cv", "diagnostic": diagnostic,
    })
    base["outer_fold_id"] = base["fold"]
    risk = {
        report.P: [0.4, 0.5, 0.6, 0.8, 0.3, 0.2, 0.1, 0.9],
        report.PW: [0.1, 0.4, 0.5, 0.3, 0.7, 0.6, 0.9, 0.2],
        report.PN: [0.1, 0.7, 0.5, 0.2, 0.8, 0.6, 0.4, 0.3],
        report.PNW: [0.1, 0.3, 0.9, 0.8, 0.7, 0.5, 0.4, 0.2],
    }

    paths = {}
    for index, arm in enumerate(report.ARMS):
        fit = root / arm
        (fit / "artifacts").mkdir(parents=True)
        for name in ("calibration.json", "threshold.json"):
            (fit / "artifacts" / name).write_text("{}\n")
        path = fit / "predictions" / "test.csv"
        path.parent.mkdir()
        frame = base.assign(feature_set=arm, y_prob_raw=risk[arm], y_prob_calibrated=risk[arm])
        frame["y_pred_label"] = frame["y_prob_calibrated"].ge(frame["threshold"]).astype(int)
        frame.sample(frac=1, random_state=index).to_csv(path, index=False)
        paths[outcome, model_type, arm] = path
    return paths


def test_report_uses_paired_patient_draws_and_exports_one_display(tmp_path):
    paths = _prediction_paths(tmp_path / "models")
    output = tmp_path / "report"
    manifest = report.build_report(paths, output, diagnostic=True, bootstrap_replicates=40)
    assert manifest["diagnostic"] is True
    assert manifest["cohort_scope"] == "main_shared"
    assert len(manifest["bootstrap"]["draw_sha256"]["any_aki"]) == 64
    assert manifest["artifact_sha256"]["performance_table.docx"] == file_sha256(output / "performance_table.docx")
    assert len(Document(output / "performance_table.docx").tables) == 1

    metrics = pd.read_csv(output / "model_metrics.csv").set_index("feature_set")
    assert set(metrics.index) == set(report.ARMS)
    assert set(report.METRIC_COLUMNS).issubset(metrics.columns)
    assert metrics["diagnostic"].all()
    assert (metrics["n_patients"] == 7).all()

    contrasts = pd.read_csv(output / "paired_contrasts.csv")
    assert len(contrasts) == 8
    assert set(contrasts["contrast"]) == set(report.CONTRASTS)
    primary = contrasts.loc[contrasts["contrast"].eq(report.PRIMARY_CONTRAST)].set_index("metric")

    n = pd.read_csv(paths["any_aki", "logistic_regression", report.PN]).sort_values("caseid").reset_index(drop=True)
    w = pd.read_csv(paths["any_aki", "logistic_regression", report.PNW]).sort_values("caseid").reset_index(drop=True)
    patients = n.groupby("subjectid", sort=False).indices
    rng = np.random.default_rng(0)
    draws = [np.concatenate([patients[patient] for patient in rng.choice(list(patients), size=len(patients), replace=True)])
             for _ in range(40)]
    for metric, score in (("auprc", average_precision_score), ("auroc", roc_auc_score)):
        assert primary.loc[metric, "difference"] == pytest.approx(
            score(w["y_true"], w["y_prob_calibrated"]) - score(n["y_true"], n["y_prob_calibrated"])
        )
        differences = [
            score(w.iloc[draw]["y_true"], w.iloc[draw]["y_prob_calibrated"])
            - score(n.iloc[draw]["y_true"], n.iloc[draw]["y_prob_calibrated"])
            for draw in draws if (
                n.iloc[draw]["y_true"].any() if metric == "auprc" else n.iloc[draw]["y_true"].nunique() == 2
            )
        ]
        assert primary.loc[metric, "bootstrap_valid"] == len(differences)
        np.testing.assert_allclose(primary.loc[metric, ["lower", "upper"]].to_numpy(dtype=float),
                                   np.percentile(differences, [2.5, 97.5]))

    dictionary = pd.read_csv(output / "predictor_dictionary.csv")
    assert dictionary["feature"].tolist() == list(NUMERIC_COLUMNS)
    assert dictionary["vitaldb_track"].nunique() == 16
    assert "software verification" in (output / "manuscript_handoff.md").read_text()


@pytest.mark.parametrize("scope,outcome", [("main_shared", "any_aki"), ("icu_waveform_sensitivity", "icu_admission")])
def test_parallel_report_preserves_serial_bootstrap_and_paired_outputs(tmp_path, scope, outcome):
    paths = _prediction_paths(tmp_path / "models", cohort_scope=scope, outcome=outcome)
    kwargs = {"diagnostic": True, "bootstrap_replicates": 40, "cohort_scope": scope}
    serial = report.build_report(paths, tmp_path / "serial", **kwargs)
    parallel = report.build_report(paths, tmp_path / "parallel", bootstrap_workers=3, **kwargs)
    assert serial["bootstrap"] == parallel["bootstrap"]
    for name in ("model_metrics.csv", "paired_contrasts.csv", "performance_table.md"):
        assert serial["artifact_sha256"][name] == parallel["artifact_sha256"][name]


@pytest.mark.parametrize("column,value", [("y_true", 1), ("subjectid", 900), ("outer_fold_id", 1)])
def test_report_rejects_unmatched_identity_before_publishing(tmp_path, column, value):
    paths = _prediction_paths(tmp_path / "models")
    path = paths["any_aki", "logistic_regression", report.PNW]
    frame = pd.read_csv(path)
    # Use the only operation for its patient so a fold change tests cross-fit alignment.
    index = frame["caseid"].eq(4)
    frame.loc[index, column] = value
    if column == "outer_fold_id":
        frame.loc[index, "fold"] = value
    frame.to_csv(path, index=False)
    output = tmp_path / "report"
    with pytest.raises(ValidationError, match="Unmatched cases, labels, patients or outer folds"):
        report.build_report(paths, output, diagnostic=True, bootstrap_replicates=2)
    assert not output.exists()


def test_report_requires_all_arms_including_for_diagnostic(tmp_path):
    paths = _prediction_paths(tmp_path / "models")
    paths.pop(("any_aki", "logistic_regression", report.P))
    output = tmp_path / "report"
    with pytest.raises(ValidationError, match="all four arms"):
        report.build_report(paths, output, diagnostic=True, bootstrap_replicates=2)
    assert not output.exists()


@pytest.mark.parametrize("scope,outcome", [("main_shared", "any_aki"), ("icu_waveform_sensitivity", "icu_admission")])
def test_reconciles_reference_summary_metrics_and_draw_identity(tmp_path, scope, outcome):
    paths = _prediction_paths(tmp_path / "models", cohort_scope=scope, outcome=outcome)
    sets, rosters = report._load_matched_sets(paths, diagnostic=True, expected_predictions=None, cohort_scope=scope)
    performance, _, draw_hashes = report._evaluate(sets, rosters, replicates=40, seed=0)
    baseline = performance.loc[performance["feature_set"].isin((report.P, report.PW))]
    reference = baseline.assign(
        model_name="Logistic regression", cohort_scope=scope, branch="non_windowed",
        validation_scheme="nested_cv", analysis_status="definitive", bootstrap_replicates=5000,
        bootstrap_seed=0, bootstrap_stratified=False, uncertainty_protocol_version=3,
        bootstrap_draw_hash=draw_hashes[outcome],
    ).drop(columns="model_type")
    summary = tmp_path / "metrics_summary.csv"
    reference.to_csv(summary, index=False)
    saved = pd.read_csv(summary)
    report._reconcile_reference(performance, saved, draw_hashes, cohort_scope=scope)

    changed = saved.assign(auprc_lower=saved["auprc_lower"] + .01)
    with pytest.raises(ValidationError, match="differs.*auprc_lower"):
        report._reconcile_reference(performance, changed, draw_hashes, cohort_scope=scope)
    changed = saved.assign(bootstrap_draw_hash="changed")
    with pytest.raises(ValidationError, match="bootstrap draws differ"):
        report._reconcile_reference(performance, changed, draw_hashes, cohort_scope=scope)

    if scope == "icu_waveform_sensitivity":
        with pytest.raises(ValidationError, match="Missing matched icu_waveform_sensitivity"):
            report._reconcile_reference(performance, saved.assign(cohort_scope="main_shared"),
                                        draw_hashes, cohort_scope=scope)


def test_broader_icu_report_labels_outputs(tmp_path):
    scope = "icu_waveform_sensitivity"
    paths = _prediction_paths(tmp_path / "models", cohort_scope=scope, outcome="icu_admission")
    output = tmp_path / "report"
    manifest = report.build_report(paths, output, diagnostic=True, bootstrap_replicates=20, cohort_scope=scope)
    assert manifest["cohort_scope"] == scope
    assert set(manifest["bootstrap"]["draw_sha256"]) == {"icu_admission"}
    for file in ("model_metrics.csv", "paired_contrasts.csv"):
        table = pd.read_csv(output / file)
        assert table["cohort_scope"].eq(scope).all()
        assert table["outcome"].eq("icu_admission").all()
    assert "broader ICU cohort" in (output / "performance_table.md").read_text()
    assert "broader ICU cohort" in (output / "manuscript_handoff.md").read_text()


def test_broader_icu_definitive_loader_requires_all_families_and_rejects_shared_baseline(tmp_path):
    scope = "icu_waveform_sensitivity"
    paths = {}
    for family in report.FAMILIES:
        paths.update(_prediction_paths(tmp_path / family, cohort_scope=scope, outcome="icu_admission",
                                       model_type=family, diagnostic=False))
    kwargs = {"diagnostic": False, "expected_predictions": None, "cohort_scope": scope}
    sets, rosters = report._load_matched_sets(paths, **kwargs)
    assert set(sets) == set(paths)
    assert set(rosters) == {"icu_admission"}
    without_ebm = {key: path for key, path in paths.items() if key[1] != "ebm"}
    with pytest.raises(ValidationError, match="all four arms"):
        report._load_matched_sets(without_ebm, **kwargs)
    main_paths = _prediction_paths(tmp_path / "main", outcome="icu_admission", diagnostic=False)
    key = ("icu_admission", "logistic_regression", report.P)
    with pytest.raises(ValidationError, match="outer-test predictions for icu_waveform_sensitivity"):
        report._load_matched_sets({**paths, key: main_paths[key]}, **kwargs)
