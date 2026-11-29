import numpy as np
import pandas as pd
import pytest

from experimental.monitor_numeric.extraction import NUMERIC_COLUMNS
from experimental.monitor_numeric.reference import NUMERIC_ARMS
from experimental.monitor_numeric.study import _priority_blocker, _record
from model_creation import utils, validation


def test_numeric_membership_requires_opt_in_and_exact_schema(monkeypatch):
    waveforms = [f"{prefix}_{name}" for prefix in utils.EEG_WAVEFORM_PREFIXES.values()
                 for name in utils.catch24_descriptor_names()]
    frame = pd.DataFrame(np.nan, index=range(2), columns=[*waveforms, "age", *NUMERIC_COLUMNS])
    monkeypatch.setenv("AKI_STUDY_PROFILE", "eeg")
    original = utils.get_feature_sets(frame, branch="non_windowed")
    assert all(arm not in original for arm in NUMERIC_ARMS)
    monkeypatch.setenv("AKI_MONITOR_NUMERIC", "1")
    features = utils.get_feature_sets(frame.assign(BIS_SQI=1, raw_records=10), branch="non_windowed")
    assert {arm: features[arm] for arm in original} == original
    assert features[NUMERIC_ARMS[0]] == ["age", *NUMERIC_COLUMNS]
    assert features[NUMERIC_ARMS[1]] == ["age", *NUMERIC_COLUMNS, *original["all_five_waveforms"]]
    with pytest.raises(ValueError, match="registered"):
        utils.get_feature_sets(frame.assign(num_unregistered=1), branch="non_windowed")
    with pytest.raises(ValueError, match="registered"):
        utils.get_feature_sets(frame.assign(**{NUMERIC_COLUMNS[0]: "invalid"}), branch="non_windowed")


def test_frozen_split_mode_uses_existing_cache_and_never_regenerates(tmp_path, monkeypatch):
    y = pd.Series([0, 1] * 10)
    groups = pd.Series(range(len(y)))
    frame = pd.DataFrame({"x": np.arange(len(y))})
    monkeypatch.setenv("AKI_SPLIT_CACHE_DIR", str(tmp_path))
    expected, _ = validation.build_cv_splits(frame, y, groups, 2, 42)
    path, = tmp_path.glob("*.json")
    monkeypatch.setenv("AKI_REQUIRE_FROZEN_SPLITS", "1")
    received, _ = validation.build_cv_splits(frame, y, groups, 2, 42)
    assert [(a.tolist(), b.tolist()) for a, b in expected] == [
        (a.tolist(), b.tolist()) for a, b in received
    ]
    validation._balanced_grouped_splits.cache_clear()
    path.write_text("invalid")
    with pytest.raises(ValueError, match="Missing or invalid frozen split cache"):
        validation.build_cv_splits(frame, y, groups, 2, 42)
    assert path.read_text() == "invalid"


def test_definitive_run_preserves_eeg_and_clinical_priority(tmp_path):
    eeg = tmp_path / "eeg"
    status = eeg / "control/eeg-supervisor.status"
    status.parent.mkdir(parents=True)
    clinical = tmp_path / "clinical"
    status.write_text("status=running\n")
    assert "EEG" in _priority_blocker(eeg, clinical)
    status.write_text("status=completed\n")
    assert "clinical" in _priority_blocker(eeg, clinical)
    manifest = clinical / "evaluation_manifest.json"
    scopes = {"main_shared": {"status": "evaluated"}, "icu_waveform_sensitivity": {"status": "blocked"}}
    _record(manifest, {"scopes": scopes})
    assert "both scopes" in _priority_blocker(eeg, clinical)
    scopes["icu_waveform_sensitivity"]["status"] = "evaluated"
    _record(manifest, {"scopes": scopes})
    assert _priority_blocker(eeg, clinical) is None


def test_cpu_budget_defaults_to_available_and_bounds_extraction(monkeypatch):
    from experimental.monitor_numeric.study import _arguments

    monkeypatch.setattr("runtime_resources.available_cpu_count", lambda: 64)
    defaults = _arguments(["run"])
    assert (defaults.cpu_budget, defaults.workers) == (64, 64)
    capped = _arguments(["run", "--cpu-budget", "16", "--workers", "4"])
    assert (capped.cpu_budget, capped.workers) == (16, 4)
    with pytest.raises(SystemExit):
        _arguments(["run", "--cpu-budget", "16", "--workers", "17"])


def test_definitive_dispatch_shares_budget_and_preserves_model_settings(tmp_path, monkeypatch):
    from itertools import product
    from types import SimpleNamespace

    from data_preparation.artifact_metadata import metadata_path_for
    from experimental.monitor_numeric import report, study
    from data_preparation.cohort_scopes import SCOPE_OUTCOMES
    from experimental.monitor_numeric.reference import BASELINES, FAMILIES, POLICY_FIELDS, results_path
    from model_creation import config_scheduler, run_inventory

    matrix = tmp_path / "inputs.csv"
    matrix.write_text("caseid,subjectid,eligible_icu_admission,y_icu_admit,eligible_any_aki,aki_label\n"
                      "1,101,1,0,1,0\n2,102,1,1,1,1\n")
    metadata_path_for(matrix).write_text("{}")
    arms = BASELINES + NUMERIC_ARMS
    membership = dict.fromkeys(arms, [])
    scope = "main_shared"
    outcomes = SCOPE_OUTCOMES[scope]
    reference = SimpleNamespace(membership=membership, root=tmp_path / "reference", cohort_scope=scope,
                                outcomes=outcomes)
    policies = {}
    for family, threads, blas in (("logistic_regression", 12, 4), ("xgboost", 4, 1), ("ebm", 12, 1)):
        policies[family] = {
            **dict.fromkeys(POLICY_FIELDS, "fixed"), "threads_per_model": threads,
            "thread_environment": {
                "OPENBLAS_NUM_THREADS": str(blas), "MKL_NUM_THREADS": str(blas),
                "OMP_NUM_THREADS": str(threads), "NUMBA_NUM_THREADS": str(threads),
            },
        }
    refs = {(outcome, family, arm): {"validation_fingerprint": policies[family],
                                     "prediction_path": f"{outcome}/{family}/{arm}/test.csv"}
            for outcome, family, arm in product(outcomes, FAMILIES, BASELINES)}
    monkeypatch.setenv("AKI_REQUIRE_FROZEN_SPLITS", "0")
    monkeypatch.setattr("runtime_resources.available_cpu_count", lambda: 64)
    monkeypatch.setattr("model_creation.experiment_queue.available_cpu_count", lambda: 64)
    monkeypatch.setattr(study, "_check_preparation", lambda *_: matrix)
    monkeypatch.setattr(study, "_copy_frozen_splits", lambda *_: None)
    monkeypatch.setattr(study, "_plan_folds",
                        lambda *_, **__: dict.fromkeys(outcomes, {"fold_assignment_hash": "frozen"}))
    monkeypatch.setattr(utils, "get_feature_sets", lambda *_, **__: membership)

    def fingerprint(**params):
        return {**params, **policies[params["model_type"]]}

    monkeypatch.setattr(validation, "build_validation_fingerprint", fingerprint)
    monkeypatch.setattr(run_inventory, "verify_completed_configuration",
                        lambda directory, **kwargs: {"prediction_path": str(directory / "predictions/test.csv")})

    def dispatch(jobs, *, output_dir, cpu_budget, on_finished):
        assert cpu_budget == 64
        assert len(jobs) == 12
        assert {job.key.rsplit("/", 1)[-1] for job in jobs} == set(NUMERIC_ARMS)
        records = []
        for job in reversed(jobs):
            cli = job.command
            assert job.cpu_reservation == (18 if job.family == "ebm" else 20)
            for option, value in (("--max-workers", "5"), ("--n-trials", "50"), ("--outer-folds", "5"),
                                  ("--inner-folds", "3"), ("--calibration-folds", "5"),
                                  ("--threads-per-model", str(policies[job.family]["threads_per_model"]))):
                assert cli[cli.index(option) + 1] == value
            assert job.env["AKI_EXPECTED_FOLD_HASH"] == "frozen"
            record = {"key": job.key, "exit_code": 0}
            on_finished(record)
            records.append(record)
        return records

    def check_report(paths, directory, **kwargs):
        assert len(paths) == 24
        assert kwargs["bootstrap_workers"] == 64
        assert kwargs["bootstrap_replicates"] == 5000

    monkeypatch.setattr(config_scheduler, "run_configurations", dispatch)
    monkeypatch.setattr(report, "build_report", check_report)
    study._fit_and_report(tmp_path, reference, refs, diagnostic=False, cpu_budget=64)
    expected_order = product(outcomes, FAMILIES, NUMERIC_ARMS)
    records = study.read_json(tmp_path / "control/fit_inventory.json")["new_fits"]
    assert [record["prediction_path"] for record in records] == [
        str(study.model_dir(tmp_path / results_path(scope), *key) / "predictions/test.csv") for key in expected_order
    ]


def test_cohort_option_has_own_root_and_protects_existing_main(tmp_path):
    from experimental.monitor_numeric.study import _arguments, _output_root, STUDY_NAMES

    main = _arguments(["verify"])
    broad = _arguments(["verify", "--cohort-scope", "icu_waveform_sensitivity"])
    assert main.cohort_scope == "main_shared"
    assert main.output_root.name == STUDY_NAMES[main.cohort_scope]
    assert broad.output_root.name == STUDY_NAMES[broad.cohort_scope]
    assert broad.output_root != main.output_root
    _record(tmp_path / "control/supplement.json", {"study": STUDY_NAMES[main.cohort_scope]})
    with pytest.raises(ValueError, match="different monitor-numeric cohort"):
        _output_root(tmp_path, cohort_scope=broad.cohort_scope)
    with pytest.raises(SystemExit):
        _arguments(["verify", "--cohort-scope", "mortality_waveform_sensitivity"])


def test_broader_scope_builds_only_icu_folds_including_unascertained_aki(tmp_path, monkeypatch):
    from experimental.monitor_numeric.reference import ReferenceStudy
    from experimental.monitor_numeric.study import _plan_folds

    scope = "icu_waveform_sensitivity"
    reference = ReferenceStudy(tmp_path, tmp_path / "matrix.csv", tmp_path / "roster.json",
                               {}, {}, {}, {}, (), scope)
    waveforms = [f"{prefix}_{name}" for prefix in utils.EEG_WAVEFORM_PREFIXES.values()
                 for name in utils.catch24_descriptor_names()]
    frame = pd.DataFrame(1.0, index=range(24), columns=waveforms).assign(
        caseid=range(24), subjectid=np.arange(24) // 2,
        age=60, eligible_icu_admission=1, y_icu_admit=np.arange(24) // 2 % 2,
        eligible_any_aki=0, aki_label=np.nan,
    )
    monkeypatch.setenv("AKI_STUDY_PROFILE", "eeg")
    plan = _plan_folds(frame, reference, diagnostic=True)
    assert set(plan) == {"icu_admission"}
    assert sorted(case for fold in plan["icu_admission"]["outer_test_caseids"] for case in fold) == list(range(24))


def test_broader_reference_attestation_uses_own_scope(tmp_path, monkeypatch):
    from itertools import product

    from experimental.monitor_numeric.reference import (
        BASELINES, FAMILIES, POLICY_FIELDS, REFERENCE_REVISION, REPORT_SETTINGS, VALIDATION_SETTINGS,
        ReferenceStudy, model_dir, results_path, validate_reference_fits,
    )
    from model_creation import run_inventory

    scope = "icu_waveform_sensitivity"
    outcome = "icu_admission"
    hashes = {field: field for field in ("split_preflight", "reference_matrix", "reference_sidecar")}
    plans = {outcome: {"fold_assignment_hash": "outer"}}
    matrix = tmp_path / "matrix.csv"
    matrix.write_text("caseid\n1\n")
    reference = ReferenceStudy(tmp_path, matrix, tmp_path / "roster.json", {}, plans, {}, hashes, (1,), scope)
    results = tmp_path / results_path(scope)
    cards, expected = [], {}
    for family, arm in product(FAMILIES, BASELINES):
        fingerprint = {
            **dict.fromkeys(POLICY_FIELDS, "fixed"),
            "outcome": outcome, "model_type": family, "feature_set": arm, "branch": "non_windowed",
            "cohort_scope": scope, "code_revision": REFERENCE_REVISION, "n_trials": 50,
            "diagnostic": False, "base_random_state": 42, "preserve_nan": True,
            "dataset_hash": hashes["reference_matrix"], "eeg_input_provenance_sha256": hashes["reference_sidecar"],
            "fold_assignment_hash": plans[outcome]["fold_assignment_hash"], **VALIDATION_SETTINGS,
        }
        directory = model_dir(results, outcome, family, arm)
        record = {"validation_fingerprint": fingerprint}
        expected[directory] = record
        cards.append({"outcome": outcome, "model_type": family, "feature_set": arm, "branch": "non_windowed",
                      "completed_reference": record, "status": "completed"})
    manifest = {
        "status": "validated", "manifest_cohort_id": "eeg_icu_waveform_sensitivity_amplitude_harmonized_v1",
        "cohort_scope": scope, "diagnostic": False, "validation_scheme": "nested_cv",
        "study_identity": {"code_revision": REFERENCE_REVISION}, "eeg_split_preflight_sha256": hashes["split_preflight"],
        "reporting": REPORT_SETTINGS, "configurations": cards, **VALIDATION_SETTINGS,
    }
    path = results / "run_manifest.json"
    _record(path, manifest)
    monkeypatch.setattr(run_inventory, "verify_completed_configuration",
                        lambda directory, **kwargs: expected[directory])
    records, attestation = validate_reference_fits(reference, require_validated=True)
    assert len(records) == 6 and attestation["path"] == str(path)
    cards[0]["completed_reference"]["validation_fingerprint"]["cohort_scope"] = "main_shared"
    _record(path, manifest)
    with pytest.raises(ValueError, match="Unexpected reference validation fingerprint"):
        validate_reference_fits(reference, require_validated=True)


def test_broader_runner_dispatches_six_fits_and_reports_all_four_arms(tmp_path, monkeypatch):
    from itertools import product

    from data_preparation.artifact_metadata import metadata_path_for
    from experimental.monitor_numeric import report, study
    from experimental.monitor_numeric.reference import (
        BASELINES, FAMILIES, POLICY_FIELDS, ReferenceStudy, results_path,
    )
    from model_creation import config_scheduler, run_inventory

    scope = "icu_waveform_sensitivity"
    outcome = "icu_admission"
    matrix = tmp_path / "inputs.csv"
    matrix.write_text("caseid,subjectid,eligible_icu_admission,y_icu_admit\n1,101,1,0\n2,102,1,1\n")
    metadata_path_for(matrix).write_text("{}")
    arms = BASELINES + NUMERIC_ARMS
    membership = dict.fromkeys(arms, [])
    reference = ReferenceStudy(tmp_path / "reference", matrix, tmp_path / "roster.json",
                               membership, {}, {}, {}, (1, 2), scope)
    policy = {**dict.fromkeys(POLICY_FIELDS, "fixed"),                 "threads_per_model": 2, "thread_environment": {"OPENBLAS_NUM_THREADS": "1"}}
    refs = {(outcome, family, arm): {
        "validation_fingerprint": policy, "prediction_path": f"{family}/{arm}/test.csv",
    } for family, arm in product(FAMILIES, BASELINES)}
    monkeypatch.setenv("AKI_REQUIRE_FROZEN_SPLITS", "0")
    monkeypatch.setattr(study, "_check_preparation", lambda *_: matrix)
    monkeypatch.setattr(study, "_copy_frozen_splits", lambda *_: None)
    monkeypatch.setattr(study, "_plan_folds", lambda *_, **__: {outcome: {"fold_assignment_hash": "frozen"}})
    monkeypatch.setattr(utils, "get_feature_sets", lambda *_, **__: membership)
    monkeypatch.setattr(validation, "build_validation_fingerprint", lambda **kw: {**kw, **policy})
    monkeypatch.setattr("runtime_resources.available_cpu_count", lambda: 64)
    monkeypatch.setattr("model_creation.experiment_queue.available_cpu_count", lambda: 64)
    monkeypatch.setattr(run_inventory, "verify_completed_configuration",
                        lambda directory, **kwargs: {"prediction_path": str(directory / "predictions/test.csv")})
    fitted = []

    def dispatch(jobs, *, output_dir, cpu_budget, on_finished):
        assert cpu_budget == 64
        records = []
        for job in jobs:
            cli = job.command
            assert cli[cli.index("--cohort-scope") + 1] == scope
            fitted.append((cli[cli.index("--outcome") + 1], job.family, cli[cli.index("--feature_set") + 1]))
            record = {"key": job.key, "exit_code": 0}
            on_finished(record)
            records.append(record)
        return records

    monkeypatch.setattr(config_scheduler, "run_configurations", dispatch)

    calls = []

    def capture_report(paths, directory, **kwargs):
        assert set(paths) == {(outcome, family, arm) for family, arm in product(FAMILIES, arms)}
        assert directory == tmp_path / study._report_path(scope)
        assert kwargs["cohort_scope"] == scope
        assert kwargs["reference_summary"] == reference.root / results_path(scope) / "tables/metrics_summary.csv"
        calls.append(True)

    monkeypatch.setattr(report, "build_report", capture_report)
    study._fit_and_report(tmp_path, reference, refs, diagnostic=False, cpu_budget=64)
    assert calls == [True]
    assert len(fitted) == 6
    assert set(fitted) == {(outcome, family, arm) for family, arm in product(FAMILIES, NUMERIC_ARMS)}
