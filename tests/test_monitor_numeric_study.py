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
    from experimental.monitor_numeric.reference import BASELINES, FAMILIES, OUTCOMES, POLICY_FIELDS
    from model_creation import config_scheduler, run_inventory

    matrix = tmp_path / "inputs.csv"
    matrix.write_text("caseid,subjectid,eligible_icu_admission,y_icu_admit,eligible_any_aki,aki_label\n"
                      "1,101,1,0,1,0\n2,102,1,1,1,1\n")
    metadata_path_for(matrix).write_text("{}")
    arms = BASELINES + NUMERIC_ARMS
    membership = dict.fromkeys(arms, [])
    reference = SimpleNamespace(membership=membership, root=tmp_path / "reference")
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
            for outcome, family, arm in product(OUTCOMES, FAMILIES, BASELINES)}
    monkeypatch.setenv("AKI_REQUIRE_FROZEN_SPLITS", "0")
    monkeypatch.setattr("runtime_resources.available_cpu_count", lambda: 64)
    monkeypatch.setattr("model_creation.experiment_queue.available_cpu_count", lambda: 64)
    monkeypatch.setattr(study, "_check_preparation", lambda *_: matrix)
    monkeypatch.setattr(study, "_copy_frozen_splits", lambda *_: None)
    monkeypatch.setattr(study, "_plan_folds",
                        lambda *_, **__: dict.fromkeys(OUTCOMES, {"fold_assignment_hash": "frozen"}))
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
    expected_order = product(OUTCOMES, FAMILIES, NUMERIC_ARMS)
    records = study.read_json(tmp_path / "control/fit_inventory.json")["new_fits"]
    assert [record["prediction_path"] for record in records] == [
        str(study.model_dir(tmp_path / study.RESULTS_PATH, *key) / "predictions/test.csv") for key in expected_order
    ]
