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
