"""Checks for the prespecified native monitor-numeric representation."""

import csv
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from data_preparation.artifact_metadata import ArtifactCompatibilityError, file_sha256, metadata_path_for
from data_preparation.cohort_scopes import build_cohort_manifest
from data_preparation.vitaldb_native import VitalDBInventory, VitalDBSourceError
from experimental.monitor_numeric import extraction as numeric


def _track(spec, records, **overrides):
    metadata = dict(type=2, fmt=1, srate=0.0, unit=spec.native_unit, gain=1.0, offset=0.0)
    return SimpleNamespace(
        **(metadata | overrides), recs=[dict(dt=timestamp, val=value) for timestamp, value in records],
    )


def test_registry_contains_only_the_sixteen_ordered_tracks_and_six_summaries():
    assert numeric.TRACK_NAMES == (
        "Solar8000/HR", "Solar8000/ST_II", "Solar8000/ST_V5", "Solar8000/PLETH_HR", "Solar8000/PLETH_SPO2",
        "Primus/ETCO2", "Primus/INCO2", "Primus/RR_CO2", "Primus/PIP_MBAR", "Primus/PEEP_MBAR",
        "Primus/MAWP_MBAR", "Primus/PPLAT_MBAR", "BIS/BIS", "BIS/SEF", "BIS/SR", "BIS/TOTPOW",
    )
    assert len(numeric.NUMERIC_COLUMNS) == len(set(numeric.NUMERIC_COLUMNS)) == 96
    assert numeric.NUMERIC_COLUMNS[:6] == (
        "num_solar8000_hr_mean", "num_solar8000_hr_median", "num_solar8000_hr_sd",
        "num_solar8000_hr_iqr", "num_solar8000_hr_p05", "num_solar8000_hr_p95",
    )
    assert numeric.NUMERIC_COLUMNS[-1] == "num_bis_totpow_p95"


def test_event_relative_clipping_limits_and_record_weighting():
    st_ii = numeric.TRACKS[1]
    records = [
        (1019.9, 7), (1020, -12), (1021, 0), (1021, 0), (1030, 12),
        (1040, 9), (1021, float("inf")), (1022, "bad"), (1023, 12.1),
        (1024, -12.1), (float("nan"), 5), (float("inf"), 5),
    ]
    stats, counts = numeric.summarize_track(_track(st_ii, records), st_ii, origin=1000, opstart=20, opend=40)
    assert stats == pytest.approx([0, 0, np.sqrt(96), 6, -10.2, 10.2])
    assert counts == {
        "source_present": True, "source_records": 12, "nonfinite_timestamps": 2, "outside_operation": 2,
        "operative_records": 8, "invalid_values": 2, "out_of_range": 2, "valid_records": 4,
    }


def test_unavailable_singleton_constant_and_out_of_range_tracks():
    rr = numeric.TRACKS[7]
    site = dict(origin=1000, opstart=0, opend=10)
    absent, absent_counts = numeric.summarize_track(None, rr, **site)
    assert absent == [None] * 6
    assert absent_counts["source_present"] is False
    invalid, invalid_counts = numeric.summarize_track(_track(rr, [(1000, -1)]), rr, **site)
    assert invalid == [None] * 6
    assert invalid_counts["source_present"] is True
    singleton, _ = numeric.summarize_track(_track(rr, [(1000, 0)]), rr, **site)
    assert singleton == [0.0, 0.0, None, 0.0, 0.0, 0.0]
    constant, _ = numeric.summarize_track(_track(rr, [(1000, 100), (1001, 100)]), rr, **site)
    assert constant == [100.0, 100.0, 0.0, 0.0, 100.0, 100.0]
    totpow = numeric.TRACKS[-1]
    power, _ = numeric.summarize_track(_track(totpow, [(1000, -5025.2)]), totpow, **site)
    assert power == [-5025.2, -5025.2, None, 0.0, -5025.2, -5025.2]


@pytest.mark.parametrize("overrides", [{"unit": "mV"}, {"gain": 10}, {"offset": 0.1}, {"fmt": 5}, {"type": 1}])
def test_unexpected_native_metadata_is_a_source_error(overrides):
    st_ii = numeric.TRACKS[1]
    track = _track(st_ii, [(1000, 3)], **overrides)
    with pytest.raises(VitalDBSourceError, match="Unexpected native scalar format or unit"):
        numeric.summarize_track(track, st_ii, origin=1000, opstart=0, opend=10)


@pytest.fixture
def study(tmp_path, monkeypatch):
    raw_dir = tmp_path / "release"
    raw_dir.mkdir()
    clinical = pd.DataFrame(
        {"caseid": [1, 3, 5, 8], "subjectid": [10, 13, 15, 18], "opstart": [20] * 4, "opend": [80] * 4},
    )
    clinical.to_csv(raw_dir / "clinical_data.csv", index=False)
    pd.DataFrame([
        {"Parameter": entry.name, "Type/Hz": "N", "Unit": entry.catalog_unit} for entry in numeric.TRACKS
    ]).to_csv(raw_dir / "track_names.csv", index=False)

    input_dir = tmp_path / "reference"
    input_dir.mkdir()
    matrix = input_dir / "aki_features_master_wide.csv"
    frame = pd.DataFrame({
        "caseid": [5, 3, 8, 1], "subjectid": [15, 13, 18, 10],
        "eligible_any_aki": [1, 1, 0, 1], "aki_label": [1, 0, np.nan, 0],
        "eligible_icu_admission": [1, 1, 1, 1], "y_icu_admit": [0, 1, 0, 0],
        "ane_type": ["General"] * 4, "age": ["19", "54", "68", ">89"],
        "SNUADC_PLETH_DN_mean": [0.12345678912345678, 0.03212312312312312, 0.1, np.nan],
        "split_group_any_aki": ["train", "test", None, "train"],
    })
    frame.to_csv(matrix, index=False)
    main = build_cohort_manifest(frame, "main_shared", "non_windowed")
    broader = build_cohort_manifest(frame, "icu_waveform_sensitivity", "non_windowed")
    eeg_catalog = input_dir / "eeg_source_tracks.csv"
    eeg_catalog.write_text("caseid,track\n5,BIS/EEG1_WAV\n")
    roster = input_dir / "cohort_rosters.json"
    roster.write_text(json.dumps({
        "main_shared": {"intersection": main},
        "icu_waveform_sensitivity": {"intersection": broader},
    }))
    metadata_path_for(matrix).write_text(json.dumps({
        "artifact_role": "step_05_merged", "schema_version": 5, "study_profile": "eeg", "branch": "non_windowed",
        "source_hashes": {
            "clinical_data_sha256": file_sha256(raw_dir / "clinical_data.csv"),
            "vitaldb_inventory_sha256": "inventory",
            "vitaldb_track_catalog_sha256": file_sha256(eeg_catalog),
            "vitaldb_waveform_release_sha256": "release",
        },
        "cohort_scopes": {"main_shared": main, "icu_waveform_sensitivity": broader},
        "available_columns": frame.columns.tolist(),
        "data_sha256": file_sha256(matrix),
    }))
    sources = {}
    for caseid in clinical["caseid"]:
        path = raw_dir / f"{caseid}.vital"
        path.write_bytes(b"test recording")
        sources[caseid] = {"path": path.name, "sha256": file_sha256(path)}
    inventory = VitalDBInventory(raw_dir, "inventory", "release", sources)
    monkeypatch.setattr(numeric.vitaldb_native, "load_inventory", lambda _path: inventory)
    calls = []

    def mock_open_case(inventory, caseid, names, opstart, opend):
        assert inventory.cases[caseid] == sources[caseid]
        assert names == numeric.TRACK_NAMES and (opstart, opend) == (20.0, 80.0)
        calls.append(caseid)
        hr = numeric.TRACKS[0]
        tracks = {hr.name: _track(hr, [(1021, 60), (1031, 90)])} if caseid != 3 else {}
        return SimpleNamespace(trks=tracks), 1000.0

    monkeypatch.setattr(numeric.vitaldb_native, "open_case", mock_open_case)
    return SimpleNamespace(
        arguments={
            "raw_dir": raw_dir, "reference_matrix": matrix, "reference_roster": roster,
            "output_dir": tmp_path / "output", "checkpoint_dir": tmp_path / "checkpoints",
        },
        calls=calls,
    )


def test_main_join_preserves_reference_rows_payload_and_checkpoints(study):
    args = study.arguments
    before = file_sha256(args["reference_matrix"])
    outputs = numeric.prepare_numeric_features(**args)
    assert study.calls == [5, 3, 1]
    features = pd.read_csv(outputs["numeric_features"])
    assert features.columns.tolist() == ["caseid", "subjectid", *numeric.NUMERIC_COLUMNS]
    assert features["caseid"].tolist() == [5, 3, 1]
    assert features.loc[features["caseid"].eq(3), list(numeric.NUMERIC_COLUMNS)].isna().all(axis=None)
    assert features.loc[features["caseid"].eq(5), "num_solar8000_hr_mean"].item() == 75
    with open(outputs["merged_matrix"], newline="") as actual, args["reference_matrix"].open(newline="") as reference:
        actual_rows = list(csv.reader(actual))
        prior_rows = list(csv.reader(reference))
    assert [row[:len(prior_rows[0])] for row in actual_rows] == prior_rows
    assert actual_rows[3][-96:] == [""] * 96
    assert file_sha256(args["reference_matrix"]) == before

    counts = pd.read_csv(outputs["diagnostics"])
    assert len(counts) == 48
    assert counts.loc[counts["caseid"].eq(3), "valid_records"].sum() == 0
    missing = pd.read_csv(outputs["missingness"])
    assert missing.loc[missing["track"].eq("Solar8000/HR"), "valid_available"].item() == 2
    metadata = json.loads(metadata_path_for(args["output_dir"] / "aki_features_master_wide.csv").read_text())
    assert metadata["monitor_numeric"]["reference_matrix_sha256"] == before
    assert metadata["data_sha256"] == outputs["sha256"]["merged_matrix"]
    resumed = numeric.prepare_numeric_features(**args)
    assert study.calls == [5, 3, 1]
    assert resumed["reused_checkpoints"] == 3
    assert resumed["sha256"] == outputs["sha256"]


def test_diagnostic_subset_changes_scope_and_rejects_changed_checkpoint(study):
    args = study.arguments | {"caseids": [1, 5]}
    outputs = numeric.prepare_numeric_features(**args)
    assert study.calls == [5, 1]
    merged = pd.read_csv(outputs["merged_matrix"])
    assert merged["caseid"].tolist() == [5, 1]
    metadata = json.loads(metadata_path_for(args["output_dir"] / "aki_features_master_wide.csv").read_text())
    assert metadata["monitor_numeric"]["diagnostic"] is True
    assert metadata["cohort_scopes"]["main_shared"]["operations"] == 2
    checkpoint = args["checkpoint_dir"] / "5.json"
    bad_checkpoint = json.loads(checkpoint.read_text())
    bad_checkpoint["payload"]["features"][0] = 80.0
    checkpoint.write_text(json.dumps(bad_checkpoint))
    with pytest.raises(ArtifactCompatibilityError, match="checkpoint checksums"):
        numeric.prepare_numeric_features(**args)


def test_resume_detects_same_size_source_change_and_roster_mismatch(study):
    args = study.arguments | {"caseids": [5]}
    numeric.prepare_numeric_features(**args)
    casefile = args["raw_dir"] / "5.vital"
    casefile.write_bytes(b"bad! recording")
    with pytest.raises(ArtifactCompatibilityError, match="native recording changed"):
        numeric.prepare_numeric_features(**args)
    with pytest.raises(ArtifactCompatibilityError, match="Incompatible monitor-numeric extraction cache"):
        numeric.prepare_numeric_features(**(args | {"caseids": [3]}))


def test_broader_icu_retains_operations_without_aki_ascertainment(study):
    scope = "icu_waveform_sensitivity"
    args = study.arguments
    outputs = numeric.prepare_numeric_features(**args, cohort_scope=scope)

    features = pd.read_csv(outputs["numeric_features"]).set_index("caseid")
    assert study.calls == features.index.tolist() == [5, 3, 8, 1]
    assert features.loc[3, list(numeric.NUMERIC_COLUMNS)].isna().all()
    assert features.loc[8, "num_solar8000_hr_mean"] == 75
    merged = pd.read_csv(outputs["merged_matrix"]).set_index("caseid")
    assert pd.isna(merged.loc[8, "aki_label"])
    assert merged.loc[8, "eligible_any_aki"] == 0
    assert merged.loc[8, "eligible_icu_admission"] == 1
    metadata = json.loads(metadata_path_for(args["output_dir"] / "aki_features_master_wide.csv").read_text())
    assert metadata["monitor_numeric"]["cohort_scope"] == scope
    fingerprint = json.loads((args["checkpoint_dir"] / "fingerprint.json").read_text())
    assert fingerprint["payload"]["cohort_scope"] == scope


def test_scope_is_part_of_diagnostic_checkpoint_identity(study):
    args = study.arguments | {"caseids": [5]}
    numeric.prepare_numeric_features(**args)
    with pytest.raises(ArtifactCompatibilityError, match="Incompatible monitor-numeric extraction cache"):
        numeric.prepare_numeric_features(**args, cohort_scope="icu_waveform_sensitivity")
    with pytest.raises(ValueError, match="Unsupported monitor-numeric cohort scope"):
        numeric.prepare_numeric_features(**args, cohort_scope="mortality_waveform_sensitivity")
