from pathlib import Path

import numpy as np
import pytest
import vitaldb

from data_preparation import vitaldb_native as native
from data_preparation.artifact_metadata import file_sha256
from data_preparation.vitaldb_inventory import build_inventory


@pytest.fixture
def local_release(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    path = raw / native.case_relative_path(1)
    path.parent.mkdir(parents=True)

    origin = 4102444800.0
    recording = vitaldb.VitalFile([])
    recording.dtstart, recording.dtend = origin, origin + 8.25
    recording.add_track(native.EVENT_TRACK, [
        {"dt": origin + dt, "val": name}
        for name, dt in zip(native.EVENT_NAMES, (0.0, 1.0, 7.0, 8.25))
    ])
    recording.add_track("SNUADC/ECG_II", [
        {"dt": origin + 1.5, "val": np.arange(25, dtype=np.float32)}
    ], srate=500.0, unit="mV")
    assert recording.to_vital(str(path))

    for name in native.ANCILLARY_FILES:
        contents = "caseid,casestart,opstart,opend,caseend\n1,0,1,7,8\n" if name == "clinical_data.csv" else "fixture\n"
        (raw / name).write_text(contents, encoding="utf-8-sig" if name == "clinical_data.csv" else "utf-8")
    catalogue = raw / "SHA256SUMS.txt"
    names = (*native.ANCILLARY_FILES, native.case_relative_path(1))
    catalogue.write_text("".join(f"{file_sha256(raw / name)} {name}\n" for name in names))
    monkeypatch.setattr(native, "CASE_IDS", frozenset({1}))
    monkeypatch.setattr(native, "RELEASE_SHA256", file_sha256(catalogue))
    monkeypatch.delenv("AKI_VITALDB_INVENTORY", raising=False)
    return raw, path


def test_inventory_and_one_local_decode(local_release, monkeypatch):
    raw, path = local_release
    output = native.inventory_path(raw)
    assert output == raw.parent / "vitaldb-1.0.0.inventory.json"
    build_inventory(raw, output, 1)
    digest = file_sha256(output)
    build_inventory(raw, output, 1)
    assert file_sha256(output) == digest

    monkeypatch.setenv("AKI_VITALDB_INVENTORY", str(output))
    inventory = native.load_inventory(raw)
    assert inventory.digest == digest
    assert inventory.release_sha256 == native.RELEASE_SHA256
    assert inventory.available_cases("SNUADC/ECG_II") == {1}
    assert inventory.available_cases("ECG_II") == set()
    assert inventory.cases[1]["tracks"]["SNUADC/ECG_II"]["rate_hz"] == 500

    calls = []
    real_reader = native.vitaldb.VitalFile.load_vital

    def read(recording, path, **kwargs):
        calls.append((Path(path), kwargs["track_names"]))
        return real_reader(recording, path, **kwargs)

    monkeypatch.setattr(native.vitaldb.VitalFile, "load_vital", read)
    recording, origin = native.open_case(inventory, 1, ("SNUADC/ECG_II", "absent"), 1, 7)
    assert calls == [(path, ["SNUADC/ECG_II", "absent", "EVENT"])]
    assert origin == 4102444800.0
    assert recording.trks["SNUADC/ECG_II"].recs[0]["dt"] - origin == 1.5
    with pytest.raises(native.VitalDBSourceError, match="clock differs"):
        native.open_case(inventory, 1, ("SNUADC/ECG_II",), 2, 7)


def test_rejects_changed_release_bytes_and_keeps_existing_inventory(local_release):
    raw, path = local_release
    output = native.inventory_path(raw)
    build_inventory(raw, output, 1)
    inventory = native.load_inventory(raw)
    before = output.read_bytes()

    contents = path.read_bytes()
    path.write_bytes(bytes([contents[0] ^ 1]) + contents[1:])
    with pytest.raises(native.VitalDBSourceError, match="source bytes changed"):
        native.open_case(inventory, 1, ("SNUADC/ECG_II",), 1, 7)
    with pytest.raises(native.VitalDBSourceError, match="Checksum mismatch"):
        build_inventory(raw, output, 1)
    assert output.read_bytes() == before

    (raw / "lab_data.csv").write_text("changed")
    with pytest.raises(native.VitalDBSourceError, match="checksum mismatch"):
        native.load_inventory(raw)


def test_decoder_failure_is_not_an_absent_track(local_release, monkeypatch):
    raw, _ = local_release
    build_inventory(raw, native.inventory_path(raw), 1)
    inventory = native.load_inventory(raw)
    real_reader = native.vitaldb.VitalFile.load_vital

    def partial_decode(recording, path, **kwargs):
        assert real_reader(recording, path, **kwargs)
        return False

    monkeypatch.setattr(native.vitaldb.VitalFile, "load_vital", partial_decode)
    with pytest.raises(native.VitalDBSourceError, match="did not finish"):
        native.open_case(inventory, 1, ("SNUADC/ECG_II",), 1, 7)


def test_mapping_preserves_timestamps_and_masks_missing_and_conflicted_slots():
    origin = 100.0
    records = [
        {"dt": origin + 0.018, "val": np.array([8, 9, 65535, 11], dtype=np.uint16)},
        {"dt": origin + 0.018, "val": np.array([8, 9, 65535, 11], dtype=np.uint16)},
        {"dt": origin + 0.066, "val": np.array([5, 12], dtype=np.uint16)},
        {"dt": origin + 0.0, "val": np.array([4], dtype=np.uint16)},
        {"dt": np.nan, "val": np.array([4], dtype=np.uint16)},
    ]
    values, times, audit = native.map_waveform(
        records, origin, 1, 7, 62.5, 2.0, -1.0, 0.5, missing_code=65535,
    )
    np.testing.assert_allclose(values, [7.5, 8.5, np.nan, np.nan, 11.5, np.nan], equal_nan=True)
    np.testing.assert_allclose(times, [0.018, 0.034, 0.05, np.nan, 0.082, np.nan], equal_nan=True)
    assert audit["nonfinite_waveform_packet_timestamps"] == 1
    assert audit["nonmonotone_waveform_packet_timestamps"] == 1
    assert audit["waveform_collision_slots"] == 4
    assert audit["waveform_conflict_slots"] == 1
    assert audit["observed_packet_samples"] == 10
    assert audit["max_abs_packet_grid_offset_seconds"] == pytest.approx(0.002)


def test_mapping_crops_packets_on_half_open_grid():
    values, times, audit = native.map_waveform(
        [{"dt": 9.875, "val": np.arange(5, dtype=float)}], 10.0,
        0, 2, 8.0, 1.0, 0.0, 1.0,
    )
    np.testing.assert_equal(values, [1, 2])
    np.testing.assert_equal(times, [0, 0.125])
    assert audit["observed_packet_samples"] == 2
