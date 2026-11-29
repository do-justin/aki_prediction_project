from math import inf, nan
from types import SimpleNamespace

import pytest

from data_preparation.vitaldb_native import VitalDBSourceError
from results_recreation import clinical_score_functions as scores


@pytest.mark.parametrize(("raw", "ordinal", "positive"), [(2, 2, False), ("III", 3, True), ("4.0", 4, True)])
def test_asa_preserves_ordinal_and_fixed_threshold(raw, ordinal, positive):
    assert scores.asa_score(raw) == {
        "score": ordinal, "risk_score": ordinal, "positive": positive, "status": "available", "reasons": (),
    }


@pytest.mark.parametrize("raw", [None, nan, inf, 0, 3.1, "IIIE", True])
def test_asa_does_not_impute_invalid_classes(raw):
    result = scores.asa_score(raw)
    assert result["status"] == "missing"
    assert result["score"] is result["risk_score"] is result["positive"] is None


@pytest.mark.parametrize("raw", [5, "VI"])
def test_asa_v_vi_are_ineligible(raw):
    assert scores.asa_score(raw)["status"] == "ineligible"


@pytest.mark.parametrize(("value", "points"), [(0, 3), (100, 3), (100.1, 2), (600, 2), (600.1, 1), (1000, 1), (1000.1, 0)])
def test_sas_ebl_boundary(value, points):
    result = scores.sas_score(value, [(0, 75), (1, 75)], [(0, 60), (1, 60)], (), 0, 300)
    assert result["ebl_points"] == points


@pytest.mark.parametrize(("value", "points"), [(25, 0), (39.9, 0), (40, 1), (54.9, 1), (55, 2), (69.9, 2), (70, 3), (180, 3)])
def test_sas_map_boundary(value, points):
    result = scores.sas_score(100, [(0, 75), (1, 75)], [(0, value), (1, value)], (), 0, 300)
    assert result["map_points"] == points


@pytest.mark.parametrize(("value", "points"), [(20, 4), (55, 4), (55.1, 3), (65, 3), (65.1, 2), (75, 2), (75.1, 1), (85, 1), (85.1, 0), (200, 0)])
def test_sas_hr_boundary(value, points):
    result = scores.sas_score(100, [(0, value), (1, value)], [(0, 60), (1, 60)], (), 0, 300)
    assert result["hr_points"] == points


def test_sas_uses_observed_bin_medians_arterial_priority_and_cuff_fallback():
    result = scores.sas_score(
        100,
        [(9.9, 21), (10, 72), (11, 74), (308, 201), (310, 65), (311, 66), (312, 19), (460, 40)],
        [(10, 60), (12, 65), (310, 24), (315, inf)],
        [(10, 25), (11, 29), (310, 40), (315, 45)],
        10, 460,
    )
    assert result["status"] == "available"
    assert result["lowest_hr_bpm"] == 65.5
    assert result["lowest_map_mmhg"] == 42.5
    assert result["operation_bins"] == result["hr_used_bins"] == result["map_used_bins"] == 2
    assert result["art_map_used_bins"] == result["cuff_map_used_bins"] == 1
    assert result["map_used_timestamps"] == result["hr_used_timestamps"] == 4
    assert result["hr_invalid_values"] == result["art_map_invalid_values"] == 2
    assert result["score"] == 6 and result["risk_score"] == 4
    assert result["positive"] is True


def test_sas_does_not_fill_empty_bins_or_count_duplicate_samples():
    result = scores.sas_score(
        100, [(5, 60), (5, 60), (6, 62), (6, 64)],
        (), [(1, 50), (1, 50), (601, 60), (603, 181)], 0, 660,
    )
    assert result["status"] == "missing"
    assert result["reasons"] == ("insufficient_hr_observations",)
    assert result["hr_duplicate_times"] == 2
    assert result["hr_conflicting_times"] == 1
    assert result["hr_used_timestamps"] == 1
    assert result["map_used_timestamps"] == result["cuff_map_used_bins"] == 2
    assert result["map_bin_coverage"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("value", [-1, None, nan, inf, "not recorded"])
def test_sas_unavailable_ebl_without_documented_zero_rbc(value):
    result = scores.sas_score(value, [(0, 60), (1, 60)], [(0, 60), (1, 60)], (), 0, 300)
    assert result["status"] == "missing"
    assert result["reasons"] == ("ebl_missing_or_invalid",)


@pytest.mark.parametrize("ebl", [None, "", " ", nan])
def test_sas_imputes_blank_ebl_with_recorded_zero_rbc(ebl):
    result = scores.sas_score(ebl, [(0, 75), (1, 75)], [(0, 60), (1, 60)], (), 0, 300, rbc_units=0)
    assert result["status"] == "available"
    assert result["ebl_ml"] is None
    assert result["ebl_used_ml"] == result["rbc_units"] == 0
    assert result["ebl_imputed"] is True
    assert result["ebl_points"] == 3
    assert result["score"] == 7


@pytest.mark.parametrize(("ebl", "rbc"), [
    (None, 1), (None, None), (None, nan), (None, inf), (None, -1), (None, ""),
    (None, False), (-1, 0), (inf, 0), ("invalid", 0),
])
def test_sas_excludes_blank_ebl_with_transfusion_or_unknown_status_and_invalid_ebl(ebl, rbc):
    result = scores.sas_score(ebl, [(0, 75), (1, 75)], [(0, 60), (1, 60)], (), 0, 300, rbc_units=rbc)
    assert result["reasons"] == ("ebl_missing_or_invalid",)
    assert result["ebl_imputed"] is False
    assert result["ebl_used_ml"] is None


@pytest.mark.parametrize(("ebl", "rbc", "points"), [(0, 2, 3), (500, 3, 2), (700, None, 1)])
def test_sas_uses_recorded_ebl_regardless_of_rbc(ebl, rbc, points):
    result = scores.sas_score(ebl, [(0, 75), (1, 75)], [(0, 60), (1, 60)], (), 0, 300, rbc_units=rbc)
    assert result["ebl_ml"] == result["ebl_used_ml"] == ebl
    assert result["ebl_imputed"] is False
    assert result["ebl_points"] == points


def test_sas_direction_fixed_class_and_documented_rhythm_exception():
    kwargs = {"hr": [(0, 55), (1, 55)], "art_map": [(0, 51), (1, 51)],
              "cuff_map": (), "opstart": 0, "opend": 300}
    result = scores.sas_score(101, **kwargs)
    assert result["score"] == 7 and result["positive"] is True
    result = scores.sas_score(100, **kwargs)
    assert result["score"] == 8 and result["positive"] is False
    assert result["risk_score"] == 2
    result = scores.sas_score(100, **kwargs, pathological_rhythm=True)
    assert result["pathological_rhythm_confirmed"]
    assert result["score"] == 4 and result["hr_points"] == 0


@pytest.mark.parametrize(("ebl", "rbc", "imputed"), [(10, 1, False), ("", 0, True)])
def test_sas_native_packets_use_event_origin_and_require_expected_units(monkeypatch, ebl, rbc, imputed):
    records = [
        SimpleNamespace(type=2, fmt=1, unit="/min", recs=[{"dt": 110, "val": 60}, {"dt": 111, "val": 62}]),
        SimpleNamespace(type=2, fmt=1, unit="mmHg", recs=[{"dt": 110, "val": 60}, {"dt": 111, "val": 62}]),
    ]
    tracks = dict(zip(scores.SAS_TRACKS[:2], records))
    inventory = SimpleNamespace(cases={1: {"tracks": {track: {"nonempty": True} for track in tracks}}})
    row = {"caseid": 1, "opstart": 10, "opend": 20, "intraop_ebl": ebl, "intraop_rbc": rbc}

    def open_case(received, caseid, names, start, end):
        assert (received, caseid, names, start, end) == (inventory, 1, scores.SAS_TRACKS, 10, 20)
        return SimpleNamespace(trks=tracks), 100

    monkeypatch.setattr(scores, "open_case", open_case)
    result = scores.sas_from_native(inventory, row)
    assert result["status"] == "available"
    assert result["ebl_ml"] == (None if imputed else ebl)
    assert result["ebl_used_ml"] == (0 if imputed else ebl)
    assert result["ebl_imputed"] is imputed
    assert result["ebl_points"] == 3
    assert result["lowest_hr_bpm"] == result["lowest_map_mmhg"] == 61
    assert result["pathological_rhythm_confirmed"] is None
    assert result["art_map_track_nonempty"] is True
    assert result["cuff_map_track_present"] is False
    records[1].unit = "kPa"
    with pytest.raises(VitalDBSourceError, match="numeric track encoding"):
        scores.sas_from_native(inventory, row)


@pytest.mark.parametrize("rbc", [None, 0, 1])
def test_sas_native_does_not_read_structurally_unavailable_recordings(monkeypatch, rbc):
    inventory = SimpleNamespace(cases={1: {"tracks": {scores.SAS_TRACKS[0]: {"nonempty": True}}}})
    row = {"caseid": 1, "opstart": 10, "opend": 20, "intraop_ebl": None, "intraop_rbc": rbc}
    monkeypatch.setattr(scores, "open_case", lambda *_: pytest.fail("structurally unavailable case was opened"))
    result = scores.sas_from_native(inventory, row)
    assert result["status"] == "missing"
    ebl_reasons = () if rbc == 0 else ("ebl_missing_or_invalid",)
    assert result["reasons"] == (*ebl_reasons, "map_tracks_absent_or_empty")
    assert result["ebl_imputed"] is (rbc == 0)
    assert result["hr_track_present"] is True
    assert result["map_used_timestamps"] is None


def test_sas_pure_scoring_keeps_equal_distinct_cuff_measurements():
    result = scores.sas_score(100, [(0, 60), (1, 60)], (), [(1, 50), (2, 50)], 0, 300)
    assert result["status"] == "available"
    assert result["cuff_map_usable_times"] == 2


def test_sas_infers_cuff_reading_starts_before_cropping_native_packets(monkeypatch):
    origin = 1000
    sample_sets = [
        [(10, 61), (20, 61), (320, 62)],
        [(10, 80), (11, 82), (320, 24)],
        [
            (6, 50), (8, 50), (10, 50), (20, 50),  # Preoperative hold, including exactly 10 s.
            (31, 50), (34, 50), (36, 52), (37, nan), (39, 52),
            (306, 60), (308, 60), (310, 60), (312, 60),  # Hold crosses the operative bin boundary.
            (314, 62), (314, 62), (316, 65), (316, 64), (318, 62),
            (500, 26),  # Exact operative end.
        ],
    ]
    tracks = {
        name: SimpleNamespace(
            type=2, fmt=1, unit=unit, recs=[{"dt": origin + t, "val": v} for t, v in samples],
        )
        for name, unit, samples in zip(scores.SAS_TRACKS, ("/min", "mmHg", "mmHg"), sample_sets, strict=True)
    }
    inventory = SimpleNamespace(cases={1: {"tracks": {track: {"nonempty": True} for track in tracks}}})
    row = {"caseid": 1, "opstart": 10, "opend": 500, "intraop_ebl": 10}
    monkeypatch.setattr(scores, "open_case", lambda *_: (SimpleNamespace(trks=tracks), origin))

    result = scores.sas_from_native(inventory, row)
    assert result["status"] == "available"
    assert result["cuff_map_records"] == 19
    assert result["cuff_map_in_window"] == 16
    assert result["cuff_map_held_packets"] == 7
    assert result["cuff_map_usable_times"] == 5
    assert result["cuff_map_usable_bins"] == 2
    assert result["cuff_map_invalid_values"] == 1
    assert result["cuff_map_duplicate_times"] == 2
    assert result["cuff_map_conflicting_times"] == 1
    assert result["art_map_used_bins"] == result["cuff_map_used_bins"] == 1
    assert result["map_used_timestamps"] == 3
    assert result["lowest_map_mmhg"] == 62
