"""Standalone clinical scores for the supplemental VitalDB comparison."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
import math
from numbers import Real
from statistics import median

from data_preparation.vitaldb_native import VitalDBInventory, VitalDBSourceError, open_case


# Sim et al., J Intern Med 2026; 300:329–344, Table 2 and final PI equations.
SIM_AKI_TERMS = (
    ("age", 0.008, 0.014),
    ("male", 0.965, 0.412),
    ("asa_ge_3", 0.553, 0.786),
    ("diabetes", 0.171, 0.244),
    ("emergency", 0.622, 1.372),
    ("cancer_surgery", 0.654, 0.148),
    ("major_abdominal_surgery", 0.579, 0.590),
    ("hypoalbuminemia", 0.378, 0.647),
    ("anemia", 0.250, 0.528),
    ("egfr_30_to_45", 1.597, 0.300),
    ("egfr_45_to_60", 0.895, 0.314),
    ("rbc_transfusion", 0.577, 0.753),
    ("operation_hours", 0.161, 0.218),
)
SIM_AKI_INTERCEPTS = (-6.168, -8.198)
SIM_AKI_HIGH_RISK = 0.10
SIM_AKI_MODERATE_RISK = 0.02
SAS_TRACKS = ("Solar8000/HR", "Solar8000/ART_MBP", "Solar8000/NIBP_MBP")
SAS_BIN_SECONDS = 300
SAS_CUFF_GAP_SECONDS = 10

_ROMAN_ASA = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6}


def _number(raw) -> float | None:
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _binary(raw) -> bool | None:
    if isinstance(raw, bool):
        return raw
    value = _number(raw)
    return bool(value) if value in (0.0, 1.0) else None


def _ordered_interval(start, end) -> tuple[float, float] | None:
    start, end = _number(start), _number(end)
    if start is None or end is None or not 0 <= start < end:
        return None
    return start, end


def _result(score=None, risk_score=None, positive=None, *, missing=(), ineligible=(), **details) -> dict:
    status = "available"
    if ineligible:
        status = "ineligible"
    elif missing:
        status = "missing"
    return {
        "score": score,
        "risk_score": risk_score,
        "positive": positive,
        "status": status,
        "reasons": (*ineligible, *missing),
        **details,
    }


def asa_score(raw) -> dict:
    """Use the recorded ordinal ASA class and the fixed class III threshold."""
    if isinstance(raw, str):
        raw = raw.strip().upper()
        raw = _ROMAN_ASA.get(raw, raw)
    value = _number(raw)
    if value in (5, 6):
        return _result(ineligible=("asa_class_v_vi",))
    if value not in (1, 2, 3, 4):
        return _result(missing=("asa_missing_or_invalid",))
    ordinal = int(value)
    return _result(ordinal, ordinal, ordinal >= 3)


def _egfr_ckdepi_2021(creatinine: float, age: float, sex: str) -> float:
    # Scalar counterpart of Step 03's race-free creatinine-only calculation.
    female = sex == "F"
    ratio = creatinine / (0.7 if female else 0.9)
    exponent = -0.241 if female else -0.302
    return (
        142 * min(ratio, 1) ** exponent * max(ratio, 1) ** -1.200
        * 0.9938 ** age * (1.012 if female else 1.0)
    )


def sim_aki_probabilities(pi1: float, pi2: float) -> tuple[float, float, float]:
    """Return P(no AKI), P(stage 1), and P(stages 2–3) from the three logits."""
    maximum = max(0.0, pi1, pi2)
    components = (math.exp(-maximum), math.exp(pi1 - maximum), math.exp(pi2 - maximum))
    total = sum(components)
    return tuple(weight / total for weight in components)


def sim_aki_risk_class(probability: float) -> str:
    if probability >= SIM_AKI_HIGH_RISK:
        return "high"
    if probability >= SIM_AKI_MODERATE_RISK:
        return "moderate"
    return "low"


def sim_aki_score(row: Mapping, procedure: Mapping) -> dict:
    """Apply the published equation with the documented VitalDB lab mapping.

    WHO 2011 adult Hb cutoffs and the project CKD-EPI 2021 equation are
    adaptations for source definitions that have not been confirmed.
    """
    age = _number(row.get("age"))
    sex = str(row.get("sex")).strip().upper()
    asa = asa_score(row.get("asa"))
    creatinine = _number(row.get("preop_cr"))
    hemoglobin = _number(row.get("preop_hb"))
    albumin = _number(row.get("preop_alb"))
    rbc = _number(row.get("intraop_rbc"))
    interval = _ordered_interval(row.get("opstart"), row.get("opend"))
    major_noncardiac = _binary(procedure.get("major_noncardiac"))
    nephrectomy = _binary(procedure.get("nephrectomy"))
    kidney_transplant = _binary(procedure.get("kidney_transplant"))
    known_dialysis = _binary(procedure.get("known_dialysis"))

    egfr = None
    if creatinine is not None and creatinine > 0 and age is not None and age >= 0 and sex in ("M", "F"):
        try:
            egfr = _number(_egfr_ckdepi_2021(creatinine, age, sex))
        except (OverflowError, ZeroDivisionError):
            pass
    terms = {
        "age": age if age is not None and age >= 0 else None,
        "male": sex == "M" if sex in ("M", "F") else None,
        "asa_ge_3": asa["positive"],
        "diabetes": _binary(row.get("preop_dm")),
        "emergency": _binary(row.get("emop")),
        "cancer_surgery": _binary(procedure.get("cancer_surgery")),
        "major_abdominal_surgery": _binary(procedure.get("major_abdominal_surgery")),
        "hypoalbuminemia": albumin < 3.5 if albumin is not None and albumin > 0 else None,
        "anemia": (
            hemoglobin < (13.0 if sex == "M" else 12.0)
            if hemoglobin is not None and hemoglobin > 0 and sex in ("M", "F")
            else None
        ),
        "egfr_30_to_45": 30 <= egfr < 45 if egfr is not None else None,
        "egfr_45_to_60": 45 <= egfr < 60 if egfr is not None else None,
        "rbc_transfusion": rbc > 0 if rbc is not None and rbc >= 0 else None,
        "operation_hours": (interval[1] - interval[0]) / 3600 if interval else None,
    }
    missing = [
        f"{term}_missing_or_invalid"
        for term, value in terms.items()
        if value is None and term not in ("egfr_30_to_45", "egfr_45_to_60")
    ]
    if egfr is None:
        missing.append("egfr_missing_or_invalid")
    if major_noncardiac is None:
        missing.append("major_noncardiac_unknown")
    ineligible = [
        reason
        for reason, applies in (
            ("age_under_18", age is not None and 0 <= age < 18),
            ("asa_class_v_vi", asa["status"] == "ineligible"),
            ("noneligible_procedure", major_noncardiac is False),
            ("nephrectomy", nephrectomy is True),
            ("kidney_transplant", kidney_transplant is True),
            ("known_baseline_dialysis", known_dialysis is True),
            ("egfr_below_30", egfr is not None and egfr < 30),
            ("creatinine_at_least_2", creatinine is not None and creatinine >= 2),
        )
        if applies
    ]
    details = {
        **terms,
        "asa_class": asa["score"],
        "creatinine_mg_dl": creatinine,
        "hemoglobin_g_dl": hemoglobin,
        "albumin_g_dl": albumin,
        "rbc_units": rbc,
        "egfr_ml_min_1_73m2": egfr,
        "major_noncardiac": major_noncardiac,
        "nephrectomy": nephrectomy,
        "kidney_transplant": kidney_transplant,
        "known_dialysis": known_dialysis,
        "pi1": None,
        "pi2": None,
        "p_no_aki": None,
        "p_aki_stage_1": None,
        "p_aki_stage_2_3": None,
        "risk_class": None,
    }
    if missing or ineligible:
        return _result(missing=missing, ineligible=ineligible, **details)

    pi1 = SIM_AKI_INTERCEPTS[0] + sum(coef * terms[term] for term, coef, _ in SIM_AKI_TERMS)
    pi2 = SIM_AKI_INTERCEPTS[1] + sum(coef * terms[term] for term, _, coef in SIM_AKI_TERMS)
    no_aki, stage_1, stage_2_3 = sim_aki_probabilities(pi1, pi2)
    any_aki = stage_1 + stage_2_3
    risk_class = sim_aki_risk_class(any_aki)
    details.update(
        pi1=pi1, pi2=pi2, p_no_aki=no_aki, p_aki_stage_1=stage_1,
        p_aki_stage_2_3=stage_2_3, risk_class=risk_class,
    )
    return _result(any_aki, any_aki, risk_class == "high", **details)


def _observed_bins(
    observations: Iterable[tuple[float, float]], start: float, end: float,
    lower: float, upper: float, *, infer_cuff_readings: bool = False,
) -> tuple[dict, dict]:
    """Index accepted observed samples by operative time bin and timestamp."""
    values = {}
    conflicts = set()
    audit = {"records": 0, "in_window": 0, "invalid_times": 0, "invalid_values": 0, "duplicate_times": 0}
    for raw_time, raw_value in observations:
        audit["records"] += 1
        timestamp = _number(raw_time)
        if timestamp is None:
            audit["invalid_times"] += 1
            continue
        in_window = start <= timestamp < end
        if not in_window and not infer_cuff_readings:
            continue

        audit["in_window"] += in_window
        value = _number(raw_value)
        if value is None or not lower <= value <= upper:
            audit["invalid_values"] += in_window
            value = None
        if timestamp in values:
            audit["duplicate_times"] += in_window
            if values[timestamp] != value:
                conflicts.add(timestamp)
        else:
            values[timestamp] = value

    bins = defaultdict(list)
    usable_times = []
    previous_time, previous_value = None, None
    held_packets = 0
    for timestamp, value in sorted(values.items()):
        if timestamp in conflicts:
            continue
        # The Solar8000 re-reports an unchanged cuff result. Detect reading
        # starts on the full native stream, including the preoperative hold.
        # https://github.com/metrology-atlas/vitaldb-bench/blob/main/examples/cuff_vs_arterial.py
        held = (
            infer_cuff_readings and previous_time is not None
            and value == previous_value and timestamp - previous_time <= SAS_CUFF_GAP_SECONDS
        )
        previous_time, previous_value = timestamp, value
        if value is None or not start <= timestamp < end:
            continue
        if held:
            held_packets += 1
            continue
        bins[int((timestamp - start) // SAS_BIN_SECONDS)].append(value)
        usable_times.append(timestamp)
    if infer_cuff_readings:
        audit["held_packets"] = held_packets
    intervals = [right - left for left, right in zip(usable_times, usable_times[1:])]
    audit.update(
        conflicting_times=sum(start <= timestamp < end for timestamp in conflicts),
        usable_times=len(usable_times),
        usable_bins=len(bins),
        median_cadence_seconds=median(intervals) if intervals else None,
    )
    return bins, audit


def _sas_points(ebl: float, lowest_map: float, lowest_hr: float, pathological_rhythm: bool | None) -> tuple[int, int, int]:
    # Continuous extensions of the integer categories in Regenbogen et al., Table 1.
    return (
        sum(ebl <= cutoff for cutoff in (1000, 600, 100)),
        sum(lowest_map >= cutoff for cutoff in (40, 55, 70)),
        0 if pathological_rhythm else sum(lowest_hr <= cutoff for cutoff in (85, 75, 65, 55)),
    )


def sas_blood_loss(ebl, rbc_units=None) -> dict:
    """Assign zero EBL for scoring only when EBL is blank and RBC units are recorded as zero."""
    recorded_ebl = _number(ebl)
    units = _number(rbc_units)
    missing_ebl = (
        ebl is None
        or isinstance(ebl, str) and not ebl.strip()
        or isinstance(ebl, Real) and math.isnan(ebl)
    )
    imputed = missing_ebl and units == 0
    used_ebl = 0.0 if imputed else recorded_ebl
    if used_ebl is not None and used_ebl < 0:
        used_ebl = None
    return {
        "ebl_ml": recorded_ebl,
        "ebl_used_ml": used_ebl,
        "ebl_imputed": imputed,
        "rbc_units": units,
    }


def _sas_details(blood_loss: Mapping, pathological_rhythm: bool | None = None) -> dict:
    return {
        **blood_loss,
        "lowest_hr_bpm": None,
        "lowest_map_mmhg": None,
        "ebl_points": None,
        "map_points": None,
        "hr_points": None,
        "pathological_rhythm_confirmed": pathological_rhythm,
        "operation_bins": None,
        "hr_used_timestamps": None,
        "map_used_timestamps": None,
        "hr_used_bins": None,
        "map_used_bins": None,
        "hr_bin_coverage": None,
        "map_bin_coverage": None,
        "art_map_used_bins": None,
        "cuff_map_used_bins": None,
    }


def sas_score(ebl, hr, art_map, cuff_map, opstart, opend, *, pathological_rhythm=False, rbc_units=None) -> dict:
    """Surgical Apgar from case data and observed HR and MAP, including actual cuff readings."""
    return _sas_score(
        sas_blood_loss(ebl, rbc_units), hr, art_map, cuff_map, opstart, opend,
        pathological_rhythm=pathological_rhythm,
    )


def _sas_score(blood_loss, hr, art_map, cuff_map, opstart, opend, *, pathological_rhythm, infer_cuff_readings=False) -> dict:
    ebl = blood_loss["ebl_used_ml"]
    interval = _ordered_interval(opstart, opend)
    details = _sas_details(blood_loss, pathological_rhythm)
    if interval is None:
        return _result(missing=("invalid_operation_interval",), **details)
    start, end = interval
    hr_bins, hr_audit = _observed_bins(hr, start, end, 20, 200)
    art_bins, art_audit = _observed_bins(art_map, start, end, 25, 180)
    cuff_bins, cuff_audit = _observed_bins(cuff_map, start, end, 25, 180, infer_cuff_readings=infer_cuff_readings)
    selected_cuff = {index: values for index, values in cuff_bins.items() if index not in art_bins}
    map_bins = {**selected_cuff, **art_bins}

    total_bins = math.ceil((end - start) / SAS_BIN_SECONDS)
    hr_count = hr_audit["usable_times"]
    map_count = sum(map(len, map_bins.values()))
    lowest_hr = min(map(median, hr_bins.values())) if hr_bins else None
    lowest_map = min(map(median, map_bins.values())) if map_bins else None
    details.update(
        lowest_hr_bpm=lowest_hr,
        lowest_map_mmhg=lowest_map,
        operation_bins=total_bins,
        hr_used_timestamps=hr_count,
        map_used_timestamps=map_count,
        hr_used_bins=len(hr_bins),
        map_used_bins=len(map_bins),
        hr_bin_coverage=len(hr_bins) / total_bins,
        map_bin_coverage=len(map_bins) / total_bins,
        art_map_used_bins=len(art_bins),
        cuff_map_used_bins=len(selected_cuff),
    )
    for name, audit in (("hr", hr_audit), ("art_map", art_audit), ("cuff_map", cuff_audit)):
        details.update({f"{name}_{key}": value for key, value in audit.items()})

    missing = [
        reason
        for reason, applies in (
            ("ebl_missing_or_invalid", ebl is None),
            ("insufficient_hr_observations", hr_count < 2),
            ("insufficient_map_observations", map_count < 2),
        )
        if applies
    ]
    if missing:
        return _result(missing=missing, **details)

    ebl_points, map_points, hr_points = _sas_points(ebl, lowest_map, lowest_hr, pathological_rhythm)
    score = ebl_points + map_points + hr_points
    details.update(ebl_points=ebl_points, map_points=map_points, hr_points=hr_points)
    return _result(score, 10 - score, score <= 7, **details)


def _numeric_observations(track, origin: float, name: str, unit: str):
    if track is None:
        return ()
    if track.type != 2 or track.fmt != 1 or str(track.unit).strip() != unit:
        raise VitalDBSourceError(f"Unexpected native numeric track encoding for {name}")
    return ((record["dt"] - origin, record["val"]) for record in track.recs)


def sas_from_native(inventory: VitalDBInventory, row: Mapping) -> dict:
    """Use the native EVENT clock and verified scalar HR and MAP packets."""
    caseid = int(row["caseid"])
    entry = inventory.cases.get(caseid)
    if entry is None:
        raise VitalDBSourceError(f"Case {caseid} is absent from the VitalDB inventory")
    track_catalog = entry["tracks"]
    hr_present, art_present, cuff_present = (name in track_catalog for name in SAS_TRACKS)
    hr_nonempty, art_nonempty, cuff_nonempty = (
        track_catalog.get(name, {}).get("nonempty", False) for name in SAS_TRACKS
    )
    track_details = {
        "hr_track_present": hr_present,
        "art_map_track_present": art_present,
        "cuff_map_track_present": cuff_present,
        "hr_track_nonempty": hr_nonempty,
        "art_map_track_nonempty": art_nonempty,
        "cuff_map_track_nonempty": cuff_nonempty,
    }
    interval = _ordered_interval(row.get("opstart"), row.get("opend"))
    blood_loss = sas_blood_loss(row.get("intraop_ebl"), row.get("intraop_rbc"))
    missing = [
        reason for reason, applies in (
            ("invalid_operation_interval", interval is None),
            ("ebl_missing_or_invalid", blood_loss["ebl_used_ml"] is None),
            ("hr_track_absent_or_empty", not hr_nonempty),
            ("map_tracks_absent_or_empty", not (art_nonempty or cuff_nonempty)),
        ) if applies
    ]
    if missing:
        return _result(missing=missing, cuff_map_held_packets=None, **_sas_details(blood_loss), **track_details)

    start, end = interval
    recording, origin = open_case(inventory, caseid, SAS_TRACKS, start, end)
    tracks = [recording.trks.get(name) for name in SAS_TRACKS]
    hr, art_map, cuff_map = (
        _numeric_observations(track, origin, name, unit)
        for track, name, unit in zip(tracks, SAS_TRACKS, ("/min", "mmHg", "mmHg"), strict=True)
    )
    result = _sas_score(
        blood_loss, hr, art_map, cuff_map, start, end, pathological_rhythm=None, infer_cuff_readings=True,
    )
    result.update(track_details)
    return result
