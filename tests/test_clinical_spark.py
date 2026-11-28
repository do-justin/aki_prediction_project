import json
from math import inf, nan, nextafter

import pytest

from results_recreation import clinical_spark as spark


@pytest.fixture
def row():
    return {
        "age": 38, "sex": "F", "opstart": 11, "opend": 3611, "emop": 0, "preop_dm": 0,
        "preop_cr": 0.7, "preop_alb": 3.5, "preop_hb": 12, "preop_na": 135,
        "department": "General surgery",
    }


def test_reference_case_uses_only_observed_components(row):
    result = spark.spark_score(row)
    assert result["status"] == "available"
    assert result["eligibility"] == "eligible"
    assert result["score"] == result["risk_score"] == 5
    assert result["positive"] is None
    assert result["all_components_available"] is True
    assert result["component_available"] == dict.fromkeys(spark.SPARK_SPECIFICATION["components"], True)
    assert result["nephrectomy"] is result["known_dialysis"] is result["deceased_donor"] is None
    assert "known_dialysis_history_unverified" in result["unascertainable_eligibility_reasons"]
    assert "preoperative_creatinine_trajectory_unverified" in result["unascertainable_eligibility_reasons"]
    assert result["full_score_lower"] == 5
    assert result["full_score_upper"] == 17
    assert result["original_class_lower"] == result["original_class_upper"] == "A"
    assert result["full_class_determinate"] is True
    assert result["class_40_status"] == "definitely_below"
    json.dumps(spark.SPARK_SPECIFICATION, allow_nan=False)


def test_all_terms_use_published_points_and_unrounded_duration(row):
    result = spark.spark_score(row | {
        "age": 85, "sex": "M", "opend": 5861, "emop": 1, "preop_dm": 1, "preop_cr": 2.6,
        "preop_alb": 3.4, "preop_hb": 12.9, "preop_na": 134.9,
    })
    assert result["status"] == "available"
    assert result["operation_hours"] == 1.625
    assert [result[f"{name}_points"] for name in spark.SPARK_SPECIFICATION["components"]] == [
        13, 8, 8.125, 7, 4, 22, 8, 4, 3,
    ]
    assert result["score"] == 77.125
    assert result["full_score_upper"] == 89.125


@pytest.mark.parametrize(("age", "points"), [(39, 0), (40, 6), (59, 6), (60, 9), (79, 9), (80, 13)])
def test_age_bands(row, age, points):
    assert spark.spark_score(row | {"age": age})["age_points"] == points


# Independent high-precision values from the applicable piecewise CKD-EPI equation.
@pytest.mark.parametrize(("sex", "creatinine", "reference"), [
    ("F", 0.6, 99.07117051568169),
    ("F", 1.1, 54.52574075963097),
    ("M", 0.8, 97.09518847609277),
    ("M", 1.4, 54.22310974630254),
])
def test_egfr_matches_2009_ckdepi_at_age_60(row, sex, creatinine, reference):
    result = spark.spark_score(row | {"age": 60, "sex": sex, "preop_cr": creatinine})
    assert result["egfr_ml_min_1_73m2"] == pytest.approx(reference, rel=1e-12)


@pytest.mark.parametrize(("egfr", "points", "eligibility"), [
    (nextafter(15, -inf), None, "ineligible"), (15, 22, "eligible"),
    (nextafter(30, -inf), 22, "eligible"), (30, 15, "eligible"),
    (nextafter(45, -inf), 15, "eligible"), (45, 8, "eligible"),
    (nextafter(60, -inf), 8, "eligible"), (60, 0, "eligible"),
])
def test_egfr_eligibility_and_scoring_boundaries(row, monkeypatch, egfr, points, eligibility):
    monkeypatch.setattr(spark, "_egfr_ckdepi_2009", lambda *_: egfr)
    result = spark.spark_score(row)
    assert result["component_available"]["egfr"] is True
    assert result["egfr_points"] == points
    assert result["eligibility"] == eligibility
    assert (result["status"] == "ineligible") is (eligibility == "ineligible")


@pytest.mark.parametrize(("overrides", "name", "points"), [
    ({"preop_hb": nextafter(12, -inf)}, "anemia", 4),
    ({"preop_hb": 12}, "anemia", 0),
    ({"sex": "M", "preop_hb": nextafter(13, -inf)}, "anemia", 4),
    ({"sex": "M", "preop_hb": 13}, "anemia", 0),
    ({"preop_alb": nextafter(3.5, -inf)}, "hypoalbuminemia", 8),
    ({"preop_alb": 3.5}, "hypoalbuminemia", 0),
    ({"preop_na": nextafter(135, -inf)}, "hyponatremia", 3),
    ({"preop_na": 135}, "hyponatremia", 0),
])
def test_strict_lab_thresholds(row, overrides, name, points):
    assert spark.spark_score(row | overrides)[f"{name}_points"] == points


@pytest.mark.parametrize(("overrides", "reason"), [
    ({"age": 17}, "age_under_18"),
    ({"opend": 3610}, "operation_under_one_hour"),
    ({"preop_cr": 4}, "creatinine_at_least_4"),
    ({"department": "Thoracic surgery"}, "department_outside_published_scope"),
    ({"department": "Cardiac surgery"}, "department_outside_published_scope"),
    ({"nephrectomy": True}, "nephrectomy"),
    ({"kidney_transplant": True}, "kidney_transplant"),
    ({"known_dialysis": True}, "known_baseline_dialysis"),
    ({"deceased_donor": True}, "deceased_donor_procedure"),
])
def test_known_exclusions(row, overrides, reason):
    result = spark.spark_score(row | overrides)
    assert result["eligibility"] == result["status"] == "ineligible"
    assert reason in result["eligibility_reasons"]
    assert result["score"] is result["positive"] is result["full_score_lower"] is None


@pytest.mark.parametrize("department", [" Gynecology ", "urology", "Neurosurgery", "Orthopedics",
                                        "Obstetrics and Gynecology", "Urologic Surgery"])
def test_source_department_encodings(row, department):
    assert spark.spark_score(row | {"department": department})["eligibility"] == "eligible"


@pytest.mark.parametrize(("overrides", "eligibility", "component"), [
    ({"preop_alb": nan}, "eligible", "hypoalbuminemia"),
    ({"preop_hb": 0}, "eligible", "anemia"),
    ({"preop_na": -1}, "eligible", "hyponatremia"),
    ({"preop_dm": 2}, "eligible", "diabetes"),
    ({"emop": None}, "eligible", "emergency"),
    ({"sex": "unknown"}, "unascertainable", "sex"),
    ({"opend": inf}, "unascertainable", "operation_duration"),
    ({"age": "unknown"}, "unascertainable", "age"),
    ({"preop_cr": 0}, "unascertainable", "egfr"),
])
def test_missing_predictors_are_not_zero_points(row, overrides, eligibility, component):
    result = spark.spark_score(row | overrides)
    assert result["status"] == "missing"
    assert result["eligibility"] == eligibility
    assert result["component_available"][component] is False
    assert f"{component}_missing_or_invalid" in result["reasons"]
    assert result["score"] is result[f"{component}_points"] is None
    assert result["all_components_available"] is False


def test_uncertain_department_leaves_complete_predictors_but_no_score(row):
    result = spark.spark_score(row | {"department": None})
    assert result["status"] == "missing"
    assert result["eligibility"] == "unascertainable"
    assert "department_unascertainable" in result["unascertainable_eligibility_reasons"]
    assert result["all_components_available"] is True
    assert result["score"] is None


def test_censored_age_has_known_age_band_and_unknown_egfr(row):
    result = spark.spark_score(row | {"age": ">89"})
    assert result["adult_age_censored"] is True
    assert result["age_points"] == 13
    assert result["component_available"]["age"] is True
    assert result["component_available"]["egfr"] is False
    assert result["egfr_ml_min_1_73m2"] is None
    assert "adult_age_unascertainable" not in result["unascertainable_eligibility_reasons"]
    assert result["eligibility"] == "unascertainable"
    assert result["score"] is None


@pytest.mark.parametrize(("score", "lower_class", "upper_class", "boundary"), [
    (7.99, "A", "A", "definitely_below"),
    (8, "A", "B", "definitely_below"),
    (19.99, "A", "B", "definitely_below"),
    (20, "B", "B", "definitely_below"),
    (27.99, "B", "B", "definitely_below"),
    (28, "B", "C", "indeterminate"),
    (39.99, "B", "C", "indeterminate"),
    (40, "C", "C", "definitely_above"),
    (48, "C", "D", "definitely_above"),
    (60, "D", "D", "definitely_above"),
])
def test_score_bounds_capture_original_class_uncertainty(row, score, lower_class, upper_class, boundary):
    result = spark.spark_score(row | {"opend": 11 + score * 720})
    assert result["score"] == pytest.approx(score)
    assert result["full_score_upper"] == pytest.approx(score + 12)
    assert result["original_class_lower"] == lower_class
    assert result["original_class_upper"] == upper_class
    assert result["full_class_determinate"] is (lower_class == upper_class)
    assert result["class_40_status"] == boundary
    assert result["positive"] is None
