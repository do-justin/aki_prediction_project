import json
from math import inf, nan, nextafter

import pytest

from results_recreation import clinical_spark as spark


@pytest.fixture
def row():
    return {
        "age": 38, "sex": "F", "opstart": 11, "opend": 3611, "emop": 0, "preop_dm": 0,
        "preop_cr": 0.7, "preop_alb": 3.5, "preop_hb": 12, "preop_na": 135,
    }


def test_reference_case_uses_only_observed_components(row):
    result = spark.spark_score(row)
    assert result["status"] == "available"
    assert result["score"] == result["risk_score"] == 5
    assert result["positive"] is False
    assert result["score_class"] == "A"
    assert result["all_components_available"] is True
    assert result["component_available"] == dict.fromkeys(spark.SPARK_SPECIFICATION["components"], True)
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
    assert result["score_class"] == "D"
    assert result["positive"] is True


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


@pytest.mark.parametrize(("egfr", "points"), [
    (nextafter(15, -inf), None), (15, 22),
    (nextafter(30, -inf), 22), (30, 15),
    (nextafter(45, -inf), 15), (45, 8),
    (nextafter(60, -inf), 8), (60, 0),
])
def test_egfr_scoring_domain_and_boundaries(row, monkeypatch, egfr, points):
    monkeypatch.setattr(spark, "_egfr_ckdepi_2009", lambda *_: egfr)
    result = spark.spark_score(row)
    assert result["component_available"]["egfr"] is True
    assert result["egfr_points"] == points
    if egfr < 15:
        assert result["reasons"] == ("egfr_below_15",)
        assert result["status"] == "undefined"
        assert result["score"] is result["positive"] is result["score_class"] is None
    else:
        assert result["status"] == "available"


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


def test_adult_ckdepi_domain_is_distinct_from_missing_age(row):
    result = spark.spark_score(row | {"age": 17})
    assert result["status"] == "undefined"
    assert result["reasons"] == ("age_below_18_for_ckdepi",)
    assert result["component_available"]["age"] is True
    assert result["component_available"]["egfr"] is False
    assert result["score"] is result["positive"] is result["score_class"] is None


def test_nonfinite_ckdepi_result_is_undefined(row, monkeypatch):
    monkeypatch.setattr(spark, "_egfr_ckdepi_2009", lambda *_: inf)
    result = spark.spark_score(row)
    assert result["status"] == "undefined"
    assert result["reasons"] == ("egfr_calculation_undefined",)


def test_scores_available_inputs_outside_original_development_population(row):
    result = spark.spark_score(row | {
        "age": 18, "sex": "M", "opend": 1811, "preop_cr": 4.0,
        "department": "Thoracic surgery", "nephrectomy": True, "kidney_transplant": True,
        "known_dialysis": True, "deceased_donor": True,
    })
    assert result["status"] == "available"
    assert result["operation_hours"] == 0.5
    assert result["operation_duration_points"] == 2.5
    assert result["egfr_ml_min_1_73m2"] >= 15


@pytest.mark.parametrize(("overrides", "component"), [
    ({"preop_alb": nan}, "hypoalbuminemia"),
    ({"preop_hb": 0}, "anemia"),
    ({"preop_na": -1}, "hyponatremia"),
    ({"preop_dm": 2}, "diabetes"),
    ({"emop": None}, "emergency"),
    ({"sex": "unknown"}, "sex"),
    ({"opend": inf}, "operation_duration"),
    ({"opend": 11}, "operation_duration"),
    ({"age": "unknown"}, "age"),
    ({"preop_cr": 0}, "egfr"),
])
def test_missing_predictors_are_not_zero_points(row, overrides, component):
    result = spark.spark_score(row | overrides)
    assert result["status"] == "missing"
    assert result["component_available"][component] is False
    assert f"{component}_missing_or_invalid" in result["reasons"]
    assert result["score"] is result["positive"] is result["score_class"] is None
    assert result[f"{component}_points"] is None
    assert result["all_components_available"] is False


def test_censored_age_has_known_age_band_and_unknown_egfr(row):
    result = spark.spark_score(row | {"age": ">89"})
    assert result["adult_age_censored"] is True
    assert result["age_points"] == 13
    assert result["component_available"]["age"] is True
    assert result["component_available"]["egfr"] is False
    assert result["egfr_ml_min_1_73m2"] is None
    assert result["reasons"] == ("exact_age_unavailable_for_egfr",)
    assert result["status"] == "missing"
    assert result["score"] is None


@pytest.mark.parametrize(("score", "score_class", "positive"), [
    (19.99, "A", False), (20, "B", False),
    (39.99, "B", False), (40, "C", True),
    (59.99, "C", True), (60, "D", True),
])
def test_descriptive_classes_and_prespecified_operating_point(row, score, score_class, positive):
    result = spark.spark_score(row | {"opend": 11 + score * 720})
    assert result["score"] == pytest.approx(score)
    assert result["score_class"] == score_class
    assert result["positive"] is positive
    assert spark.SPARK_THRESHOLD == 40
