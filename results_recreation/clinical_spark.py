"""Adapted nine-component SPARK index using structured VitalDB inputs."""

from bisect import bisect_right
from collections.abc import Mapping

from results_recreation.clinical_score_functions import _binary, _number, _ordered_interval


SPARK_THRESHOLD = 40

# Park et al., JASN 2019, Figure 4, Supplemental Methods 1 and 2.
# https://pmc.ncbi.nlm.nih.gov/articles/PMC6317608/
SPARK_SPECIFICATION = {
    "name": "Adapted SPARK index (9 components)",
    "source_doi": "10.1681/ASN.2018070757",
    "source_supplement": "https://jasn.asnjournals.org/lookup/suppl/doi:10.1681/ASN.2018070757/-/DCSupplemental",
    "source_calculator": (
        "https://github.com/SNUHnephrology/postop/blob/"
        "d740a2968317361b2f878bbc7ccd5996df52e355/src/App.tsx"
    ),
    "prediction_time": "operation_end",
    "components": {
        "age": {"source": "age", "lower_bounds": [40, 60, 80], "points": [0, 6, 9, 13]},
        "sex": {"source": "sex", "points": {"F": 0, "M": 8}},
        "operation_duration": {"source_seconds": ["opstart", "opend"], "points_per_hour": 5, "round": False},
        "emergency": {"source": "emop", "positive_points": 7},
        "diabetes": {"source": "preop_dm", "positive_points": 4},
        "egfr": {
            "source": ["preop_cr", "age", "sex"],
            "unit": "mL/min/1.73 m²",
            "equation": "CKD-EPI 2009 creatinine, non-Black coefficients as in the source cohort",
            "round": False,
            "minimum_adult_age_years": 18,
            "minimum_defined_egfr": 15,
            "lower_bounds": [30, 45, 60],
            "points": [22, 15, 8, 0],
        },
        "hypoalbuminemia": {"source": "preop_alb", "unit": "g/dL", "below": 3.5, "points": 8},
        "anemia": {"source": "preop_hb", "unit": "g/dL", "below": {"F": 12, "M": 13}, "points": 4},
        "hyponatremia": {"source": "preop_na", "unit": "mmol/L", "below": 135, "points": 3},
    },
    "omitted_predictors": ["dipstick_albuminuria", "raas_inhibitor_use"],
    "original_class_boundaries": [20, SPARK_THRESHOLD, 60],
    "binary_positive_at_or_above": SPARK_THRESHOLD,
}

_COMPONENTS = SPARK_SPECIFICATION["components"]


def _positive_number(raw) -> float | None:
    value = _number(raw)
    return value if value is not None and value > 0 else None


def _egfr_ckdepi_2009(creatinine: float, age: float, sex: str) -> float:
    """Creatinine CKD-EPI 2009 using coefficients for the original Korean cohort."""
    female = sex == "F"
    ratio = creatinine / (0.7 if female else 0.9)
    alpha = -0.329 if female else -0.411
    return (
        141 * min(ratio, 1) ** alpha * max(ratio, 1) ** -1.209
        * 0.993 ** age * (1.018 if female else 1.0)
    )


def _bin_points(value: float, component: str) -> int:
    config = _COMPONENTS[component]
    return config["points"][bisect_right(config["lower_bounds"], value)]


def _low_lab_points(value: float | None, component: str, sex: str | None = None) -> int | None:
    if value is None:
        return None
    config = _COMPONENTS[component]
    threshold = config["below"] if sex is None else config["below"][sex]
    return config["points"] if value < threshold else 0


def spark_score(row: Mapping) -> dict:
    """Benchmark the nine retained components wherever the points are defined."""
    raw_age = row.get("age")
    age = _number(raw_age)
    age = age if age is not None and age >= 0 else None
    censored_older_adult = isinstance(raw_age, str) and raw_age.strip() == ">89"
    egfr_config = _COMPONENTS["egfr"]
    age_below_domain = age is not None and age < egfr_config["minimum_adult_age_years"]
    sex = str(row.get("sex")).strip().upper()
    sex_points = _COMPONENTS["sex"]["points"].get(sex)

    interval = _ordered_interval(row.get("opstart"), row.get("opend"))
    duration_seconds = interval[1] - interval[0] if interval else None
    operation_hours = duration_seconds / 3600 if duration_seconds is not None else None
    emergency = _binary(row.get("emop"))
    diabetes = _binary(row.get("preop_dm"))
    creatinine = _positive_number(row.get("preop_cr"))
    albumin = _positive_number(row.get("preop_alb"))
    hemoglobin = _positive_number(row.get("preop_hb"))
    sodium = _positive_number(row.get("preop_na"))
    egfr = None
    undefined = []
    minimum_egfr = egfr_config["minimum_defined_egfr"]
    if age_below_domain:
        undefined.append("age_below_18_for_ckdepi")
    elif age is not None and sex_points is not None and creatinine is not None:
        try:
            egfr = _number(_egfr_ckdepi_2009(creatinine, age, sex))
        except (OverflowError, ZeroDivisionError):
            pass
        if egfr is None:
            undefined.append("egfr_calculation_undefined")
        elif egfr < minimum_egfr:
            undefined.append("egfr_below_15")

    points = {
        "age": _bin_points(age, "age") if age is not None else (13 if censored_older_adult else None),
        "sex": sex_points,
        "operation_duration": (
            duration_seconds / (3600 / _COMPONENTS["operation_duration"]["points_per_hour"])
            if duration_seconds is not None else None
        ),
        "emergency": _COMPONENTS["emergency"]["positive_points"] * emergency if emergency is not None else None,
        "diabetes": _COMPONENTS["diabetes"]["positive_points"] * diabetes if diabetes is not None else None,
        "egfr": _bin_points(egfr, "egfr") if egfr is not None and egfr >= minimum_egfr else None,
        "hypoalbuminemia": _low_lab_points(albumin, "hypoalbuminemia"),
        "anemia": _low_lab_points(hemoglobin, "anemia", sex) if sex_points is not None else None,
        "hyponatremia": _low_lab_points(sodium, "hyponatremia"),
    }
    available = {name: value is not None for name, value in points.items()}
    available["egfr"] = egfr is not None
    missing = [
        f"{name}_missing_or_invalid"
        for name, present in available.items()
        if not present and name != "egfr"
    ]
    if egfr is None and not undefined:
        missing.append("exact_age_unavailable_for_egfr" if censored_older_adult else "egfr_missing_or_invalid")

    status = "undefined" if undefined else "missing" if missing else "available"
    score = sum(points.values()) if status == "available" else None
    boundaries = SPARK_SPECIFICATION["original_class_boundaries"]
    return {
        "score": score,
        "risk_score": score,
        "positive": score >= SPARK_THRESHOLD if score is not None else None,
        "score_class": "ABCD"[bisect_right(boundaries, score)] if score is not None else None,
        "status": status,
        "reasons": (*undefined, *missing),
        "component_available": available,
        "all_components_available": all(available.values()),
        "operation_hours": operation_hours,
        "egfr_ml_min_1_73m2": egfr,
        "adult_age_censored": censored_older_adult,
        **{f"{name}_points": value for name, value in points.items()},
    }
