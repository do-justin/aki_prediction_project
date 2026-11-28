"""Adapted nine-component SPARK index using structured VitalDB inputs."""

from bisect import bisect_right
from collections.abc import Mapping

from results_recreation.clinical_score_functions import _binary, _number, _ordered_interval, _result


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
            "lower_bounds": [30, 45, 60],
            "points": [22, 15, 8, 0],
        },
        "hypoalbuminemia": {"source": "preop_alb", "unit": "g/dL", "below": 3.5, "points": 8},
        "anemia": {"source": "preop_hb", "unit": "g/dL", "below": {"F": 12, "M": 13}, "points": 4},
        "hyponatremia": {"source": "preop_na", "unit": "mmol/L", "below": 135, "points": 3},
    },
    "structurally_unavailable_points": {"dipstick_albuminuria": 6, "raas_inhibitor_use": 6},
    "original_class_boundaries": [20, 40, 60],
    "threshold_for_uncertainty_audit": 40,
    "eligibility": {
        "minimum_age_years": 18,
        "minimum_surgery_seconds": 3600,
        "minimum_egfr_ml_min_1_73m2": 15,
        "exclusive_maximum_creatinine_mg_dl": 4,
        "source_department_aliases": [
            "general surgery", "gynecology", "neurosurgery", "obstetrics and gynecology",
            "orthopedic surgery", "orthopedics", "urologic surgery", "urology",
        ],
        "known_exclusions": ["nephrectomy", "kidney_transplant", "known_dialysis", "deceased_donor"],
        "retain_observably_eligible_with_unverified_source_history": True,
        "repeat_operations": "retain",
    },
}

_COMPONENTS = SPARK_SPECIFICATION["components"]
_ELIGIBILITY = SPARK_SPECIFICATION["eligibility"]
_DEPARTMENTS = frozenset(_ELIGIBILITY["source_department_aliases"])
_UNOBSERVED_POINTS = sum(SPARK_SPECIFICATION["structurally_unavailable_points"].values())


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


def _full_score_details(score: float | None) -> dict:
    if score is None:
        return dict.fromkeys((
            "full_score_lower", "full_score_upper", "original_class_lower",
            "original_class_upper", "full_class_determinate", "class_40_status",
        ))
    upper = score + _UNOBSERVED_POINTS
    boundaries = SPARK_SPECIFICATION["original_class_boundaries"]
    low_class = "ABCD"[bisect_right(boundaries, score)]
    high_class = "ABCD"[bisect_right(boundaries, upper)]
    threshold = SPARK_SPECIFICATION["threshold_for_uncertainty_audit"]
    boundary_status = "indeterminate"
    if score >= threshold:
        boundary_status = "definitely_above"
    elif upper < threshold:
        boundary_status = "definitely_below"
    return {
        "full_score_lower": score,
        "full_score_upper": upper,
        "original_class_lower": low_class,
        "original_class_upper": high_class,
        "full_class_determinate": low_class == high_class,
        "class_40_status": boundary_status,
    }


def spark_score(row: Mapping) -> dict:
    """Score nine retained components and audit observable source eligibility.

    Optional exclusion flags record positive evidence separately from uncertain
    history. Missing source history does not invalidate an otherwise observable
    score. Component availability counts measured inputs even outside domain.
    """
    raw_age = row.get("age")
    age = _number(raw_age)
    age = age if age is not None and age >= 0 else None
    censored_older_adult = isinstance(raw_age, str) and raw_age.strip() == ">89"
    is_adult = age >= _ELIGIBILITY["minimum_age_years"] if age is not None else None
    if censored_older_adult:
        is_adult = True

    sex = str(row.get("sex")).strip().upper()
    sex_points = _COMPONENTS["sex"]["points"].get(sex)
    department = row.get("department")
    department = department.strip().casefold() if isinstance(department, str) else None
    if department in ("", "unknown", "na", "n/a", "nan", "none", "<na>"):
        department = None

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
    if is_adult and age is not None and sex_points is not None and creatinine is not None:
        try:
            egfr = _number(_egfr_ckdepi_2009(creatinine, age, sex))
        except (OverflowError, ZeroDivisionError):
            pass

    minimum_egfr = _ELIGIBILITY["minimum_egfr_ml_min_1_73m2"]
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
    missing = tuple(f"{name}_missing_or_invalid" for name, present in available.items() if not present)

    flags = {name: _binary(row.get(name)) for name in _ELIGIBILITY["known_exclusions"]}
    ineligible = tuple(
        reason for reason, applies in (
            ("age_under_18", is_adult is False),
            ("department_outside_published_scope", department is not None and department not in _DEPARTMENTS),
            ("operation_under_one_hour",
             duration_seconds is not None and duration_seconds < _ELIGIBILITY["minimum_surgery_seconds"]),
            ("creatinine_at_least_4",
             creatinine is not None and creatinine >= _ELIGIBILITY["exclusive_maximum_creatinine_mg_dl"]),
            ("egfr_below_15", egfr is not None and egfr < minimum_egfr),
            ("nephrectomy", flags["nephrectomy"] is True),
            ("kidney_transplant", flags["kidney_transplant"] is True),
            ("known_baseline_dialysis", flags["known_dialysis"] is True),
            ("deceased_donor_procedure", flags["deceased_donor"] is True),
        ) if applies
    )
    unknown_screen = tuple(
        reason for reason, applies in (
            ("adult_age_unascertainable", is_adult is None),
            ("department_unascertainable", department is None),
            ("surgical_duration_unascertainable", duration_seconds is None),
            ("baseline_creatinine_unascertainable", creatinine is None),
            ("baseline_egfr_unascertainable", egfr is None and is_adult is not False),
        ) if applies
    )
    unknown_history = tuple(f"{name}_history_unverified" for name, value in flags.items() if value is None)
    unknown_history += ("preoperative_creatinine_trajectory_unverified",)
    eligibility = "ineligible" if ineligible else "unascertainable" if unknown_screen else "eligible"

    score = None if missing or ineligible or unknown_screen else sum(points.values())
    return _result(
        score, score, missing=(*missing, *unknown_screen), ineligible=ineligible,
        component_available=available,
        all_components_available=all(available.values()),
        eligibility=eligibility,
        eligibility_reasons=(*ineligible, *unknown_screen),
        unascertainable_eligibility_reasons=(*unknown_screen, *unknown_history),
        operation_hours=operation_hours,
        egfr_ml_min_1_73m2=egfr,
        adult_age_censored=censored_older_adult,
        department=department,
        **flags,
        **{f"{name}_points": value for name, value in points.items()},
        **_full_score_details(score),
    )
