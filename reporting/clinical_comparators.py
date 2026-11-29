"""Write the clinical comparator supplement from matched aggregate results."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from reporting.manuscript_workspace.revise_publication import add_table, document, heading, note, row
from reporting.manuscript_workspace.revision_data import FAMILIES


COMPARATORS = {
    "asa": "ASA physical status",
    "sas": "Numeric Surgical Apgar Score",
    "spark": "Adapted SPARK index (9 components)",
}
OUTCOMES = {"any_aki": "Any AKI", "icu_admission": "ICU admission"}
SCOPES = {"main_shared": "Shared cohort", "icu_waveform_sensitivity": "Broader ICU sensitivity cohort"}
INPUTS = {
    "preop_only": "Preoperative",
    "all_five_waveforms": "Five waveforms",
    "preop_and_all_five": "Combined",
}
PANEL = ["cohort_scope", "outcome", "comparator"]
KEY = ["model_type", "feature_set"]
RECORDED_EBL_FILES = (
    "sas_recorded_ebl_metrics.csv",
    "sas_recorded_ebl_paired_comparisons.csv",
    "sas_recorded_ebl_matched_coverage.csv",
)
OPERATING_POINTS = {"asa_ge_3": "ASA ≥III", "sas_le_4": "SAS ≤4", "sas_le_7": "SAS ≤7", "spark_ge_40": "SPARK ≥40"}
BINARY_METRICS = ("sensitivity", "specificity", "precision", "f1", "accuracy")
SPARK_CLASS_BANDS = {"A": "<20", "B": "20–<40", "C": "40–<60", "D": "≥60"}
SPARK_MAPPING_HEADERS = ("Predictor", "VitalDB field or derivation", "Points")
SPARK_MAPPING = (
    ("Age", "age (years)", "<40: 0, 40–<60: 6, 60–<80: 9, ≥80: 13"),
    ("Sex", "sex", "Female: 0, male: 8"),
    ("Actual operative duration", "(opend − opstart) / 3,600 (hours)", "5 per hour, unrounded"),
    ("Emergency operation", "emop", "7 if present, otherwise 0"),
    ("Diabetes mellitus", "preop_dm", "4 if present, otherwise 0"),
    ("Baseline eGFR", "2009 CKD-EPI from preop_cr, age and sex (mL/min/1.73 m²)",
     "≥60: 0, 45–<60: 8, 30–<45: 15, 15–<30: 22. Undefined below 15."),
    ("Hypoalbuminemia", "preop_alb (g/dL)", "8 if <3.5, otherwise 0"),
    ("Anemia", "preop_hb (g/dL) and sex", "4 if <12 for females or <13 for males, otherwise 0"),
    ("Hyponatremia", "preop_na (mmol/L)", "3 if <135, otherwise 0"),
    ("Preoperative dipstick albuminuria", "Unavailable", "Omitted"),
    ("Preoperative RAAS inhibitor use", "Unavailable", "Omitted"),
)
METHODS = (
    "In a supplemental post-development analysis, we benchmarked preoperative ASA physical status and "
    "end-of-operation Surgical Apgar Score (SAS) for 72-hour creatinine-defined AKI and observed ICU admission. "
    "Discrimination used the ordinal ASA class and 10 − SAS. Fixed operating points were ASA ≥III for both "
    "outcomes, SAS ≤4 for AKI, and SAS ≤7 for ICU admission. The SAS thresholds draw on evidence from "
    "emergency surgery and consensus guidance for elective major abdominal surgery, respectively. A radical "
    "cystectomy study also associated low SAS with AKI. [1–5]",
    "For the Adapted SPARK index (9 components), we omitted preoperative dipstick albuminuria and "
    "renin–angiotensin–aldosterone system (RAAS) inhibitor use and substituted actual for expected operative "
    "duration. We retained the published weights for the nine available predictors and used the 2009 "
    "creatinine-based CKD-EPI equation without the race multiplier. We evaluated the continuous adapted index "
    "and the published ≥40-point operating point among operations in the existing VitalDB AKI cohort with "
    "calculable scores. Published A–D boundaries defined descriptive score bands. [6,7]",
    "We paired each clinical score with calibrated, pooled outer-test predictions from LR, XGBoost and EBM "
    "on identical scorable operations. The models used preoperative inputs, all five waveforms, or both. "
    "Model classifications used the saved fold-specific thresholds. Average precision (AP) was primary and "
    "AUROC was secondary. We calculated nominal 95% percentile intervals for score and model estimates and "
    "paired model-minus-score differences using 5,000 shared, unstratified patient-cluster bootstrap draws. "
    "We compared prevalence and model discrimination with the original cohort to describe selection into "
    "each matched subset.",
)
LIMITATIONS = (
    "Each matched subset depended on availability of the required measurements. The VitalDB cohort retains "
    "repeat operations and uses a 72-hour creatinine endpoint. The original SPARK study used the first "
    "operation per patient, selected surgical departments, additional eligibility criteria, and creatinine "
    "measurements extending to two weeks. Actual duration moves the adapted assessment to operation completion. "
    "Omitting albuminuria and RAAS inhibitor use can lower raw scores and alter threshold performance. "
    "The clinical benchmark applies to the nine-component adaptation. Published class risks apply to the "
    "original instrument. [6,7]",
    "SAS used numeric monitor observations. Pathological bradyarrhythmias were unascertainable. A change "
    "in stored cuff pressure or a recording gap indicated a new reading, so identical consecutive cuff "
    "readings may have been missed. Estimated blood loss was a case summary with unverified availability "
    "at the exact operation end. ICU admission reflects observed care and local practice. Comparator and "
    "model cutoffs represent different operating points. The intervals condition on the saved fits and "
    "use nominal coverage across comparisons. [2,5,7,8]",
)
SAS_EBL_METHODS = (
    "For the primary SAS analysis, we assigned 0 mL of estimated blood loss (EBL) only when the EBL field "
    "was blank and the recorded intraoperative red-cell transfusion was zero. We retained valid recorded "
    "blood loss, including recorded zero. Wanderer et al. provide precedent for assigning zero to missing "
    "EBL when calculating SAS. We restricted the sensitivity analysis to scorable operations with recorded "
    "EBL and matched SAS and all models on those operations. [9]"
)
SAS_EBL_LIMITATIONS = (
    "Operations without red-cell transfusion can still have blood loss above 100 mL. The zero-fill assumption "
    "about documentation remains unverified at Seoul National University Hospital. The recorded-EBL analysis "
    "changes the evaluated population, so shifts in benchmark performance can also reflect case mix."
)
SAS_EBL_REFERENCE = ("Wanderer JP et al. Anesthesiology. 2013;119:516–524.", "https://doi.org/10.1097/ALN.0b013e31829ce8fd")
REFERENCES = (
    ("American Society of Anesthesiologists. Anesthesiology Open. 2026;1:e0002.",
     "https://doi.org/10.1097/ao9.0000000000000002"),
    ("Regenbogen SE et al. Arch Surg. 2009;144:30–36.", "https://doi.org/10.1001/archsurg.2008.504"),
    ("Toyonaga Y et al. Acta Anaesthesiol Scand. 2017;61:1253–1261.", "https://doi.org/10.1111/aas.12965"),
    ("Lone Z et al. Urol Oncol. 2022;40:194.e1–194.e6.", "https://doi.org/10.1016/j.urolonc.2021.09.006"),
    ("Lavezzo B et al. J Anesth Analg Crit Care. 2025;5:20.", "https://doi.org/10.1186/s44158-025-00239-w"),
    ("Park S et al. J Am Soc Nephrol. 2019;30:170–181.", "https://doi.org/10.1681/ASN.2018070757"),
    ("Lee HC et al. Sci Data. 2022;9:279.", "https://doi.org/10.1038/s41597-022-01411-5"),
    ("Goodwin AJ et al. VitalDB metrology atlas.", "https://vitaldb.metrology-atlas.org/examples/cuff-vs-arterial.html"),
)


def _estimate(value: float, lower: float, upper: float, *, signed: bool = False) -> str:
    if pd.isna(value):
        return "—"
    point = format(value, "+.3f" if signed else ".3f")
    if pd.isna(lower) or pd.isna(upper):
        return point
    return f"{point} ({lower:.3f} to {upper:.3f})"


def _model_display(measurement) -> tuple[str, str]:
    if measurement.model_type == "clinical_score":
        return "Clinical score", "—"
    return FAMILIES[measurement.model_type][0], INPUTS[measurement.feature_set]


def _discrimination_table(doc, measurements: pd.DataFrame, deltas: pd.DataFrame) -> None:
    table = add_table(doc, [0.89, 0.97, 1.28, 1.28, 1.28, 1.28])
    row(table, [
        "Model", "Inputs", "AP (95% CI)", "AUROC (95% CI)", "ΔAP (95% CI)", "ΔAUROC (95% CI)",
    ], header=True, compact=True, font_size=8)
    for measurement in measurements.itertuples(index=False):
        contrasts = ["—", "—"]
        if measurement.model_type != "clinical_score":
            contrasts = []
            for metric in ("ap", "auroc"):
                contrast = deltas.loc[(measurement.model_type, measurement.feature_set, metric)]
                contrasts.append(_estimate(contrast.delta, contrast.ci_lower, contrast.ci_upper, signed=True))
        row(table, [
            *_model_display(measurement),
            _estimate(measurement.ap, measurement.ap_ci_lower, measurement.ap_ci_upper),
            _estimate(measurement.auroc, measurement.auroc_ci_lower, measurement.auroc_ci_upper),
            *contrasts,
        ], compact=True, font_size=8)


def _operating_point_table(doc, measurements: pd.DataFrame, score) -> None:
    note(doc, f"Fixed comparator operating point {OPERATING_POINTS[score.threshold_policy]}.")
    table = add_table(doc, [1.11, 1.10, 0.99, 0.99, 0.99, 0.83, 0.99])
    row(table, [
        "Model", "Inputs", "Sensitivity", "Specificity", "Precision", "F1", "Accuracy",
    ], header=True, compact=True, font_size=8)
    for measurement in measurements.itertuples(index=False):
        values = [getattr(measurement, key) for key in BINARY_METRICS]
        row(table, [
            *_model_display(measurement),
            *("—" if pd.isna(value) else f"{value:.3f}" for value in values),
        ], compact=True, font_size=8)


def _selection_text(measurements: pd.DataFrame) -> str:
    changes = []
    for metric, label in (("ap", "AP"), ("auroc", "AUROC")):
        shift = measurements[f"matched_minus_full_{metric}"].dropna()
        if not shift.empty:
            changes.append(f"{label} {shift.min():+.3f} to {shift.max():+.3f}")
    return (
        "Matched minus original-cohort ML estimates across configurations were "
        + " and ".join(changes)
        + "."
    ) if changes else ""


def _spark_class_counts(output: Path) -> dict:
    path = output / "score_manifest.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text())
    return manifest.get("coverage", {}).get("main_shared", {}).get("spark", {}).get("numerical_class_counts", {})


def _spark_class_text(counts: dict, n_operations: int) -> str:
    if sum(counts.values()) != n_operations or not counts.keys() <= SPARK_CLASS_BANDS.keys():
        raise ValueError("Observed SPARK classes differ from the matched denominator")
    labels = [
        f"{grade} ({bounds}) {counts.get(grade, 0):,} ({counts.get(grade, 0) / n_operations:.1%})"
        for grade, bounds in SPARK_CLASS_BANDS.items()
    ]
    return "Descriptive adapted SPARK classes were " + ", ".join(labels) + "."


def _spark_predictor_mapping(doc) -> str:
    heading(doc, "Adapted SPARK predictor mapping")
    table = add_table(doc, [1.55, 2.27, 3.16])
    row(table, SPARK_MAPPING_HEADERS, header=True)
    for components in SPARK_MAPPING:
        row(table, components)
    markdown_rows = (SPARK_MAPPING_HEADERS, ("---", "---", "---"), *SPARK_MAPPING)
    return "\n".join("| " + " | ".join(items) + " |" for items in markdown_rows)


def _recorded_ebl_shift(primary: pd.DataFrame, recorded: pd.DataFrame) -> str:
    if set(primary.index) != set(recorded.index):
        raise ValueError("Recorded-EBL sensitivity uses different model configurations than the primary analysis")
    parts = []
    for metric, label in (("ap", "ΔAP"), ("auroc", "ΔAUROC")):
        values = pd.concat([
            primary.xs(metric, level="metric").delta.rename("primary"),
            recorded.xs(metric, level="metric").delta.rename("recorded"),
        ], axis=1).dropna()
        if not values.empty:
            shift = values.recorded - values.primary
            reversals = int((values.recorded * values.primary < 0).sum())
            parts.append(
                f"{label} {shift.min():+.3f} to {shift.max():+.3f} (sign reversals {reversals}/{len(shift)})"
            )
    if not parts:
        return ""
    return "Changes in model-minus-SAS point differences (recorded EBL minus primary) were " + " and ".join(parts) + "."


def _recorded_ebl_results(doc, output: Path, coverage: pd.DataFrame, primary_differences: dict) -> list[str]:
    paths = [output / name for name in RECORDED_EBL_FILES]
    present = [path.is_file() for path in paths]
    if not any(present):
        return []
    if not all(present):
        raise ValueError("Recorded-EBL SAS sensitivity requires all three aggregate files")
    metrics, deltas, recorded = (pd.read_csv(path) for path in paths)
    primary = coverage.loc[coverage.comparator.eq("sas")].set_index(PANEL, verify_integrity=True)
    recorded = recorded.set_index(PANEL, verify_integrity=True)
    if primary.empty or set(recorded.index) != set(primary.index):
        raise ValueError("Recorded-EBL sensitivity coverage differs from the primary SAS panels")

    heading(doc, "Surgical Apgar sensitivity with recorded blood loss")
    results = []
    for panel, denominator in recorded.iterrows():
        scope, outcome, _ = panel
        main = primary.loc[panel]
        if (
            (denominator.n_source_operations, denominator.n_source_patients, denominator.n_source_events)
            != (main.n_source_operations, main.n_source_patients, main.n_source_events)
            or denominator.n_operations > main.n_operations
            or denominator.n_patients > main.n_patients
            or denominator.n_events > main.n_events
        ):
            raise ValueError(f"Recorded-EBL SAS denominators differ from the primary cohort for {panel}")
        n_imputed = main.n_operations - denominator.n_operations
        description = f"{OUTCOMES[outcome]} in the {SCOPES[scope].lower()}"
        if denominator.n_operations == 0:
            result = (
                f"For {description}, zero of {main.n_operations:,.0f} primary scorable operations "
                "had recorded EBL."
            )
        else:
            mask = metrics[PANEL].eq(panel).all(axis=1)
            score, = metrics.loc[mask & metrics.model_type.eq("clinical_score")].itertuples(index=False)
            differences = deltas.loc[deltas[PANEL].eq(panel).all(axis=1)].set_index(KEY + ["metric"], verify_integrity=True)
            result = (
                f"For {description}, recorded EBL was available for {denominator.n_operations:,.0f} of "
                f"{main.n_operations:,.0f} primary scorable operations. "
                f"The recorded subset included {denominator.n_patients:,.0f} patients and "
                f"{denominator.n_events:,.0f} events ({denominator.prevalence:.1%}) versus "
                f"{main.n_events:,.0f} ({main.prevalence:.1%}) in the primary analysis. "
                f"The primary analysis included {n_imputed:,.0f} operations with imputed EBL. "
                f"On the recorded subset, SAS yielded AP {_estimate(score.ap, score.ap_ci_lower, score.ap_ci_upper)} "
                f"and AUROC {_estimate(score.auroc, score.auroc_ci_lower, score.auroc_ci_upper)}."
            )
            shift = _recorded_ebl_shift(primary_differences[panel], differences)
            if shift:
                result += " " + shift
        note(doc, result)
        results.append(result)
    return results


def write_supplement(output: Path) -> tuple[Path, Path]:
    """Render each comparator on its own validated denominator."""
    metrics = pd.read_csv(output / "metrics.csv")
    deltas = pd.read_csv(output / "paired_comparisons.csv")
    coverage = pd.read_csv(output / "matched_coverage.csv")
    spark_classes = _spark_class_counts(output)
    metric_panels = dict(tuple(metrics.groupby(PANEL, sort=False)))
    difference_panels = {
        panel: values.set_index(KEY + ["metric"], verify_integrity=True)
        for panel, values in deltas.groupby(PANEL, sort=False)
    }
    doc = document("Clinical score benchmarks")
    heading(doc, "Supplemental clinical score benchmarks")
    note(doc, (
        "ΔAP and ΔAUROC are model minus clinical score on the same operations. "
        "Combined denotes preoperative inputs plus all five waveforms."
    ))
    results = []
    for denominator in coverage.itertuples(index=False):
        panel = (denominator.cohort_scope, denominator.outcome, denominator.comparator)
        scope, outcome, comparator = panel
        name = f"{OUTCOMES[outcome]} · {COMPARATORS[comparator]}"
        heading(doc, f"{name} · {SCOPES[scope]}")
        if not denominator.n_operations:
            sentence = (
                f"{name} had no scorable operations among "
                f"{denominator.n_source_operations:,} operations in the {SCOPES[scope].lower()}."
            )
            note(doc, sentence)
            results.append(sentence)
            continue
        note(doc, (
            f"{denominator.n_operations:,} operations from {denominator.n_patients:,} patients, "
            f"including {denominator.n_events:,} events in {denominator.n_event_patients:,} patients. "
            f"Outcome prevalence was {denominator.prevalence:.1%} on matched operations and "
            f"{denominator.source_prevalence:.1%} in the original cohort. "
            f"Coverage was {denominator.retained_fraction:.1%} of "
            f"{denominator.n_source_operations:,} original operations."
        ))
        measurements = metric_panels[panel]
        score, = measurements.loc[measurements["model_type"].eq("clinical_score")].itertuples(index=False)
        differences = difference_panels[panel]
        _discrimination_table(doc, measurements, differences)
        selection = _selection_text(measurements)
        if selection:
            note(doc, selection)
        _operating_point_table(doc, measurements, score)
        class_summary = ""
        if comparator == "spark" and spark_classes:
            class_summary = _spark_class_text(spark_classes, denominator.n_operations)
            note(doc, class_summary)
        ap = _estimate(score.ap, score.ap_ci_lower, score.ap_ci_upper)
        auroc = _estimate(score.auroc, score.auroc_ci_lower, score.auroc_ci_upper)
        sentence = (
            f"For {OUTCOMES[outcome].lower()} in the {SCOPES[scope].lower()}, "
            f"{COMPARATORS[comparator]} yielded AP {ap} and AUROC {auroc} on "
            f"{denominator.n_operations:,} matched operations ({denominator.retained_fraction:.1%} coverage). "
            f"Outcome prevalence was {denominator.prevalence:.1%} in the matched subset and "
            f"{denominator.source_prevalence:.1%} in the original cohort."
        )
        results.append(" ".join(filter(None, (sentence, selection, class_summary))))

    recorded_ebl_results = _recorded_ebl_results(doc, output, coverage, difference_panels)
    methods = (*METHODS, SAS_EBL_METHODS) if recorded_ebl_results else METHODS
    limitations = (*LIMITATIONS, SAS_EBL_LIMITATIONS) if recorded_ebl_results else LIMITATIONS
    references = (*REFERENCES, SAS_EBL_REFERENCE) if recorded_ebl_results else REFERENCES
    spark_mapping = _spark_predictor_mapping(doc)
    for title, paragraphs in (("Methods", methods), ("Limitations", limitations)):
        heading(doc, title)
        for paragraph in paragraphs:
            note(doc, paragraph)
    heading(doc, "References")
    for index, (reference, url) in enumerate(references, start=1):
        note(doc, f"{index}. {reference} {url}")
    manuscript = (
        "# Supplemental clinical benchmarks\n\n"
        "Place the clinical score tables after the primary model-comparison supplement. Cite the "
        "tables from the supplemental Methods and Results.\n\n"
        "## Methods\n\n"
        + "\n\n".join(methods)
        + "\n\n## Adapted SPARK predictor mapping\n\n"
        + spark_mapping
        + "\n\n## Results\n\n"
        + "\n\n".join(results)
        + ("\n\n### Surgical Apgar sensitivity with recorded blood loss\n\n" + "\n\n".join(recorded_ebl_results)
           if recorded_ebl_results else "")
        + "\n\n## Limitations\n\n"
        + "\n\n".join(limitations)
        + "\n\n## References\n\n"
        + "\n".join(f"{index}. [{reference}]({url})" for index, (reference, url) in enumerate(references, start=1))
        + "\n"
    )
    document_path = output / "clinical_comparator_supplement.docx"
    manuscript_path = output / "manuscript_text.md"
    with TemporaryDirectory(dir=output) as path:
        directory = Path(path)
        doc.save(directory / document_path.name)
        (directory / manuscript_path.name).write_text(manuscript, encoding="utf-8")
        (directory / document_path.name).replace(document_path)
        (directory / manuscript_path.name).replace(manuscript_path)
    return document_path, manuscript_path
