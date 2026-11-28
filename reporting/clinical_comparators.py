"""Write the clinical comparator supplement from matched aggregate results."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from reporting.manuscript_workspace.revise_publication import add_table, document, heading, note, row


COMPARATORS = {
    "asa": "ASA physical status",
    "sim_aki": "Adapted SIM-AKI",
    "sas": "Numeric Surgical Apgar Score",
}
OUTCOMES = {"any_aki": "Any AKI", "icu_admission": "ICU admission"}
SCOPES = {"main_shared": "Shared cohort", "icu_waveform_sensitivity": "Broader ICU sensitivity cohort"}
FAMILIES = {"lr": "LR", "xgb": "XGBoost", "ebm": "EBM"}
INPUTS = {
    "preop_only": "Preoperative",
    "all_five_waveforms": "Waveforms",
    "preop_and_all_five": "Combined",
}
PANEL = ["cohort_scope", "outcome", "comparator"]
METHODS = (
    "In a supplemental post-development analysis, we compared preoperative ASA physical status for both "
    "outcomes, end-of-operation SIM-AKI for 72-hour AKI, and the end-of-operation Surgical Apgar Score for "
    "observed ICU admission. We paired each clinical score with calibrated, pooled outer-test predictions "
    "from the original models on identical scorable operations. The models were fitted on their original "
    "training folds. AP was the primary discrimination metric and AUROC was secondary. We calculated "
    "nominal 95% percentile intervals from 5,000 shared, unstratified patient-cluster bootstrap draws. "
    "Fixed operating points were ASA ≥III, SIM-AKI ≥10%, and SAS ≤7. Model classifications used the "
    "saved fold-specific thresholds. Comparator Brier score applies to SIM-AKI. [1–5]"
)
LIMITATIONS = (
    "The score-specific denominators reflect predictor availability and eligibility. SIM-AKI used an "
    "outcome-blinded procedure mapping, an adult hemoglobin proxy, and CKD-EPI 2021. The recorded "
    "diagnosis had no verified assignment time. Its published "
    "probabilities target seven-day AKI, and the Seoul National University Hospital validation period "
    "overlaps the VitalDB collection period. VitalDB contains repeat operations and lacks complete evidence "
    "for baseline dialysis and other source eligibility criteria. Estimated blood loss and transfusion are "
    "case summaries with unverified availability at the exact end of surgery. The Surgical Apgar Score "
    "used numeric monitor observations and could not apply the pathological bradyarrhythmia exception. "
    "A change in stored cuff MAP or a recording gap indicated a new reading, so some identical "
    "consecutive cuff readings may have been missed. "
    "ICU admission reflects observed care and local practice. Comparator cutoffs and model thresholds "
    "represent different operating points. Intervals are conditional on the saved fits and unadjusted "
    "for multiplicity. [1–5]"
)
REFERENCES = (
    "1. Sim JH et al. J Intern Med. 2026;300:329–344. https://doi.org/10.1111/joim.70130",
    "2. Regenbogen SE et al. Arch Surg. 2009;144:30–36. https://doi.org/10.1001/archsurg.2008.504",
    "3. Lavezzo B et al. J Anesth Analg Crit Care. 2025;5:20. https://doi.org/10.1186/s44158-025-00239-w",
    "4. Lee HC et al. Sci Data. 2022;9:279. https://doi.org/10.1038/s41597-022-01411-5",
    "5. Goodwin AJ. VitalDB metrology atlas. https://vitaldb.metrology-atlas.org/examples/cuff-vs-arterial.html",
)


def _estimate(value: float, lower: float, upper: float, *, signed: bool = False) -> str:
    if pd.isna(value):
        return "—"
    point = format(value, "+.3f" if signed else ".3f")
    if pd.isna(lower) or pd.isna(upper):
        return point
    return f"{point} ({lower:.3f} to {upper:.3f})"


def write_supplement(output: Path) -> tuple[Path, Path]:
    """Render each comparator on its own validated denominator."""
    metrics = pd.read_csv(output / "metrics.csv")
    deltas = pd.read_csv(output / "paired_comparisons.csv")
    coverage = pd.read_csv(output / "matched_coverage.csv")
    metric_panels = dict(tuple(metrics.groupby(PANEL, sort=False)))
    delta_ap = deltas.loc[deltas["metric"].eq("ap")].set_index(
        PANEL + ["model_type", "feature_set"], verify_integrity=True,
    )
    doc = document("Clinical score benchmarks")
    heading(doc, "Supplemental clinical score benchmarks")
    results = []
    for denominator in coverage.itertuples(index=False):
        panel = (denominator.cohort_scope, denominator.outcome, denominator.comparator)
        scope, outcome, comparator = panel
        name = f"{OUTCOMES[outcome]} · {COMPARATORS[comparator]}"
        subheading = f"{name} · {SCOPES[scope]}"
        heading(doc, subheading)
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
            f"including {denominator.n_events:,} events in {denominator.n_event_patients:,} patients "
            f"({denominator.prevalence:.1%} operation-level prevalence). "
            f"Coverage was {denominator.retained_fraction:.1%} of the eligible study operations."
        ))
        table = add_table(doc, [1.50, 1.02, 1.49, 1.49, 1.49])
        row(table, ["Model", "Inputs", "AP (95% CI)", "AUROC (95% CI)", "ΔAP (95% CI)"], header=True)
        for measurement in metric_panels[panel].itertuples(index=False):
            is_comparator = measurement.model_type == "clinical_score"
            contrast = "—"
            if not is_comparator:
                difference = delta_ap.loc[(*panel, measurement.model_type, measurement.feature_set)]
                contrast = _estimate(difference.delta, difference.ci_lower, difference.ci_upper, signed=True)
            row(table, [
                COMPARATORS[comparator] if is_comparator else FAMILIES[measurement.model_type],
                "Clinical score" if is_comparator else INPUTS[measurement.feature_set],
                _estimate(measurement.ap, measurement.ap_ci_lower, measurement.ap_ci_upper),
                _estimate(measurement.auroc, measurement.auroc_ci_lower, measurement.auroc_ci_upper),
                contrast,
            ])
            if is_comparator:
                ap = _estimate(measurement.ap, measurement.ap_ci_lower, measurement.ap_ci_upper)
                sentence = (
                    f"For {OUTCOMES[outcome].lower()} in the {SCOPES[scope].lower()}, "
                    f"{COMPARATORS[comparator]} yielded AP {ap} on "
                    f"{denominator.n_operations:,} matched operations "
                    f"({denominator.retained_fraction:.1%} coverage)."
                )
                combined = deltas.loc[
                    deltas["metric"].eq("ap")
                    & deltas["cohort_scope"].eq(scope)
                    & deltas["outcome"].eq(outcome)
                    & deltas["comparator"].eq(comparator)
                    & deltas["feature_set"].eq("preop_and_all_five"), "delta"
                ].dropna()
                if len(combined) == len(FAMILIES):
                    sentence += (
                        f" The combined-model AP differences ranged from "
                        f"{combined.min():+.3f} to {combined.max():+.3f} across the three families."
                    )
                results.append(sentence)
    note(doc, METHODS)
    note(doc, LIMITATIONS)
    for reference in REFERENCES:
        note(doc, reference)
    manuscript = (
        "# Supplemental clinical benchmarks\n\n"
        "Place the clinical score tables after the primary model-comparison supplement. Cite the "
        "tables from the supplemental Methods and Results. Review coverage and fidelity for "
        "each score using the feasibility and matched coverage files before manuscript inclusion.\n\n"
        f"## Methods\n\n{METHODS}\n\n## Results\n\n"
        + "\n\n".join(results)
        + f"\n\n## Limitations\n\n{LIMITATIONS}\n\n## References\n\n"
        + "\n".join(REFERENCES)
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
