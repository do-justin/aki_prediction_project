"""Build manuscript-formatted tables from the frozen EEG cohorts and model results."""

from importlib.metadata import version
from pathlib import Path

from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
import joblib
import numpy as np
import pandas as pd

from reporting.display_dictionary import load_display_dictionary
from reporting.missingness_table import compute_missingness_table
from reporting.manuscript_workspace.revise_publication import (
    MODEL_KEY, OUTCOME_KEY, abbreviation_key, add_frame, add_table, heading, note, row,
)
from reporting.manuscript_workspace.revision_data import (
    BRANCHES, FAMILIES, INPUTS, METRICS, OUTCOMES, Study, verify_baselines,
)
from reporting.manuscript_workspace.revision_tables import (
    CATEGORIES, CHANNEL_SPECS, DESCRIPTORS, LABS, clinical_predictor_table,
)
from reporting.preop_descriptives import _ecg_display, _restrict_to_roster
from data_preparation.eeg import AMPLITUDE_PROTOCOL, EEG_WAVEFORM, PROTOCOL
from results_recreation.clinical_comparator_evaluation import OUTCOME_COMPARATORS


COHORT_SOURCES = ("aki_pleth_ecg_co2_awp.csv", "aki_preop_processed.csv")
PREDICTOR_DICTIONARIES = ("clinical_parameters.csv", "lab_parameters.csv")
NATIVE_WAVEFORM_SOURCE = "physionet-vitaldb-1.0.0-native"
WAVEFORM_RATE_TRACKS = (*[spec[1].split(";", 1)[0] for spec in CHANNEL_SPECS.values()], EEG_WAVEFORM)
WAVEFORM_RATE_LABELS = ("ECG", "PPG", "CO₂", "airway pressure", "EEG")
MISSINGNESS_COHORTS = {"main_shared": "Shared", "icu_waveform_sensitivity": "Broader ICU"}
WAVEFORM_PREFIXES = {
    "SNUADC_ECG_II_": "ECG", "SNUADC_PLETH_": "PPG", "Primus_CO2_": "CO₂",
    "Primus_AWP_": "Airway pressure", "BIS_EEG1_WAV_": "EEG",
}
INPUT_CONFIGURATIONS = {
    "preop_only": "Preoperative only",
    "original_four_waveforms": "Four waveforms",
    "all_five_waveforms": "Four waveforms + EEG",
    "preop_and_original_four": "Preoperative + four waveforms",
    "preop_and_all_five": "Preoperative + four waveforms + EEG",
}
MANUSCRIPT_INPUTS = {
    "preop_only": INPUTS["preop_only"],
    "all_five_waveforms": INPUTS["all_waveforms"],
    "preop_and_all_five": INPUTS["preop_and_all_waveforms"],
}
COHORT_BANDS = (
    "Study population", "Demographics", "Operative characteristics", "Comorbidities",
    "Procedure type", "Preoperative laboratory values",
)
AGE_NOTE = "VitalDB ages recorded as >89 are counted as missing numeric age."
CI_NOTE = "95% patient-cluster intervals are conditional on the saved outer-fold fits."
CLINICAL_SCORE_GROUP = "Clinical score"
CLINICAL_SCORE_LABELS = {"asa": "ASA-PS", "sas": "Surgical Apgar Score", "spark": "Adapted SPARK"}
PHYSIOLOGIC_TABLE_TITLE = "Change in average precision after adding waveform features"
PHYSIOLOGIC_ROWS = {
    ("main_shared", "any_aki"): "AKI, shared cohort",
    ("main_shared", "icu_admission"): "ICU admission, shared cohort",
    ("icu_waveform_sensitivity", "icu_admission"): "ICU admission, broader cohort",
}


def _number(series):
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _median(series, precision):
    q1, median, q3 = series.quantile([.25, .5, .75])
    if pd.isna(median):
        return "—"
    return f"{median:.{precision}f} ({q1:.{precision}f}, {q3:.{precision}f})"


def _count(mask):
    return f"{int(mask.sum()):,} ({mask.mean():.1%})"


def _duration(cohort):
    return (_number(cohort.opend) - _number(cohort.opstart)) / 60


def _primary_characteristics(cohort):
    def continuous(label, values, precision):
        return label, _median(values, precision), _count(values.isna())

    def categorical(label, mask, source):
        return label, _count(mask), _count(source.isna())

    age, bmi, asa = (_number(cohort[key]) for key in ("age", "bmi", "asa"))
    records = [
        ("Study population", "", ""),
        ("Operations", f"{len(cohort):,}", ""),
        ("Unique patients", f"{cohort.subjectid.nunique():,}", ""),
        ("AKI within 72 hours", _count(cohort.aki_label.eq(1)), ""),
        (" Stage 2–3 AKI", _count(cohort.aki_stage.ge(2)), ""),
        ("ICU admission", _count(cohort.y_icu_admit.eq(1)), ""),
        ("Demographics", "", ""),
        continuous("Age (years)", age, 0),
        continuous("BMI (kg/m²)", bmi, 1),
        categorical("Male sex", cohort.sex.eq("M"), cohort.sex),
        ("Operative characteristics", "", ""),
        *(categorical(f"ASA-PS {label}", asa.eq(i), asa)
          for i, label in enumerate(("I", "II", "III", "IV"), 1)),
        categorical("Emergency surgery", cohort.emop.eq(1), cohort.emop),
        categorical("Open approach", cohort.approach.eq("Open"), cohort.approach),
        continuous("Operative duration (min)", _duration(cohort), 0),
        ("Comorbidities", "", ""),
        categorical("Hypertension", cohort.preop_htn.eq(1), cohort.preop_htn),
        categorical("Diabetes", cohort.preop_dm.eq(1), cohort.preop_dm),
    ]
    ecg = _ecg_display(cohort.preop_ecg)
    records.append(("Preoperative ECG finding", "", _count(ecg.eq("Missing"))))
    records.extend((f" {label}", _count(ecg.eq(label)), "")
                   for label in ("Normal sinus rhythm", "Abnormal", "Unknown")
                   if label != "Unknown" or ecg.eq(label).any())
    procedures = cohort.optype.astype("string").str.strip().replace("", pd.NA)
    records.append(("Procedure type", "", _count(procedures.isna())))
    records.extend((f" {label}", _count(procedures.eq(label).fillna(False)), "")
                   for label in sorted(procedures.dropna().unique()))
    records.append(("Preoperative laboratory values", "", ""))
    records.extend(continuous(label, _number(cohort[field]), precision) for field, label, precision in (
        ("preop_hb", "Hemoglobin (g/dL)", 1), ("preop_cr", "Creatinine (mg/dL)", 2),
        ("preop_egfr_ckdepi_2021", "eGFR (mL/min/1.73 m²)", 1), ("preop_bun", "BUN (mg/dL)", 0),
        ("preop_alb", "Albumin (g/dL)", 1), ("preop_wbc", "WBC (10³/µL)", 2),
        ("preop_crp", "CRP (mg/dL)", 2),
    ))
    return pd.DataFrame(records, columns=["Characteristic", f"Finding (N = {len(cohort):,})", "Missing n (%)"])


def _comparison_characteristics(cohort, label):
    creatinine = _number(cohort.preop_cr)
    return pd.Series({
        "Operations": f"{len(cohort):,}",
        "Unique patients": f"{cohort.subjectid.nunique():,}",
        "ICU admission": _count(cohort.y_icu_admit.eq(1)),
        "Age, years": _median(_number(cohort.age), 0),
        "Male sex": _count(cohort.sex.eq("M")),
        "BMI, kg/m²": _median(_number(cohort.bmi), 1),
        "Emergency surgery": _count(cohort.emop.eq(1)),
        "ASA-PS III–IV": _count(cohort.asa.isin([3, 4])),
        "Open surgical approach": _count(cohort.approach.eq("Open")),
        "Operative duration, min": _median(_duration(cohort), 0),
        "Colorectal procedure": _count(cohort.optype.eq("Colorectal")),
        "Transplantation": _count(cohort.optype.eq("Transplantation")),
        "Hypertension": _count(cohort.preop_htn.eq(1)),
        "Diabetes": _count(cohort.preop_dm.eq(1)),
        "Preoperative creatinine, mg/dL": _median(creatinine, 2),
        "No finite positive baseline creatinine": _count(~cohort.aki_has_baseline_cr.eq(1)),
        "Baseline creatinine >4 mg/dL": _count(creatinine.gt(4)),
        "No finite positive postoperative creatinine by 72 h": _count(~cohort.aki_has_postop_cr_72h.eq(1)),
        "Ineligible for AKI ascertainment": _count(~cohort.eligible_any_aki.eq(1)),
        "C-reactive protein unavailable": _count(_number(cohort.preop_crp).isna()),
    }, name=label)


def descriptive_tables(studies, processed: Path, attrition):
    source, derived = (pd.read_csv(processed / name) for name in COHORT_SOURCES)
    derived_fields = ("preop_egfr_ckdepi_2021", "preop_wbc", "preop_crp")
    cohorts = {}
    for scope, study in studies.items():
        roster = Path(study["manifest"]["branch_rosters"]["non_windowed"]["path"])
        context = _restrict_to_roster(source, roster)
        additions = _restrict_to_roster(derived, roster)
        cohort = context.merge(additions[["caseid", *derived_fields]], on="caseid", validate="one_to_one")
        expected = attrition["scopes"][scope]
        if (len(cohort), cohort.subjectid.nunique(), int(cohort.y_icu_admit.sum())) != (
            expected["operations"], expected["patients"], expected["outcomes"]["icu_admission"]["positive_operations"],
        ):
            raise ValueError(f"Unexpected cohort characteristics denominator for {scope}")
        cohorts[scope] = cohort
    shared, broader = cohorts["main_shared"], cohorts["icu_waveform_sensitivity"]
    if not set(shared.caseid).issubset(broader.caseid):
        raise ValueError("The broader ICU roster must include the shared EEG roster")
    if int(shared.aki_label.sum()) != attrition["scopes"]["main_shared"]["outcomes"]["any_aki"]["positive_operations"]:
        raise ValueError("Unexpected shared EEG AKI event count")
    comparison = pd.concat([
        _comparison_characteristics(shared, "Main shared cohort"),
        _comparison_characteristics(broader, "Broader ICU cohort"),
    ], axis=1).rename_axis("Characteristic").reset_index()
    return _primary_characteristics(shared), comparison


def _clinical_metric_display(estimate, lower, upper):
    if pd.isna(estimate):
        return "—"
    if pd.isna(lower) or pd.isna(upper):
        return f"{estimate:.3f}"
    return f"{estimate:.3f}\n({lower:.3f}–{upper:.3f})"


def performance_table(study, *, artifact_root: Path, manuscript: bool = False,
                      clinical_scores: pd.DataFrame | None = None):
    """Build display rows and source metrics from frozen model and optional clinical scores."""
    source = study["metrics"].set_index(["outcome", "model_type", "feature_set", "branch"], verify_integrity=True)
    baseline_study = Study(artifact_root, "main_shared")
    metrics = [key for metric in METRICS for key in (metric, f"{metric}_lower", f"{metric}_upper")]
    if clinical_scores is not None:
        expected = {(outcome, score) for outcome, scores in OUTCOME_COMPARATORS.items() for score in scores}
        clinical = clinical_scores.set_index(["outcome", "comparator"], verify_integrity=True)
        if (set(clinical.index) != expected or not clinical.model_type.eq("clinical_score").all()
                or not clinical.cohort_scope.eq("main_shared").all()):
            raise ValueError("Expected one main-cohort row for each clinical score and applicable outcome")
        clinical = clinical.rename(columns={
            "ap": "auprc", "ap_ci_lower": "auprc_lower", "ap_ci_upper": "auprc_upper",
            "auroc_ci_lower": "auroc_lower", "auroc_ci_upper": "auroc_upper",
        })
    displayed, full = [], []
    for outcome, outcome_label in OUTCOMES.items():
        if clinical_scores is not None:
            for score in OUTCOME_COMPARATORS[outcome]:
                estimates = clinical.loc[outcome, score]
                record = {"outcome": outcome, "comparator": score, **estimates.to_dict()}
                record.update(brier=np.nan, brier_lower=np.nan, brier_upper=np.nan)
                full.append(record)
                n, total = estimates[["n_operations", "n_source_operations"]]
                displayed.append({
                    "Outcome": outcome_label, "Model": CLINICAL_SCORE_GROUP,
                    "Input configuration": f"{CLINICAL_SCORE_LABELS[score]} ({int(n):,}/{int(total):,})",
                    **{METRICS[metric]: _clinical_metric_display(
                        estimates[metric], estimates[f"{metric}_lower"], estimates[f"{metric}_upper"],
                    ) for metric in ("auprc", "auroc")},
                    "Brier score": "—",
                })
        for family, (family_label, _) in FAMILIES.items():
            baseline = verify_baselines({family: baseline_study}, outcome, family)
            matched = baseline["predictions_equal"] and baseline["fitting_metadata_equal"] and source.loc[
                (outcome, family, "preop_only", "non_windowed"), metrics
            ].equals(source.loc[(outcome, family, "preop_only", "windowed"), metrics])
            if manuscript and not matched:
                raise ValueError(f"The shared preoperative Table 2 row requires matching fits for {outcome}, {family}")
            for features, input_label in (MANUSCRIPT_INPUTS if manuscript else INPUT_CONFIGURATIONS).items():
                for branch, branch_label in BRANCHES.items():
                    key = (outcome, family, features, branch)
                    scores = source.loc[key]
                    full.append(dict(zip(source.index.names, key, strict=True), **scores.to_dict()))
                    if features == "preop_only" and matched and branch == "windowed":
                        continue
                    label = input_label if features == "preop_only" and matched else f"{input_label} ({branch_label.lower()})"
                    displayed.append({
                        "Outcome": outcome_label, "Model": family_label, "Input configuration": label,
                        **{name: f"{scores[metric]:.3f}\n({scores[metric+'_lower']:.3f}–{scores[metric+'_upper']:.3f})"
                           for metric, name in METRICS.items()},
                    })
    display = pd.DataFrame(displayed)
    if clinical_scores is not None:
        display.attrs["outcome_incidence"] = {
            label: tuple(int(clinical.loc[outcome, "asa"][key]) for key in ("n_events", "n_source_operations"))
            for outcome, label in OUTCOMES.items()
        }
    return display, pd.DataFrame(full)


def descriptor_table(extractor_version):
    if extractor_version == "0.4.5":
        table = pd.DataFrame(DESCRIPTORS.items(), columns=["Catch24 descriptor", "Description"])
    else:
        import pycatch22

        installed = version("pycatch22")
        if installed != extractor_version or not hasattr(pycatch22, "feature_table"):
            raise ValueError(f"EEG descriptor definitions require the frozen pycatch22 {extractor_version} build. "
                             f"Installed version is {installed}.")
        definitions = pycatch22.feature_table(catch24=True)
        table = pd.DataFrame(((entry["name"], entry["hctsa_call"]) for entry in definitions),
                             columns=["Catch24 descriptor", "hctsa reference call"])
        table.attrs["legacy_names"] = {entry["name"]: entry["legacy_name"] for entry in definitions}
    if len(table) != 24 or not table["Catch24 descriptor"].is_unique:
        raise ValueError(f"Invalid Catch24 definitions for pycatch22 {extractor_version}.")
    table.attrs["pycatch22_version"] = extractor_version
    return table


def predictor_tables(study, *, extractor_version, raw: Path, sampling, eeg_protocol=PROTOCOL,
                     manuscript: bool = False):
    baseline = study["predictions"][("ebm", "any_aki", "non_windowed", "preop_only")]
    path = baseline.path.parent.parent / "artifacts/folds/repeat_00/outer_00/preprocessor.pkl"
    if not path.resolve().is_relative_to(study["root"].resolve()):
        raise ValueError(f"EEG predictor source escapes the saved study: {path}")
    fitted = joblib.load(path)
    fields = set(fitted.categorical_columns_) | set(fitted.numeric_columns_)
    if set(fitted.categorical_columns_) != CATEGORIES.keys():
        raise ValueError(f"Unexpected EEG categorical predictor fields: {path}")
    clinical, labs = (pd.read_csv(raw / name).set_index("Parameter", verify_integrity=True)
                      for name in PREDICTOR_DICTIONARIES)
    waveforms = [spec for spec in CHANNEL_SPECS.values()]
    waveforms.append((
        "Electroencephalogram (EEG)" if manuscript else "Frontal EEG (EEG)",
        "BIS/EEG1_WAV; loading fallback BIS/EEG2_WAV" if manuscript
        else "BIS/EEG1_WAV, loading fallback BIS/EEG2_WAV",
        "128 Hz", "0.5–50 Hz band-pass",
    ))
    channels = pd.DataFrame(waveforms, columns=["Waveform", "VitalDB track", "Original sampling rate", "Filter"])
    waveform_source = sampling.get("waveform_source")
    if waveform_source == NATIVE_WAVEFORM_SOURCE:
        channels.loc[channels["VitalDB track"].str.startswith("SNUADC/"), "Original sampling rate"] = "100 or 500 Hz"
    channels.attrs["waveform_source"] = waveform_source
    channels.attrs["eeg_protocol"] = eeg_protocol
    rates = sampling["rates_hz"]
    for column, branch in (("Whole-operation rate", "non_windowed"), ("Windowed rate", "windowed")):
        channels[column] = [f"{rates[branch][track]:g} Hz" for track in WAVEFORM_RATE_TRACKS]
    channels.attrs["window_strides"] = {
        f"{rate:g} Hz": int(sampling["window_slide_seconds"] * rate)
        for rate in rates["windowed"].values()
    }
    descriptors = descriptor_table(extractor_version)
    if "legacy_names" in descriptors.attrs:
        descriptions = descriptors["Catch24 descriptor"].map(descriptors.attrs["legacy_names"]).map(DESCRIPTORS)
        descriptors.insert(1, "Description", descriptions.fillna(descriptors["hctsa reference call"]))
    if manuscript:
        descriptors["Description"] = descriptors["Description"].str.replace(
            "filtered, resampled signal units", "filtered signal units", regex=False,
        )
    return clinical_predictor_table(fields, clinical, labs), channels, descriptors


def predictor_missingness(studies, clinical):
    """Count unusable feature values before fold-local model preprocessing."""
    fields = clinical["Model input"].tolist()
    identity = ("caseid", "subjectid")
    predictor_columns = set((*identity, *fields))
    dictionary = load_display_dictionary()
    blocks = {}
    for branch in BRANCHES:
        path = studies["main_shared"]["matrix_paths"][branch]
        matrix = pd.read_csv(path, usecols=lambda key: key in predictor_columns
                             or key.startswith(tuple(WAVEFORM_PREFIXES)))
        for scope, label in MISSINGNESS_COHORTS.items():
            study = studies[scope]
            if study["matrix_paths"][branch] != path:
                raise ValueError(f"EEG cohorts do not share the same {branch} feature matrix.")
            roster = Path(study["manifest"]["branch_rosters"][branch]["path"])
            data = _restrict_to_roster(matrix, roster)
            blocks[branch, label] = compute_missingness_table(
                data, dictionary, exclude_columns=identity,
            ).set_index("feature_name")["missing_count"]

    whole, windowed = (pd.concat({label: blocks[branch, label] for label in MISSINGNESS_COHORTS.values()},
                                 axis=1) for branch in ("non_windowed", "windowed"))
    preop = whole.loc[fields]
    if not preop.equals(windowed.loc[fields]):
        raise ValueError("Preoperative feature missingness differs across EEG extraction branches.")
    clinical = clinical.join(preop, on="Model input")
    clinical.attrs["missingness_denominators"] = {
        label: studies[scope]["manifest"]["branch_rosters"]["non_windowed"]["operations"]
        for scope, label in MISSINGNESS_COHORTS.items()
    }
    exceptions = []
    for branch, counts in (("Whole-operation", whole), ("Windowed", windowed)):
        wave = counts.drop(index=fields)
        missing = wave[wave.gt(0).any(axis=1)]
        for prefix, channel in WAVEFORM_PREFIXES.items():
            channel_features = missing[missing.index.str.startswith(prefix)].copy()
            names = channel_features.index.str.removeprefix(prefix)
            channel_features["descriptor"] = names if branch == "Whole-operation" else names.str.rsplit("_", n=1).str[0]
            for descriptor, group in channel_features.groupby("descriptor", sort=False):
                values = group[preop.columns]
                if branch == "Windowed" and len(values) == 4 and len(values.drop_duplicates()) == 1:
                    title = ("Embedding-distance descriptor" if descriptor == "CO_Embed2_Dist_tau_d_expfit_meandiff"
                             else descriptor)
                    exceptions.append((branch, f"{channel} · {title} (all four aggregates)", *values.iloc[0]))
                else:
                    exceptions.extend((branch, f"{channel} · {key.removeprefix(prefix)}", *row_values)
                                      for key, row_values in values.iterrows())
    missing = pd.DataFrame(exceptions, columns=["Extraction", "Channel and feature", *preop.columns])
    missing.attrs["complete_features"] = {
        branch: int(counts.drop(index=fields).eq(0).all(axis=1).sum())
        for branch, counts in (("whole-operation", whole), ("windowed", windowed))
    }
    return clinical, missing


def _missing_label(n, total):
    if n == 0:
        return "0"
    fraction = n / total
    return f"{n:,} (<0.1%)" if fraction < .001 else f"{n:,} ({fraction:.1%})"


def _compact_cell_margins(table):
    margins = OxmlElement("w:tblCellMar")
    for edge in ("left", "right"):
        margin = OxmlElement(f"w:{edge}")
        margin.set(qn("w:w"), "48")
        margin.set(qn("w:type"), "dxa")
        margins.append(margin)
    table._tbl.tblPr.append(margins)


def _table_1(doc, frame, *, manuscript):
    table = add_table(doc, (3.518, 2.228, 1.524) if manuscript else (3.43, 2.16, 1.47))
    row(table, frame.columns, header=True, compact=True)
    if manuscript:
        for i, cell in enumerate(table.rows[0].cells):
            properties = cell._tc.get_or_add_tcPr()
            properties.remove(properties.find(qn("w:shd")))
            if i:
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for values in frame.itertuples(index=False, name=None):
        row(table, values, band=values[0] in COHORT_BANDS, compact=True)
        for cell in table.rows[-1].cells[1:]:
            for paragraph in cell.paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        if values[0] == "Procedure type":
            for run in table.rows[-1].cells[2].paragraphs[0].runs:
                run.bold = False
    note(doc, "Median (first, third quartiles) or n (%) of operations. " + AGE_NOTE + " "
         + abbreviation_key(*OUTCOME_KEY, "ASA-PS", "BMI", "ECG", "eGFR", "BUN", "WBC", "CRP"))
    return 1


def _best_display_cells(group):
    scores = group[list(METRICS.values())].apply(lambda col: col.str.split("\n").str[0].astype(float))
    best = (scores.AP.max(), scores.AUROC.max(), scores["Brier score"].min())
    return [
        tuple(3 + j for j, (value, top) in enumerate(zip(values, best, strict=True)) if value == top)
        for values in scores.itertuples(index=False, name=None)
    ]


def _compact_clinical_performance(doc, frame):
    names = {"LR": "Logistic regression", "XGBoost": "XGBoost", "EBM": "Explainable boosting machine"}
    marks = {"ASA-PS": "*", "Surgical Apgar Score": "†", "Adapted SPARK": "‡"}
    input_labels = {"Preoperative only": "Preoperative", "Waveforms only": "Waveforms",
                    "Preoperative + waveforms": "Combined"}
    windows = {"": "—", "whole-operation)": "Whole operation", "windowed)": "Windowed"}
    coverage = {score: {} for score in marks}
    for outcome, display in frame.groupby("Outcome", sort=False):
        p = doc.add_paragraph()
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(2)
        p.add_run(outcome).bold = True
        if outcome in frame.attrs.get("outcome_incidence", {}):
            events, operations = frame.attrs["outcome_incidence"][outcome]
            p.add_run(f"  |  {events:,}/{operations:,} operations ({events / operations:.1%})").font.color.rgb = (
                RGBColor.from_string("505B62")
            )

        table = add_table(doc, (1.38, .86, 1.0, 1.27, 1.27, 1.28))
        _compact_cell_margins(table)
        row(table, ("Model or score", "Inputs", "Windowing", *METRICS.values()), header=True, compact=True)
        for model, group in display.groupby("Model", sort=False):
            clinical = model == CLINICAL_SCORE_GROUP
            bold = [()] * len(group) if clinical else _best_display_cells(group)
            first = len(table.rows)
            for i, (values, bold_columns) in enumerate(zip(group.itertuples(index=False, name=None), bold, strict=True)):
                _, _, inputs, *metrics = values
                label, _, suffix = inputs.partition(" (")
                metrics = [value.replace("\n", " ") for value in metrics]
                if clinical:
                    coverage[label][outcome] = suffix.removesuffix(")")
                    row(table, (label, "", "", *metrics), compact=True, font_size=8.5)
                    table.rows[-1].cells[0].paragraphs[0].add_run(marks[label]).font.superscript = True
                else:
                    row(table, (names[model] if i == 0 else "", input_labels[label], windows[suffix], *metrics),
                        compact=True, font_size=8.5)
                    for column in bold_columns:
                        p = table.rows[-1].cells[column].paragraphs[0]
                        estimate, _, interval = p.text.partition(" ")
                        p.runs[0].text = estimate
                        p.runs[0].bold = True
                        p.add_run(f" {interval}").font.size = Pt(8.5)
            if not clinical:
                merged = table.rows[first].cells[0].merge(table.rows[-1].cells[0])
                merged.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                merged.text = names[model]
                p = merged.paragraphs[0]
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = Pt(9.6)
                p.runs[0].font.size = Pt(8.5)
                for cell in table.rows[first].cells:
                    borders = OxmlElement("w:tcBorders")
                    border = OxmlElement("w:top")
                    for key, value in (("val", "single"), ("sz", "6"), ("color", "9CA5AB")):
                        border.set(qn(f"w:{key}"), value)
                    borders.append(border)
                    cell._tc.get_or_add_tcPr().append(borders)
        for index, table_row in enumerate(table.rows):
            if index:
                for cell in table_row.cells:
                    cell.paragraphs[0].paragraph_format.line_spacing = Pt(11.5)
                for cell in table_row.cells[2:]:
                    for run in cell.paragraphs[0].runs:
                        run.font.size = Pt(8)
            for cell in table_row.cells[3:]:
                cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER

    notes = [
        "Combined uses preoperative inputs and waveforms. Estimates (95% CIs). Bold marks the highest AP and AUROC "
        "and lowest Brier score within each outcome and model. " + abbreviation_key(*OUTCOME_KEY, "AP", "AUROC"),
        "Clinical scores use scorable operations. Model estimates use the full cohort. "
        "See Supplementary Data 2 for matched comparisons.",
    ]
    for score, by_outcome in coverage.items():
        values = list(dict.fromkeys(by_outcome.values()))
        ratio = values[0] if len(values) == 1 else " | ".join(f"{outcome} {count}" for outcome, count in by_outcome.items())
        label = abbreviation_key("ASA-PS") if score == "ASA-PS" else f"{score}."
        detail = " Uses 9 of the original 11 components." if score == "Adapted SPARK" else ""
        notes.append(f"{marks[score]} {label} Coverage was {ratio} operations.{detail}")
    for text in notes:
        p = note(doc, text)
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(0)
        p.runs[0].font.size = Pt(8.5)
    return len(frame.Outcome.unique())


def _table_2(doc, frame, *, manuscript):
    if frame.Model.eq(CLINICAL_SCORE_GROUP).any():
        if not manuscript:
            raise ValueError("Clinical score displays require a manuscript output")
        return _compact_clinical_performance(doc, frame)
    displays = (frame,) if manuscript else tuple(group for _, group in frame.groupby("Outcome", sort=False))
    for count, display in enumerate(displays):
        if count:
            heading(doc, "Table 2. Performance by input configuration (continued)", page_break=True)
        table = add_table(doc, (.78, .67, 2.40, 1.07, 1.07, 1.07))
        row(table, frame.columns, header=True, compact=True)
        for _, group in display.groupby(["Outcome", "Model"], sort=False):
            bold_columns = _best_display_cells(group)
            for i, (values, bold) in enumerate(zip(group.itertuples(index=False, name=None), bold_columns, strict=True)):
                shown = values if i == 0 else ("", "", *values[2:])
                row(table, shown, font_size=8.5, compact=True, bold_columns=bold)
        interval_note = "Estimates (95% CIs)." if manuscript else CI_NOTE
        note(doc, interval_note + " Bold marks the highest AP and AUROC and lowest Brier score within each outcome and model. "
             + abbreviation_key(*MODEL_KEY, "AP", "AUROC"))
    return len(displays)


def _rate_summary(rates, *, manuscript):
    if len(set(rates[:-1])) == 1 and rates[0] != rates[-1]:
        if manuscript:
            return f"{rates[0]} for ECG, PPG, CO₂ and airway pressure, {rates[-1]} for EEG"
        return f"{rates[0]} original four, {rates[-1]} EEG"
    groups = {}
    for rate, label in zip(rates, WAVEFORM_RATE_LABELS, strict=True):
        groups.setdefault(rate, []).append(label)
    return ", ".join(f"{rate} {'/'.join(labels)}" for rate, labels in groups.items())


def _predictors(doc, clinical, channels, descriptors, missing=None, *, manuscript):
    denominators = clinical.attrs.get("missingness_denominators")
    if denominators:
        table = add_table(doc, (1.38, 1.42, 2.32, .95, .99))
        _compact_cell_margins(table)
        row(table, ("Preoperative predictors", "Missing, n (%)"), merge=((0, 2), (3, 4)),
            header=True, compact=True, font_size=8.5)
        table.rows[-1].cells[3].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        row(table, ("Predictor", "Model input", "Coding and source notes", *denominators),
            header=True, compact=True, font_size=8.5)
        for cell in table.rows[-1].cells[3:]:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        table = add_table(doc, (1.46, 1.71, 1.81, 2.08))
        row(table, ("Predictor", "Model input", "Unit or coding", "VitalDB clinical-table exceptions"),
            band=True, compact=True)
    categorical = clinical["Type or unit"].str.startswith("Categorical.")
    for label, fields in (("Categorical preoperative predictors", clinical[categorical]),
                          ("Numeric preoperative predictors", clinical[~categorical])):
        row(table, [label], band=True, merge=((0, 4 if denominators else 3),), compact=True)
        for name, field, unit, source, *counts in fields.itertuples(index=False, name=None):
            if source == "VitalDB clinical table":
                source = ""
            elif field in LABS:
                source = f"Lab records ({LABS[field]})"
            name = name.removeprefix("Preoperative ")
            unit = unit.removeprefix("Categorical. ").removeprefix("Continuous, ")
            if denominators:
                counts = [_missing_label(n, total) for n, total in zip(counts, denominators.values(), strict=True)]
                row(table, (name, field, f"{unit}. {source}" if source else unit, *counts), compact=True, font_size=8.5)
                for cell in table.rows[-1].cells[3:]:
                    cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                row(table, (name, field, unit, source), compact=True)
    if denominators:
        shared, broader = denominators.values()
        note(doc, f"Pre-imputation missing counts use {shared:,} shared and {broader:,} broader ICU operations. "
             "Preoperative counts are identical for whole-operation and windowed models.")
        table = add_table(doc, (1.46, 1.71, 1.81, 2.08))
        _compact_cell_margins(table)
    row(table, ["Waveform sources and preprocessing"], band=True, merge=((0, 3),), compact=True)
    eeg_protocol = channels.attrs.get("eeg_protocol")
    native = channels.attrs.get("waveform_source") == NATIVE_WAVEFORM_SOURCE
    whole_rates = _rate_summary(channels["Whole-operation rate"].tolist(), manuscript=manuscript)
    window_rates = _rate_summary(channels["Windowed rate"].tolist(), manuscript=manuscript)
    strides = [f"{samples}{' samples' if i == 0 else ''} at {rate}"
               for i, (rate, samples) in enumerate(channels.attrs["window_strides"].items())]
    stride_note = (", ".join(strides[:-1]) + f", and {strides[-1]}") if len(strides) > 1 else strides[0]
    channels = channels[["Waveform", "VitalDB track", "Original sampling rate", "Filter"]]
    row(table, channels.columns, band=True, compact=True)
    for values in channels.itertuples(index=False, name=None):
        row(table, values, compact=True)
    if manuscript:
        crop_note = "Map local .vital packets to the operative grid." if native else "Crop to the operative interval."
        row(table, [f"{crop_note} Allow at most 5% missing or nonfinite samples. Raw EEG amplitudes "
                    "outside ±100 µV also count toward this limit. Interpolate before zero-phase Butterworth filtering "
                    "(design N = 4). Resampling uses polyphase antialiasing. BIS SQI is descriptive."],
            merge=((0, 3),), compact=True)
    else:
        crop_note = "Map local .vital packets to the operative grid." if native else "Crop to the operation."
        row(table, [f"{crop_note} For the original four waveforms, reject segments with more than 5% "
                    "nonfinite samples and interpolate qualifying gaps before zero-phase Butterworth filtering "
                    "(design N = 4) and polyphase antialiasing resampling."],
            merge=((0, 3),), compact=True)
        if eeg_protocol == AMPLITUDE_PROTOCOL:
            mask_note = ("For EEG, flag missing or nonfinite samples and amplitudes outside ±100 µV. "
                         "BIS SQI is descriptive metadata. This sample-level mask adapts amplitude limits "
                         "used for segment or epoch rejection.")
        else:
            mask_note = ("For EEG, mask missing samples, SQI below 50 or unavailable within the preceding second, "
                         "and amplitudes outside ±100 µV.")
        row(table, [f"{mask_note} The combined mask may cover at most 5% of the grid. Interpolate with nearest endpoint fill "
                    "before zero-phase Butterworth filtering (design N = 4)."], merge=((0, 3),), compact=True)
    row(table, ["Feature construction"], band=True, merge=((0, 3),), compact=True)
    row(table, ("", "Whole-operation", "Windowed"), band=True, merge=((2, 3),), compact=True)
    for values in (
        ("Sampling rate", whole_rates, window_rates),
        ("Feature extraction", "Catch24 across the complete operative waveform", "Catch24 on 10-second windows advancing about 5 seconds"),
        ("Aggregation", "None", "Mean, sample SD, minimum and maximum across windows"),
        ("Features per channel", "24", "96"),
        (("Total waveform features", "120", "480") if manuscript
         else ("Total with EEG", "120 (96 from original four)", "480 (384 from original four)")),
    ):
        row(table, values, merge=((2, 3),), compact=True)
    row(table, [f"Window stride is {stride_note}. "
                "Single-window SD is missing. Undefined descriptors propagate to aggregates."],
        merge=((0, 3),), compact=True)
    if missing is not None:
        row(table, ["Waveform feature missingness"], band=True, merge=((0, 3),), compact=True)
        if not missing.empty:
            row(table, ("Feature or descriptor", *denominators), band=True, merge=((0, 1),), compact=True)
            for branch, label, *counts in missing.itertuples(index=False, name=None):
                values = [_missing_label(n, total) for n, total in zip(counts, denominators.values(), strict=True)]
                row(table, (f"{branch} {label}", *values), merge=((0, 1),), compact=True, font_size=8.5)
        features = " and ".join(f"{n} {branch}" for branch, n in missing.attrs["complete_features"].items())
        row(table, [f"{features} waveform features had no missing values in either cohort. "
                    "Four windowed aggregates are mean, SD, minimum, and maximum."],
            merge=((0, 3),), compact=True)
    row(table, ["Catch24 descriptors"], band=True, merge=((0, 3),), compact=not manuscript)
    row(table, ("Canonical descriptor", "Description"), band=True, merge=((0, 1), (2, 3)), compact=not manuscript)
    for name, description in descriptors[["Catch24 descriptor", "Description"]].itertuples(index=False, name=None):
        row(table, (name, description), merge=((0, 1), (2, 3)), font_size=8.5, compact=True)
    note(doc, f"The preoperative feature set contained {len(clinical)} raw predictors. The number of encoded inputs varied "
         f"across folds and model families. Waveform descriptors use the frozen pycatch22 "
         f"{descriptors.attrs['pycatch22_version']} build. Catch22 descriptors use internally standardized signals.")
    note(doc, "EEG, electroencephalography. SQI, signal quality index. "
         + abbreviation_key("ALT", "ASA-PS", "AST", "aPTT", "CKD-EPI", "PaCO₂", "PaO₂", "PT", "SD", "SpO₂"))
    return 2 if denominators else 1


def physiologic_delta_ap_table(primary: pd.DataFrame) -> pd.DataFrame:
    """Format the nine paired AP contrasts for the supplemental display."""
    keys = ["cohort_scope", "outcome", "model_type"]
    indexed = primary.set_index(keys, verify_integrity=True)
    wanted = {(scope, outcome, family) for scope, outcome in PHYSIOLOGIC_ROWS for family in FAMILIES}
    if set(indexed.index) != wanted:
        raise ValueError("Expected one primary physiologic AP contrast per outcome, cohort, and model")
    values = indexed[["difference", "lower", "upper"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values[:, 1] > values[:, 2]):
        raise ValueError("Invalid physiologic AP estimate or confidence interval")

    rows = []
    for (scope, outcome), label in PHYSIOLOGIC_ROWS.items():
        row_values = {"Outcome and cohort": label}
        for family, (family_label, _) in FAMILIES.items():
            estimate, lower, upper = indexed.loc[(scope, outcome, family), ["difference", "lower", "upper"]]
            row_values[family_label] = f"{estimate:+.3f}\n({lower:+.3f} to {upper:+.3f})".replace("-", "−")
        rows.append(row_values)
    return pd.DataFrame(rows)


def _physiologic_delta_ap_display(doc, frame):
    table = add_table(doc, (2.35, 1.57, 1.57, 1.57))
    _compact_cell_margins(table)
    row(table, frame.columns, header=True, compact=True)
    for values in frame.itertuples(index=False, name=None):
        row(table, values, compact=True)
    for table_row in table.rows:
        for cell in table_row.cells[1:]:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    note(doc, "Values are changes in AP (95% confidence intervals) after adding whole-operation Catch24 features "
         "from all five waveforms to preoperative inputs and 96 summaries of 16 conventional monitor numerics. "
         "Each contrast uses the same operations and outer folds within its cohort. " + CI_NOTE)
    note(doc, "AKI, acute kidney injury. ICU, intensive care unit. AP, average precision. "
         "LR, logistic regression. EBM, explainable boosting machine.")
    return 1


def add_table_display(doc, label, frames, *, manuscript: bool = False):
    """Append one numbered display below the caller's title and return the Word table count."""
    if label == "Table 1":
        return _table_1(doc, *frames, manuscript=manuscript)
    if label == "Table 2":
        return _table_2(doc, *frames, manuscript=manuscript)
    if label == "Table S1":
        return _predictors(doc, *frames, manuscript=manuscript)
    if label == "Table S2":
        add_frame(doc, frames[0], (3.84, 1.61, 1.61))
        note(doc, "Median (first, third quartiles) or n (%) of operations. The cohorts overlap. " + AGE_NOTE
             + " " + abbreviation_key(*OUTCOME_KEY, "BMI", "ASA-PS"))
        return 1
    if label == "Table S11":
        return _physiologic_delta_ap_display(doc, *frames)
    raise ValueError(f"Unknown EEG manuscript table: {label}")
