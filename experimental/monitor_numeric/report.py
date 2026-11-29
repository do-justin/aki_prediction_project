"""Matched whole-operation monitor-numeric sensitivity tables and manuscript handoff."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Mapping

from joblib import delayed
import numpy as np
import pandas as pd

from data_preparation.artifact_metadata import file_sha256
from data_preparation.cohort_scopes import SCOPE_OUTCOMES
from experimental.monitor_numeric.extraction import STATISTICS, TRACKS
from experimental.monitor_numeric.reference import SUPPORTED_SCOPES
from reporting.manuscript_workspace.revise_publication import add_frame, document, heading, note
from reporting.table_rendering import write_markdown_sections
from results_recreation import metrics_summary as metrics


OUTCOMES = {"any_aki": "AKI", "icu_admission": "ICU admission"}
FAMILIES = {"logistic_regression": "LR", "xgboost": "XGBoost", "ebm": "EBM"}
ARMS = {
    "preop_only": "P",
    "preop_and_all_five": "P+W",
    "preop_and_monitor_numerics": "P+N",
    "preop_and_monitor_numerics_and_all_five": "P+N+W",
}
P, PW, PN, PNW = ARMS
PRIMARY_CONTRAST = "waveform_increment_given_numerics"
CONTRASTS = {
    PRIMARY_CONTRAST: (PNW, PN),
    "waveform_vs_numeric": (PW, PN),
    "numeric_increment_over_preop": (PN, P),
    "numeric_increment_given_waveforms": (PNW, PW),
}
METRIC_COLUMNS = (
    "auprc", "auroc", "brier", "sensitivity", "specificity", "precision", "f1", "accuracy",
)
BOOTSTRAP_COLUMNS = ("n", "prevalence", "threshold", *METRIC_COLUMNS)
IDENTITY_COLUMNS = ("caseid", "subjectid", "y_true", "repeat_id", "outer_fold_id")
DEFINITIONS = {
    "mean": "Arithmetic mean",
    "median": "50th percentile",
    "sd": "Sample standard deviation (ddof=1)",
    "iqr": "75th percentile minus 25th percentile",
    "p05": "5th percentile",
    "p95": "95th percentile",
}
TABLE_TITLE = "Supplementary table. Monitor numerics and waveform discrimination"
TABLE_NOTE = (
    "Cells show pooled held-out average precision (AP) and 95% patient-cluster bootstrap "
    "confidence intervals conditional on the saved fits. ΔAP is P+N+W minus P+N, using paired patient draws. "
    "P, preoperative predictors. N, 96 monitor-numeric summaries. W, five whole-operation "
    "Catch24 waveform feature sets. AKI, acute kidney injury. ICU, intensive care unit. "
    "LR, logistic regression. EBM, explainable boosting machine."
)
SOURCE_METHODS = (
    "We extracted native scalar records from the same verified VitalDB 1.0.0 release as the "
    "waveform analysis. The 16 tracks comprised Solar8000 heart rate, ST in leads II and V5, "
    "plethysmographic pulse rate and SpO₂, Primus end-tidal CO₂, inspired CO₂, capnography "
    "respiratory rate, peak inspiratory pressure, PEEP, mean airway pressure and plateau "
    "pressure, and BIS index, spectral edge frequency, suppression ratio and total power. "
    "We anchored timestamps to the recording's Case started event and included records at or "
    "after operation start and before operation end. We excluded nonfinite values and those "
    "outside the prespecified track-specific inclusive bounds in the predictor dictionary. "
    "The total-power track retained finite values. For each track, we calculated the mean, "
    "median, sample standard deviation, interquartile range, 5th percentile and 95th percentile "
    "with linear quantile interpolation. These summaries weighted recorded observations "
    "equally and retained repeated values and timestamps. We left undefined summaries missing "
    "and used no time-series imputation or minimum coverage criterion. "
    "[1](https://doi.org/10.13026/czw8-9p62) "
    "[2](https://vitaldb.net/docs/?documentId=OpenDataset/Overview.md)"
)
FILTER_METHODS = (
    "We applied the prior 20–200 bpm research range to both heart rate and pulse rate. "
    "The corresponding device specifications informed the ST, pressures, CO₂ and BIS bounds. "
    "Recorded zero capnography respiratory rates were retained under the study policy. "
    "[7](https://doi.org/10.1001/archsurg.2008.504) "
    "[8](https://avobus.com/pdf/GE/GEHC-Solar8000M-Service.pdf) "
    "[9](https://www.draeger.com/Content/Documents/Content/IfU_Primus_SW_4.5n_EN_9053461.pdf) "
    "[10](https://www.sec.gov/Archives/edgar/data/886235/000095012309059381/b77440exv10w6.htm)"
)
LIMITATIONS = (
    "Monitor numerics such as SpO₂ and BIS can contain information beyond the exported "
    "waveforms. Record-weighted distributions discard temporal order and may retain residual "
    "artifact. Their quantiles describe the observed records. The analysis covers the specified "
    "inputs and representations and omits other intraoperative exposures such as blood pressure "
    "and treatment. The contrasts are exploratory and support no equivalence conclusion."
)


def _load_matched_sets(paths, *, diagnostic, expected_predictions, cohort_scope):
    groups = {(outcome, family) for outcome, family, _ in paths}
    allowed = {(outcome, family) for outcome in SCOPE_OUTCOMES[cohort_scope] for family in FAMILIES}
    if (not groups or groups - allowed or (not diagnostic and groups != allowed)
            or set(paths) != {(outcome, family, arm) for outcome, family in groups for arm in ARMS}):
        raise metrics.ValidationError("Monitor-numeric reporting requires all four arms for each requested outcome and model")
    if expected_predictions is not None and {outcome for outcome, _ in groups} - set(expected_predictions):
        raise metrics.ValidationError("Expected prediction identities must cover every requested outcome")
    if len(set(paths.values())) != len(paths):
        raise metrics.ValidationError("Prediction paths must be distinct for all model configurations")

    required = {*IDENTITY_COLUMNS, "model_type", "diagnostic", "cohort_scope",
                "validation_scheme", "outcome", "branch", "feature_set", "model_name", "pipeline"}
    sets, outcome_rosters = {}, {}
    for outcome, family, arm in sorted(paths):
        path = paths[outcome, family, arm]
        pred = metrics._load_predictions(path, strict=True)
        frame = pred.df.sort_values("caseid", kind="stable").reset_index(drop=True)
        if required - set(frame) or frame[list(required)].isna().any().any():
            raise metrics.ValidationError(f"Missing monitor-numeric prediction identity in {path}")
        if ((pred.outcome, pred.branch, pred.feature_set, pred.cohort_scope, pred.validation_scheme)
                != (outcome, "non_windowed", arm, cohort_scope, "nested_cv")
                or metrics._model_id(pred.model_name) != family
                or not frame["model_type"].eq(family).all()
                or not frame["diagnostic"].eq(diagnostic).all()
                or not frame["is_oof"].eq(True).all()
                or not frame["repeat_id"].eq(0).all()
                or not frame["fold"].eq(frame["outer_fold_id"]).all()
                or frame["y_true"].nunique() != 2
                or frame.groupby("subjectid")["outer_fold_id"].nunique().gt(1).any()
                or (not diagnostic and set(frame["outer_fold_id"]) != set(range(5)))):
            raise metrics.ValidationError(f"Invalid monitor-numeric outer-test predictions for {cohort_scope} in {path}")

        if outcome not in outcome_rosters:
            expected = frame if expected_predictions is None else expected_predictions[outcome]
            if set(IDENTITY_COLUMNS) - set(expected):
                raise metrics.ValidationError(f"Incomplete reference prediction identity for {outcome}")
            outcome_rosters[outcome] = expected.sort_values("caseid", kind="stable").reset_index(drop=True)
        if not metrics._prediction_frames_are_aligned(outcome_rosters[outcome], frame):
            raise metrics.ValidationError(f"Unmatched cases, labels, patients or outer folds in {path}")
        sets[outcome, family, arm] = replace(pred, df=frame, analysis_status="diagnostic" if diagnostic else "definitive")
    if not diagnostic and cohort_scope == "main_shared":
        aki, icu = (outcome_rosters[outcome][["caseid", "subjectid"]] for outcome in OUTCOMES)
        if not aki.equals(icu):
            raise metrics.ValidationError("Definitive outcomes must use the same operation and patient roster")
    return sets, outcome_rosters


def _interval(values, replicates, *, label):
    lower, upper, finite = metrics._bootstrap_interval(values, replicates, label=label)
    return {"lower": lower, "upper": upper, "bootstrap_valid": finite}


def _bootstrap_chunk(predictions, draws, first_id):
    frames = []
    for (family, arm), prediction in predictions.items():
        scores = metrics._bootstrap_metrics(prediction, len(draws), indices_list=draws)
        scores = scores.loc[:, ["bootstrap_id", *BOOTSTRAP_COLUMNS]]
        scores["bootstrap_id"] += first_id
        scores["family"] = family
        scores["feature_set"] = arm
        frames.append(scores)
    return pd.concat(frames, ignore_index=True)


def _bootstrap_by_model(predictions, draws, workers):
    if workers == 1:
        chunks = [_bootstrap_chunk(predictions, draws, 0)]
    else:
        # Each process receives one slice of the shared draws and evaluates every
        # arm against it. Send only the columns needed to score each replicate.
        columns = ["y_true", "y_prob_calibrated", "y_pred_label", "threshold"]
        inputs = {key: replace(prediction, df=prediction.df.loc[:, columns])
                  for key, prediction in predictions.items()}
        jobs = min(workers, len(draws))
        boundaries = [i * len(draws) // jobs for i in range(jobs + 1)]
        tasks = [delayed(_bootstrap_chunk)(inputs, draws[start:stop], start)
                 for start, stop in zip(boundaries[:-1], boundaries[1:], strict=True)]
        chunks = metrics._run_bootstrap_jobs(
            tasks, n_jobs=jobs, parallel_backend="processes", timeout=None, max_retries=1,
        )
    return pd.concat(chunks, ignore_index=True).set_index(
        ["family", "feature_set", "bootstrap_id"], verify_integrity=True,
    )


def _evaluate(sets, rosters, *, replicates, seed, bootstrap_workers=1):
    performance, contrasts, draw_hashes = [], [], {}
    for outcome in OUTCOMES:
        if outcome not in rosters:
            continue
        draws = metrics._generate_bootstrap_indices(rosters[outcome], replicates, stratified=False, seed=seed)
        draw_hashes[outcome] = metrics.bootstrap_draw_hash(draws)
        predictions = {(family, arm): pred for (target, family, arm), pred in sets.items() if target == outcome}
        bootstrap = _bootstrap_by_model(predictions, draws, bootstrap_workers)
        for family in FAMILIES:
            if (outcome, family, P) not in sets:
                continue
            points, boots = {}, {}
            identity = {"outcome": outcome, "model_type": family}
            for arm in ARMS:
                pred = sets[outcome, family, arm]
                points[arm] = metrics.compute_point_metrics(pred)
                boots[arm] = bootstrap.xs((family, arm), level=("family", "feature_set"))
                row = {
                    **identity, "feature_set": arm, "input_configuration": ARMS[arm],
                    "n_patients": pred.df["subjectid"].nunique(), **points[arm],
                }
                for metric in BOOTSTRAP_COLUMNS:
                    interval = _interval(boots[arm][metric], replicates, label=f"{outcome}/{family}/{arm}/{metric}")
                    row.update({f"{metric}_{name}": value for name, value in interval.items()})
                performance.append(row)

            for contrast, (candidate, reference) in CONTRASTS.items():
                for metric in ("auprc", "auroc"):
                    difference = boots[candidate][metric] - boots[reference][metric]
                    contrasts.append({
                        **identity, "contrast": contrast, "candidate_feature_set": candidate,
                        "reference_feature_set": reference, "metric": metric,
                        "difference": points[candidate][metric] - points[reference][metric],
                        **_interval(difference, replicates, label=f"{outcome}/{family}/{contrast}/{metric}"),
                    })
    return pd.DataFrame(performance), pd.DataFrame(contrasts), draw_hashes


def _reconcile_reference(performance, reference, draw_hashes, *, cohort_scope):
    keys = ["outcome", "model_type", "feature_set"]
    numeric_columns = [
        "n_patients",
        *(f"{metric}{suffix}" for metric in BOOTSTRAP_COLUMNS
          for suffix in ("", "_lower", "_upper", "_bootstrap_valid")),
    ]
    protocol = {
        "analysis_status": "definitive", "bootstrap_replicates": 5000,
        "bootstrap_seed": 0, "bootstrap_stratified": False,
        "uncertainty_protocol_version": metrics.UNCERTAINTY_PROTOCOL_VERSION,
    }
    required = {
        "outcome", "feature_set", *numeric_columns, *protocol, "model_name", "cohort_scope",
        "branch", "validation_scheme", "bootstrap_draw_hash",
    }
    missing = required - set(reference)
    if missing:
        raise metrics.ValidationError(f"Reference metrics summary lacks columns {sorted(missing)}")
    reference = reference.loc[
        reference["cohort_scope"].eq(cohort_scope) & reference["branch"].eq("non_windowed")
        & reference["validation_scheme"].eq("nested_cv") & reference["feature_set"].isin((P, PW))
    ].assign(model_type=lambda frame: frame["model_name"].map(metrics._model_id))
    if reference.duplicated(keys).any():
        raise metrics.ValidationError("Reference metrics summary contains duplicate whole-operation configurations")
    reference = reference.set_index(keys)
    baselines = performance.loc[performance["feature_set"].isin((P, PW))].set_index(keys)
    for key, row in baselines.iterrows():
        if key not in reference.index:
            raise metrics.ValidationError(f"Missing matched {cohort_scope} configuration in reference metrics summary: {key}")
        saved = reference.loc[key]
        if any(saved[field] != value for field, value in protocol.items()):
            raise metrics.ValidationError(f"Reference metrics summary protocol differs for {key}")
        if saved["bootstrap_draw_hash"] != draw_hashes[key[0]]:
            raise metrics.ValidationError(f"Reference metrics summary bootstrap draws differ for {key}")
        agreement = np.isclose(
            row[numeric_columns].to_numpy(dtype=float), saved[numeric_columns].to_numpy(dtype=float),
            rtol=0, atol=1e-12, equal_nan=True,
        )
        if not agreement.all():
            mismatches = [name for name, match in zip(numeric_columns, agreement, strict=True) if not match]
            raise metrics.ValidationError(f"Reference metrics summary differs for {key}: {mismatches}")


def _predictor_dictionary():
    return pd.DataFrame({
        "feature": column, "group": spec.group, "measurement": spec.measurement,
        "vitaldb_track": spec.name, "reporting_unit": spec.unit,
        "release_dictionary_unit": spec.catalog_unit, "native_header_unit": spec.native_unit,
        "minimum_inclusive": spec.bounds[0] if spec.bounds is not None else np.nan,
        "maximum_inclusive": spec.bounds[1] if spec.bounds is not None else np.nan,
        "statistic": statistic, "definition": DEFINITIONS[statistic],
    } for spec in TRACKS for statistic, column in zip(STATISTICS, spec.columns, strict=True))


def _format_interval(estimate, lower, upper, *, signed=False, newline=False):
    if not np.isfinite(estimate):
        return "—"
    point = f"{estimate:+.3f}" if signed else f"{estimate:.3f}"
    if not np.isfinite([lower, upper]).all():
        return point + " (CI unavailable)"
    separator = "\n" if newline else " "
    return f"{point}{separator}({lower:.3f}–{upper:.3f})"


def _display_table(performance, contrasts):
    primary = contrasts.loc[contrasts["contrast"].eq(PRIMARY_CONTRAST) & contrasts["metric"].eq("auprc")]
    primary = primary.set_index(["outcome", "model_type"], verify_integrity=True)
    rows = []
    for (outcome, family), values in performance.groupby(["outcome", "model_type"], sort=False):
        scores = values.set_index("feature_set", verify_integrity=True)
        outcomes = {"Outcome": OUTCOMES[outcome], "Model": FAMILIES[family]}
        row = {**outcomes, **{
            label: _format_interval(*scores.loc[arm, ["auprc", "auprc_lower", "auprc_upper"]], newline=True)
            for arm, label in ARMS.items()
        }}
        difference = primary.loc[(outcome, family), ["difference", "lower", "upper"]]
        row["Paired ΔAP"] = _format_interval(*difference, signed=True, newline=True)
        rows.append(row)
    return pd.DataFrame(rows), primary.reset_index()


def _write_handoff(path, performance, primary, *, bootstrap_replicates, diagnostic, broader_icu):
    cohort = "broader ICU cohort" if broader_icu else "shared cohort"
    suffix = " in the broader ICU cohort" if broader_icu else ""
    if diagnostic:
        path.write_text(f"# Monitor-numeric diagnostic{suffix}\n\nDiagnostic output for software verification.\n",
                        encoding="utf-8")
        return
    n = int(performance["n"].iloc[0])
    patients = int(performance["n_patients"].iloc[0])
    results = [
        f"The {cohort} included {n:,} operations from {patients:,} patients. "
        "The paired change in average precision after adding whole-operation Catch24 features "
        "to the preoperative and monitor-numeric model was as follows.",
    ]
    for outcome, rows in primary.groupby("outcome", sort=False):
        estimates = ", ".join(
            f"{FAMILIES[row.model_type]} {_format_interval(row.difference, row.lower, row.upper, signed=True)}"
            for row in rows.itertuples()
        )
        results.append(f"For {OUTCOMES[outcome]}, ΔAP (95% CI) was {estimates}.")
    population = (
        "For the broader ICU sensitivity analysis, all four arms used the same waveform-qualified "
        "operations with a source-defined ICU admission outcome. Operations with missing postoperative "
        "creatinine ascertainment were eligible. All arms used the same patient-grouped outer, tuning "
        "and calibration folds."
        if broader_icu else
        "The shared operative cohort, 72-hour creatinine-defined AKI and source-defined ICU admission endpoints, "
        "and patient-grouped outer, tuning and calibration folds were identical across comparisons."
    )
    paragraphs = [
        f"# Monitor-numeric sensitivity analysis{suffix}",
        "## Methods",
        SOURCE_METHODS,
        FILTER_METHODS,
        "The four inputs were preoperative predictors alone, preoperative predictors with "
        "five whole-operation Catch24 waveform groups, preoperative predictors with monitor numerics, "
        f"and all three sources combined. {population} The validated LR, XGBoost and EBM procedures handled "
        "missing features and fitted transformations, calibration and thresholds within the training data. "
        "We used calibrated outer-test predictions and calculated paired 95% percentile intervals from "
        f"{bootstrap_replicates:,} common patient-cluster bootstrap draws. Intervals are conditional on "
        "the saved fits. AP was the primary discrimination metric and AUROC was secondary. "
        "[11](https://doi.org/10.1136/bmj-2023-078378)",
        "## Results",
        *results,
        "## Limitations",
        LIMITATIONS,
    ]
    path.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")


def build_report(
    prediction_paths: Mapping[tuple[str, str, str], Path],
    output_dir: Path,
    *,
    bootstrap_replicates: int = 5000,
    bootstrap_seed: int = 0,
    bootstrap_workers: int = 1,
    diagnostic: bool = False,
    expected_predictions: Mapping[str, pd.DataFrame] | None = None,
    reference_summary: Path | None = None,
    cohort_scope: str = "main_shared",
) -> dict:
    """Write a single table, supporting numerical source and a checksummed report manifest."""
    if cohort_scope not in SUPPORTED_SCOPES:
        raise ValueError(f"Unsupported monitor-numeric cohort scope {cohort_scope!r}")
    if bootstrap_workers < 1:
        raise ValueError("Bootstrap workers must be positive")
    if bootstrap_replicates < 2 or (not diagnostic and (bootstrap_replicates, bootstrap_seed) != (5000, 0)):
        raise ValueError("Definitive reporting requires 5,000 paired bootstrap draws with seed 0")
    paths = {key: Path(path).resolve() for key, path in prediction_paths.items()}
    hashes = {str(path): file_sha256(path) for path in paths.values()}
    sets, rosters = _load_matched_sets(
        paths, diagnostic=diagnostic, expected_predictions=expected_predictions, cohort_scope=cohort_scope,
    )
    performance, contrasts, draw_hashes = _evaluate(
        sets, rosters, replicates=bootstrap_replicates, seed=bootstrap_seed,
        bootstrap_workers=bootstrap_workers,
    )
    reference_sha256 = None
    if reference_summary is not None and not diagnostic:
        reference_summary = Path(reference_summary).resolve()
        reference_sha256 = file_sha256(reference_summary)
        _reconcile_reference(performance, pd.read_csv(reference_summary), draw_hashes, cohort_scope=cohort_scope)
    for frame in (performance, contrasts):
        frame.insert(0, "cohort_scope", cohort_scope)
        frame.insert(0, "diagnostic", diagnostic)
    display, primary = _display_table(performance, contrasts)
    broader_icu = cohort_scope == "icu_waveform_sensitivity"
    title = TABLE_TITLE + (" in the broader ICU cohort" if broader_icu else "")
    if diagnostic:
        title = f"Diagnostic only. {title}"

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".monitor-numeric-report-", dir=output_dir) as temporary:
        staging = Path(temporary)
        performance.to_csv(staging / "model_metrics.csv", index=False)
        contrasts.to_csv(staging / "paired_contrasts.csv", index=False)
        _predictor_dictionary().to_csv(staging / "predictor_dictionary.csv", index=False)
        markdown = display.replace("\n", " ", regex=True)
        notes = TABLE_NOTE if not diagnostic else f"Diagnostic output for software verification. {TABLE_NOTE}"
        write_markdown_sections(staging / "performance_table.md", title=title,
                                sections=[{"heading": title, "dataframe": markdown, "notes": notes}])
        doc = document(title)
        heading(doc, title)
        add_frame(doc, display, (.79, .71, 1.04, 1.04, 1.04, 1.04, 1.40))
        note(doc, notes)
        doc.save(staging / "performance_table.docx")
        _write_handoff(staging / "manuscript_handoff.md", performance, primary,
                       bootstrap_replicates=bootstrap_replicates, diagnostic=diagnostic, broader_icu=broader_icu)

        if any(file_sha256(Path(path)) != digest for path, digest in hashes.items()):
            raise metrics.ValidationError("A prediction file changed during monitor-numeric reporting")
        if reference_sha256 is not None and file_sha256(reference_summary) != reference_sha256:
            raise metrics.ValidationError("The reference metrics summary changed during monitor-numeric reporting")
        files = sorted(staging.iterdir())
        manifest = {
            "schema_version": 1, "status": "validated", "diagnostic": diagnostic, "cohort_scope": cohort_scope,
            "bootstrap": {"replicates": bootstrap_replicates, "seed": bootstrap_seed, "stratified": False,
                          "cluster": "subjectid", "draw_sha256": draw_hashes},
            "prediction_sha256": hashes,
            "artifact_sha256": {file.name: file_sha256(file) for file in files},
        }
        if reference_sha256 is not None:
            manifest["reference_summary"] = {"path": str(reference_summary), "sha256": reference_sha256}
        manifest_path = staging / "report_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for file in (*files, manifest_path):
            file.replace(output_dir / file.name)
    return manifest
