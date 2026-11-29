"""Validate one saved EEG scope and compare clinical scores on matched operations."""
from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

from data_preparation.artifact_metadata import file_sha256
from data_preparation.cohort_scopes import selected_case_hash
from reporting.manuscript_workspace.revision_data import FAMILIES, IDENTITY
from results_recreation.clinical_spark import SPARK_THRESHOLD
from results_recreation.metrics_summary import (
    PredictionSet,
    _bootstrap_interval,
    _evaluation_hash,
    _generate_bootstrap_indices,
    _model_id,
    _prediction_frames_are_aligned,
    bootstrap_draw_hash,
)

BRANCH = "non_windowed"
FEATURE_SETS = ("preop_only", "all_five_waveforms", "preop_and_all_five")
OUTCOME_COMPARATORS = {"any_aki": ("asa", "sas", "spark"), "icu_admission": ("asa", "sas")}
SCOPE_OUTCOMES = {"main_shared": tuple(OUTCOME_COMPARATORS), "icu_waveform_sensitivity": ("icu_admission",)}
SAS_AKI_THRESHOLD = 4
SAS_ICU_THRESHOLD = 7
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 0
RANK_METRICS = ("ap", "auroc")
SCORE_COLUMNS = ("caseid", "subjectid", "comparator", "status", "reasons", "score", "risk_score", "positive")
MODEL_COLUMNS = (*IDENTITY, "y_prob_calibrated", "y_pred_label", "threshold")

COMPARISON_COLUMNS = ("cohort_scope", "outcome", "comparator")
DENOMINATOR_COLUMNS = ("n_operations", "n_patients", "n_events", "n_event_patients", "prevalence", "retained_fraction")
MODEL_ID_COLUMNS = ("model_type", "feature_set", "branch")
BOOTSTRAP_COLUMNS = ("n_bootstrap_requested", "bootstrap_draw_sha256", "matched_case_hash", "evaluation_case_hash")
METRIC_COLUMNS = (
    *COMPARISON_COLUMNS, *MODEL_ID_COLUMNS, *DENOMINATOR_COLUMNS, *BOOTSTRAP_COLUMNS,
    "threshold", "threshold_policy", "ap", "auroc", "brier", "sensitivity", "specificity",
    "precision", "f1", "accuracy", "npv", "tn", "fp", "fn", "tp",
    "full_ap", "full_auroc", "matched_minus_full_ap", "matched_minus_full_auroc",
    *(f"{metric}_{field}" for metric in RANK_METRICS for field in ("ci_lower", "ci_upper", "n_bootstrap_valid")),
)
DELTA_COLUMNS = (
    *COMPARISON_COLUMNS, *MODEL_ID_COLUMNS, *DENOMINATOR_COLUMNS, *BOOTSTRAP_COLUMNS,
    "metric", "delta", "ci_lower", "ci_upper", "n_bootstrap_valid",
)
COVERAGE_COLUMNS = (
    *COMPARISON_COLUMNS, *DENOMINATOR_COLUMNS, "n_source_operations", "n_source_patients",
    "n_source_events", "n_source_event_patients", "source_prevalence", "excluded_statuses", "excluded_reasons", "status",
)


class ScopeUnavailableError(ValueError):
    """The requested study scope has no sealed evaluation artifacts yet."""


def _expected_keys(scope: str) -> set[tuple[str, str, str, str]]:
    if scope not in SCOPE_OUTCOMES:
        raise ValueError(f"Unsupported clinical comparator scope: {scope}")
    return set(product(FAMILIES, SCOPE_OUTCOMES[scope], (BRANCH,), FEATURE_SETS))


def load_scope_predictions(study_root: Path, scope: str) -> tuple[dict[tuple, PredictionSet], dict]:
    """Validate the completed native amplitude-harmonized study before reading predictions."""
    from data_preparation.eeg import AMPLITUDE_PROTOCOL
    from data_preparation.eeg_study import eeg_scope_identities
    from data_preparation.step_02_catch_22 import NATIVE_SOURCE_POLICY
    from data_preparation.waveform_protocol import HARMONIZED_SAMPLING
    from reporting.eeg_study import _attrition_sources, _saved_waveform_sampling, _scope_inputs, _within

    expected = _expected_keys(scope)
    study_root = study_root.resolve()
    processed = _within(study_root / "data/processed", study_root)
    results = _within(study_root / "results/catch22/experiments" / scope / "nested_cv", study_root)
    manifest_path = _within(results / "run_manifest.json", results)
    if not manifest_path.is_file():
        raise ScopeUnavailableError(f"Missing definitive EEG run manifest for {scope}: {manifest_path}")
    manifest_sha = file_sha256(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "validated":
        raise ScopeUnavailableError(
            f"Definitive EEG manifest for {scope} is {manifest.get('status', 'missing status')}: {manifest_path}"
        )
    cohort_id = eeg_scope_identities(sampling=HARMONIZED_SAMPLING, amplitude=True)[scope]
    if (manifest.get("diagnostic"), manifest.get("study_profile"), manifest.get("cohort_scope"),
            manifest.get("validation_scheme"), manifest.get("manifest_cohort_id")) != (
                False, "eeg", scope, "nested_cv", cohort_id):
        raise ValueError(f"Expected the native amplitude-harmonized definitive EEG scope: {manifest_path}")

    inventory_path = _within(results / "tables/comparison_inventory.json", results)
    if not inventory_path.is_file():
        raise ScopeUnavailableError(f"Missing definitive EEG comparison inventory for {scope}: {inventory_path}")
    comparison_sha = file_sha256(inventory_path)
    comparison = json.loads(inventory_path.read_text())
    if comparison.get("comparison_status") == "partial":
        raise ScopeUnavailableError(f"Definitive EEG comparisons are incomplete for {scope}: {inventory_path}")
    if comparison.get("comparison_status") != "complete":
        raise ValueError(f"Unknown EEG comparison inventory status: {inventory_path}")

    pilot_path = _within(study_root / "pilot/protocol_freeze.json", study_root)
    pilot = json.loads(pilot_path.read_text())
    protocol = pilot["protocol"]
    preflight_path = _within(study_root / "control/eeg_split_preflight.json", study_root)
    preflight_sha = file_sha256(preflight_path)
    preflight = json.loads(preflight_path.read_text())
    if (protocol["protocol"] != AMPLITUDE_PROTOCOL or pilot.get("sampling_protocol") != HARMONIZED_SAMPLING
            or preflight.get("status") != "validated" or manifest.get("eeg_split_preflight_sha256") != preflight_sha):
        raise ValueError(f"Saved EEG protocol and split preflight disagree with {manifest_path}")
    sampling = _saved_waveform_sampling(processed, preflight, protocol)
    if (sampling["protocol"] != HARMONIZED_SAMPLING
            or sampling["waveform_source"] != NATIVE_SOURCE_POLICY["waveform_source"]):
        raise ValueError(f"Expected native harmonized waveform inputs for {scope}")

    confirmation_path = _within(study_root / "control/eeg_amplitude_cohort_confirmation.json", study_root)
    confirmation = json.loads(confirmation_path.read_text())
    attrition_path = _within(processed / "eeg_attrition.json", processed)
    attrition = json.loads(attrition_path.read_text())
    roster_hash = manifest["branch_rosters"][BRANCH]["selected_case_hash"]
    native_inventory_sha = pilot["inventory_sha256"]
    source_fingerprints = confirmation["source_fingerprints"]
    if (confirmation.get("status") != "confirmed" or confirmation.get("protocol") != AMPLITUDE_PROTOCOL
            or confirmation.get("sampling_protocol") != HARMONIZED_SAMPLING
            or confirmation.get("split_preflight_sha256") != preflight_sha
            or confirmation.get("case_audit_sha256") != attrition["case_audit_sha256"]
            or source_fingerprints["source_hashes"]["vitaldb_inventory_sha256"] != native_inventory_sha
            or source_fingerprints["track_catalog_sha256"] != pilot["track_catalog_sha256"]
            or confirmation["scopes"][scope]["selected_case_hash"] != roster_hash):
        raise ValueError(f"EEG amplitude cohort confirmation disagrees with {manifest_path}")

    source = _scope_inputs(study_root, processed, scope, cohort_id=cohort_id)
    _attrition_sources(attrition_path, {scope: source})
    predictions = {key: source["predictions"][key] for key in sorted(expected)}
    if (file_sha256(manifest_path) != manifest_sha or file_sha256(inventory_path) != comparison_sha
            or file_sha256(preflight_path) != preflight_sha):
        raise ValueError(f"Saved EEG input identities changed during validation: {scope}")
    verified_metrics = source["metrics"].set_index(["model_type", "outcome", "branch", "feature_set"])
    return predictions, {
        "status": "validated",
        "study_root": str(study_root),
        "run_manifest": str(manifest_path),
        "run_manifest_sha256": manifest_sha,
        "split_preflight_sha256": preflight_sha,
        "cohort_confirmation_sha256": file_sha256(confirmation_path),
        "case_audit_sha256": attrition["case_audit_sha256"],
        "selected_case_hash": roster_hash,
        "waveform_sampling": sampling,
        "eeg_protocol": AMPLITUDE_PROTOCOL,
        "native_inventory_sha256": native_inventory_sha,
        "comparison_inventory_sha256": comparison_sha,
        "study_identity": manifest["study_identity"],
        "prediction_content_sha256": {
            "/".join(key): verified_metrics.loc[key, "prediction_content_hash"] for key in predictions
        },
    }


def _check_predictions(scope: str, predictions: dict[tuple, PredictionSet]) -> dict:
    expected = _expected_keys(scope)
    if set(predictions) != expected:
        raise ValueError(f"Wrong whole-operation comparison grid for {scope}")
    checked = {}
    reference = {}
    for key, prediction in sorted(predictions.items()):
        name = (_model_id(prediction.model_name), prediction.outcome, prediction.branch, prediction.feature_set)
        if name != key or (prediction.cohort_scope, prediction.validation_scheme, prediction.analysis_status) != (
            scope, "nested_cv", "definitive"
        ):
            raise ValueError(f"Expected definitive nested CV predictions for {key}")
        frame = prediction.df.loc[:, MODEL_COLUMNS].sort_values("caseid", kind="stable").reset_index(drop=True)
        if frame.empty or frame.isna().any().any() or frame.caseid.duplicated().any():
            raise ValueError(f"Expected one complete saved prediction per operation for {key}")
        if (not frame.y_true.isin([0, 1]).all() or not frame.y_pred_label.isin([0, 1]).all()
                or not frame.y_prob_calibrated.between(0, 1).all() or not frame.threshold.between(0, 1).all()
                or not frame.y_pred_label.eq(frame.y_prob_calibrated.ge(frame.threshold)).all()):
            raise ValueError(f"Invalid saved labels, probabilities or thresholds for {key}")
        if frame.repeat_id.nunique() != 1 or frame.groupby("subjectid").outer_fold_id.nunique().gt(1).any():
            raise ValueError(f"Multiple repeats or patients crossing outer folds for {key}")
        baseline = reference.setdefault(key[1], frame)
        if not _prediction_frames_are_aligned(baseline, frame):
            raise ValueError(f"Saved prediction roster, labels or folds differ for {key}")
        checked[key] = frame
    return checked


def _score_inputs(matched: pd.DataFrame, comparator: str, outcome: str) -> tuple[np.ndarray, np.ndarray, int, str]:
    score = matched.score.to_numpy(dtype=float)
    risk = matched.risk_score.to_numpy(dtype=float)
    if not np.isfinite(score).all() or not np.isfinite(risk).all():
        raise ValueError(f"Nonfinite scores for {comparator}")
    if comparator == "asa":
        threshold, policy = 3, "asa_ge_3"
        valid = np.isin(score, [1, 2, 3, 4]) & (risk == score)
        positive = score >= threshold
        stored_class_valid = np.array_equal(positive, matched.positive)
    elif comparator == "sas":
        valid = np.isin(score, np.arange(11)) & (risk == 10 - score)
        # The shared score table can retain the original ICU flag. Compute the
        # endpoint-specific class from the SAS value for both comparisons.
        stored = matched.positive.notna().to_numpy()
        stored_class_valid = np.array_equal(score[stored] <= SAS_ICU_THRESHOLD, matched.positive.to_numpy()[stored])
        if outcome == "any_aki":
            threshold, policy = SAS_AKI_THRESHOLD, "sas_le_4"
        else:
            threshold, policy = SAS_ICU_THRESHOLD, "sas_le_7"
        positive = score <= threshold
    else:
        threshold, policy = SPARK_THRESHOLD, "spark_ge_40"
        valid = (score >= 0) & (risk == score)
        positive = score >= threshold
        stored_class_valid = np.array_equal(positive, matched.positive)
    if not valid.all() or not stored_class_valid:
        raise ValueError(f"Score orientation or fixed classification disagrees with the {comparator} protocol")
    return risk, positive, threshold, policy


def _denominators(frame: pd.DataFrame) -> dict:
    events = frame[frame.y_true.eq(1)]
    return {
        "n_operations": len(frame),
        "n_patients": frame.subjectid.nunique(),
        "n_events": len(events),
        "n_event_patients": events.subjectid.nunique(),
    }


def _excluded_reasons(scores: pd.DataFrame) -> str:
    counts = (
        scores.loc[~scores.status.eq("available"), "reasons"].dropna().astype("string").str.split("|").explode().str.strip()
        .loc[lambda codes: codes.ne("")].value_counts()
    )
    return json.dumps({str(code): int(n) for code, n in counts.items()}, sort_keys=True)


def _point_rank_metrics(labels: np.ndarray, risk: np.ndarray) -> dict:
    return {
        "ap": float(average_precision_score(labels, risk)) if labels.any() else np.nan,
        "auroc": float(roc_auc_score(labels, risk)) if labels.any() and not labels.all() else np.nan,
    }


def _point_metrics(labels: np.ndarray, risk: np.ndarray, positive: np.ndarray, *, probability: bool) -> dict:
    points = _point_rank_metrics(labels, risk)
    points["brier"] = float(brier_score_loss(labels, risk)) if probability else np.nan
    tn, fp, fn, tp = (int(value) for value in confusion_matrix(labels, positive, labels=[0, 1]).ravel())
    return points | {
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "accuracy": float(accuracy_score(labels, positive)),
        "npv": tn / (tn + fn) if tn + fn else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def _rank_groups(risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-risk, kind="stable")
    sorted_risk = risk[order]
    starts = np.r_[0, np.flatnonzero(sorted_risk[:-1] != sorted_risk[1:]) + 1]
    return order, starts


def _rank_replicates(labels: np.ndarray, weights: np.ndarray, order: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """AP and AUROC from patient resample counts with equal risk scores grouped."""
    ranked_weights = weights[:, order]
    positives = np.add.reduceat(ranked_weights * labels[order], starts, axis=1)
    negatives = np.add.reduceat(ranked_weights * (1 - labels[order]), starts, axis=1)
    cumulative_positive = positives.cumsum(axis=1)
    cumulative_negative = negatives.cumsum(axis=1)
    n_positive = cumulative_positive[:, -1]
    n_negative = cumulative_negative[:, -1]
    seen = cumulative_positive + cumulative_negative
    precision = np.divide(cumulative_positive, seen, out=np.zeros_like(seen, dtype=float), where=seen != 0)
    # AP uses recall increments, and AUROC gives tied positive/negative pairs half credit.
    with np.errstate(invalid="ignore", divide="ignore"):
        ap = (precision * positives).sum(axis=1) / n_positive
        auroc = ((n_negative[:, None] - cumulative_negative + 0.5 * negatives) * positives).sum(axis=1)
        auroc /= n_positive * n_negative
    return np.column_stack((ap, auroc))


def _bootstrap_rank_metrics(labels: np.ndarray, risks: list[np.ndarray], draws: list[np.ndarray]) -> np.ndarray:
    groups = [_rank_groups(risk) for risk in risks]
    estimates = np.empty((len(risks), len(draws), len(RANK_METRICS)))
    # Work in small batches while preserving the shared draws and their multiplicities.
    batch_size = 64
    for start in range(0, len(draws), batch_size):
        batch = draws[start:start + batch_size]
        weights = np.stack([np.bincount(sample, minlength=len(labels)) for sample in batch])
        for index, (order, starts) in enumerate(groups):
            estimates[index, start:start + len(batch)] = _rank_replicates(labels, weights, order, starts)
    return estimates


def _recorded_ebl_scores(scores: pd.DataFrame) -> pd.DataFrame:
    """Retain the SAS roster and exclude only scoreable imputed EBL rows."""
    if "components_json" not in scores:
        raise ValueError("Recorded-EBL sensitivity requires SAS component provenance")
    sas = scores.loc[scores.comparator.eq("sas")].reset_index(drop=True)
    imputed_rows = []
    for row in sas.loc[sas.status.eq("available")].itertuples():
        try:
            details = json.loads(row.components_json)
            imputed = details["ebl_imputed"]
            raw = details["ebl_ml"]
            used = details["ebl_used_ml"]
            rbc = details["rbc_units"]
        except (TypeError, KeyError, json.JSONDecodeError) as exc:
            raise ValueError(f"Missing or invalid EBL provenance for SAS case {row.caseid}") from exc
        if type(imputed) is not bool:
            raise ValueError(f"Expected a boolean EBL imputation flag for SAS case {row.caseid}")
        if imputed:
            valid = (
                raw is None and type(used) in (float, int) and used == 0
                and type(rbc) in (float, int) and rbc == 0
            )
            imputed_rows.append(row.Index)
        else:
            valid = type(raw) in (float, int) and type(used) in (float, int) and np.isfinite(raw) and raw >= 0 and raw == used
        if not valid:
            raise ValueError(f"Inconsistent EBL provenance for SAS case {row.caseid}")
    sas.loc[imputed_rows, "status"] = "excluded"
    sas.loc[imputed_rows, "reasons"] = "ebl_imputed"
    return sas


def evaluate_scope(
    scope: str, scores: pd.DataFrame, predictions: dict[tuple, PredictionSet], *,
    n_bootstrap: int = BOOTSTRAP_REPLICATES, recorded_ebl_only: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return matched metrics, paired differences, and coverage for one analysis."""
    if n_bootstrap < 1:
        raise ValueError("At least one patient-cluster bootstrap draw is required")
    checked = _check_predictions(scope, predictions)
    outcomes = SCOPE_OUTCOMES[scope]
    comparators_by_outcome = dict.fromkeys(outcomes, ("sas",)) if recorded_ebl_only else OUTCOME_COMPARATORS
    if recorded_ebl_only:
        scores = _recorded_ebl_scores(scores)
    scores = scores.loc[:, SCORE_COLUMNS]
    expected_scores = {comparator for outcome in outcomes for comparator in comparators_by_outcome[outcome]}
    if set(scores.comparator) != expected_scores or scores.duplicated(["caseid", "comparator"]).any():
        raise ValueError(f"Expected one score row per operation and comparator for {scope}")
    if scores[["caseid", "subjectid", "status"]].isna().any().any():
        raise ValueError(f"Missing score operation, patient or availability status for {scope}")

    metrics, deltas, coverage = [], [], []
    for outcome in outcomes:
        models = {key: frame for key, frame in checked.items() if key[1] == outcome}
        reference = next(iter(models.values()))
        source_denominators = _denominators(reference)
        full_metrics = {
            (family, feature_set): _point_rank_metrics(frame.y_true.to_numpy(), frame.y_prob_calibrated.to_numpy())
            for (family, _, _, feature_set), frame in models.items()
        }
        for comparator in comparators_by_outcome[outcome]:
            score = scores[scores.comparator.eq(comparator)].set_index("caseid")
            if len(score) != len(reference) or not reference.caseid.isin(score.index).all():
                raise ValueError(f"Score operations differ from the frozen roster for {scope}/{outcome}/{comparator}")
            score = score.loc[reference.caseid].reset_index(drop=True)
            if not np.array_equal(score.subjectid, reference.subjectid):
                raise ValueError(f"Score patients differ from the frozen roster for {scope}/{outcome}/{comparator}")
            labels = {"cohort_scope": scope, "outcome": outcome, "comparator": comparator}
            available = score.status.eq("available")
            matched = reference.loc[available].reset_index(drop=True)
            denominators = _denominators(matched)
            denominators.update(prevalence=matched.y_true.mean(), retained_fraction=len(matched) / len(reference))
            status = "unavailable" if matched.empty else "available" if matched.y_true.nunique() == 2 else "single_class"
            coverage.append(labels | denominators | {
                **{name.replace("n_", "n_source_", 1): value for name, value in source_denominators.items()},
                "source_prevalence": reference.y_true.mean(),
                "excluded_statuses": json.dumps(score.loc[~available, "status"].value_counts().to_dict(), sort_keys=True),
                "excluded_reasons": _excluded_reasons(score),
                "status": status,
            })
            if matched.empty:
                continue

            risk, positive, threshold, policy = _score_inputs(score.loc[available], comparator, outcome)
            truth = matched.y_true.to_numpy(dtype=int)
            rank_scores = [risk]
            classes = [positive]
            specifications = [("clinical_score", comparator, threshold, policy, False)]
            for (family, _, _, feature_set), frame in models.items():
                subset = frame.loc[available]
                rank_scores.append(subset.y_prob_calibrated.to_numpy(dtype=float))
                classes.append(subset.y_pred_label.to_numpy(dtype=int))
                specifications.append((family, feature_set, subset.threshold.median(), "saved_fold_local_median", True))

            draws = _generate_bootstrap_indices(matched, n_bootstrap, stratified=False, seed=BOOTSTRAP_SEED)
            identity = labels | denominators | {
                "branch": BRANCH,
                "matched_case_hash": selected_case_hash(matched),
                "evaluation_case_hash": _evaluation_hash(matched),
                "n_bootstrap_requested": n_bootstrap,
                "bootstrap_draw_sha256": bootstrap_draw_hash(draws),
            }
            rank_estimates = _bootstrap_rank_metrics(truth, rank_scores, draws)
            points = [_point_metrics(truth, risk, predicted, probability=spec[-1])
                      for risk, predicted, spec in zip(rank_scores, classes, specifications, strict=True)]
            for index, (family, feature_set, threshold, policy, _) in enumerate(specifications):
                descriptor = identity | {"model_type": family, "feature_set": feature_set}
                point = descriptor | points[index] | {"threshold": threshold, "threshold_policy": policy}
                for column, metric in enumerate(RANK_METRICS):
                    samples = rank_estimates[index, :, column]
                    lower, upper, valid = _bootstrap_interval(samples, n_bootstrap, label=metric, warn_missing=False)
                    point.update({f"{metric}_ci_lower": lower, f"{metric}_ci_upper": upper,
                                  f"{metric}_n_bootstrap_valid": valid})
                    if index:
                        full = full_metrics[(family, feature_set)][metric]
                        point.update({f"full_{metric}": full, f"matched_minus_full_{metric}": points[index][metric] - full})
                        differences = samples - rank_estimates[0, :, column]
                        lo, hi, n_valid = _bootstrap_interval(differences, n_bootstrap, label=metric, warn_missing=False)
                        deltas.append(descriptor | {
                            "metric": metric, "delta": points[index][metric] - points[0][metric],
                            "ci_lower": lo, "ci_upper": hi, "n_bootstrap_valid": n_valid,
                        })
                metrics.append(point)
    return (pd.DataFrame.from_records(metrics, columns=METRIC_COLUMNS),
            pd.DataFrame.from_records(deltas, columns=DELTA_COLUMNS),
            pd.DataFrame.from_records(coverage, columns=COVERAGE_COLUMNS))
