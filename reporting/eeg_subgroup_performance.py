"""Exploratory sex and age comparisons from a completed EEG manuscript export."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_preparation.artifact_metadata import file_sha256
from reporting.eeg_manuscript_tables import COHORT_SOURCES
from results_recreation.clinical_comparator_evaluation import _bootstrap_rank_metrics, _point_rank_metrics
from results_recreation.comparisons import FAMILIES
from results_recreation.metrics_summary import (
    _bootstrap_interval, _generate_bootstrap_indices, _load_predictions, _prediction_content_hash,
    _prediction_frames_are_aligned,
)
from runtime_resources import available_cpu_count


OUTCOMES = {"main_shared": ("any_aki", "icu_admission"), "icu_waveform_sensitivity": ("icu_admission",)}
FEATURES = ("preop_only", "preop_and_all_five")
GROUPS = {"sex": ("Female", "Male"), "age_years": ("Under 65", "65 or older")}
BOOTSTRAP_REPLICATES = 5000
SEED = 0
METRICS = ("ap", "auroc", "brier", "mean_predicted_minus_observed")


def _demographics(path):
    values = pd.read_csv(path, usecols=["caseid", "subjectid", "age", "sex"])
    age = pd.to_numeric(values.age, errors="coerce")
    return values.assign(
        age_years=pd.cut(age, [-np.inf, 65, np.inf], right=False, labels=GROUPS["age_years"]),
        sex=values.sex.map({"F": "Female", "M": "Male"}),
    ).drop(columns="age")


def _outcome_predictions(sources, outcome):
    manifest = Path(sources["run_manifest"])
    if file_sha256(manifest) != sources["run_manifest_sha256"]:
        raise ValueError(f"Run manifest changed since the verified manuscript export: {manifest}")
    configurations = {
        (row["model_type"], row["feature_set"]): row
        for row in json.loads(manifest.read_text())["configurations"]
        if row["outcome"] == outcome and row["branch"] == "non_windowed"
    }
    selected = {}
    for family in FAMILIES:
        for feature in FEATURES:
            config = configurations[family, feature]
            default = manifest.parent / "models" / family / outcome / "non_windowed" / feature
            path = (Path(config.get("artifact_path") or default) / "predictions/test.csv").resolve()
            predictions = _load_predictions(path, strict=True)
            if _prediction_content_hash(predictions) != sources["predictions"].get(str(path)):
                raise ValueError(f"Predictions changed since the verified manuscript export: {path}")
            selected[family, feature] = predictions
    return selected


def _subgroup_inputs(selected, demographics):
    reference = None
    risk = {}
    for key, predictions in selected.items():
        frame = predictions.df.sort_values("caseid").reset_index(drop=True)
        if reference is None:
            reference = frame[["caseid", "subjectid", "y_true", "repeat_id", "outer_fold_id"]]
        if not _prediction_frames_are_aligned(reference, frame):
            raise ValueError(f"Subgroup prediction cases or folds do not match: {predictions.path}")
        risk[key] = frame.y_prob_calibrated.to_numpy()
    joined = reference.merge(demographics, on=["caseid", "subjectid"], how="left", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError("The demographic file does not cover the evaluated operations.")
    return joined, risk


def _probability_draws(errors, draws):
    estimates = np.empty((len(draws), errors.shape[1] * 2))
    values = np.hstack((errors ** 2, errors))
    for start in range(0, len(draws), 64):
        sample = draws[start:start + 64]
        counts = np.stack([np.bincount(index, minlength=len(errors)) for index in sample])
        estimates[start:start + len(sample)] = (counts @ values) / counts.sum(axis=1, keepdims=True)
    return np.stack(np.split(estimates.T, 2), axis=-1)


def _group(scope, outcome, cases, risks, variable, group):
    selected = cases[variable].eq(group).to_numpy()
    frame = cases.loc[selected].reset_index(drop=True)
    labels = frame.y_true.to_numpy(dtype=int)
    excluded = cases[variable].isna()
    context = {
        "cohort_scope": scope, "outcome": outcome, "branch": "non_windowed",
        "subgroup_variable": variable, "subgroup": group, "n_operations": len(frame),
        "n_patients": frame.subjectid.nunique(), "n_events": labels.sum(),
        "prevalence": labels.mean() if len(labels) else np.nan,
        "n_unknown_subgroup_operations": excluded.sum(), "n_unknown_subgroup_events": cases.loc[excluded, "y_true"].sum(),
        "confidence_level": .95, "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": SEED,
    }
    keys = list(risks)
    probability = np.column_stack([risks[key][selected] for key in keys])
    errors = probability - labels[:, None]
    if len(labels):
        draws = _generate_bootstrap_indices(frame, BOOTSTRAP_REPLICATES, stratified=False, seed=SEED)
        intervals = np.concatenate((_bootstrap_rank_metrics(labels, list(probability.T), draws),
                                    _probability_draws(errors, draws)), axis=2)
    else:
        intervals = np.empty((len(keys), 0, len(METRICS)))
    points = {}
    rows = []
    for index, (family, feature) in enumerate(keys):
        metrics = (
            _point_rank_metrics(labels, probability[:, index]) | {
                "brier": (errors[:, index] ** 2).mean(),
                "mean_predicted_minus_observed": errors[:, index].mean(),
            }
            if len(labels) else dict.fromkeys(METRICS, np.nan)
        )
        points[family, feature] = metrics
        for j, metric in enumerate(METRICS):
            rows.append(_estimate(context, family, feature, "performance", metric, metrics[metric], intervals[index, :, j]))

    for family in FAMILIES:
        baseline, combined = (keys.index((family, feature)) for feature in FEATURES)
        for j, metric in enumerate(("ap", "auroc")):
            delta = points[family, FEATURES[1]][metric] - points[family, FEATURES[0]][metric]
            rows.append(_estimate(context, family, FEATURES[1], "combined_minus_preoperative", metric, delta,
                                  intervals[combined, :, j] - intervals[baseline, :, j]))
    return rows


def _estimate(context, family, feature, kind, metric, point, draws):
    low, high, valid = _bootstrap_interval(
        draws, BOOTSTRAP_REPLICATES, label=f"{family}/{feature}/{metric}",
        warn_missing=0 < context["n_events"] < context["n_operations"],
    )
    return context | {"model_type": family, "feature_set": feature, "estimate_type": kind, "metric": metric,
                      "estimate": point, "ci_lower": low, "ci_upper": high, "bootstrap_valid": valid}


def subgroup_performance(display_manifest, workers):
    manifest = json.loads(display_manifest.read_text())
    paths = [Path(name) for name in manifest["descriptive_sources"] if Path(name).name == COHORT_SOURCES[0]]
    path, = paths
    if file_sha256(path) != manifest["descriptive_sources"][str(path)]:
        raise ValueError(f"Demographics changed since the verified manuscript export: {path}")
    predictions = {(scope, outcome): _outcome_predictions(manifest["sources"][scope], outcome)
                   for scope, outcomes in OUTCOMES.items() for outcome in outcomes}
    return _summarize(predictions, _demographics(path), workers)


def manuscript_subgroup_performance(studies, demographics_path):
    """Reuse the predictions already verified by the manuscript exporter."""
    predictions = {
        (scope, outcome): {(family, feature): studies[scope]["predictions"][family, outcome, "non_windowed", feature]
                           for family in FAMILIES for feature in FEATURES}
        for scope, outcomes in OUTCOMES.items() for outcome in outcomes
    }
    return _summarize(predictions, _demographics(demographics_path), min(4, available_cpu_count()))


def _summarize(predictions, demographics, workers):
    jobs = []
    for (scope, outcome), selected in predictions.items():
        cases, risks = _subgroup_inputs(selected, demographics)
        jobs.extend((scope, outcome, cases, risks, variable, group)
                    for variable, groups in GROUPS.items() for group in groups)
    with threadpool_limits(limits=1, user_api="blas"), ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return pd.DataFrame(row for subset in pool.map(lambda job: _group(*job), jobs) for row in subset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("display_manifest", type=Path, help="The completed manuscript export's display_manifest.json")
    parser.add_argument("output", type=Path, help="Aggregate exploratory subgroup CSV")
    parser.add_argument("--workers", type=int, default=min(4, available_cpu_count()))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    table = subgroup_performance(args.display_manifest, min(args.workers, available_cpu_count()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(args.output)


if __name__ == "__main__":
    main()
