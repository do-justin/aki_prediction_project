"""Read sealed clinical score results for the EEG manuscript displays."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from data_preparation.artifact_metadata import file_sha256
from data_preparation.cohort_scopes import selected_case_hash
from results_recreation.clinical_comparator_evaluation import OUTCOME_COMPARATORS, _point_rank_metrics, _score_inputs
from results_recreation.metrics_summary import _evaluation_hash


@dataclass(frozen=True)
class ClinicalScoreDisplays:
    metrics: pd.DataFrame
    asa_curves: dict[str, pd.DataFrame]
    supplement: Path
    source: dict
    benchmark_tables: dict[str, tuple[pd.DataFrame, ...]]


def _verified_file(root: Path, name: str, digest: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root) or file_sha256(path) != digest:
        raise ValueError(f"Clinical score artifact disagrees with the evaluation manifest: {name}")
    return path


def _asa_curve_rows(matched, outcome, risk, truth, row, score_sha):
    metadata = {
        "cohort_scope": "main_shared", "outcome": outcome, "branch": "non_windowed",
        "model_type": "clinical_score", "feature_set": "asa", "operations": len(matched),
        "patients": matched.subjectid.nunique(), "scores_sha256": score_sha,
        "matched_case_hash": row.matched_case_hash, "evaluation_case_hash": row.evaluation_case_hash,
    }
    fpr, tpr, thresholds = roc_curve(truth, risk)
    precision, recall, pr_thresholds = precision_recall_curve(truth, risk)
    return {
        "roc": pd.DataFrame({**metadata, "x": fpr, "y": tpr, "threshold": thresholds, "score": row.auroc}),
        "pr": pd.DataFrame({
            **metadata, "x": recall[::-1], "y": precision[::-1],
            "threshold": np.r_[pr_thresholds, np.nan][::-1], "score": row.ap, "prevalence": row.prevalence,
        }),
    }


def _validate_study(evaluation, scope, study, *, verify_inventory=False):
    evaluated = evaluation["scopes"][scope]
    roster = study["manifest"]["branch_rosters"]["non_windowed"]
    expected = {"run_manifest_sha256": file_sha256(study["manifest_path"]),
                "selected_case_hash": roster["selected_case_hash"]}
    if verify_inventory:
        expected["comparison_inventory_sha256"] = file_sha256(study["tables"] / "comparison_inventory.json")
    if evaluated.get("status") != "evaluated" or any(
        evaluated["source"].get(key) != value for key, value in expected.items()
    ):
        raise ValueError(f"Clinical scores require the evaluated cohort of the selected EEG study: {scope}")


def load_clinical_scores(root: Path, shared: dict, *, broader_icu: dict | None = None) -> ClinicalScoreDisplays:
    """Load the sealed benchmark data once for the requested manuscript displays."""
    root = root.resolve()
    manifest_path = root / "evaluation_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    evaluation = json.loads(manifest_bytes)
    _validate_study(evaluation, "main_shared", shared, verify_inventory=broader_icu is not None)
    if broader_icu is not None:
        _validate_study(evaluation, "icu_waveform_sensitivity", broader_icu, verify_inventory=True)

    hashes = evaluation["artifacts"]
    csv_path = _verified_file(root, "metrics.csv", hashes["metrics.csv"])
    suffix = "clinical_comparator_supplement.docx"
    supplement = _verified_file(root, suffix, hashes[suffix])
    score_sha = evaluation["scores_sha256"]
    score_path = _verified_file(root, "scores.csv", score_sha)
    all_metrics = pd.read_csv(csv_path, float_precision="round_trip")
    metrics = all_metrics.loc[
        all_metrics.cohort_scope.eq("main_shared") & all_metrics.model_type.eq("clinical_score")
        & all_metrics.branch.eq("non_windowed")
    ].set_index(["outcome", "comparator"], verify_integrity=True)
    expected = {(outcome, score) for outcome, scores in OUTCOME_COMPARATORS.items() for score in scores}
    if set(metrics.index) != expected:
        raise ValueError("Incomplete shared-cohort clinical score metrics")

    score_rows = pd.read_csv(
        score_path,
        usecols=["caseid", "subjectid", "comparator", "status", "score", "risk_score", "positive", "in_main_shared"],
        float_precision="round_trip",
    )
    score_rows = score_rows.loc[score_rows.in_main_shared]
    curve_rows = {}
    for outcome, comparators in OUTCOME_COMPARATORS.items():
        reference = shared["predictions"]["ebm", outcome, "non_windowed", "preop_only"].df
        metrics.loc[outcome, "n_source_operations"] = len(reference)
        for comparator in comparators:
            row = metrics.loc[outcome, comparator]
            scores = score_rows.loc[score_rows.comparator.eq(comparator)].drop(columns="comparator")
            if len(scores) != len(reference):
                raise ValueError(f"Clinical score roster size differs for {outcome}/{comparator}")
            matched = reference.merge(scores, on=["caseid", "subjectid"], validate="one_to_one")
            if len(matched) != len(reference):
                raise ValueError(f"Clinical score operations or patients differ for {outcome}/{comparator}")
            matched = matched.loc[matched.status.eq("available")].sort_values("caseid")
            truth = matched.y_true.to_numpy(dtype=int)
            if (
                len(matched) != row.n_operations or truth.sum() != row.n_events
                or selected_case_hash(matched) != row.matched_case_hash
                or _evaluation_hash(matched) != row.evaluation_case_hash
            ):
                raise ValueError(f"Clinical score denominators or labeled rows differ for {outcome}/{comparator}")
            risk, *_ = _score_inputs(matched, comparator, outcome)
            if any(not np.isclose(value, row[metric], rtol=0, atol=1e-12)
                   for metric, value in _point_rank_metrics(truth, risk).items()):
                raise ValueError(f"Clinical score estimates differ for {outcome}/{comparator}")
            if comparator == "asa":
                if len(matched) != len(reference):
                    raise ValueError("Main-figure ASA requires the full shared analysis cohort")
                curve_rows[outcome] = _asa_curve_rows(matched, outcome, risk, truth, row, score_sha)

    return ClinicalScoreDisplays(
        metrics.reset_index(), {kind: pd.concat([rows[kind] for rows in curve_rows.values()], ignore_index=True)
                                for kind in ("roc", "pr")}, supplement,
        {"evaluation_manifest": str(manifest_path), "evaluation_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
         "metrics_sha256": hashes["metrics.csv"], "scores_sha256": score_sha, "supplement_sha256": hashes[suffix]},
        _load_benchmark_tables(root, hashes, all_metrics) if broader_icu is not None else {},
    )


def _load_benchmark_tables(root, hashes, all_metrics):
    results = {}
    for analysis, prefix in (("clinical_matched", ""), ("sas_recorded_ebl", "sas_recorded_ebl_")):
        names = tuple(prefix + suffix for suffix in ("metrics.csv", "paired_comparisons.csv", "matched_coverage.csv"))
        if prefix and not any(name in hashes for name in names):
            continue
        results[analysis] = tuple(all_metrics if name == "metrics.csv" else
                                  pd.read_csv(_verified_file(root, name, hashes[name]), float_precision="round_trip")
                                  for name in names)
    return results
