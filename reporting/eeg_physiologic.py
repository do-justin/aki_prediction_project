"""Read the completed monitor-numeric studies for the EEG manuscript."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation.artifact_metadata import file_sha256
from data_preparation.cohort_scopes import SCOPE_OUTCOMES, selected_case_hash
from experimental.monitor_numeric.reference import (
    BASELINES, FAMILIES, NUMERIC_ARMS, REPORT_SETTINGS, read_json, require_hash, results_path,
)
from experimental.monitor_numeric.report import (
    ARMS, CONTRASTS, PRIMARY_CONTRAST, _load_matched_sets, _reconcile_reference,
)
from results_recreation.metrics_summary import compute_point_metrics


RUN_REVISIONS = {
    "main_shared": "d983b36500c4903ef78f6cc1adb34f73de31ef1f",
    "icu_waveform_sensitivity": "043781ce042910ce4692adf11aa3213193137c31",
}
KEYS = ("outcome", "model_type", "feature_set")
BRANCH = "non_windowed"


@dataclass(frozen=True)
class PhysiologicResults:
    metrics: pd.DataFrame
    paired: pd.DataFrame
    sources: dict

    @property
    def primary_ap(self) -> pd.DataFrame:
        return self.paired.loc[
            self.paired["contrast"].eq(PRIMARY_CONTRAST) & self.paired["metric"].eq("auprc")
        ]


def _exact_rows(frame, keys, expected, scope):
    actual = list(frame[list(keys)].itertuples(index=False, name=None))
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Unexpected monitor-numeric rows for {scope} by {', '.join(keys)}")
    if not frame["diagnostic"].eq(False).all():
        raise ValueError(f"Diagnostic monitor-numeric rows supplied for {scope}")
    if "cohort_scope" in frame and not frame["cohort_scope"].eq(scope).all():
        raise ValueError(f"Monitor-numeric rows belong to another scope: {scope}")


def _load_scope(root, scope, study):
    root = root.resolve(strict=True)
    results = results_path(scope)
    report = root / "results/catch22/paper" / scope / "nested_cv/monitor_numeric"
    paths = {name: report / name for name in ("report_manifest.json", "model_metrics.csv", "paired_contrasts.csv")}
    paths.update({name: root / "control" / name for name in ("execution_identity.json", "fit_inventory.json")})
    if any(not path.resolve(strict=True).is_relative_to(root) for path in paths.values()):
        raise ValueError(f"Monitor-numeric artifacts must reside in their study root: {root}")
    manifest = read_json(paths["report_manifest.json"])
    execution = read_json(paths["execution_identity.json"])
    inventory = read_json(paths["fit_inventory.json"])
    boot = manifest["bootstrap"]
    if (
        manifest["status"] != "validated" or manifest["diagnostic"] is not False
        or manifest.get("cohort_scope", "main_shared") != scope or inventory["diagnostic"] is not False
        or execution["code_revision"] != RUN_REVISIONS[scope]
        or (boot["replicates"], boot["seed"], boot["stratified"], boot["cluster"])
        != (REPORT_SETTINGS["bootstrap_replicates"], REPORT_SETTINGS["bootstrap_seed"], False, "subjectid")
        or set(boot["draw_sha256"]) != set(SCOPE_OUTCOMES[scope])
    ):
        raise ValueError(f"Expected the definitive monitor-numeric report for {scope}")
    ref = execution["reference_run_manifest"]
    if ref["status"] != "validated" or Path(ref["path"]).resolve() != study["manifest_path"].resolve():
        raise ValueError(f"Monitor-numeric fits use a different EEG reference for {scope}")
    require_hash(study["manifest_path"], ref["sha256"])
    ref_summary = manifest["reference_summary"]
    summary_path = study["tables"] / "metrics_summary.csv"
    if Path(ref_summary["path"]).resolve() != summary_path.resolve():
        raise ValueError(f"Monitor-numeric report uses a different EEG metric summary for {scope}")
    require_hash(summary_path, ref_summary["sha256"])

    source_hashes = {str(path): file_sha256(path) for path in paths.values()}
    for name in ("model_metrics.csv", "paired_contrasts.csv"):
        if source_hashes[str(paths[name])] != manifest["artifact_sha256"][name]:
            raise ValueError(f"Monitor-numeric report checksum mismatch: {paths[name]}")

    outcomes = SCOPE_OUTCOMES[scope]
    expected_keys = set(product(outcomes, FAMILIES, ARMS))
    prediction_paths, prediction_hashes = {}, {}
    for name, arms in (("new_fits", NUMERIC_ARMS), ("reference_fits", BASELINES)):
        entries = inventory[name]
        if len(entries) != len(outcomes) * len(FAMILIES) * len(arms):
            raise ValueError(f"Incomplete monitor-numeric fit inventory for {scope}/{name}")
        for record in entries:
            fingerprint = record["validation_fingerprint"]
            key = tuple(fingerprint[field] for field in KEYS)
            outcome, family, arm = key
            if (key not in expected_keys or key in prediction_paths or arm not in arms
                    or record["status"] != "verified_completed" or fingerprint["cohort_scope"] != scope
                    or fingerprint["branch"] != BRANCH or fingerprint["diagnostic"] is not False
                    or fingerprint["validation_scheme"] != "nested_cv" or record["fold_count"] != 5):
                raise ValueError(f"Invalid monitor-numeric fit inventory for {scope}/{key}")
            path = Path(record["prediction_path"]).resolve(strict=True)
            if name == "reference_fits":
                expected_path = study["predictions"][family, outcome, BRANCH, arm].path.resolve()
            else:
                if fingerprint["code_revision"] != RUN_REVISIONS[scope]:
                    raise ValueError(f"Monitor-numeric fit uses a different run revision for {scope}/{key}")
                expected_path = root / results / "models" / family / outcome / BRANCH / arm / "predictions/test.csv"
            digest = record["artifact_sha256"][str(path)]
            if path != expected_path or digest != manifest["prediction_sha256"][str(path)]:
                raise ValueError(f"Monitor-numeric prediction provenance mismatch for {scope}/{key}")
            prediction_paths[key] = path
            prediction_hashes[str(path)] = require_hash(path, digest)
    if prediction_hashes != manifest["prediction_sha256"]:
        raise ValueError(f"Monitor-numeric prediction manifest differs from the fit inventory for {scope}")

    anchors = {outcome: study["predictions"]["logistic_regression", outcome, BRANCH, "preop_only"].df
               for outcome in outcomes}
    predictions, rosters = _load_matched_sets(
        prediction_paths, diagnostic=False, expected_predictions=anchors, cohort_scope=scope,
    )
    expected_roster = study["manifest"]["branch_rosters"][BRANCH]["selected_case_hash"]
    if any(selected_case_hash(roster) != expected_roster for roster in rosters.values()):
        raise ValueError(f"Monitor-numeric predictions differ from the frozen EEG roster for {scope}")
    metrics = pd.read_csv(paths["model_metrics.csv"])
    _exact_rows(metrics, KEYS, expected_keys, scope)
    indexed = metrics.set_index(list(KEYS), verify_integrity=True)
    for key, prediction in predictions.items():
        row = indexed.loc[key]
        points = compute_point_metrics(prediction)
        if (row["n_patients"] != prediction.df["subjectid"].nunique()
                or any(not np.isclose(row[metric], value, rtol=0, atol=1e-12, equal_nan=True)
                       for metric, value in points.items())):
            raise ValueError(f"Monitor-numeric metrics disagree with saved predictions for {scope}/{key}")
    _reconcile_reference(metrics, study["metrics"], boot["draw_sha256"], cohort_scope=scope)

    paired = pd.read_csv(paths["paired_contrasts.csv"])
    expected_pairs = {(outcome, family, contrast, candidate, baseline, metric)
                      for outcome, family in product(outcomes, FAMILIES)
                      for contrast, (candidate, baseline) in CONTRASTS.items()
                      for metric in ("auprc", "auroc")}
    _exact_rows(paired, ("outcome", "model_type", "contrast", "candidate_feature_set", "reference_feature_set", "metric"),
                expected_pairs, scope)
    for row in paired.itertuples(index=False):
        candidate = indexed.loc[(row.outcome, row.model_type, row.candidate_feature_set)]
        baseline = indexed.loc[(row.outcome, row.model_type, row.reference_feature_set)]
        if (not np.isclose(candidate[row.metric] - baseline[row.metric], row.difference, rtol=0, atol=1e-12)
                or not np.isfinite([row.lower, row.upper]).all() or row.lower > row.upper
                or not 2 <= row.bootstrap_valid <= boot["replicates"]):
            raise ValueError(f"Invalid paired monitor-numeric estimate for {scope}/{row.outcome}/{row.contrast}")

    return (
        metrics.assign(cohort_scope=scope, branch=BRANCH, validation_scheme="nested_cv",
                       bootstrap_replicates=boot["replicates"]),
        paired.assign(cohort_scope=scope, branch=BRANCH, bootstrap_replicates=boot["replicates"],
                      bootstrap_seed=boot["seed"]),
        {"code_revision": execution["code_revision"], "files_sha256": source_hashes,
         "prediction_sha256": prediction_hashes, "bootstrap_draw_sha256": boot["draw_sha256"],
         "reference_run_manifest": ref, "reference_summary": ref_summary},
    )


def load_physiologic_results(main_root: Path, broader_icu_root: Path, studies) -> PhysiologicResults:
    """Verify both original reports and every paired operation against the manuscript EEG inputs."""
    if main_root.resolve() == broader_icu_root.resolve():
        raise ValueError("The shared and broader ICU monitor-numeric studies require separate roots")
    metrics, paired, sources = [], [], {}
    for scope, root in zip(RUN_REVISIONS, (main_root, broader_icu_root), strict=True):
        points, contrasts, sources[scope] = _load_scope(root, scope, studies[scope])
        metrics.append(points)
        paired.append(contrasts)
    return PhysiologicResults(pd.concat(metrics, ignore_index=True), pd.concat(paired, ignore_index=True), sources)
