"""Read and validate the frozen whole-operation EEG reference study."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path

from data_preparation.artifact_metadata import file_sha256, metadata_path_for
from data_preparation.cohort_scopes import SCOPE_OUTCOMES

REFERENCE_REVISION = "04c643482531a0f24d097a4f16ceb99b2be86393"
SUPPORTED_SCOPES = ("main_shared", "icu_waveform_sensitivity")
FAMILIES = ("logistic_regression", "xgboost", "ebm")
BASELINES = ("preop_only", "preop_and_all_five")
NUMERIC_ARMS = ("preop_and_monitor_numerics", "preop_and_monitor_numerics_and_all_five")
REPORT_SETTINGS = {"bootstrap_replicates": 5000, "bootstrap_seed": 0, "bootstrap_stratified": False}
VALIDATION_SETTINGS = {"outer_folds": 5, "inner_folds": 3, "calibration_folds": 5, "repeats": 1}
POLICY_FIELDS = (
    *VALIDATION_SETTINGS, "base_random_state", "n_trials", "threads_per_model",
    "thread_environment", "preserve_nan", "preprocessing_protocol", "numeric_missing_policy",
    "numeric_scaling", "class_weighting", "compute_profile", "environment",
    "validation_protocol_version", "checkpoint_bundle_protocol_version", "cv_split_strategy",
)


def read_json(path: Path) -> dict:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def require_hash(path: Path, expected: str) -> str:
    actual = file_sha256(path)
    if actual != expected:
        raise ValueError(f"Checksum mismatch for {path}")
    return actual


def results_path(cohort_scope: str) -> Path:
    return Path("results/catch22/experiments") / cohort_scope / "nested_cv"


def model_dir(results: Path, outcome: str, family: str, arm: str) -> Path:
    return results / "models" / family / outcome / "non_windowed" / arm


@dataclass(frozen=True)
class ReferenceStudy:
    root: Path
    matrix: Path
    roster: Path
    membership: dict
    plans: dict
    cache_hashes: dict
    hashes: dict
    caseids: tuple[int, ...]
    cohort_scope: str = "main_shared"

    @property
    def outcomes(self) -> tuple[str, ...]:
        return SCOPE_OUTCOMES[self.cohort_scope]


def load_reference(
    root: Path, raw_dir: Path, inventory: Path, *, cohort_scope: str = "main_shared",
) -> ReferenceStudy:
    """Validate immutable preparation artifacts independently of run progress."""
    from data_preparation.cohort_scopes import select_cohort, selected_case_hash
    from data_preparation.eeg_study import TRACK_CATALOG_NAME, eeg_scope_identities
    from data_preparation.vitaldb_native import verified_release
    from model_creation.utils import get_eeg_feature_sets
    import pandas as pd

    if cohort_scope not in SUPPORTED_SCOPES:
        raise ValueError(f"Unsupported monitor-numeric cohort scope: {cohort_scope}")
    scope_id = eeg_scope_identities(sampling="harmonized-v1", amplitude=True)[cohort_scope]
    control = root / "control"
    processed = root / "data/processed"
    matrix = processed / "aki_features_master_wide.csv"
    sidecar = metadata_path_for(matrix)
    roster = processed / "cohort_rosters.json"
    preflight_path = control / "eeg_split_preflight.json"
    confirmation_path = control / "eeg_amplitude_cohort_confirmation.json"
    preflight, confirmation, meta = map(read_json, (preflight_path, confirmation_path, sidecar))
    extraction = meta["extraction_fingerprint"]
    plan = preflight["split_plan"]
    scope = confirmation["scopes"][cohort_scope]
    if (preflight["status"] != "validated" or plan["status"] != "validated"
            or confirmation["status"] != "confirmed"
            or preflight["study_identity"]["code_revision"] != REFERENCE_REVISION
            or meta["cohort_scopes"][cohort_scope]["cohort_manifest_identity"] != scope_id
            or meta["branch"] != "non_windowed"
            or extraction["sampling_protocol"] != "harmonized-v1"
            or extraction["eeg_protocol"]["protocol"] != "eeg-qc-amplitude-v1"
            or any(plan[key] != VALIDATION_SETTINGS[key] for key in ("outer_folds", "inner_folds", "calibration_folds"))):
        raise ValueError("Incompatible native amplitude-harmonized EEG reference")
    for package, required in {**preflight["study_identity"]["environment"], "pycatch22": "1.0.2",
                              "vitaldb": "1.7.2"}.items():
        if version(package) != required:
            raise ValueError(f"Reference requires {package}=={required}, found {version(package)}")
    hashes = {
        "cohort_confirmation": file_sha256(confirmation_path),
        "split_preflight": require_hash(preflight_path, confirmation["split_preflight_sha256"]),
        "reference_matrix": require_hash(matrix, preflight["dataset_sha256"]["non_windowed"]),
        "reference_sidecar": require_hash(sidecar, preflight["input_provenance_sha256"]["non_windowed"]),
        "reference_roster": file_sha256(roster),
    }
    source_files = {
        "clinical_data_sha256": raw_dir / "clinical_data.csv",
        "lab_data_sha256": raw_dir / "lab_data.csv",
        "vitaldb_track_catalog_sha256": processed / TRACK_CATALOG_NAME,
        "vitaldb_waveform_release_sha256": raw_dir / "SHA256SUMS.txt",
        "vitaldb_inventory_sha256": inventory,
    }
    for key, path in source_files.items():
        hashes[key] = require_hash(path, meta["source_hashes"][key])
    _, release_files = verified_release(raw_dir)
    hashes["vitaldb_release_track_dictionary_sha256"] = release_files["track_names.csv"]
    matrix_data = pd.read_csv(matrix, low_memory=False)
    selected = select_cohort(matrix_data, cohort_scope)
    roster_data = read_json(roster)[cohort_scope]["intersection"]
    caseids = tuple(roster_data["caseids"])
    if (set(caseids) != set(selected["caseid"]) or len(caseids) != len(selected)
            or (len(selected), selected["subjectid"].nunique()) != (scope["operations"], scope["patients"])
            or selected_case_hash(selected) != scope["selected_case_hash"]
            or roster_data["selected_case_hash"] != scope["selected_case_hash"]):
        raise ValueError(f"The reference matrix differs from the confirmed operation roster for {cohort_scope}")
    membership = preflight["feature_membership"]["non_windowed"]
    if membership != get_eeg_feature_sets(matrix_data, branch="non_windowed"):
        raise ValueError("Frozen reference feature membership differs from the reference matrix")
    cache_hashes = preflight["split_cache_sha256"]
    if not cache_hashes:
        raise ValueError("Frozen reference split cache inventory is empty")
    for name, expected in cache_hashes.items():
        if Path(name).name != name:
            raise ValueError("Unexpected split cache path in the reference preflight")
        require_hash(control / "split_cache" / name, expected)
    plans = {outcome: plan["scope_outcome_plans"][f"{cohort_scope}/{outcome}"]
             for outcome in SCOPE_OUTCOMES[cohort_scope]}
    return ReferenceStudy(root, matrix, roster, membership, plans, cache_hashes, hashes, caseids, cohort_scope)


def validate_reference_fits(reference: ReferenceStudy, *, require_validated: bool = False) -> tuple[dict, dict]:
    """Verify the selected scope's frozen reference fits against their original cards."""
    from data_preparation.eeg_study import eeg_scope_identities
    from model_creation.run_inventory import verify_completed_configuration
    import pandas as pd

    cohort_scope = reference.cohort_scope
    scope_id = eeg_scope_identities(sampling="harmonized-v1", amplitude=True)[cohort_scope]
    results = reference.root / results_path(cohort_scope)
    manifest_path = results / "run_manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if require_validated and (manifest["status"] != "validated" or manifest.get("failures")):
        raise ValueError(f"Definitive comparisons require the validated EEG manifest for {cohort_scope}")
    if (manifest["manifest_cohort_id"] != scope_id
            or manifest["cohort_scope"] != cohort_scope or manifest["diagnostic"]
            or manifest["validation_scheme"] != "nested_cv"
            or manifest["study_identity"]["code_revision"] != REFERENCE_REVISION
            or manifest["eeg_split_preflight_sha256"] != reference.hashes["split_preflight"]
            or manifest["reporting"] != REPORT_SETTINGS
            or any(manifest[key] != count for key, count in VALIDATION_SETTINGS.items())):
        raise ValueError("The reference run manifest disagrees with the frozen study protocol")
    cards = {}
    for card in manifest["configurations"]:
        if card["branch"] == "non_windowed" and card["feature_set"] in BASELINES:
            key = (card["outcome"], card["model_type"], card["feature_set"])
            if key in cards:
                raise ValueError(f"Duplicate reference configuration {key}")
            cards[key] = card
    matrix = pd.read_csv(reference.matrix, low_memory=False)
    records = {}
    for outcome, family, arm in product(reference.outcomes, FAMILIES, BASELINES):
        key = (outcome, family, arm)
        card = cards.get(key, {})
        saved = card.get("completed_reference")
        if not saved or card["status"] not in {"completed", "resumed"}:
            raise ValueError(f"Required reference fit has no completion attestation: {key}")
        fp = saved["validation_fingerprint"]
        expected = {
            "outcome": outcome, "model_type": family, "feature_set": arm, "branch": "non_windowed",
            "cohort_scope": cohort_scope, "code_revision": REFERENCE_REVISION, "n_trials": 50,
            "diagnostic": False, "base_random_state": 42, "preserve_nan": True,
            "dataset_hash": reference.hashes["reference_matrix"],
            "eeg_input_provenance_sha256": reference.hashes["reference_sidecar"],
            "fold_assignment_hash": reference.plans[outcome]["fold_assignment_hash"],
            **VALIDATION_SETTINGS,
        }
        if any(fp.get(field) != value for field, value in expected.items()):
            raise ValueError(f"Unexpected reference validation fingerprint: {key}")
        record = verify_completed_configuration(model_dir(results, *key), expected_fingerprint=fp,
                                                dataset_path=reference.matrix, dataset=matrix)
        if record != saved:
            raise ValueError(f"Reference attestation differs from the verified artifacts: {key}")
        records[key] = record
    for outcome, family in product(reference.outcomes, FAMILIES):
        a, b = (records[(outcome, family, arm)]["validation_fingerprint"] for arm in BASELINES)
        if any(a[field] != b[field] for field in POLICY_FIELDS):
            raise ValueError(f"Reference training policy differs between arms: {outcome}/{family}")
    if require_validated:
        require_hash(manifest_path, manifest_sha256)
    return records, {"path": str(manifest_path), "sha256": manifest_sha256, "status": manifest["status"]}
