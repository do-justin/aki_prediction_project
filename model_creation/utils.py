import os
import pandas as pd
import numpy as np
from pathlib import Path
import logging
from functools import lru_cache
from typing import Tuple, List, Dict, Optional
from sklearn.model_selection import StratifiedGroupKFold

from artifact_paths import get_paper_dir, get_processed_dir, get_results_dir
from data_preparation.artifact_metadata import (
    STEP_05_MERGED_ARTIFACT,
    ArtifactCompatibilityError,
    read_versioned_csv,
)
from data_preparation.eeg_study import EEG_SCOPE_IDENTITIES as EEG_SCOPE_IDS, EEG_WAVEFORM, eeg_profile
from data_preparation.outcome_registry import (
    ALL_ELIGIBILITY_COLUMNS,
    ALL_OUTCOME_COLUMNS,
    ALL_SPLIT_COLUMNS,
    LEGACY_SPLIT_ALIAS,
    TRAINABLE_OUTCOME_SPECS,
    get_trainable_outcome_spec,
)
from model_creation.preprocessing import CONTINUOUS_PREOP_COLUMNS, RAW_CATEGORICAL_PREOP_COLUMNS

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Constants
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = get_processed_dir(PROJECT_ROOT)

# Results layout (defaults to the reorganized Catch22 tree)
RESULTS_ROOT = get_results_dir(PROJECT_ROOT)
PAPER_ROOT = get_paper_dir(PROJECT_ROOT)
XAI_ROOT = Path(os.getenv("XAI_DIR", RESULTS_ROOT.parent / "xai"))

# Backwards-compatible alias used throughout the codebase for experiment outputs
RESULTS_DIR = RESULTS_ROOT

# Input Files
FULL_FEATURES_FILE = DATA_DIR / 'aki_features_master_wide.csv'
WINDOWED_FEATURES_FILE = DATA_DIR / 'aki_features_master_wide_windowed.csv'

# Outcomes
OUTCOMES = {spec.name: spec.target_col for spec in TRAINABLE_OUTCOME_SPECS}

# Waveform Prefixes
WAVEFORM_PREFIXES = {
    'pleth': 'SNUADC_PLETH',
    'ecg': 'SNUADC_ECG_II',
    'co2': 'Primus_CO2',
    'awp': 'Primus_AWP'
}

EEG_PREFIX = EEG_WAVEFORM.replace("/", "_")
EEG_WAVEFORM_PREFIXES = {**WAVEFORM_PREFIXES, "eeg": EEG_PREFIX}
_EEG_ORIGINAL_GROUPS = tuple(WAVEFORM_PREFIXES)
_EEG_ALL_GROUPS = tuple(EEG_WAVEFORM_PREFIXES)
EEG_FEATURE_MEMBERSHIP = {
    "preop_only": ("preop",),
    **{f"{name}_only": (name,) for name in _EEG_ALL_GROUPS},
    "original_four_waveforms": _EEG_ORIGINAL_GROUPS,
    "all_five_waveforms": _EEG_ALL_GROUPS,
    **{f"preop_and_{name}": ("preop", name) for name in _EEG_ALL_GROUPS},
    "preop_and_all_five": ("preop", *_EEG_ALL_GROUPS),
    **{f"preop_and_five_minus_{name}": ("preop", *(g for g in _EEG_ALL_GROUPS if g != name))
       for name in _EEG_ORIGINAL_GROUPS},
    "preop_and_original_four": ("preop", *_EEG_ORIGINAL_GROUPS),
    **{f"preop_and_four_minus_{name}": ("preop", *(g for g in _EEG_ORIGINAL_GROUPS if g != name))
       for name in _EEG_ORIGINAL_GROUPS},
}
EEG_FEATURE_SETS = tuple(EEG_FEATURE_MEMBERSHIP)
EEG_CORE_FEATURE_SETS = (
    "preop_only", "original_four_waveforms", "all_five_waveforms",
    "preop_and_original_four", "preop_and_all_five",
)
APPROVED_PREOP_COLUMNS = frozenset(CONTINUOUS_PREOP_COLUMNS) | frozenset(RAW_CATEGORICAL_PREOP_COLUMNS) | {"inpatient_preop"}

# Continuous preoperative columns.
CONTINUOUS_PREOP_COLS = [
    'age', 'bmi', 'preop_hb', 'preop_plt', 'preop_pt', 'preop_aptt', 'preop_na',
    'preop_k', 'preop_gluc', 'preop_alb', 'preop_ast', 'preop_alt',
    'preop_bun', 'preop_cr', 'preop_hco3'
]

PATIENT_GROUP_COLUMNS = ("subjectid", "subject_id")
MERGED_REQUIRED_COLUMNS = [
    "caseid",
    "subjectid",
    *ALL_OUTCOME_COLUMNS,
    *ALL_ELIGIBILITY_COLUMNS,
    *ALL_SPLIT_COLUMNS,
]


def prepare_working_dataset_for_outcome(
    df: pd.DataFrame,
    outcome_name: str,
    *,
    require_holdout_split: bool = False,
    cohort_scope: Optional[str] = None,
) -> Tuple[pd.DataFrame, object]:
    spec = get_trainable_outcome_spec(outcome_name)
    if spec.target_col not in df.columns:
        raise ValueError(f"Target column {spec.target_col} not found in dataframe.")

    if cohort_scope is not None:
        from data_preparation.cohort_scopes import select_cohort
        working_df = select_cohort(df, cohort_scope, outcome=outcome_name)
    else:
        working_df = df.copy()

    if spec.eligibility_col not in working_df.columns:
        raise ValueError(
            f"Eligibility column {spec.eligibility_col} not found in dataframe for outcome '{outcome_name}'."
        )

    working_df = working_df[working_df[spec.eligibility_col] == 1].copy()
    working_df = working_df.dropna(subset=[spec.target_col]).copy()

    if spec.split_col and spec.split_col in working_df.columns:
        working_df[LEGACY_SPLIT_ALIAS] = working_df[spec.split_col]
    elif LEGACY_SPLIT_ALIAS in working_df.columns:
        working_df = working_df.drop(columns=[LEGACY_SPLIT_ALIAS])

    if require_holdout_split:
        working_df = require_persisted_holdout_split(
            working_df,
            spec=spec,
            outcome_name=outcome_name,
            source_metadata=df.attrs.get("artifact_metadata"),
        )

    return working_df, spec

def load_data(branch: str) -> pd.DataFrame:
    """
    Loads the dataset based on the branch (windowed or non-windowed).
    """
    if branch == 'non_windowed':
        file_path = FULL_FEATURES_FILE
    elif branch == 'windowed':
        file_path = WINDOWED_FEATURES_FILE
    else:
        raise ValueError(f"Invalid branch: {branch}. Must be 'windowed' or 'non_windowed'.")

    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")

    logger.info(f"Loading data from {file_path}...")
    df, metadata = read_versioned_csv(
        file_path,
        artifact_role=STEP_05_MERGED_ARTIFACT,
        required_columns=MERGED_REQUIRED_COLUMNS,
    )

    df.attrs["artifact_metadata"] = metadata
    if eeg_profile():
        if metadata.get("study_profile") != "eeg":
            raise ArtifactCompatibilityError(f"EEG study requires an EEG-profile merged artifact: {file_path}")
        if os.getenv("AKI_MONITOR_NUMERIC") == "1":
            from data_preparation.artifact_metadata import file_sha256
            from experimental.monitor_numeric.extraction import NUMERIC_COLUMNS, PROTOCOL

            supplement = metadata.get("monitor_numeric", {})
            if (supplement.get("protocol") != PROTOCOL
                    or supplement.get("columns") != list(NUMERIC_COLUMNS)
                    or metadata.get("data_sha256") != file_sha256(file_path)):
                raise ArtifactCompatibilityError(f"Invalid monitor-numeric matrix provenance: {file_path}")
            get_feature_sets(df, branch=branch)
        else:
            get_eeg_feature_sets(df, branch=branch)
    else:
        unexpected = sorted(set(get_feature_sets(df)["preop_only"]) - APPROVED_PREOP_COLUMNS)
        if unexpected:
            raise ArtifactCompatibilityError(
                f"Unapproved preoperative predictor columns in {file_path}: {unexpected}. "
                "Register their clinical timing and predictor role before model development."
            )
    logger.info(f"Data loaded. Shape: {df.shape}")
    return df

@lru_cache(maxsize=1)
def catch24_descriptor_names() -> tuple[str, ...]:
    """Read descriptor names from the same pinned library used by extraction."""
    from data_preparation.catch24 import descriptor_names

    return descriptor_names()


def get_eeg_feature_sets(df: pd.DataFrame, *, branch: str | None = None) -> dict[str, list[str]]:
    preop = [column for column in df.columns if column in APPROVED_PREOP_COLUMNS]
    if not preop:
        raise ValueError("The EEG modeling matrix has no approved preoperative predictors.")
    full = set(catch24_descriptor_names())
    windowed = {f"{name}_{reducer}" for name in full for reducer in ("mean", "std", "min", "max")}
    allowed = {"non_windowed": (full,), "windowed": (windowed,), None: (full, windowed)}[branch]
    observed = {}
    for group, prefix in EEG_WAVEFORM_PREFIXES.items():
        observed[group] = [column for column in df.columns if column.startswith(f"{prefix}_")]
    if df.columns.has_duplicates or not any(
        all({column.removeprefix(f"{EEG_WAVEFORM_PREFIXES[group]}_") for column in columns} == suffixes
            for group, columns in observed.items())
        for suffixes in allowed
    ):
        raise ValueError(
            f"Invalid EEG Catch24 column schema for {branch or 'the modeling matrix'}. "
            "Every waveform must contain the exact descriptor columns for the same branch."
        )
    columns_by_group = {"preop": preop, **observed}
    return {feature: [column for group in groups for column in columns_by_group[group]]
            for feature, groups in EEG_FEATURE_MEMBERSHIP.items()}


def get_feature_sets(df: pd.DataFrame, *, branch: str | None = None) -> Dict[str, List[str]]:
    """
    Returns a dictionary of available feature sets based on columns in the dataframe.
    """
    if eeg_profile():
        feature_sets = get_eeg_feature_sets(df, branch=branch)
        if os.getenv("AKI_MONITOR_NUMERIC") == "1":
            from experimental.monitor_numeric.extraction import NUMERIC_COLUMNS

            numeric = list(NUMERIC_COLUMNS)
            if (branch == "windowed"
                    or [column for column in df if column.startswith("num_")] != numeric
                    or not all(pd.api.types.is_numeric_dtype(df[column]) for column in numeric)):
                raise ValueError("Monitor-numeric models require the registered whole-operation numeric columns.")
            return {
                **feature_sets,
                "preop_and_monitor_numerics": feature_sets["preop_only"] + numeric,
                "preop_and_monitor_numerics_and_all_five": (
                    feature_sets["preop_only"] + numeric + feature_sets["all_five_waveforms"]
                ),
            }
        return feature_sets
    all_cols = df.columns.tolist()
    feature_sets = {}

    # 1. Pre-op features alone
    # We define preop features as everything that is NOT a waveform feature, NOT an ID, and NOT an outcome.
    # Note: 'split_group' is also excluded.
    
    # Identify waveform columns
    waveform_cols = []
    for prefix in WAVEFORM_PREFIXES.values():
        waveform_cols.extend([c for c in all_cols if c.startswith(prefix)])
        
    # Identify excluded columns (IDs, outcomes, split_group)
    excluded_cols = set(['caseid', 'subjectid', 'subject_id', 'hadm_id', LEGACY_SPLIT_ALIAS])
    excluded_cols.update(ALL_OUTCOME_COLUMNS)
    excluded_cols.update(ALL_ELIGIBILITY_COLUMNS)
    excluded_cols.update(ALL_SPLIT_COLUMNS)
    # Postoperative ascertainment and identity fields must never become preop predictors.
    excluded_cols.update(c for c in all_cols if c.startswith(("aki_has_", "aki_baseline_", "cohort_", "postop_")))
    excluded_cols.update({"aki_stage", "validation_scheme", "selected_case_hash", "diagnostic"})
    
    # Preop cols = All cols - Waveform cols - Excluded cols
    preop_cols = [c for c in all_cols if c not in waveform_cols and c not in excluded_cols]
    
    feature_sets['preop_only'] = preop_cols

    # 2. Waveform A alone
    for name, prefix in WAVEFORM_PREFIXES.items():
        cols = [c for c in all_cols if c.startswith(prefix)]
        feature_sets[f'{name}_only'] = cols

    # 3. All Waveforms combined
    feature_sets['all_waveforms'] = waveform_cols

    # 4. Pre-op + All Waveforms
    feature_sets['preop_and_all_waveforms'] = preop_cols + waveform_cols

    # 5. Ventilator Only (etco2 and AWP)
    vent_cols = feature_sets['co2_only'] + feature_sets['awp_only']
    feature_sets['ventilator_only'] = vent_cols

    # 6. Monitors only (ECG & SPo2/Pleth)
    monitor_cols = feature_sets['ecg_only'] + feature_sets['pleth_only']
    feature_sets['monitors_only'] = monitor_cols

    # Ablation Models: Pre-op + [Waveform A]
    for name, prefix in WAVEFORM_PREFIXES.items():
        feature_sets[f'preop_and_{name}'] = preop_cols + feature_sets[f'{name}_only']

    # Ablation Models: Pre-op + All Waveforms minus [Waveform A]
    for name, prefix in WAVEFORM_PREFIXES.items():
        cols = [c for c in waveform_cols if not c.startswith(prefix)]
        feature_sets[f'preop_and_all_minus_{name}'] = preop_cols + cols

    return feature_sets


def get_patient_group_column(df: pd.DataFrame) -> Optional[str]:
    """Return the first available patient-group column name, if present."""
    for candidate in PATIENT_GROUP_COLUMNS:
        if candidate in df.columns:
            return candidate
    return None


def get_patient_groups(df: pd.DataFrame, indices: Optional[pd.Index] = None) -> Optional[pd.Series]:
    """Return patient-group labels aligned to ``indices`` when available."""
    group_col = get_patient_group_column(df)
    if group_col is None:
        return None

    groups = df[group_col] if indices is None else df.loc[indices, group_col]
    if groups.isna().any():
        raise ValueError(f"Patient group column '{group_col}' contains missing values.")
    return groups


def _describe_split_status(
    source_metadata: Optional[dict],
    outcome_name: str,
) -> Optional[dict]:
    if not source_metadata:
        return None

    split_status = source_metadata.get("split_status")
    if not isinstance(split_status, dict):
        return None

    outcome_status = split_status.get(outcome_name)
    return outcome_status if isinstance(outcome_status, dict) else None


def require_persisted_holdout_split(
    df: pd.DataFrame,
    *,
    spec,
    outcome_name: str,
    source_metadata: Optional[dict] = None,
) -> pd.DataFrame:
    split_col = spec.split_col
    if split_col is None:
        raise ValueError(f"Outcome '{outcome_name}' does not define a persisted holdout split.")

    status_payload = _describe_split_status(source_metadata, outcome_name)
    status = (status_payload or {}).get("status")
    reason = (status_payload or {}).get("reason")
    if status == "unsupported_in_artifact":
        raise ValueError(
            f"Outcome '{outcome_name}' is unsupported in this processed artifact for holdout use: {reason}. "
            "Rebuild Step 03 and Step 05 on a cohort with enough patient-level class support or use nested_cv."
        )
    if status == "invalid":
        raise ValueError(
            f"Outcome '{outcome_name}' has an invalid persisted holdout split in this artifact: {reason}. "
            "Rebuild Step 03 and Step 05."
        )

    if split_col not in df.columns:
        raise ValueError(
            f"Holdout validation for outcome '{outcome_name}' requires persisted split column '{split_col}'. "
            "Run Step 03 and Step 05 to rebuild processed artifacts."
        )

    split_series = df[split_col]
    invalid_values = sorted(
        set(split_series.dropna().astype(str)) - {"train", "test"}
    )
    if invalid_values:
        raise ValueError(
            f"Persisted split column '{split_col}' contains invalid values {invalid_values} for outcome '{outcome_name}'."
        )

    if split_series.isna().any():
        missing_count = int(split_series.isna().sum())
        raise ValueError(
            f"Persisted split column '{split_col}' is missing assignments for {missing_count} eligible labeled "
            f"rows in outcome '{outcome_name}'. Rebuild Step 03 and Step 05."
        )

    train_mask = split_series == "train"
    test_mask = split_series == "test"
    if not train_mask.any() or not test_mask.any():
        raise ValueError(
            f"Persisted split column '{split_col}' must contain at least one train row and one test row "
            f"for outcome '{outcome_name}'."
        )

    group_col = get_patient_group_column(df)
    if group_col is not None:
        train_groups = set(df.loc[train_mask, group_col])
        test_groups = set(df.loc[test_mask, group_col])
        overlap = sorted(train_groups & test_groups)
        if overlap:
            raise ValueError(
                f"Persisted split column '{split_col}' leaks patients across train/test via '{group_col}': {overlap[:5]}"
            )

    if df.loc[train_mask, spec.target_col].nunique() < 2 or df.loc[test_mask, spec.target_col].nunique() < 2:
        raise ValueError(
            f"Persisted split column '{split_col}' requires both classes in train and test for outcome "
            f"'{outcome_name}'. Rebuild Step 03 and Step 05 on a cohort with adequate class support."
        )


    working_df = df.copy()
    working_df[LEGACY_SPLIT_ALIAS] = split_series.astype("object")
    return working_df


def select_patient_level_holdout_positions(
    y: pd.Series,
    groups: pd.Series,
    *,
    random_state: int = 42,
    target_test_size: float = 0.2,
    max_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return patient-disjoint train/test positional indices for a grouped holdout split."""
    class_counts = y.value_counts()
    if class_counts.empty:
        raise ValueError("Cannot split an empty target vector.")

    unique_groups_per_class = [
        int(groups[y == class_value].nunique()) for class_value in sorted(y.dropna().unique())
    ]
    if not unique_groups_per_class:
        raise ValueError("Unable to derive patient-level class counts.")

    n_splits = min(
        max_splits,
        int(class_counts.min()),
        int(groups.nunique()),
        min(unique_groups_per_class),
    )
    if n_splits < 2:
        raise ValueError(
            "Need at least two patient groups in each class to create a grouped holdout split."
        )

    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    target_test_rows = max(1, int(round(len(y) * target_test_size)))

    best_train = None
    best_test = None
    best_gap = None

    dummy = np.zeros(len(y), dtype=int)
    for train_idx, test_idx in splitter.split(dummy, y.to_numpy(), groups.to_numpy()):
        if y.iloc[train_idx].nunique() < 2 or y.iloc[test_idx].nunique() < 2:
            continue
        gap = abs(len(test_idx) - target_test_rows)
        if best_gap is None or gap < best_gap:
            best_gap = gap
            best_train = train_idx
            best_test = test_idx

    if best_train is None or best_test is None:
        raise ValueError("Failed to construct a patient-level holdout split with both classes in train and test.")

    train_groups = set(groups.iloc[best_train])
    test_groups = set(groups.iloc[best_test])
    overlap = train_groups & test_groups
    if overlap:
        raise ValueError(f"Patient overlap detected across grouped holdout split: {sorted(overlap)[:5]}")

    return best_train, best_test

def prepare_data(
    df: pd.DataFrame,
    outcome_name: str,
    feature_set_name: str,
    random_state: int = 42,
    preserve_nan: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, float]:
    """
    Prepares data for training: selects features, handles leakage, splits data.
    Returns X_train, X_test, y_train, y_test, scale_pos_weight.

    Args:
        df: Input dataframe containing features and outcomes.
        outcome_name: Key for the outcome to predict.
        feature_set_name: Name of the feature set to use.
        random_state: Seed for the train/test split when applicable.
        preserve_nan: If True, leave NaN values in place for models that can
            handle them; if False, apply legacy imputation (-99 for pre-op,
            0 for waveform features).
    """
    df, spec = prepare_working_dataset_for_outcome(
        df,
        outcome_name,
        require_holdout_split=True,
    )
    target_col = spec.target_col
    
    # Get feature columns
    feature_sets = get_feature_sets(df)
    if feature_set_name not in feature_sets:
        raise ValueError(f"Invalid feature set: {feature_set_name}. Available: {list(feature_sets.keys())}")
    
    selected_features = feature_sets[feature_set_name]
    
    # Select X and y
    X = df[selected_features].copy()
    y = df[target_col].copy()

    # Handle missing values (simple imputation as per original notebook logic)
    # Preop features -> -99, Waveform features -> 0
    if not preserve_nan:
        logger.info("Applying legacy imputation for missing values.")
        for col in X.columns:
            if col in CONTINUOUS_PREOP_COLS:
                X[col] = X[col].fillna(-99)
            else:
                X[col] = X[col].fillna(0)

    train_mask = df[LEGACY_SPLIT_ALIAS] == 'train'
    test_mask = df[LEGACY_SPLIT_ALIAS] == 'test'

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_test = X[test_mask]
    y_test = y[test_mask]

    # Calculate scale_pos_weight
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    
    logger.info(f"Data prepared. Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    logger.info(f"Positive samples in train: {pos}, Negative: {neg}, Scale Pos Weight: {scale_pos_weight:.4f}")

    return X_train, X_test, y_train, y_test, scale_pos_weight

def compute_quantile_cuts_per_feature(X: np.ndarray, max_bins: int = 256) -> List:
    """
    Returns feature_types list where each entry is a list of float cutpoints
    (InterpretML EBM accepts [List[float]] as explicit continuous cut values).
    
    This allows 'freezing' the bins so they are not re-computed for every HPO trial.
    """
    X = np.asarray(X)
    n_samples, n_features = X.shape

    # We want at most (max_bins - 2) internal cutpoints:
    # (one bin reserved for missing, plus one for values below first cut, etc.)
    n_cuts = max(0, max_bins - 2)
    
    # Fallback to uniform if only 2 bins (basically binary) or less requested
    if n_cuts == 0:
        return ["uniform"] * n_features

    qs = np.linspace(0, 1, n_cuts + 2, endpoint=True)[1:-1]  # drop 0 and 1

    feature_types = []
    for j in range(n_features):
        col = X[:, j].astype(np.float64, copy=False)
        # Invalid numeric values cannot define finite continuous cutpoints.
        col = col[np.isfinite(col)]
        
        if col.size == 0:
            feature_types.append("continuous")  # nothing to cut on
            continue

        cuts = np.quantile(col, qs)
        cuts = np.unique(cuts)  # remove duplicates from ties
        feature_types.append(cuts.tolist())

    return feature_types
