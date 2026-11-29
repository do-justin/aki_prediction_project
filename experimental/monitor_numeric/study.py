"""Run the isolated VitalDB monitor-numeric supplement from frozen EEG inputs."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from artifact_paths import DEFAULT_ARTIFACT_ROOT, DEFAULT_MEDIA_ROOT, enforce_storage_policy
from data_preparation.artifact_metadata import file_sha256, metadata_path_for
from experimental.monitor_numeric.reference import (
    BASELINES, FAMILIES, NUMERIC_ARMS, POLICY_FIELDS, REPORT_SETTINGS,
    SUPPORTED_SCOPES, VALIDATION_SETTINGS, load_reference, model_dir, read_json,
    require_hash, results_path, validate_reference_fits,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STUDIES = DEFAULT_ARTIFACT_ROOT / "studies"
DEFAULT_REFERENCE = STUDIES / "eeg-vitaldb-native-amplitude-harmonized-v1"
STUDY_NAMES = {
    "main_shared": "monitor-numeric-sensitivity-v1",
    "icu_waveform_sensitivity": "monitor-numeric-icu-waveform-sensitivity-v1",
}
DEFAULT_CLINICAL = STUDIES / "vitaldb-clinical-comparators-v4"
DEFAULT_RAW = DEFAULT_MEDIA_ROOT / "projects/aki_prediction_project/data/raw"

def _report_path(cohort_scope: str) -> Path:
    return Path("results/catch22/paper") / cohort_scope / "nested_cv/monitor_numeric"


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _record(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def _freeze(path: Path, payload: dict) -> None:
    if path.exists():
        if read_json(path) != json.loads(json.dumps(payload)):
            raise ValueError(f"Frozen study identity changed: {path}. Use a fresh root for a revised protocol.")
    else:
        _record(path, payload)


def _output_root(path: Path, *inputs: Path, cohort_scope: str) -> Path:
    requested = path.expanduser().absolute()
    root = requested.resolve()
    if requested != root:
        raise ValueError(f"Output root must use its canonical path: {requested}")
    protected = {p.expanduser().resolve() for p in inputs}
    marker = root / "control/supplement.json"
    own_study = marker.is_file()
    if own_study and read_json(marker).get("cohort_scope", "main_shared") != cohort_scope:
        raise ValueError(f"Output root belongs to a different monitor-numeric cohort: {root}")
    protected.update(p.resolve() for p in STUDIES.glob("*") if p.resolve() != root or not own_study)
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in protected):
        raise ValueError(f"Output root overlaps protected data or code: {root}")
    enforce_storage_policy({"monitor-numeric supplement": root})
    if root.exists():
        if not own_study and any(root.iterdir()):
            raise ValueError(f"Output root is already in use: {root}")
        for path in root.rglob("*"):
            if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
                raise ValueError(f"Output root contains a writable path alias: {path}")
    return root


def _configure(root: Path, raw: Path, inventory: Path) -> None:
    paths = {
        "AKI_ARTIFACT_ROOT": root,
        "DATA_DIR": root / "data",
        "PROCESSED_DIR": root / "data/processed",
        "RESULTS_DIR": root / "results/catch22/experiments",
        "PAPER_DIR": root / "results/catch22/paper",
        "LOG_FILE": root / "logs/experiment_log.txt",
        "XAI_DIR": root / "results/catch22/xai",
        "FIGURES_DIR": root / "results/catch22/paper/figures",
        "TABLES_DIR": root / "results/catch22/paper/tables",
        "REPORTS_DIR": root / "results/catch22/paper/reports",
        "AKI_SPLIT_CACHE_DIR": root / "control/split_cache",
        "RAW_DIR": raw,
        "INPUT_FILE": raw / "clinical_data.csv",
        "LAB_DATA_FILE": raw / "lab_data.csv",
        "AKI_VITALDB_INVENTORY": inventory,
        "TMPDIR": root / "tmp",
        "TEMP": root / "tmp",
        "TMP": root / "tmp",
        "MPLCONFIGDIR": root / "tmp/matplotlib",
        "XDG_CACHE_HOME": root / "tmp/cache",
        "NUMBA_CACHE_DIR": root / "tmp/numba",
        "JOBLIB_TEMP_FOLDER": root / "tmp/joblib",
    }
    for name in ("PROCESSED_DIR", "RESULTS_DIR", "TMPDIR"):
        paths[name].mkdir(parents=True, exist_ok=True)
    for name in ("AKI_CONFIG_CPU_RESERVATION", "AKI_EXPECTED_FOLD_HASH", "AKI_REQUIRE_FROZEN_SPLITS",
                 "WIDE_FEATURES_FILE", "WIDE_FEATURES_WINDOWED_FILE", "MERGED_DATASET_PATH"):
        os.environ.pop(name, None)
    os.environ.update({name: str(value) for name, value in paths.items()})
    os.environ.update(AKI_STUDY_PROFILE="eeg", AKI_MONITOR_NUMERIC="1", AKI_LR_CLASS_WEIGHT="balanced",
                      AKI_EEG_QC_PROTOCOL="eeg-qc-amplitude-v1", AKI_WAVEFORM_SAMPLING="harmonized-v1",
                      MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")


def _priority_blocker(eeg: Path, clinical: Path) -> str | None:
    eeg_status = eeg / "control/eeg-supervisor.status"
    status = eeg_status.read_text().splitlines() if eeg_status.is_file() else []
    if any(line.startswith("status=exit_") for line in status):
        raise ValueError(f"Reference EEG supervisor exited unsuccessfully: {eeg_status}")
    if "status=completed" not in status:
        return f"Waiting for the EEG supervisor to finish: {eeg_status}"
    clinical_manifest = clinical / "evaluation_manifest.json"
    if not clinical_manifest.is_file():
        return f"Waiting for the prioritized clinical comparator evaluation: {clinical_manifest}"
    scopes = read_json(clinical_manifest).get("scopes", {})
    if set(scopes) != {"main_shared", "icu_waveform_sensitivity"} or any(
        scope.get("status") != "evaluated" for scope in scopes.values()
    ):
        return f"Waiting for the clinical comparator evaluation to finish both scopes: {clinical_manifest}"
    return None


def _copy_frozen_splits(reference, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name, expected in reference.cache_hashes.items():
        origin = reference.root / "control/split_cache" / name
        target = destination / name
        if not target.exists():
            temporary = target.with_suffix(".json.tmp")
            temporary.write_bytes(origin.read_bytes())
            require_hash(temporary, expected)
            temporary.replace(target)
        require_hash(target, expected)


def _plan_folds(frame, reference, *, diagnostic: bool) -> dict:
    from model_creation.split_plan import _digest as split_digest
    from model_creation.validation import build_cv_splits, select_modeling_dataset

    counts = (2, 2, 2) if diagnostic else (5, 3, 5)
    plans = {}
    for outcome in reference.outcomes:
        _, X, y, caseids, groups = select_modeling_dataset(
            frame, outcome, "preop_only", cohort_scope=reference.cohort_scope,
        )
        outer, actual = build_cv_splits(X, y, groups, counts[0], 42)
        if actual != counts[0]:
            raise ValueError(f"Outer fold count differs for {outcome}")
        roster = [{"train": caseids.iloc[train].tolist(), "test": caseids.iloc[test].tolist()}
                  for train, test in outer]
        plan = {
            "ordered_roster_sha256": split_digest(list(zip(caseids.tolist(), groups.tolist(), y.tolist()))),
            "fold_assignment_hash": split_digest(roster),
            "outer_test_caseids": [item["test"] for item in roster],
        }
        for role, count in zip(("hpo", "calibration"), counts[1:]):
            hashes = []
            for fold, (train, _) in enumerate(outer):
                splits, actual = build_cv_splits(X.iloc[train], y.iloc[train], groups.iloc[train], count, 42 + fold)
                if actual != count:
                    raise ValueError(f"{role} fold count differs for {outcome} outer fold {fold}")
                hashes.append(split_digest([caseids.iloc[train[test]].tolist() for _, test in splits]))
            plan[f"{role}_fold_hashes"] = hashes
        if not diagnostic and any(reference.plans[outcome][key] != value for key, value in plan.items()):
            raise ValueError(f"Modeling roster or grouped splits differ from the frozen plan for {outcome}")
        plans[outcome] = plan
    return plans


def _probe_and_smoke_cases(reference, raw: Path) -> tuple[list[int], list[int]]:
    """An outcome-blind reader probe and an independent two-class model diagnostic."""
    from data_preparation.cohort_scopes import select_cohort
    from data_preparation.outcome_registry import get_trainable_outcome_spec
    from data_preparation.vitaldb_native import load_inventory
    import pandas as pd

    inventory = load_inventory(raw)
    cases = [inventory.cases[caseid] for caseid in reference.caseids]
    timed = sorted(zip(reference.caseids, cases), key=lambda pair: (pair[1]["opend"] - pair[1]["opstart"], pair[0]))
    probe = {timed[i][0] for i in (0, len(timed) // 2, len(timed) - 1)}
    patterns = {}
    for caseid, case in timed:
        pattern = tuple(case["tracks"].get(f"Solar8000/ST_{lead}", {}).get("nonempty", False)
                        for lead in ("II", "V5"))
        patterns.setdefault(pattern, caseid)
    if len(patterns) != 4:
        raise ValueError("The reference inventory lacks one of the four expected ST availability patterns")
    probe.update(patterns.values())

    matrix = pd.read_csv(reference.matrix, low_memory=False)
    cohort = select_cohort(matrix, reference.cohort_scope).sort_values("caseid", kind="stable")
    cohort = cohort.drop_duplicates("subjectid")
    labels = [get_trainable_outcome_spec(outcome).target_col for outcome in reference.outcomes]
    sampled = cohort.groupby(labels, sort=True, group_keys=False).head(12)
    if len(sampled) != 12 * 2 ** len(labels):
        raise ValueError("The diagnostic requires 12 separate patients in each outcome category")
    return sorted(probe), sorted(set(sampled["caseid"]) | probe)


def _prepare(root: Path, reference, raw: Path, *, workers: int, caseids=None) -> dict:
    from experimental.monitor_numeric.extraction import prepare_numeric_features

    print(f"Preparing native monitor numerics with up to {workers} workers", flush=True)
    outputs = prepare_numeric_features(
        raw_dir=raw, reference_matrix=reference.matrix, reference_roster=reference.roster,
        output_dir=root / "data/processed", checkpoint_dir=root / "control/extraction",
        workers=workers, caseids=caseids, cohort_scope=reference.cohort_scope,
    )
    _record(root / "control/preparation.json", outputs)
    print(f"Prepared monitor numerics for {outputs['operations']:,} operations "
          f"({outputs['reused_checkpoints']:,} resumed)", flush=True)
    return outputs


def _check_preparation(root: Path, reference) -> Path:
    outputs = read_json(root / "control/preparation.json")
    for name, expected in outputs["sha256"].items():
        path = Path(outputs[name])
        if not path.is_relative_to(root):
            raise ValueError(f"Numeric preparation points outside the supplement: {path}")
        require_hash(path, expected)
    matrix = root / "data/processed/aki_features_master_wide.csv"
    if Path(outputs["merged_matrix"]) != matrix or Path(outputs["matrix_sidecar"]) != metadata_path_for(matrix):
        raise ValueError("Numeric preparation uses an unexpected modeling matrix or sidecar")
    sidecar = read_json(metadata_path_for(matrix))
    numeric = sidecar["monitor_numeric"]
    if (sidecar["data_sha256"] != outputs["sha256"]["merged_matrix"]
            or numeric.get("cohort_scope", "main_shared") != reference.cohort_scope
            or any(numeric[f"{key}_sha256"] != reference.hashes[key]
                   for key in ("reference_matrix", "reference_sidecar", "reference_roster"))):
        raise ValueError("Numeric matrix provenance differs from the frozen reference")
    return matrix


def _fit_and_report(root: Path, reference, refs: dict, *, diagnostic: bool,
                    cpu_budget: int, report_only: bool = False) -> None:
    from data_preparation.cohort_scopes import select_cohort, selected_case_hash
    from model_creation.config_scheduler import run_configurations
    from model_creation.experiment_queue import resource_plan
    from model_creation.run_inventory import verify_completed_configuration
    from model_creation.utils import get_feature_sets
    from model_creation.validation import build_validation_fingerprint, compare_validation_fingerprints
    import pandas as pd

    matrix = _check_preparation(root, reference)
    sidecar = metadata_path_for(matrix)
    data = pd.read_csv(matrix, low_memory=False)
    dataset_hash, sidecar_hash = file_sha256(matrix), file_sha256(sidecar)
    cohort_scope = reference.cohort_scope
    selected_hash = selected_case_hash(select_cohort(data, cohort_scope))
    membership = get_feature_sets(data, branch="non_windowed")
    if any(membership[key] != value for key, value in reference.membership.items()):
        raise ValueError("Existing model feature membership changed")
    if not diagnostic:
        _copy_frozen_splits(reference, root / "control/split_cache")
        os.environ["AKI_REQUIRE_FROZEN_SPLITS"] = "1"
    plans = _plan_folds(data, reference, diagnostic=diagnostic)
    _freeze(root / "control/model_input.json", {
        "dataset_sha256": dataset_hash, "sidecar_sha256": sidecar_hash,
        "feature_membership": {arm: membership[arm] for arm in BASELINES + NUMERIC_ARMS},
        "split_plans": plans, "diagnostic": diagnostic,
    })
    folds = 2 if diagnostic else 5
    inner = 2 if diagnostic else 3
    trials = 1 if diagnostic else 50
    results = root / results_path(cohort_scope)
    inventory_path = root / "control/fit_inventory.json"
    diagnostic_revisions = {}
    if diagnostic and inventory_path.is_file():
        # Allow an already verified diagnostic to be replayed after recording
        # its working tree in Git. The fingerprint still checks model code bytes.
        diagnostic_revisions = {record["key"]: record["validation_fingerprint"]["code_revision"]
                                for record in read_json(inventory_path)["new_fits"]}
    completed = {}
    jobs, pending = [], {}
    configurations = list(product(reference.outcomes, FAMILIES, BASELINES + NUMERIC_ARMS if diagnostic else NUMERIC_ARMS))
    for key in configurations:
        outcome, family, arm = key
        directory = model_dir(results, *key)
        if diagnostic:
            thread_env = {"OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                          "OMP_NUM_THREADS": "2", "NUMBA_NUM_THREADS": "2"}
            threads = 2
        else:
            reference_fp = refs[(outcome, family, BASELINES[0])]["validation_fingerprint"]
            threads = reference_fp["threads_per_model"]
            thread_env = reference_fp["thread_environment"]
        expected = build_validation_fingerprint(
            dataset_hash=dataset_hash, validation_scheme="nested_cv", model_type=family,
            outcome=outcome, branch="non_windowed", feature_set=arm, outer_folds=folds,
            inner_folds=inner, calibration_folds=folds, repeats=1, n_trials=trials,
            threads_per_model=threads, preserve_nan=True, base_random_state=42, cohort_scope=cohort_scope,
            selected_case_hash=selected_hash, fold_assignment_hash=plans[outcome]["fold_assignment_hash"],
            diagnostic=diagnostic, eeg_input_provenance_sha256=sidecar_hash,
        )
        expected["thread_environment"] = thread_env
        config_key = f"{cohort_scope}/{family}/{outcome}/non_windowed/{arm}"
        if config_key in diagnostic_revisions:
            expected["code_revision"] = diagnostic_revisions[config_key]
        if not diagnostic and any(expected[field] != reference_fp[field] for field in POLICY_FIELDS):
            raise ValueError(f"Numeric model policy differs from its reference: {key}")
        validation_path = directory / "artifacts/validation.json"
        must_exist = report_only or inventory_path.is_file()
        if validation_path.is_file() or must_exist:
            try:
                completed[key] = verify_completed_configuration(
                    directory, expected_fingerprint=expected, dataset_path=matrix, dataset=data,
                )
            except (OSError, ValueError, KeyError):
                if must_exist:
                    raise
                try:
                    saved = read_json(validation_path).get("validation_fingerprint")
                except json.JSONDecodeError:
                    saved = None  # An interrupted root write can be rebuilt from the verified folds.
                if saved and not compare_validation_fingerprints(expected, saved)[0]:
                    raise
                print(f"Resuming an incomplete configuration {'/'.join(key)}", flush=True)
        if key in completed:
            print(f"Verified saved fit {'/'.join(key)}", flush=True)
            continue
        resources = resource_plan(SimpleNamespace(
            cpu_budget=cpu_budget, scheduler="optimized", max_workers=1 if diagnostic else folds,
            threads_per_model=threads, blas_threads=int(thread_env["OPENBLAS_NUM_THREADS"]),
        ), family)
        jobs.append(_fit_job(
            root, key, config_key, thread_env, resources, folds, inner, trials,
            plans[outcome]["fold_assignment_hash"], diagnostic=diagnostic, cohort_scope=cohort_scope,
        ))
        pending[config_key] = (key, directory, expected)

    def finished(record):
        if record["exit_code"] == 0:
            key, directory, expected = pending[record["key"]]
            completed[key] = verify_completed_configuration(
                directory, expected_fingerprint=expected, dataset_path=matrix, dataset=data,
            )
            print(f"Verified {'diagnostic' if diagnostic else 'definitive'} fit {'/'.join(key)}", flush=True)

    if jobs:
        print(f"Dispatching {len(jobs)} configurations with a {cpu_budget}-CPU budget", flush=True)
        records = run_configurations(
            jobs, output_dir=root / "control/training_scheduler", cpu_budget=cpu_budget, on_finished=finished,
        )
        failed = [record["key"] for record in records if record["exit_code"] != 0]
        if failed:
            raise RuntimeError(f"Fits failed for {failed}. See the configuration logs in {root / 'logs'}")

    completed = {key: completed[key] for key in configurations}
    combined = completed if diagnostic else {**refs, **completed}
    _freeze(inventory_path, {
        "diagnostic": diagnostic, "new_fits": list(completed.values()),
        "reference_fits": [] if diagnostic else list(refs.values()),
    })
    from experimental.monitor_numeric.report import build_report

    report = root / _report_path(cohort_scope)
    build_report(
        {key: Path(record["prediction_path"]) for key, record in combined.items()},
        report,
        bootstrap_replicates=60 if diagnostic else REPORT_SETTINGS["bootstrap_replicates"],
        bootstrap_seed=REPORT_SETTINGS["bootstrap_seed"], diagnostic=diagnostic,
        bootstrap_workers=cpu_budget,
        reference_summary=None if diagnostic else reference.root / results_path(cohort_scope) / "tables/metrics_summary.csv",
        cohort_scope=cohort_scope,
    )
    print(f"Validated report: {report / 'report_manifest.json'}", flush=True)


def _fit_job(root: Path, key, config_key, thread_env, resources, folds, inner, trials, fold_hash, *, diagnostic, cohort_scope):
    from model_creation.config_scheduler import ConfigJob

    outcome, family, arm = key
    threads, workers = resources["threads_per_model"], resources["max_workers"]
    command = [sys.executable, "-B", "-m", "model_creation.step_07_train_evaluate",
               "--outcome", outcome, "--branch", "non_windowed", "--feature_set", arm, "--model_type", family,
               "--cohort-scope", cohort_scope, "--validation-scheme", "nested_cv",
               "--outer-folds", str(folds), "--calibration-folds", str(folds), "--inner-folds", str(inner),
               "--n-trials", str(trials), "--max-workers", str(workers), "--threads-per-model", str(threads),
               "--repeats", "1", "--resume"]
    if diagnostic:
        command.append("--diagnostic")
    log = root / "logs" / f"{outcome}-{family}-{arm}.log"
    reservation = resources["cpu_reservation"]
    history = model_dir(root / results_path(cohort_scope), *key) / "artifacts/trials"
    environment = {**os.environ, **thread_env, "AKI_EXPECTED_FOLD_HASH": fold_hash,
                   "AKI_CONFIG_CPU_RESERVATION": str(reservation), "AKI_TRIAL_HISTORY_DIR": str(history)}
    if diagnostic:
        command = ["nice", "-n", "10", *command]
    return ConfigJob(config_key, family, command, environment, PROJECT_ROOT, log, reservation)


def _execution_identity(root: Path) -> dict:
    code_paths = sorted(Path(__file__).parent.glob("*.py"))
    return {
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                                  text=True).strip(),
        "tracked_diff_sha256": hashlib.sha256(subprocess.check_output(
            ["git", "diff", "--binary", "HEAD"], cwd=PROJECT_ROOT,
        )).hexdigest(),
        "supplement_code_sha256": {path.name: file_sha256(path) for path in code_paths},
        "protocol_sha256": file_sha256(root / "control/protocol.json"),
        "python_version": sys.version,
    }


def _require_smoke(root: Path, reference) -> None:
    diagnostic = root / "diagnostic"
    report = diagnostic / _report_path(reference.cohort_scope)
    inventory = read_json(diagnostic / "control/fit_inventory.json")
    manifest = read_json(report / "report_manifest.json")
    expected_fits = {f"{reference.cohort_scope}/{family}/{outcome}/non_windowed/{arm}"
                     for outcome, family, arm in product(reference.outcomes, FAMILIES, BASELINES + NUMERIC_ARMS)}
    actual_fits = [row["key"] for row in inventory.get("new_fits", [])]
    if (not inventory.get("diagnostic") or len(actual_fits) != len(expected_fits)
            or set(actual_fits) != expected_fits or not manifest.get("diagnostic")
            or manifest.get("status") != "validated"
            or manifest.get("cohort_scope", "main_shared") != reference.cohort_scope):
        raise ValueError("Definitive work requires a completed diagnostic fit and report for the selected cohort")
    for name, expected in manifest["artifact_sha256"].items():
        if Path(name).name != name:
            raise ValueError(f"Unexpected diagnostic report path: {name}")
        require_hash(report / name, expected)


def _arguments(argv):
    from runtime_resources import available_cpu_count

    available_cpus = available_cpu_count()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify", "smoke", "prepare", "run", "report"))
    parser.add_argument("--reference-root", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_RAW.parent / "vitaldb-1.0.0.inventory.json")
    parser.add_argument("--cohort-scope", choices=SUPPORTED_SCOPES, default="main_shared",
                        help="use the shared main cohort or the broader waveform-qualified ICU cohort")
    parser.add_argument("--output-root", type=Path, help="defaults to the selected cohort's separate study root")
    parser.add_argument("--clinical-root", type=Path, default=DEFAULT_CLINICAL)
    parser.add_argument("--cpu-budget", type=int, default=available_cpus,
                        help="CPU budget for fitting and reporting (default: all available CPUs)")
    parser.add_argument("--workers", type=int, help="native extraction workers (default: the CPU budget)")
    parser.add_argument("--wait-for-priority", action="store_true", help="keep the run queued while protected work is pending")
    args = parser.parse_args(argv)
    if not 1 <= args.cpu_budget <= available_cpus:
        parser.error(f"--cpu-budget must be between 1 and {available_cpus} available CPUs")
    if args.workers is None:
        args.workers = args.cpu_budget
    if not 1 <= args.workers <= args.cpu_budget:
        parser.error("--workers must be positive and within the CPU budget")
    if args.wait_for_priority and args.stage != "run":
        parser.error("--wait-for-priority applies only to run")
    if args.output_root is None:
        args.output_root = STUDIES / STUDY_NAMES[args.cohort_scope]
    return args


def main(argv=None) -> int:
    args = _arguments(argv)
    raw, inventory, eeg, clinical = (p.expanduser().resolve() for p in
                                      (args.raw_dir, args.inventory, args.reference_root, args.clinical_root))
    cohort_scope = args.cohort_scope
    other_roots = [STUDIES / name for scope, name in STUDY_NAMES.items() if scope != cohort_scope]
    root = _output_root(args.output_root, PROJECT_ROOT, raw, inventory, eeg, clinical, *other_roots,
                        cohort_scope=cohort_scope)
    # A queued run does not hold the writer lock while the other studies run.
    queued_identity = (_execution_identity(root) if args.wait_for_priority
                       and (root / "control/protocol.json").is_file() else None)
    if args.stage in {"prepare", "run"}:
        previous = None
        while reason := _priority_blocker(eeg, clinical):
            if reason != previous:
                print(reason, flush=True)
                previous = reason
            if not args.wait_for_priority:
                return 2
            time.sleep(60)
    control = root / "control"
    control.mkdir(parents=True, exist_ok=True)
    with (control / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _freeze(control / "supplement.json", {
            "study": STUDY_NAMES[cohort_scope], "reference_root": str(eeg),
            **({"cohort_scope": cohort_scope} if cohort_scope != "main_shared" else {}),
            "raw_dir": str(raw), "inventory": str(inventory), "clinical_priority_root": str(clinical),
        })
        active = root / "diagnostic" if args.stage == "smoke" else root
        _configure(active, raw, inventory)
        from experimental.monitor_numeric.extraction import NUMERIC_COLUMNS, TRACKS

        reference = load_reference(eeg, raw, inventory, cohort_scope=cohort_scope)
        _freeze(control / "protocol.json", {
            "reference_hashes": reference.hashes, "split_cache_sha256": reference.cache_hashes,
            **({"cohort_scope": cohort_scope} if cohort_scope != "main_shared" else {}),
            "tracks": [asdict(track) for track in TRACKS], "feature_columns": list(NUMERIC_COLUMNS),
            "unit_policy": "native unit or the verified release dictionary for declared blank headers",
            "interval": "[opstart, opend) relative to the native Case started event",
            "statistics": ["mean", "median", "sd (ddof=1)", "iqr", "p05", "p95"],
            "quantile_method": "linear", "weight": "one per retained native scalar record",
            "validation": VALIDATION_SETTINGS, "hpo_trials": 50, "training_seed": 42,
            "reporting": REPORT_SETTINGS,
        })
        if args.stage == "smoke":
            probe, caseids = _probe_and_smoke_cases(reference, raw)
            _freeze(active / "control/sample.json", {"reader_probe_caseids": probe, "model_caseids": caseids})
            _prepare(active, reference, raw, workers=1, caseids=caseids)
            _fit_and_report(active, reference, {}, diagnostic=True, cpu_budget=args.cpu_budget)
        elif args.stage == "prepare":
            _require_smoke(root, reference)
            _prepare(root, reference, raw, workers=args.workers)
        else:
            refs, reference_manifest = validate_reference_fits(reference, require_validated=args.stage != "verify")
            if args.stage == "verify":
                _copy_frozen_splits(reference, control / "split_cache")
                os.environ["AKI_REQUIRE_FROZEN_SPLITS"] = "1"
                os.environ.pop("AKI_MONITOR_NUMERIC")
                # The split gate must also pass before numeric extraction.
                import pandas as pd

                plans = _plan_folds(pd.read_csv(reference.matrix, low_memory=False), reference, diagnostic=False)
                _record(control / "verification.json", {
                    "status": "validated", "reference_hashes": reference.hashes,
                    "split_plans": plans, "reference_fits": list(refs.values()),
                    "reference_run_manifest": reference_manifest,
                })
                print(f"Verified {len(refs)} reference fits and the frozen outer, HPO, and calibration partitions",
                      flush=True)
            else:
                execution_path = control / "execution_identity.json"
                identity = {**_execution_identity(root), "reference_run_manifest": reference_manifest}
                if args.stage == "run":
                    _require_smoke(root, reference)
                    if queued_identity is not None and queued_identity != _execution_identity(root):
                        raise ValueError("The verified checkout changed while the run was queued")
                    _freeze(execution_path, identity)
                    _prepare(root, reference, raw, workers=args.workers)
                elif read_json(execution_path) != identity:
                    raise ValueError("The reporting checkout differs from the definitive fit identity")
                _fit_and_report(root, reference, refs, diagnostic=False, cpu_budget=args.cpu_budget,
                                report_only=args.stage == "report")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
