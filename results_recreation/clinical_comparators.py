"""Outcome-blinded score extraction and matched evaluation of saved EEG predictions."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
import fcntl
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from artifact_paths import enforce_storage_policy
from data_preparation.artifact_metadata import file_sha256
from data_preparation.cohort_scopes import selected_case_hash
from data_preparation.eeg import AMPLITUDE_PROTOCOL
from data_preparation.vitaldb_native import VitalDBInventory, load_inventory
from data_preparation.waveform_protocol import HARMONIZED_SAMPLING
from results_recreation import clinical_procedure_mapping as procedures
from results_recreation import clinical_score_functions as scores
from results_recreation import clinical_spark as spark
from results_recreation.clinical_comparator_evaluation import (
    OUTCOME_COMPARATORS, SAS_AKI_THRESHOLD, SAS_ICU_THRESHOLD, SCOPE_OUTCOMES,
)


REPO = Path(__file__).resolve().parents[1]
PROTOCOL_VERSION = "vitaldb-clinical-comparators-v3"
SCOPES = {
    scope: tuple(dict.fromkeys(comparator for outcome in outcomes for comparator in OUTCOME_COMPARATORS[outcome]))
    for scope, outcomes in SCOPE_OUTCOMES.items()
}
SCOPE_COLUMNS = {scope: f"in_{scope}" for scope in SCOPES}
IDS = ["caseid", "subjectid"]
RAW_COLUMNS = IDS + [
    "age", "sex", "asa", "preop_dm", "emop", "dx", "opname", "department",
    "preop_hb", "preop_alb", "preop_cr", "preop_na", "intraop_ebl", "opstart", "opend",
]
FROZEN_AUDIT_FILES = ("feasibility.json", "native_smoke.json", "tabular_scores.csv")
SCORE_COLUMNS = IDS + [
    "comparator", "status", "reasons", "score", "risk_score", "positive",
    "full_score_lower", "full_score_upper", "components_json", *SCOPE_COLUMNS.values(),
]


@dataclass
class BlindedInputs:
    operations: pd.DataFrame
    inventory: VitalDBInventory
    identity: dict


def _inside(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Input is outside its study or release: {path}")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_ready(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is pd.NA or isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _json(value, *, indent=None) -> str:
    return json.dumps(_json_ready(value), indent=indent, sort_keys=True, allow_nan=False)


def _write_text(path: Path, text: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: dict) -> None:
    _write_text(path, _json(payload, indent=2) + "\n")


def _operation_paths(study: Path) -> dict[str, Path]:
    return {
        "pilot": _inside(study, "pilot/protocol_freeze.json"),
        "preflight": _inside(study, "control/eeg_split_preflight.json"),
        "confirmation": _inside(study, "control/eeg_amplitude_cohort_confirmation.json"),
        "roster": _inside(study, "data/processed/eeg_operation_attrition.csv"),
    }


def load_blinded_inputs(study: Path, raw: Path) -> BlindedInputs:
    paths = _operation_paths(study)
    pilot = _read_json(paths["pilot"])
    confirmation = _read_json(paths["confirmation"])
    preflight = _read_json(paths["preflight"])
    digests = {key: file_sha256(path) for key, path in paths.items()}
    if (
        preflight["status"] != "validated"
        or confirmation["status"] != "confirmed"
        or confirmation["protocol"] != AMPLITUDE_PROTOCOL
        or pilot["protocol"]["protocol"] != AMPLITUDE_PROTOCOL
        or confirmation["sampling_protocol"] != HARMONIZED_SAMPLING
        or pilot["sampling_protocol"] != HARMONIZED_SAMPLING
        or confirmation["split_preflight_sha256"] != digests["preflight"]
        or confirmation["case_audit_sha256"] != digests["roster"]
    ):
        raise ValueError("The blinded audit requires the confirmed native amplitude-harmonized roster")
    inventory = load_inventory(raw)
    native_hashes = confirmation["source_fingerprints"]["source_hashes"]
    if (
        pilot["inventory_sha256"] != inventory.digest
        or native_hashes["vitaldb_inventory_sha256"] != inventory.digest
        or native_hashes["vitaldb_waveform_release_sha256"] != inventory.release_sha256
    ):
        raise ValueError("The VitalDB release or inventory differs from the confirmed study")

    roster = pd.read_csv(paths["roster"], usecols=IDS + list(SCOPE_COLUMNS.values()))
    if any(not pd.api.types.is_bool_dtype(roster[column]) for column in SCOPE_COLUMNS.values()):
        raise ValueError("Expected complete boolean scope flags in the confirmed roster")
    roster = roster.loc[roster[list(SCOPE_COLUMNS.values())].any(axis=1)]
    scope_hashes = {}
    for scope, column in SCOPE_COLUMNS.items():
        scope_hashes[scope] = selected_case_hash(roster.loc[roster[column], IDS])
        if scope_hashes[scope] != confirmation["scopes"][scope]["selected_case_hash"]:
            raise ValueError(f"Audit roster differs from the confirmed {scope} roster")
    clinical_path = _inside(raw, "clinical_data.csv")
    clinical = pd.read_csv(clinical_path, usecols=RAW_COLUMNS, encoding="utf-8-sig")
    clinical["department"] = clinical["department"].fillna("").str.strip()
    operations = roster.merge(clinical, on=IDS, how="left", validate="one_to_one", indicator=True)
    if not operations["_merge"].eq("both").all() or not operations["caseid"].is_unique:
        raise ValueError("Confirmed case/patient roster does not match the raw clinical table")
    operations = operations.drop(columns="_merge").sort_values("caseid").reset_index(drop=True)
    return BlindedInputs(operations, inventory, {
        "study_root": str(study),
        "raw_dir": str(raw),
        "study_input_hashes": digests,
        "vitaldb_release_sha256": inventory.release_sha256,
        "vitaldb_inventory_sha256": inventory.digest,
        "clinical_sha256": file_sha256(clinical_path),
        "scope_roster_hashes": scope_hashes,
    })


def _protocol_identity(inputs: BlindedInputs) -> dict:
    versioned_paths = [
        Path(__file__), Path(scores.__file__), Path(spark.__file__), Path(procedures.__file__),
        REPO / "results_recreation/clinical_comparator_evaluation.py",
        REPO / "results_recreation/clinical_comparators.md",
    ]
    return {
        "protocol": PROTOCOL_VERSION,
        "outcome_comparators": {outcome: list(comparators) for outcome, comparators in OUTCOME_COMPARATORS.items()},
        "inputs": inputs.identity,
        "score_specification": {
            "asa": {"classes": [1, 2, 3, 4], "positive_at_or_above": 3},
            "spark": spark.SPARK_SPECIFICATION,
            "sas": {
                "native_tracks": list(scores.SAS_TRACKS),
                "bin_seconds": scores.SAS_BIN_SECONDS,
                "cuff_new_reading_gap_seconds": scores.SAS_CUFF_GAP_SECONDS,
                "any_aki_positive_below": SAS_AKI_THRESHOLD,
                "icu_admission_positive_at_or_below": SAS_ICU_THRESHOLD,
            },
        },
        "specification_sha256": {
            str(path.relative_to(REPO)): file_sha256(path) for path in versioned_paths
        },
    }


def _provenance(command: list[str]) -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()

    return {
        "argv": command,
        "git_commit": git("rev-parse", "HEAD"),
        "git_status": git("status", "--porcelain"),
        "git_diff_sha256": hashlib.sha256(
            subprocess.check_output(["git", "diff", "HEAD", "--binary"], cwd=REPO)
        ).hexdigest(),
        "python": sys.version.split()[0],
        "dependencies": {
            name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "vitaldb", "python-docx",
            )
        },
    }


def _track_flags(inventory: VitalDBInventory, caseid: int) -> tuple[bool, ...]:
    tracks = inventory.cases[caseid]["tracks"]
    return tuple(tracks.get(name, {}).get("nonempty", False) for name in scores.SAS_TRACKS)


def _native_sample(inputs: BlindedInputs, size: int) -> list[dict]:
    strata = {}
    for operation in inputs.operations.to_dict("records"):
        native = _track_flags(inputs.inventory, operation["caseid"])
        strata.setdefault(native, []).append(operation)

    # Sample different durations within each native source combination, with fixed case-ID ties.
    selected = []
    for items in strata.values():
        items.sort(key=lambda r: (r["opend"] - r["opstart"], r["caseid"]))
    for quantile in (0.5, 0.0, 1.0, 0.25, 0.75):
        for _, items in sorted(strata.items()):
            index = int(quantile * (len(items) - 1))
            operation = items[index]
            if operation["caseid"] not in selected and len(selected) < size:
                selected.append(operation["caseid"])
    indexed = inputs.operations.set_index("caseid", drop=False)
    return [
        {"caseid": caseid, **scores.sas_from_native(inputs.inventory, indexed.loc[caseid])}
        for caseid in selected
    ]


def _spark_inputs(operation: dict) -> dict:
    """Extract only previously reviewed named renal exclusions and dialysis evidence."""
    name = procedures.normalize_procedure_text(operation["opname"])
    dx = procedures.normalize_procedure_text(operation["dx"])
    dialysis, _ = procedures._dialysis_status(dx)
    present_operation = bool(name) and not procedures._RENAL_SURGERY_HISTORY.search(name)
    # Explicit procurement labels can establish deceased-donor status. A
    # recipient of a deceased-donor transplant has a different indication.
    deceased_donor = name in {"deceased donor organ procurement", "cadaveric organ procurement"}
    return {
        **operation,
        "nephrectomy": bool(procedures._NEPHRECTOMY.search(name)) if present_operation else None,
        "kidney_transplant": bool(procedures._KIDNEY_TRANSPLANT.search(name)) if present_operation else None,
        "known_dialysis": dialysis,
        "deceased_donor": True if deceased_donor else None,
    }


def _status_counts(items: list[dict]) -> dict:
    return {
        "status": dict(Counter(item["status"] for item in items)),
        "reasons": dict(Counter(reason for item in items for reason in item["reasons"])),
    }


def _amount_counts(values: list) -> dict[str, int]:
    numbers = pd.to_numeric(pd.Series(values), errors="coerce")
    valid = np.isfinite(numbers) & numbers.ge(0)
    return {
        "positive": int((valid & numbers.gt(0)).sum()),
        "zero": int((valid & numbers.eq(0)).sum()),
        "unavailable": int((~valid).sum()),
    }


def _spark_feasibility(cases: list[dict]) -> dict:
    scored = [case["spark"] for case in cases]
    available = [row for row in scored if row["status"] == "available"]
    value_counts = Counter(row["score"] for row in available)
    class_40 = Counter(row["class_40_status"] for row in available)
    determinate = len(available) - class_40["indeterminate"]
    history_unknown = [row for row in scored if row["unascertainable_eligibility_reasons"]]
    percentiles = {}
    if available:
        summary = np.percentile([row["score"] for row in available], [0, 25, 50, 75, 100])
        percentiles = dict(zip(("min", "q1", "median", "q3", "max"), summary))
    return {
        **_status_counts(scored),
        "all_nine_predictors_available": sum(row["all_components_available"] for row in scored),
        "all_nine_predictors_available_fraction": (
            sum(row["all_components_available"] for row in scored) / len(scored) if scored else None
        ),
        "scorable_fraction": len(available) / len(scored) if scored else None,
        "component_missingness": {
            component: sum(not row["component_available"][component] for row in scored)
            for component in scored[0]["component_available"]
        } if scored else {},
        "observable_eligibility": dict(Counter(row["eligibility"] for row in scored)),
        "known_ineligibility_reasons": dict(Counter(
            reason for row in scored if row["eligibility"] == "ineligible"
            for reason in row["eligibility_reasons"] if reason not in row["unascertainable_eligibility_reasons"]
        )),
        "operations_with_unascertainable_eligibility_criteria": len(history_unknown),
        "scorable_with_unascertainable_source_criteria": sum(
            bool(row["unascertainable_eligibility_reasons"]) for row in available
        ),
        "unascertainable_eligibility_reasons": dict(Counter(
            reason for row in history_unknown
            for reason in row["unascertainable_eligibility_reasons"]
        )),
        "score_quantiles": percentiles,
        "unique_scores": len(value_counts),
        "operations_in_tied_scores": sum(count for count in value_counts.values() if count > 1),
        "largest_tie_operations": max(value_counts.values(), default=0),
        "operations_at_minimum": value_counts[min(value_counts)] if value_counts else 0,
        "operations_at_maximum": value_counts[max(value_counts)] if value_counts else 0,
        "operations_above_100_points": sum(count for value, count in value_counts.items() if value > 100),
        "original_class_determinate": sum(row["full_class_determinate"] for row in available),
        "original_class_indeterminate": sum(not row["full_class_determinate"] for row in available),
        "class_40_boundary": {
            "counts": dict(class_40),
            "determinate_fraction": determinate / len(available) if available else None,
            "indeterminate_fraction": class_40["indeterminate"] / len(available) if available else None,
        },
        "operations_by_department_and_score_status": {
            department: dict(Counter(case["spark"]["status"] for case in cases
                                     if (case["department"] or "Unavailable") == department))
            for department in sorted({case["department"] or "Unavailable" for case in cases})
        },
    }


def _audit(inputs: BlindedInputs, output: Path, sample_size: int, command: list[str]) -> None:
    freeze = output / "protocol.json"
    if freeze.exists():
        _check_protocol(inputs, output)
        return
    cases = []
    tabular_scores = []
    for operation in inputs.operations.to_dict("records"):
        asa = scores.asa_score(operation["asa"])
        tabular_scores.append(_score_row(operation, "asa", asa))
        case = {**operation, "asa": asa}
        if operation["in_main_shared"]:
            adapted = spark.spark_score(_spark_inputs(operation))
            case["spark"] = adapted
            tabular_scores.append(_score_row(operation, "spark", adapted))
        cases.append(case)
    tabular = pd.DataFrame.from_records(tabular_scores, columns=SCORE_COLUMNS)
    _write_text(output / "tabular_scores.csv", tabular.to_csv(index=False))
    sample = _native_sample(inputs, sample_size)
    _write_json(output / "native_smoke.json", {"requested_cases": sample_size, "cases": sample})
    coverage = {}
    for scope, column in SCOPE_COLUMNS.items():
        roster = [record for record in cases if record[column]]
        coverage[scope] = {
            "operations": len(roster),
            "patients": len({r["subjectid"] for r in roster}),
            "asa": _status_counts([case["asa"] for case in roster]),
            "sas_native_track_availability": {
                name: sum(_track_flags(inputs.inventory, case["caseid"])[index] for case in roster)
                for index, name in enumerate(scores.SAS_TRACKS)
            },
            "recorded_ebl_ml": _amount_counts([case["intraop_ebl"] for case in roster]),
        }
        if "spark" in SCOPES[scope]:
            coverage[scope]["spark"] = _spark_feasibility(roster)
    _write_json(output / "feasibility.json", {
        "scope_coverage": coverage, "native_smoke": _status_counts(sample),
        "provenance": _provenance(command),
    })
    _write_json(freeze, {
        "identity": _protocol_identity(inputs),
        "audit_sha256": {
            name: file_sha256(output / name)
            for name in FROZEN_AUDIT_FILES
        },
    })


def _check_protocol(inputs: BlindedInputs, output: Path) -> str:
    freeze = output / "protocol.json"
    protocol = _read_json(freeze)
    if protocol["identity"] != _protocol_identity(inputs):
        raise ValueError("The sources or score specification changed after the protocol freeze")
    for name in FROZEN_AUDIT_FILES:
        if protocol["audit_sha256"][name] != file_sha256(output / name):
            raise ValueError(f"Frozen comparator audit file differs: {name}")
    return file_sha256(freeze)


def _score_row(operation: dict, comparator: str, score: dict) -> dict:
    core = ("status", "reasons", "score", "risk_score", "positive")
    bounds = ("full_score_lower", "full_score_upper")
    return {
        **{field: operation[field] for field in (*IDS, *SCOPE_COLUMNS.values())},
        **{field: score[field] for field in core},
        "comparator": comparator,
        "positive": None if score["positive"] is None else int(score["positive"]),
        "reasons": "|".join(score["reasons"]),
        **{field: score.get(field) for field in bounds},
        "components_json": _json({k: v for k, v in score.items() if k not in (*core, *bounds)}),
    }


def _score_operation(inputs: BlindedInputs, operation: dict) -> list[dict]:
    records = [
        _score_row(operation, "asa", scores.asa_score(operation["asa"])),
        _score_row(operation, "sas", scores.sas_from_native(inputs.inventory, operation)),
    ]
    if operation["in_main_shared"]:
        records.append(_score_row(operation, "spark", spark.spark_score(_spark_inputs(operation))))
    return records


def _score_coverage(records: list[dict], comparator: str) -> dict:
    status = _status_counts([
        {"status": row["status"], "reasons": tuple(filter(None, row["reasons"].split("|")))}
        for row in records
    ])
    available = [row for row in records if row["status"] == "available"]
    if comparator == "spark":
        status["class_40_boundary_counts"] = dict(Counter(
            json.loads(row["components_json"])["class_40_status"] for row in available
        ))
    else:
        status["score_counts"] = dict(Counter(int(row["score"]) for row in available))
    if comparator == "sas":
        field_names = [
            "hr_bin_coverage", "map_bin_coverage", "art_map_used_bins", "cuff_map_used_bins",
            "hr_median_cadence_seconds", "art_map_median_cadence_seconds", "cuff_map_median_cadence_seconds",
        ]
        details = pd.DataFrame([json.loads(row["components_json"]) for row in available], columns=field_names)
        status["available_case_qc_medians"] = details.astype(float).median().to_dict()
    return status


def _score(inputs: BlindedInputs, output: Path, protocol_sha: str, limit: int | None,
           command: list[str]) -> None:
    score_path = output / "scores.csv"
    manifest_path = output / "score_manifest.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if (manifest["complete"] and manifest["protocol_sha256"] == protocol_sha
                and manifest["scores_sha256"] == file_sha256(score_path)):
            return
    operations = inputs.operations if limit is None else inputs.operations.head(limit)
    with closing(sqlite3.connect(output / "score_checkpoint.sqlite")) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS protocol (sha256 TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS scored (caseid INTEGER PRIMARY KEY, rows TEXT NOT NULL)")
            saved = db.execute("SELECT sha256 FROM protocol").fetchone()
            if saved is None:
                db.execute("INSERT INTO protocol VALUES (?)", (protocol_sha,))
            elif saved != (protocol_sha,):
                raise ValueError("Score checkpoint differs from the frozen protocol")
        cached = dict(db.execute("SELECT caseid, rows FROM scored"))
        for operation in operations.to_dict("records"):
            caseid = operation["caseid"]
            if caseid not in cached:
                payload = _json(_score_operation(inputs, operation))
                with db:
                    db.execute("INSERT INTO scored VALUES (?, ?)", (caseid, payload))
                cached[caseid] = payload
    records = [
        row for caseid in operations["caseid"] for row in json.loads(cached[caseid])
    ]
    frame = pd.DataFrame(records, columns=SCORE_COLUMNS)
    _write_text(score_path, frame.to_csv(index=False))
    _write_json(manifest_path, {
        "complete": len(operations) == len(inputs.operations),
        "operations": len(operations),
        "protocol_sha256": protocol_sha,
        "scores_sha256": file_sha256(score_path),
        "coverage": {
            scope: {
                comparator: _score_coverage([
                    row for row in records if row["comparator"] == comparator and row[SCOPE_COLUMNS[scope]]
                ], comparator)
                for comparator in comparators
            }
            for scope, comparators in SCOPES.items()
        },
        "provenance": _provenance(command),
    })


def _evaluate(inputs: BlindedInputs, output: Path, protocol_sha: str, study: Path,
              command: list[str]) -> bool:
    from results_recreation.clinical_comparator_evaluation import (
        ScopeUnavailableError, evaluate_scope, load_scope_predictions,
    )
    from reporting.clinical_comparators import write_supplement

    manifest = _read_json(output / "score_manifest.json")
    score_path = output / "scores.csv"
    if (
        not manifest["complete"]
        or manifest["protocol_sha256"] != protocol_sha
        or manifest["scores_sha256"] != file_sha256(score_path)
    ):
        raise ValueError("Evaluation requires a verified, complete score extraction")
    scores_frame = pd.read_csv(score_path, float_precision="round_trip")
    status = {}
    completed = []
    for scope, comparators in SCOPES.items():
        try:
            predictions, provenance = load_scope_predictions(study, scope)
        except ScopeUnavailableError as exc:
            status[scope] = {"status": "blocked", "reason": str(exc)}
            continue
        if (
            provenance["selected_case_hash"] != inputs.identity["scope_roster_hashes"][scope]
            or provenance["native_inventory_sha256"] != inputs.identity["vitaldb_inventory_sha256"]
            or provenance["case_audit_sha256"] != inputs.identity["study_input_hashes"]["roster"]
            or provenance["cohort_confirmation_sha256"] != inputs.identity["study_input_hashes"]["confirmation"]
            or provenance["split_preflight_sha256"] != inputs.identity["study_input_hashes"]["preflight"]
        ):
            raise ValueError(f"Validated predictions differ from the frozen score roster for {scope}")
        subset = scores_frame.loc[
            scores_frame[SCOPE_COLUMNS[scope]] & scores_frame["comparator"].isin(comparators)
        ]
        completed.append(evaluate_scope(scope, subset, predictions))
        status[scope] = {"status": "evaluated", "source": provenance}
    artifacts = {}
    if completed:
        for filename, frames in zip(("metrics.csv", "paired_comparisons.csv", "matched_coverage.csv"),
                                    zip(*completed)):
            _write_text(output / filename, pd.concat(frames, ignore_index=True).to_csv(index=False))
            artifacts[filename] = file_sha256(output / filename)
        for path in write_supplement(output):
            artifacts[path.name] = file_sha256(path)
    _write_json(output / "evaluation_manifest.json", {
        "scopes": status, "protocol_sha256": protocol_sha, "scores_sha256": manifest["scores_sha256"],
        "artifacts": artifacts, "provenance": _provenance(command),
    })
    for scope, result in status.items():
        if result["status"] == "blocked":
            print(f"{scope} pending: {result['reason']}", file=sys.stderr)
    return len(completed) == len(SCOPES)


def _validate_destination(output: Path, *protected: Path) -> None:
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("Comparator output must use a separate root outside code, source and study paths")
    enforce_storage_policy({"clinical_comparators": output})


def _args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--study-root", required=True, type=Path)
    shared.add_argument("--raw-dir", required=True, type=Path)
    shared.add_argument("--output-root", required=True, type=Path)
    phases = parser.add_subparsers(dest="stage", required=True)
    audit = phases.add_parser("audit", parents=[shared], help="Verify sources and freeze the blinded protocol")
    audit.add_argument("--native-sample-size", type=int, default=12)
    score = phases.add_parser("score", parents=[shared], help="Extract or resume case-level scores")
    score.add_argument("--limit-cases", type=int, help="Bound the extraction for a smoke test")
    phases.add_parser("evaluate", parents=[shared], help="Evaluate complete scores against sealed predictions")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    args = _args(command)
    study, raw, output = [path.expanduser().resolve() for path in (
        args.study_root, args.raw_dir, args.output_root,
    )]
    try:
        _validate_destination(output, study, raw, REPO)
        if args.stage == "audit" and args.native_sample_size < 1:
            raise ValueError("--native-sample-size must be positive")
        if args.stage == "score" and args.limit_cases is not None and args.limit_cases < 1:
            raise ValueError("--limit-cases must be positive")
        output.mkdir(parents=True, exist_ok=True)
        with (output / ".comparator.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            inputs = load_blinded_inputs(study, raw)
            if args.stage == "audit":
                _audit(inputs, output, args.native_sample_size, command)
            else:
                digest = _check_protocol(inputs, output)
                if args.stage == "score":
                    _score(inputs, output, digest, args.limit_cases, command)
                elif not _evaluate(inputs, output, digest, study, command):
                    return 2
    except (OSError, RuntimeError, ValueError, KeyError, sqlite3.Error) as exc:
        print(f"Clinical comparators: {exc}", file=sys.stderr)
        return 1
    if args.stage == "score" and args.limit_cases is not None:
        print(f"Bounded score extraction saved at {output}")
    else:
        print(f"{args.stage} complete at {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
