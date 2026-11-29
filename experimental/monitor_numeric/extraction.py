"""Read and summarize the prespecified native VitalDB monitor numerics."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation import vitaldb_native
from data_preparation.artifact_metadata import (
    STEP_05_MERGED_ARTIFACT,
    ArtifactCompatibilityError,
    file_sha256,
    metadata_path_for,
    read_versioned_csv,
)
from data_preparation.cohort_scopes import build_cohort_manifest, select_cohort, selected_case_hash
from data_preparation.eeg_study import write_csv, write_json
from experimental.monitor_numeric.reference import SUPPORTED_SCOPES


PROTOCOL = "monitor-numeric-v1"
STATISTICS = ("mean", "median", "sd", "iqr", "p05", "p95")
IDENTITIES = ["caseid", "subjectid"]
COUNTS = (
    "source_records", "nonfinite_timestamps", "outside_operation", "operative_records",
    "invalid_values", "out_of_range", "valid_records",
)


@dataclass(frozen=True)
class TrackSpec:
    name: str
    group: str
    measurement: str
    unit: str
    catalog_unit: str
    native_unit: str
    bounds: tuple[float, float] | None

    @property
    def columns(self) -> tuple[str, ...]:
        track = self.name.lower().replace("/", "_")
        return tuple(f"num_{track}_{stat}" for stat in STATISTICS)


TRACKS = (
    TrackSpec("Solar8000/HR", "ECG", "Heart rate", "bpm", "/min", "/min", (20, 200)),
    TrackSpec("Solar8000/ST_II", "ECG", "ST deviation, lead II", "mm", "mm", "mm", (-12, 12)),
    TrackSpec("Solar8000/ST_V5", "ECG", "ST deviation, lead V5", "mm", "mm", "mm", (-12, 12)),
    TrackSpec("Solar8000/PLETH_HR", "PPG", "Pulse rate", "bpm", "/min", "", (20, 200)),
    TrackSpec("Solar8000/PLETH_SPO2", "PPG", "Peripheral oxygen saturation", "%", "%", "", (0, 100)),
    TrackSpec("Primus/ETCO2", "CO₂", "End-tidal CO₂", "mmHg", "mmHg", "mmHg", (0, 102)),
    TrackSpec("Primus/INCO2", "CO₂", "Inspired CO₂", "mmHg", "mmHg", "mmHg", (0, 102)),
    TrackSpec("Primus/RR_CO2", "CO₂", "Capnography respiratory rate", "breaths/min", "/min", "/min", (0, 100)),
    TrackSpec("Primus/PIP_MBAR", "AWP", "Peak inspiratory pressure", "mbar", "mbar", "mbar", (-20, 99)),
    TrackSpec("Primus/PEEP_MBAR", "AWP", "Positive end-expiratory pressure", "mbar", "mbar", "mbar", (-20, 99)),
    TrackSpec("Primus/MAWP_MBAR", "AWP", "Mean airway pressure", "mbar", "mbar", "mbar", (-20, 99)),
    TrackSpec("Primus/PPLAT_MBAR", "AWP", "Plateau pressure", "mbar", "mbar", "mbar", (-20, 99)),
    TrackSpec("BIS/BIS", "EEG", "Bispectral index", "index", "unitless", "", (0, 100)),
    TrackSpec("BIS/SEF", "EEG", "Spectral edge frequency", "Hz", "Hz", "Hz", (0.5, 30)),
    TrackSpec("BIS/SR", "EEG", "Suppression ratio", "%", "%", "%", (0, 100)),
    TrackSpec("BIS/TOTPOW", "EEG", "Total spectral power", "dB", "dB", "dB", None),
)
TRACK_NAMES = tuple(track.name for track in TRACKS)
NUMERIC_COLUMNS = tuple(column for track in TRACKS for column in track.columns)


def _digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _float_records(records, key: str) -> np.ndarray:
    try:
        return np.fromiter((record[key] for record in records), dtype=np.float64, count=len(records))
    except (TypeError, ValueError, OverflowError):
        return pd.to_numeric([record[key] for record in records], errors="coerce").astype(np.float64)


def _statistics(values: np.ndarray) -> list[float | None]:
    if values.size == 0:
        return [None] * len(STATISTICS)
    if np.all(values == values[0]):
        value = float(values[0])
        return [value, value, 0.0 if values.size > 1 else None, 0.0, value, value]
    with np.errstate(over="ignore", invalid="ignore"):
        p05, lower, median, upper, p95 = np.quantile(values, (0.05, 0.25, 0.5, 0.75, 0.95), method="linear")
        stats = (np.mean(values), median, np.std(values, ddof=1), upper - lower, p05, p95)
    return [float(value) if np.isfinite(value) else None for value in stats]


def summarize_track(track, spec: TrackSpec, *, origin: float, opstart: float, opend: float):
    """Summarize the original observations in the half-open clinical interval."""
    if track is None:
        return [None] * len(STATISTICS), {
            "source_present": False, **dict.fromkeys(COUNTS, 0),
        }
    if (track.type, track.fmt, track.srate, track.unit, track.gain, track.offset) != (
        2, 1, 0.0, spec.native_unit, 1.0, 0.0,
    ):
        raise vitaldb_native.VitalDBSourceError(f"Unexpected native scalar format or unit for {spec.name}")

    seconds = _float_records(track.recs, "dt") - origin
    finite_time = np.isfinite(seconds)
    in_operation = finite_time & (seconds >= opstart) & (seconds < opend)
    values = _float_records(track.recs, "val")[in_operation]
    finite_values = values[np.isfinite(values)]
    valid = finite_values
    if spec.bounds is not None:
        lower, upper = spec.bounds
        valid = finite_values[(finite_values >= lower) & (finite_values <= upper)]
    return _statistics(valid), {
        "source_present": True,
        "source_records": len(seconds),
        "nonfinite_timestamps": len(seconds) - int(finite_time.sum()),
        "outside_operation": int(finite_time.sum()) - len(values),
        "operative_records": len(values),
        "invalid_values": len(values) - len(finite_values),
        "out_of_range": len(finite_values) - len(valid),
        "valid_records": len(valid),
    }


def _verify_catalog(path: Path) -> None:
    catalog = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    registry_rows = catalog.loc[catalog["Parameter"].isin(TRACK_NAMES)]
    if registry_rows["Parameter"].duplicated().any():
        raise vitaldb_native.VitalDBSourceError("Duplicate numeric track in VitalDB release dictionary")
    actual = {row[0]: row[1:] for row in registry_rows[["Parameter", "Type/Hz", "Unit"]].itertuples(index=False, name=None)}
    expected = {track.name: ("N", track.catalog_unit) for track in TRACKS}
    if actual != expected:
        raise vitaldb_native.VitalDBSourceError("Numeric track units or types differ from the verified VitalDB release dictionary")


def _case_identity(caseid: int, subjectid: int, opstart: float, opend: float, source: dict) -> dict:
    return {
        "caseid": caseid, "subjectid": subjectid, "opstart": opstart, "opend": opend,
        "source_sha256": source["sha256"],
    }


def _read_checkpoint(path: Path, identity: dict, fingerprint: str, source_path: Path) -> dict:
    try:
        envelope = json.loads(path.read_text())
        payload = envelope["payload"]
        if (envelope["sha256"] != _digest(payload) or payload["identity"] != identity
                or payload["fingerprint_sha256"] != fingerprint
                or len(payload["features"]) != len(NUMERIC_COLUMNS)
                or any(value is not None and (type(value) not in (float, int) or not math.isfinite(value))
                       for value in payload["features"])
                or tuple(row["track"] for row in payload["diagnostics"]) != TRACK_NAMES):
            raise ValueError("checkpoint checksums, schema or source identity differ")
        source_fingerprint = vitaldb_native.file_fingerprint(source_path)
        if list(source_fingerprint) != payload["source_fingerprint"] and (
            file_sha256(source_path) != identity["source_sha256"]
            or vitaldb_native.file_fingerprint(source_path) != source_fingerprint
        ):
            raise ValueError("native recording changed")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ArtifactCompatibilityError(f"Cannot resume numeric extraction from {path}: {exc}") from exc
    return payload


def _extract_case(job: tuple) -> dict:
    raw_dir, inventory_digest, release_digest, source, identity, checkpoint, fingerprint = job
    caseid = identity["caseid"]
    inventory = vitaldb_native.VitalDBInventory(raw_dir, inventory_digest, release_digest, {caseid: source})
    source_path = raw_dir / source["path"]
    source_fingerprint = vitaldb_native.file_fingerprint(source_path)
    opstart, opend = identity["opstart"], identity["opend"]
    recording, origin = vitaldb_native.open_case(inventory, caseid, TRACK_NAMES, opstart, opend)
    if vitaldb_native.file_fingerprint(source_path) != source_fingerprint:
        raise vitaldb_native.VitalDBSourceError(f"Recording changed during preparation for case {caseid}")
    features, diagnostics = [], []
    for spec in TRACKS:
        summaries, counts = summarize_track(
            recording.trks.get(spec.name), spec, origin=origin, opstart=opstart, opend=opend,
        )
        features.extend(summaries)
        diagnostics.append({"caseid": caseid, "track": spec.name, **counts})
    payload = {
        "identity": identity, "fingerprint_sha256": fingerprint,
        "source_fingerprint": list(source_fingerprint), "features": features, "diagnostics": diagnostics,
    }
    write_json(checkpoint, {"sha256": _digest(payload), "payload": payload})
    return payload


def _reference_inputs(
    matrix: Path, roster: Path, cohort_scope: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    sidecar = metadata_path_for(matrix)
    reference_hashes = {
        "reference_matrix_sha256": file_sha256(matrix),
        "reference_sidecar_sha256": file_sha256(sidecar),
        "reference_roster_sha256": file_sha256(roster),
    }
    frame, metadata = read_versioned_csv(matrix, artifact_role=STEP_05_MERGED_ARTIFACT, required_columns=IDENTITIES)
    if (metadata.get("study_profile") != "eeg" or metadata.get("branch") != "non_windowed"
            or metadata.get("diagnostic_trim") is not None
            or metadata.get("data_sha256") != reference_hashes["reference_matrix_sha256"]):
        raise ArtifactCompatibilityError(f"Expected the definitive whole-operation EEG matrix at {matrix}")
    selected = select_cohort(frame, cohort_scope)
    frozen = json.loads(roster.read_text())[cohort_scope]["intersection"]
    identity = selected_case_hash(selected)
    ref_scope = metadata["cohort_scopes"][cohort_scope]
    if (sorted(selected["caseid"].tolist()) != frozen["caseids"] or frozen["selected_case_hash"] != identity
            or ref_scope["caseids"] != frozen["caseids"] or ref_scope["selected_case_hash"] != identity):
        raise ArtifactCompatibilityError(f"Whole-operation EEG matrix and frozen cohort differ for {cohort_scope}")
    if set(NUMERIC_COLUMNS) & set(frame.columns):
        raise ArtifactCompatibilityError("Reference EEG data already contain monitor-numeric columns")
    return frame, selected, metadata, reference_hashes


def _write_merged_matrix(
    reference: Path, output: Path, frame: pd.DataFrame, features: pd.DataFrame, *, diagnostic: bool,
) -> None:
    # Retain the existing serialized predictors exactly. Re-encoding parsed
    # floats could change what the original Step 07 CSV parser reads back.
    joined = frame[IDENTITIES].merge(features, on="caseid", how="left", sort=False, validate="one_to_one",
                                     suffixes=("", "_numeric"))
    matched = joined["subjectid_numeric"].notna()
    if not joined.loc[matched, "subjectid_numeric"].eq(joined.loc[matched, "subjectid"]).all():
        raise ArtifactCompatibilityError("Numeric features do not match reference patient IDs")
    by_case = {
        int(caseid): [f"{value:.17g}" if np.isfinite(value) else "" for value in row]
        for caseid, row in zip(joined["caseid"], joined[list(NUMERIC_COLUMNS)].to_numpy())
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    try:
        with reference.open(encoding="utf-8-sig", newline="") as src, temporary.open(
            "w", encoding="utf-8", newline="",
        ) as dst:
            reader = csv.reader(src)
            writer = csv.writer(dst, lineterminator="\n")
            header = next(reader)
            if header != frame.columns.tolist():
                raise ArtifactCompatibilityError("Reference CSV column identity differs")
            case_index = header.index("caseid")
            writer.writerow([*header, *NUMERIC_COLUMNS])
            seen = []
            for row in reader:
                caseid = int(row[case_index])
                if diagnostic and caseid not in by_case:
                    continue
                seen.append(caseid)
                writer.writerow([*row, *by_case[caseid]])
            if seen != frame["caseid"].tolist():
                raise ArtifactCompatibilityError("Merged numeric matrix changes the reference row order")
        if not diagnostic:
            saved = pd.read_csv(temporary, low_memory=False, usecols=frame.columns)
            pd.testing.assert_frame_equal(saved, frame, check_exact=True)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_numeric_features(
    *,
    raw_dir: Path,
    reference_matrix: Path,
    reference_roster: Path,
    output_dir: Path,
    checkpoint_dir: Path,
    workers: int = 1,
    caseids: Sequence[int] | None = None,
    cohort_scope: str = "main_shared",
) -> dict:
    """Prepare isolated numeric features and the model matrix, reusing validated case checkpoints."""
    if cohort_scope not in SUPPORTED_SCOPES:
        raise ValueError(f"Unsupported monitor-numeric cohort scope: {cohort_scope}")
    if workers < 1:
        raise ValueError("Numeric extraction requires at least one worker")
    raw_dir, reference_matrix, reference_roster, output_dir, checkpoint_dir = (
        Path(path).expanduser().resolve()
        for path in (raw_dir, reference_matrix, reference_roster, output_dir, checkpoint_dir)
    )
    protected = (raw_dir, reference_matrix.parent, reference_roster.parent)
    if any(path.is_relative_to(parent) for path in (output_dir, checkpoint_dir) for parent in protected):
        raise ValueError("Numeric preparation requires output directories outside the source and reference directories")
    reference, selected, metadata, ref_hashes = _reference_inputs(reference_matrix, reference_roster, cohort_scope)
    scope_metadata = {"cohort_scope": cohort_scope} if cohort_scope != "main_shared" else {}
    diagnostic = caseids is not None
    if diagnostic:
        requested = set(caseids)
        if not requested or len(requested) != len(caseids) or not requested.issubset(selected["caseid"]):
            raise ValueError(f"Diagnostic operations must be a unique nonempty subset of {cohort_scope}")
        selected = selected.loc[selected["caseid"].isin(requested)]
        reference = selected

    inventory = vitaldb_native.load_inventory(raw_dir)
    release_dictionary = raw_dir / "track_names.csv"
    eeg_catalog = reference_matrix.parent / "eeg_source_tracks.csv"
    _verify_catalog(release_dictionary)
    clinical_path = raw_dir / "clinical_data.csv"
    identities = selected[IDENTITIES].merge(
        pd.read_csv(clinical_path, usecols=[*IDENTITIES, "opstart", "opend"]),
        on=IDENTITIES, how="left", sort=False, validate="one_to_one",
    )
    bounds = identities[["opstart", "opend"]].to_numpy()
    if not np.isfinite(bounds).all() or (bounds[:, 0] >= bounds[:, 1]).any():
        raise ArtifactCompatibilityError("Missing or invalid operative bounds or patient IDs in clinical data")
    source_hashes = {
        "clinical_data_sha256": file_sha256(clinical_path),
        "vitaldb_inventory_sha256": inventory.digest,
        "vitaldb_track_catalog_sha256": file_sha256(eeg_catalog),
        "vitaldb_waveform_release_sha256": inventory.release_sha256,
    }
    if any(metadata.get("source_hashes", {}).get(key) != value for key, value in source_hashes.items()):
        raise ArtifactCompatibilityError("Native recordings and reference EEG provenance differ")

    fingerprint = {
        "protocol": PROTOCOL,
        "operative_interval": "[opstart, opend) on the native Case started clock",
        "tracks": [asdict(track) for track in TRACKS],
        "statistics": list(STATISTICS),
        "columns": list(NUMERIC_COLUMNS),
        "source_hashes": {**source_hashes, "vitaldb_release_track_dictionary_sha256": file_sha256(release_dictionary)},
        **ref_hashes,
        **scope_metadata,
        "ordered_caseids": selected["caseid"].tolist(),
        "diagnostic": diagnostic,
        "extraction_code_sha256": file_sha256(Path(__file__)),
        "native_reader_sha256": file_sha256(Path(vitaldb_native.__file__)),
        "environment": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "vitaldb")},
    }
    digest = _digest(fingerprint)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    fingerprint_path = checkpoint_dir / "fingerprint.json"
    if fingerprint_path.exists():
        saved = json.loads(fingerprint_path.read_text())
        if saved.get("sha256") != digest or _digest(saved["payload"]) != digest:
            raise ArtifactCompatibilityError(f"Incompatible monitor-numeric extraction cache: {checkpoint_dir}")
    else:
        if any(checkpoint_dir.glob("*.json")):
            raise ArtifactCompatibilityError(f"Missing monitor-numeric fingerprint: {checkpoint_dir}")
        write_json(fingerprint_path, {"sha256": digest, "payload": fingerprint})

    payloads, pending = {}, []
    for caseid, subjectid, opstart, opend in identities.itertuples(index=False, name=None):
        source = inventory.cases[caseid]
        identity = _case_identity(caseid, subjectid, opstart, opend, source)
        checkpoint = checkpoint_dir / f"{caseid}.json"
        if checkpoint.exists():
            payloads[caseid] = _read_checkpoint(checkpoint, identity, digest, raw_dir / source["path"])
        else:
            pending.append((raw_dir, inventory.digest, inventory.release_sha256, source, identity, checkpoint, digest))
    reused = len(payloads)
    if workers == 1:
        for payload in map(_extract_case, pending):
            payloads[payload["identity"]["caseid"]] = payload
    elif pending:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            for payload in pool.map(_extract_case, pending):
                payloads[payload["identity"]["caseid"]] = payload
    ordered = [payloads[caseid] for caseid in selected["caseid"]]
    features = pd.concat([
        selected[IDENTITIES].reset_index(drop=True),
        pd.DataFrame([row["features"] for row in ordered], columns=NUMERIC_COLUMNS, dtype=np.float64),
    ], axis=1)
    diagnostics = pd.DataFrame(
        [record for row in ordered for record in row["diagnostics"]],
        columns=["caseid", "track", "source_present", *COUNTS],
    )
    missingness = diagnostics.assign(operative_available=diagnostics["operative_records"].gt(0),
                                    valid_available=diagnostics["valid_records"].gt(0)).groupby(
        "track", sort=False, as_index=False,
    ).agg(
        operations=("caseid", "size"), source_available=("source_present", "sum"),
        operative_available=("operative_available", "sum"), valid_available=("valid_available", "sum"),
        invalid_values=("invalid_values", "sum"), out_of_range=("out_of_range", "sum"),
        valid_records=("valid_records", "sum"),
    )
    missing_counts = features[list(NUMERIC_COLUMNS)].isna().sum()
    for index, statistic in enumerate(STATISTICS):
        missingness[f"missing_{statistic}"] = [int(missing_counts[spec.columns[index]]) for spec in TRACKS]

    if any(file_sha256(path) != ref_hashes[key] for key, path in (
        ("reference_matrix_sha256", reference_matrix),
        ("reference_sidecar_sha256", metadata_path_for(reference_matrix)),
        ("reference_roster_sha256", reference_roster),
    )) or file_sha256(eeg_catalog) != source_hashes["vitaldb_track_catalog_sha256"]:
        raise ArtifactCompatibilityError("Reference EEG input changed during numeric extraction")
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "numeric_features": output_dir / "monitor_numeric_features.csv",
        "diagnostics": output_dir / "monitor_numeric_extraction_counts.csv",
        "missingness": output_dir / "monitor_numeric_missingness.csv",
        "merged_matrix": output_dir / "aki_features_master_wide.csv",
    }
    for key, table in (("numeric_features", features), ("diagnostics", diagnostics), ("missingness", missingness)):
        write_csv(paths[key], table)
    _write_merged_matrix(reference_matrix, paths["merged_matrix"], reference, features, diagnostic=diagnostic)
    hashes = {key: file_sha256(path) for key, path in paths.items()}
    if metadata.get("diagnostic_trim") is None and diagnostic:
        metadata["diagnostic_trim"] = {"protocol": PROTOCOL, "operations": len(selected)}
        for scope, manifest in metadata["cohort_scopes"].items():
            manifest.update(build_cohort_manifest(reference, scope, "non_windowed"))
    metadata.update(
        data_path=str(paths["merged_matrix"]), data_sha256=hashes["merged_matrix"],
        available_columns=[*reference.columns, *NUMERIC_COLUMNS],
        monitor_numeric={
            "protocol": PROTOCOL, "columns": list(NUMERIC_COLUMNS), "diagnostic": diagnostic,
            **ref_hashes, **scope_metadata, "fingerprint_sha256": digest,
            "numeric_features_sha256": hashes["numeric_features"],
            "sha256": hashes,
        },
    )
    paths["matrix_sidecar"] = metadata_path_for(paths["merged_matrix"])
    write_json(paths["matrix_sidecar"], metadata)
    hashes["matrix_sidecar"] = file_sha256(paths["matrix_sidecar"])
    return {
        **{key: str(path) for key, path in paths.items()}, "sha256": hashes,
        "operations": len(selected), "reused_checkpoints": reused,
    }
