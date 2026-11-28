"""Compare the frozen VitalDB track cache and native packets without reading outcomes.

Run from the repository root with pycatch22 1.0.2 and vitaldb 1.0.0::

    python -B -m scripts.audit_vitaldb_native --raw-root RAW --eeg-processed PROCESSED \
        --inventory INVENTORY --alternate-reader EXTRACTED_WHEEL_DIRECTORY

The optional alternate directory contains the unpacked VitalDB and WFDB wheels.
Without an inventory, the mapping probe uses the native EVENT case origin
and the production packet mapper. With an inventory, it verifies the production
reader path as well. All inputs are read-only. JSON goes to stdout or a new file
under /tmp. This audit does not establish interchangeability between sources.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib.metadata
import importlib.util
import json
from multiprocessing import get_context
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import vitaldb
from vitaldb import dataset

from data_preparation.artifact_metadata import file_sha256
from data_preparation.waveform_processing import WAVEFORM_SPECS
from runtime_resources import available_cpu_count


TRACKS = (*WAVEFORM_SPECS, "BIS/EEG1_WAV", "BIS/EEG2_WAV", "BIS/SQI", "BIS/BIS")
W4 = ("SNUADC/PLETH", "SNUADC/ECG_II", "Primus/CO2", "Primus/AWP")
ANCHORS = (184, 1982, 3381)
SOURCE_CACHE = "eeg_legacy_track_cache"
_worker_inputs = None
OPERATIVE_COLUMNS = ("caseid", "casestart", "caseend", "opstart", "opend")


def deny_network(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname"}:
        raise RuntimeError(f"Network attempt during read-only audit: {event}")


def verify_file(path: Path, expected: str) -> str:
    digest = file_sha256(path)
    if digest != expected:
        raise ValueError(f"Input checksum mismatch: {path}")
    return digest


def alternate_decoder(root: Path):
    reader = root / "vitaldb/utils.py"
    dist = next(d for d in importlib.metadata.distributions(path=[str(root)])
                if d.metadata["Name"].lower() == "vitaldb")
    spec = importlib.util.spec_from_file_location("vitaldb_audit_alternate", reader)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(root))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(root))
    return module.VitalFile, {"version": dist.version, "source_sha256": file_sha256(reader)}


def select_cases(clinical, catalog, hashes, requested, count):
    if requested:
        return [(caseid, "requested") for caseid in dict.fromkeys(requested)]
    complete = set.intersection(*(set(catalog.loc[
        catalog.tname.eq(track) & catalog.tid.isin(hashes), "caseid"]) for track in W4))
    eligible = clinical.loc[clinical.index.isin(complete)].copy()
    valid_times = (np.isfinite(eligible.opstart) & np.isfinite(eligible.opend)
                   & eligible.opstart.ge(0) & eligible.opend.gt(eligible.opstart))
    eligible = eligible[valid_times]
    ordered = eligible.assign(duration=eligible.opend - eligible.opstart).reset_index()
    ordered = ordered.sort_values(["duration", "caseid"], kind="stable").caseid.to_numpy()
    chosen = []
    for i, stratum in enumerate(np.array_split(ordered, 3), start=1):
        available = stratum[~np.isin(stratum, ANCHORS)]
        if len(available) < count:
            raise ValueError(f"Duration tertile {i} has only {len(available)} eligible cases")
        midpoint = ((np.arange(count) + 0.5) * len(available) / count).astype(int)
        chosen.extend((int(caseid), f"duration_tertile_{i}") for caseid in available[midpoint])
    return chosen + [(caseid, "predefined_anchor") for caseid in ANCHORS]


def load_legacy(caseid, track, rate, case_catalog, path, expected):
    """Run the actual pinned vendor APIs with their one track URL bound to a file."""
    match = case_catalog.loc[case_catalog.tname.str.endswith(track), "tid"]
    tid = str(match.iloc[0])
    if not re.fullmatch(r"[0-9a-f]{40}", tid):
        raise ValueError(f"Unexpected track identifier: {tid}")
    verify_file(path, expected)
    read_csv = pd.read_csv
    export = {}
    decode_paths = []

    def read_local(url, *args, **kwargs):
        if url != f"https://api.vitaldb.net/{tid}":
            raise RuntimeError(f"Unexpected URL in legacy oracle: {url}")
        frame = read_csv(path, *args, **kwargs)
        dt = frame.iloc[:, 0].dropna()
        export.update(rows=len(frame), time_rows=[[int(i), float(t)] for i, t in dt.items()])
        decode_paths.append(path)
        return frame

    start = perf_counter()
    with patch.object(pd, "read_csv", read_local), patch.object(dataset, "dftrks", case_catalog):
        values = dataset.load_case(caseid, track, interval=1 / rate).reshape(-1)
    if not decode_paths or values.size == 0:
        raise ValueError(f"The pinned oracle could not read archived export {tid}")
    return values, {"tid": tid, "sha256": expected, "bytes": path.stat().st_size,
                    "legacy_grid_samples": len(values), "decode_seconds": perf_counter() - start, **export}


def track_record(track, origin):
    if track is None:
        return None
    clock = hashlib.sha256()
    content = hashlib.sha256()
    samples = 0
    first, last = None, None
    for record in track.recs:
        dt = float(record["dt"])
        clock.update(np.float64(dt).tobytes())
        values = np.asarray(record["val"])
        if np.issubdtype(values.dtype, np.number):
            values = np.asarray(values, dtype="<f8")
        else:
            values = np.asarray(values, dtype="U")
        content.update(np.uint64(values.size).tobytes())
        content.update(values.tobytes())
        samples += values.size
        first = dt if first is None else min(first, dt)
        last = dt if last is None else max(last, dt)
    return {
        "type": int(track.type), "format": int(track.fmt), "rate_hz": float(track.srate),
        "unit": str(track.unit), "gain": float(track.gain), "offset": float(track.offset),
        "packets": len(track.recs), "samples": samples, "first_record_s": None if first is None else first-origin,
        "last_record_s": None if last is None else last-origin, "record_times_sha256": clock.hexdigest(),
        "packet_values_sha256": content.hexdigest(),
    }


def longest_gap(values):
    missing = ~np.isfinite(values)
    edges = np.flatnonzero(np.diff(missing, prepend=False, append=False))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def array_difference(left, right):
    left = np.asarray(left)
    right = np.asarray(right)
    count = min(len(left), len(right))
    left_mask = np.isfinite(left[:count])
    right_mask = np.isfinite(right[:count])
    both = left_mask & right_mask
    result = {
        "left_count": len(left), "right_count": len(right), "overlap_slots": count,
        "left_finite": int(np.isfinite(left).sum()), "right_finite": int(np.isfinite(right).sum()),
        "left_missing_fraction": float(np.mean(~np.isfinite(left))) if len(left) else None,
        "left_longest_missing_run": longest_gap(left), "right_longest_missing_run": longest_gap(right),
        "right_missing_fraction": float(np.mean(~np.isfinite(right))) if len(right) else None,
        "finite_mask_disagreement": int((left_mask ^ right_mask).sum()), "both_finite": int(both.sum()),
    }
    if both.any():
        x, y = left[:count][both], right[:count][both]
        delta = y - x
        result.update(
            exact_values=int(np.count_nonzero(x == y)),
            close_values=int(np.isclose(x, y, rtol=1e-5, atol=1e-8).sum()),
            mean_abs_error=float(np.abs(delta).mean()),
            rms_error=float(np.sqrt(np.square(delta).mean())),
            max_abs_error=float(np.abs(delta).max()),
            left_range=[float(x.min()), float(x.max())], right_range=[float(y.min()), float(y.max())],
        )
    return result


def extract(caseid, track, samples, spec):
    from data_preparation import step_02_catch_22 as extraction

    filtered = []
    filter_times = []
    process_signal = extraction.process_signal

    def save_preprocessing(*args):
        started = perf_counter()
        result, error = process_signal(*args)
        filter_times.append(perf_counter() - started)
        if error is None:
            filtered.append(result)
        return result, error

    with (
        patch.object(extraction, "process_signal", save_preprocessing),
        patch.object(extraction, "GENERATE_FULL_FEATURES", True),
        patch.object(extraction, "GENERATE_WINDOWED_FEATURES", True),
    ):
        features, timings = extraction._process_segment(caseid, track, samples, spec)
    timings["filter_and_resample"] = sum(filter_times)
    return features, timings, filtered[0] if filtered else None


def compare_features(left, right):
    result = {}
    for branch in ("full", "windowed"):
        left_branch = left.get(branch, left.get("error", {}))
        right_branch = right.get(branch, right.get("error", {}))
        errors = [left_branch.get("error"), right_branch.get("error")]
        keys = sorted((left_branch.keys() & right_branch.keys()) - {"caseid", "waveform", "error"})
        result[branch] = {"errors": errors, "shared_descriptors": len(keys)}
        if keys:
            left_values = np.asarray([left_branch[k] for k in keys], dtype=float)
            right_values = np.asarray([right_branch[k] for k in keys], dtype=float)
            result[branch].update(array_difference(left_values, right_values))
            finite = np.isfinite(left_values) & np.isfinite(right_values)
            differs = finite & ~np.isclose(left_values, right_values, rtol=1e-5, atol=1e-8)
            result[branch]["descriptor_names_outside_tolerance"] = [
                name for name, changed in zip(keys, differs) if changed
            ]
    return result


def first_difference(raw, clock):
    if raw["left_count"] != raw["right_count"]:
        return "operative_coverage"
    if raw["finite_mask_disagreement"]:
        return "operative_finite_mask"
    if raw.get("both_finite", 0) != raw.get("close_values", 0):
        return "operative_physical_values"
    if clock and clock["max_abs_s"] > 1e-6:
        return "packet_time_vs_regular_grid"
    return "none_detected_at_reported_tolerances"


def timing_difference(times, values, start, rate):
    mask = np.isfinite(times) & np.isfinite(values)
    if not mask.any():
        return None
    expected = (start + np.flatnonzero(mask)) / rate
    delta = times[mask] - expected
    return {"compared": int(mask.sum()), "median_s": float(np.median(delta)),
            "p95_abs_s": float(np.quantile(np.abs(delta), 0.95)), "max_abs_s": float(np.abs(delta).max())}


def compare_case(caseid, group, operation, raw_root, case_catalog, hashes, eeg_processed, release,
                 inventory, alternate, skip_features):
    from data_preparation.vitaldb_native import (
        EVENT_TRACK, event_clock, map_waveform, open_case, waveform_missing_code,
    )

    path = raw_root / "vital_files" / f"{caseid:04d}.vital"
    recording_sha = verify_file(path, release[path.relative_to(raw_root).as_posix()])
    opstart, opend = float(operation.opstart), float(operation.opend)
    pinned_start = perf_counter()
    requested_tracks = [*TRACKS, EVENT_TRACK]
    pinned = vitaldb.VitalFile(str(path), track_names=requested_tracks)
    pinned_seconds = perf_counter() - pinned_start
    if inventory is None:
        recording, origin = pinned, event_clock(pinned)[0]
        production_seconds = None
    else:
        native_start = perf_counter()
        recording, origin = open_case(inventory, caseid, list(TRACKS), opstart, opend)
        production_seconds = perf_counter() - native_start
    modern = None
    alternate_seconds = None
    if alternate is not None:
        alternate_start = perf_counter()
        modern = alternate(str(path), track_names=requested_tracks)
        alternate_seconds = perf_counter() - alternate_start
    checkpoint_file = eeg_processed / "eeg_extraction_checkpoints" / f"{caseid}.json"
    checkpoint = json.loads(checkpoint_file.read_text()) if checkpoint_file.is_file() else None
    event_origin, event_start, event_end, event_case_end = event_clock(recording)
    row = {
        "caseid": caseid, "selection": group, "clinical_clock": operation.to_dict(),
        "native_event_clock": {"origin": event_origin, "opstart": event_start,
                               "opend": event_end, "caseend": event_case_end},
        "native_sha256": recording_sha, "native_bytes": path.stat().st_size, "production_origin": origin,
        "pinned_decoder_start": pinned.dtstart, "pinned_decoder_end": pinned.dtend,
        "alternate_decoder_start": modern.dtstart if modern is not None else None,
        "alternate_decoder_end": modern.dtend if modern is not None else None,
        "seconds": {"pinned_decode": pinned_seconds, "native_open": production_seconds,
                    "alternate_decode": alternate_seconds},
        "tracks": {},
    }
    for name in TRACKS:
        track = recording.trks.get(name)
        pinned_info = track_record(pinned.trks.get(name), origin)
        native_info = pinned_info if inventory is None else track_record(track, origin)
        alt_info = track_record(modern.trks.get(name), origin) if modern is not None else None
        item = {
            "catalog_present": bool(case_catalog.tname.eq(name).any()),
            "pinned": pinned_info, "native": native_info, "alternate": alt_info,
            "native_and_pinned_records_equal": native_info == pinned_info,
            "alternate_and_pinned_records_equal": alt_info == pinned_info if modern is not None else None,
        }
        row["tracks"][name] = item
        # EEG and SQI have no sealed comparison CSV in the strict W4 cache.
        if name not in WAVEFORM_SPECS:
            continue
        spec = WAVEFORM_SPECS[name]
        rate = spec["native_sr"]
        matches = case_catalog.loc[case_catalog.tname.str.endswith(name), "tid"]
        if matches.empty or matches.iloc[0] not in hashes:
            item["legacy_availability"] = "no_verified_track_export"
            continue
        tid = matches.iloc[0]
        csv_path = eeg_processed / SOURCE_CACHE / f"{tid}.csv.gz"
        legacy, legacy_info = load_legacy(caseid, name, rate, case_catalog, csv_path, hashes[tid])
        item["legacy"] = {**legacy_info, "rate_hz": rate, "unit_assumed": spec["unit"].strip()}
        if track is None or not track.recs:
            item["first_difference"] = "native_track_unavailable"
            continue
        source_rate = float(track.srate)
        start, stop = int(opstart * source_rate), int(opend * source_rate)
        legacy_segment = legacy[int(opstart * rate):int(opend * rate)]
        native_start = perf_counter()
        gain, offset = (track.gain, track.offset) if track.fmt > 2 else (1, 0)
        mapped, times, mapping = map_waveform(
            track.recs, origin, start, stop, source_rate, gain, offset, 1.0,
            missing_code=waveform_missing_code(track),
        )
        item["native_grid_seconds"] = perf_counter() - native_start
        item["native_grid"] = mapping
        clock = timing_difference(times, mapped, start, source_rate)
        item["packet_time_minus_native_nominal_slot"] = clock
        if source_rate == rate:
            raw = array_difference(legacy_segment, mapped)
            item.update(operative_samples=raw, first_difference=first_difference(raw, clock))
        else:
            item["first_difference"] = "stored_native_rate_differs_from_legacy_requested_rate"
            item["operative_sample_counts"] = {"legacy": len(legacy_segment), "native": len(mapped)}
        if skip_features:
            continue
        left, left_seconds, left_filtered = extract(caseid, name, legacy_segment, spec)
        right, right_seconds, right_filtered = extract(
            caseid, name, mapped, {**spec, "native_sr": source_rate},
        )
        item["features"] = compare_features(left, right)
        item["feature_seconds"] = {"legacy": left_seconds, "native": right_seconds}
        if left_filtered is not None and right_filtered is not None:
            item["filtered_samples"] = array_difference(left_filtered, right_filtered)
        if checkpoint and checkpoint.get("sources", {}).get(tid) == hashes[tid]:
            item["oracle_vs_strict_checkpoint"] = compare_features(left, checkpoint["results"].get(name, {}))
    return row


def initialize_worker(*inputs):
    global _worker_inputs
    _worker_inputs = inputs


def compare_selected(case):
    clinical, catalog, raw_root, hashes, processed, release, inventory, alternate, skip_features = _worker_inputs
    caseid, group = case
    result = compare_case(caseid, group, clinical.loc[caseid], raw_root, catalog[catalog.caseid.eq(caseid)],
                          hashes, processed, release, inventory, alternate, skip_features)
    print(f"Audited VitalDB case {caseid}", file=sys.stderr, flush=True)
    return result


def feature_summary(tracks, key):
    result = {}
    for branch in ("full", "windowed"):
        checked = [track[key][branch] for track in tracks if key in track]
        result[branch] = {
            "compared": len(checked),
            "different_error_status": sum(row["errors"][0] != row["errors"][1] for row in checked),
            "both_accepted": sum(not any(row["errors"]) and row["shared_descriptors"] > 0 for row in checked),
            "different_descriptors": sum(
                bool(row.get("descriptor_names_outside_tolerance") or row.get("finite_mask_disagreement"))
                for row in checked
            ),
        }
    return result


def summarize(cases):
    result = {}
    for name in TRACKS:
        tracks = [case["tracks"][name] for case in cases]
        expected = [t["catalog_present"] for t in tracks]
        nonempty = [bool(t["native"] and t["native"]["samples"]) for t in tracks]
        matched = [t for t in tracks if "operative_samples" in t]
        result[name] = {
            "catalog_available": sum(expected), "native_nonempty": sum(nonempty),
            "catalog_only": sum(e and not n for e, n in zip(expected, nonempty)),
            "native_only": sum(n and not e for e, n in zip(expected, nonempty)),
            "legacy_exports_compared": len(matched),
            "operative_finite_mask_equal": sum(
                t["operative_samples"]["finite_mask_disagreement"] == 0
                and t["operative_samples"]["left_count"] == t["operative_samples"]["right_count"]
                for t in matched
            ),
            "feature_comparison": feature_summary(tracks, "features"),
            "legacy_checkpoint_replay": feature_summary(tracks, "oracle_vs_strict_checkpoint"),
            "alternate_reader_record_disagreements": sum(
                t["alternate_and_pinned_records_equal"] is False for t in tracks
            ),
        }
    return result


def reconcile_inventory(inventory, catalog):
    reconciled = {}
    for name in TRACKS:
        expected = set(catalog.loc[catalog.tname.eq(name), "caseid"])
        observed = inventory.available_cases(name)
        reconciled[name] = {
            "catalog_available": len(expected),
            "native_nonempty": len(observed),
            "catalog_only_caseids": sorted(int(caseid) for caseid in expected - observed),
            "native_only_caseids": sorted(observed - expected),
        }
    return reconciled


def emit(result, path):
    if path is None:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    parent = path.parent.resolve(strict=True)
    if not parent.is_relative_to(Path("/tmp")):
        raise ValueError("Audit output must be in scratch storage under /tmp")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent) as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
        file.flush()
        os.link(file.name, parent / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--eeg-processed", type=Path, required=True)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--alternate-reader", type=Path)
    parser.add_argument("--case-id", type=int, action="append", help="Override the duration-tertile sample.")
    parser.add_argument("--per-tertile", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-features", action="store_true", help="Run only source and grid checks.")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if min(options.per_tertile, options.workers) < 1:
        parser.error("--per-tertile and --workers must be positive")
    versions = {name: importlib.metadata.version(name) for name in ("vitaldb", "pycatch22", "numpy", "pandas", "scipy")}
    if versions["vitaldb"] != "1.0.0" or versions["pycatch22"] != "1.0.2":
        parser.error("Activate the locked EEG environment (vitaldb 1.0.0 and pycatch22 1.0.2)")
    sys.addaudithook(deny_network)
    source_dir = Path(__file__).resolve().parents[1] / "data_preparation"
    code_paths = [Path(__file__), *(source_dir / name for name in (
        "vitaldb_native.py", "step_02_catch_22.py", "waveform_processing.py", "catch24.py",
    ))]
    code_digests = {path.name: file_sha256(path) for path in code_paths}
    raw_root = options.raw_root.resolve(strict=True)
    processed = options.eeg_processed.resolve(strict=True)
    catalog_path = processed / "eeg_source_tracks.csv"
    release_path = raw_root / "SHA256SUMS.txt"
    hash_path = processed / "eeg_track_source_hashes.json"
    metadata = json.loads((processed / "aki_pleth_ecg_co2_awp_inf.csv.metadata.json").read_text())
    fingerprint = metadata["extraction_fingerprint"]
    catalog_digest = verify_file(catalog_path, fingerprint["track_catalog_sha256"])
    release_digest = verify_file(release_path, fingerprint["waveform_release_sha256"])
    release = {name: digest for digest, name in (line.split(maxsplit=1) for line in release_path.read_text().splitlines())}
    clinical_path = raw_root / "clinical_data.csv"
    clinical_digest = verify_file(clinical_path, release[clinical_path.name])
    clinical = pd.read_csv(clinical_path, usecols=OPERATIVE_COLUMNS).set_index("caseid", verify_integrity=True)
    catalog = pd.read_csv(catalog_path, usecols=["caseid", "tname", "tid"], dtype={"tid": str})
    hashes = json.loads(hash_path.read_text())
    selected = select_cases(clinical, catalog, hashes, options.case_id, options.per_tertile)
    inventory = None
    if options.inventory is not None:
        from data_preparation.vitaldb_native import load_inventory

        with patch.dict(os.environ, {"AKI_VITALDB_INVENTORY": str(options.inventory.resolve(strict=True))}):
            inventory = load_inventory(raw_root)
    alternate, alternate_provenance = (None, None)
    if options.alternate_reader is not None:
        alternate, alternate_provenance = alternate_decoder(options.alternate_reader)
    inputs = clinical, catalog, raw_root, hashes, processed, release, inventory, alternate, options.skip_features
    workers = min(options.workers, len(selected), available_cpu_count())
    if workers == 1:
        initialize_worker(*inputs)
        cases = [compare_selected(case) for case in selected]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("fork"),
                                 initializer=initialize_worker, initargs=inputs) as pool:
            cases = list(pool.map(compare_selected, selected))
    emit({
        "format_version": 1,
        "scope": "production_bridge" if inventory is not None else "packet_mapper_probe",
        "sampling": "explicit_case_ids" if options.case_id else
                    "duration_tertiles_equal_rank_midpoints_plus_predefined_anchors",
        "versions": versions, "alternate_reader": alternate_provenance,
        "code_sha256": code_digests,
        "inputs": {"release_sha256": release_digest, "clinical_sha256": clinical_digest,
                   "catalog_sha256": catalog_digest, "export_manifest_sha256": file_sha256(hash_path),
                   "inventory_sha256": file_sha256(options.inventory) if options.inventory else None},
        "tolerance": {"rtol": 1e-5, "atol": 1e-8},
        "summary": summarize(cases), "cases": cases,
        "release_catalog_reconciliation": reconcile_inventory(inventory, catalog) if inventory else None,
    }, options.output)


if __name__ == "__main__":
    main()
