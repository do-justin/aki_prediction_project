import os
import logging
import hashlib
import json
from importlib.metadata import version
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import time

from data_preparation.artifact_metadata import (
    STEP_01_COHORT_ARTIFACT,
    ArtifactCompatibilityError,
    read_versioned_csv,
    metadata_path_for,
)
from data_preparation.catch24 import CATCH24_OPTIONS, extract_catch24
from data_preparation.inputs import (
    COHORT_FILE, 
    CATCH_22_FILE,
    CATCH_22_ERROR_FILE,
    MANDATORY_WAVEFORMS, 
    WAVEFORM_SUBSTITUTIONS, 
    WIN_SEC,
    SLIDE_SEC,
    GENERATE_FULL_FEATURES,
    GENERATE_WINDOWED_FEATURES,
    FULL_FEATURE_TARGET_SR,
    CATCH_22_WINDOWED_FILE,
    RAW_DIR,
)
from data_preparation.waveform_processing import (
    WAVEFORM_SPECS, RESAMPLING_POLICY, process_signal, harmonize_sr,
)
from data_preparation.vitaldb_native import load_inventory, map_waveform, open_case, waveform_missing_code
from data_preparation.waveform_protocol import HARMONIZED_SAMPLING, waveform_sampling
from runtime_resources import available_cpu_count

COHORT_REQUIRED_COLUMNS = ["caseid", "opstart", "opend"]
EXTRACTION_PROTOCOL_VERSION = 4
NATIVE_SOURCE_POLICY = {
    "waveform_source": "physionet-vitaldb-1.0.0-native",
    "case_clock": "case_started_event",
    "operative_grid": "truncate_bounds_at_stored_rate",
    "packet_grid": "nearest_slot_half_ties_later_conflicts_missing",
    "accepted_rates_hz": {
        name: [100, 500] if name.startswith("SNUADC/") else [spec["native_sr"]]
        for name, spec in WAVEFORM_SPECS.items()
    },
}
COMPARATOR_TRACKS = tuple(dict.fromkeys(
    name for primary in MANDATORY_WAVEFORMS
    for name in (primary, *WAVEFORM_SUBSTITUTIONS.get(primary, ()))
))


def native_source_hashes(inventory) -> dict[str, str]:
    return {
        "vitaldb_inventory_sha256": inventory.digest,
        "vitaldb_waveform_release_sha256": inventory.release_sha256,
    }


def require_cohort_inventory(cohort_metadata: dict, inventory) -> None:
    saved = cohort_metadata.get("source_hashes", {})
    if any(saved.get(key) != value for key, value in native_source_hashes(inventory).items()):
        raise ArtifactCompatibilityError("The cohort was built with a different VitalDB inventory. "
                                         "Rebuild it in a fresh processed directory.")


def extraction_worker_count(task_count: int) -> int:
    """Bound extraction processes by affinity, cgroup quota, and pending work."""
    available = available_cpu_count()
    requested = int(os.getenv("AKI_EXTRACTION_WORKERS", str(available)))
    if requested < 1 or task_count < 1:
        raise ValueError("AKI_EXTRACTION_WORKERS and task_count must be positive.")
    return min(available, requested, task_count)


def build_extraction_fingerprint(
    cohort_df: pd.DataFrame, mode: str, *, source_hashes: dict | None = None,
) -> dict:
    """Identify signal inputs/settings before permitting checkpoint reuse."""
    roster = cohort_df[COHORT_REQUIRED_COLUMNS].sort_values("caseid").to_csv(index=False)
    code_files = [Path(__file__), Path(__file__).with_name("waveform_processing.py"),
                  Path(__file__).with_name("catch24.py"), Path(__file__).with_name("vitaldb_native.py")]
    sampling = waveform_sampling()
    fingerprint = {
        "extraction_protocol_version": EXTRACTION_PROTOCOL_VERSION,
        "mode": mode,
        "cohort_roster_sha256": hashlib.sha256(roster.encode()).hexdigest(),
        "code_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in code_files},
        "pycatch22_version": version("pycatch22"),
        "catch24_options": dict(CATCH24_OPTIONS),
        "vitaldb_version": version("vitaldb"),
        "source_policy": NATIVE_SOURCE_POLICY,
        "source_hashes": {key: value for key, value in (source_hashes or {}).items()
                          if key.startswith("vitaldb_")},
        "scipy_version": version("scipy"),
        "resampling_policy": dict(RESAMPLING_POLICY),
        "waveforms": list(MANDATORY_WAVEFORMS),
        "substitutions": WAVEFORM_SUBSTITUTIONS,
        "signal_specs": WAVEFORM_SPECS,
        "full_target_sr": None if sampling == HARMONIZED_SAMPLING else FULL_FEATURE_TARGET_SR,
        "window_seconds": WIN_SEC if mode == "windowed" else None,
        "slide_seconds": SLIDE_SEC if mode == "windowed" else None,
        "max_missing_fraction": 0.05,
        "invalid_sample_policy": "nonfinite_as_missing_interpolate_up_to_5_pct",
        "signal_validity_policy": "reject_empty_or_nonfinite_after_filtering_and_resampling",
        "missing_feature_policy": "preserve_nan",
        "invalid_descriptor_policy": "nonfinite_to_nan_float64_nan_propagating_aggregates_ddof_1",
    }
    if sampling == HARMONIZED_SAMPLING:
        code_path = Path(__file__).with_name("waveform_protocol.py")
        fingerprint["code_sha256"][code_path.name] = hashlib.sha256(code_path.read_bytes()).hexdigest()
        fingerprint["sampling_protocol"] = sampling
    return fingerprint


def load_processed_pairs(output_path: Path, error_path: Path, fingerprint: dict) -> set:
    """Fail closed on unidentified historical extraction outputs or duplicates."""
    output_path, error_path = Path(output_path), Path(error_path)
    if not output_path.exists() and not error_path.exists():
        return set()
    meta_path = metadata_path_for(output_path)
    if not meta_path.exists():
        raise ArtifactCompatibilityError(
            f"Waveform output {output_path} has no extraction fingerprint; use a fresh output root."
        )
    payload = json.loads(meta_path.read_text())
    if payload.get("extraction_fingerprint") != fingerprint:
        raise ArtifactCompatibilityError(
            f"Waveform extraction fingerprint mismatch for {output_path}; use a fresh output root."
        )
    if not output_path.exists():
        return set()
    existing = pd.read_csv(output_path)
    if existing[["caseid", "waveform"]].isna().any().any():
        raise ArtifactCompatibilityError(f"Missing case/channel identity in {output_path}.")
    if existing.duplicated(["caseid", "waveform"]).any():
        raise ArtifactCompatibilityError(f"Duplicate case/channel pairs in {output_path}.")
    return set(zip(existing["caseid"], existing["waveform"]))


def _save_mode_checkpoint(conf: dict, fingerprint: dict) -> None:
    """Atomically replace complete checkpoints, leaving feature NaNs intact.

    Snapshot replacement costs more I/O than append, but a killed writer can
    never leave a truncated feature record that looks like a valid NaN row.
    """
    output_path, error_path = Path(conf["file"]), Path(conf["error_file"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for key, path in (("features", output_path), ("errors", error_path)):
        records = conf[key]
        if records:
            frame = pd.DataFrame(records)
            columns = ["caseid", "waveform"] + [c for c in frame if c not in ("caseid", "waveform")]
            frame = frame[columns]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                existing = pd.read_csv(path, float_precision="round_trip")
                frame = pd.concat([existing, frame], ignore_index=True)
            if key == "features" and frame.duplicated(["caseid", "waveform"]).any():
                raise ArtifactCompatibilityError(f"Duplicate case/channel pairs in checkpoint {path}.")
            if key == "features":
                feature_columns = [column for column in frame if column not in ("caseid", "waveform")]
                # Serialize feature values consistently across checkpoint batches.
                frame[feature_columns] = frame[feature_columns].astype(np.float64)
            temporary = path.with_suffix(path.suffix + ".tmp")
            frame.to_csv(temporary, index=False, float_format="%.17g")
            temporary.replace(path)
            conf[key] = []
    payload = {"extraction_protocol_version": EXTRACTION_PROTOCOL_VERSION,
               "extraction_fingerprint": fingerprint,
               "error_file": str(error_path),
               "requested_caseids": conf.get("requested_caseids", []),
               "successful_pairs": len(conf["processed_pairs"]),
               "ecg_selected_leads": conf.get("ecg_selected_leads", {})}
    meta_path = metadata_path_for(output_path)
    temporary = meta_path.with_suffix(meta_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    temporary.replace(meta_path)

# Validation
if GENERATE_WINDOWED_FEATURES:
    assert WIN_SEC is not None and SLIDE_SEC is not None, "WIN_SEC and SLIDE_SEC must be set for windowed extraction."

def _process_segment(caseid: int, waveform_key: str, seg: np.ndarray, spec: dict) -> tuple[dict, dict]:
    """Extract both feature representations from the supplied operative grid."""
    timings = {}
    results = {}

    try:
        # 6. Treat all nonfinite samples as missing under the same 5% rule.
        if seg.size == 0:
            err = {'caseid': caseid, 'waveform': waveform_key, 'error': 'invalid_signal_empty'}
            return {'error': err}, timings
        invalid_mask = ~np.isfinite(seg)
        invalid_pct = np.mean(invalid_mask)
        if invalid_pct > 0.05:
            err = {'caseid': caseid, 'waveform': waveform_key, 'error': 'invalid_signal_gt_5_pct_nonfinite'}
            return {'error': err}, timings

        if invalid_pct > 0:
            x = np.arange(seg.size)
            seg = np.interp(x=x, xp=x[~invalid_mask], fp=seg[~invalid_mask])
        
        # 7. & 8. Filtering and Resampling
        seg, error_msg = process_signal(seg, spec, caseid, waveform_key)
        if error_msg:
            if error_msg.startswith(("filtering_error:", "resampling_error:")):
                raise RuntimeError(error_msg)
            err = {"caseid": caseid, "waveform": waveform_key, "error": error_msg}
            return {"error": err}, timings

        target_sr = spec['target_sr']

        # === FULL FEATURE EXTRACTION ===
        if GENERATE_FULL_FEATURES:
            start_full = time.perf_counter()
            if np.isnan(seg).all() or np.nanstd(seg) < 1e-6: 
                # Log error but don't fail the whole case if windowed might work (unlikely but possible)
                results['full'] = {'caseid': caseid, 'waveform': waveform_key, 'error': 'invalid_signal_flatline_or_all_nan'}
            else:
                # Harmonized extraction uses the same preprocessed samples as windowed extraction.
                seg_full = (seg if waveform_sampling() == HARMONIZED_SAMPLING
                            else harmonize_sr(seg, target_sr, FULL_FEATURE_TARGET_SR))
                if seg_full.size == 0 or not np.isfinite(seg_full).all():
                    results['full'] = {'caseid': caseid, 'waveform': waveform_key,
                                       'error': 'invalid_full_resampled_signal_empty_or_nonfinite'}
                else:
                    all_feature_results = extract_catch24(seg_full)
                    out = {n: v if np.isfinite(v) else np.nan
                           for n, v in zip(all_feature_results['names'], all_feature_results['values'])}
                    out['caseid'] = caseid
                    out['waveform'] = waveform_key
                    results['full'] = out
                
            timings['process_full'] = time.perf_counter() - start_full

        # === WINDOWED FEATURE EXTRACTION ===
        if GENERATE_WINDOWED_FEATURES:
            start_win = time.perf_counter()
            win_samp = int(WIN_SEC * target_sr)
            slide_samp = int(SLIDE_SEC * target_sr)
            
            if seg.size < win_samp:
                results['windowed'] = {'caseid': caseid, 'waveform': waveform_key, 'error': 'segment_too_short_for_window'}
            else:
                feats_list = []
                
                # Pre-calculate window indices
                window_starts = range(0, seg.size - win_samp + 1, slide_samp)
                
                for i in window_starts:
                    win = seg[i:i + win_samp]
                    is_valid = (not np.isnan(win).all()) and (np.nanstd(win) >= 1e-6)
                    
                    if is_valid:
                        all_feature_results = extract_catch24(win)
                        feats_list.append(all_feature_results)

                if not feats_list:
                    results['windowed'] = {'caseid': caseid, 'waveform': waveform_key, 'error': 'no_valid_windows_found'}
                else:
                    feature_names = feats_list[0]['names']
                    feature_values = [res['values'] for res in feats_list]
                    m = np.asarray(feature_values, dtype=np.float64)
                    m[~np.isfinite(m)] = np.nan
                    # Keep undefined-window propagation and sample SD unchanged.
                    # Float64 avoids overflow from finite float32-sized descriptors.
                    with np.errstate(over='ignore', invalid='ignore'):
                        out = {
                            **{f'{n}_mean': v for n, v in zip(feature_names, m.mean(0))},
                            **{f'{n}_std':  v for n, v in zip(feature_names, m.std(0, ddof=1))},
                            **{f'{n}_min':  v for n, v in zip(feature_names, m.min(0))},
                            **{f'{n}_max':  v for n, v in zip(feature_names, m.max(0))}
                        }
                    out = {n: v if np.isfinite(v) else np.nan for n, v in out.items()}
                    out['caseid'] = caseid
                    out['waveform'] = waveform_key
                    results['windowed'] = out

            timings['process_windowed'] = time.perf_counter() - start_win

        return results, timings

    except Exception as exc:
        raise RuntimeError(f"Catch24 failed for case {caseid}, waveform {waveform_key}: {exc}") from exc

def _native_comparator(recording, origin, caseid, opstart, opend, waveform_key):
    """Select and map the native signal before running the existing cleaning policy."""
    started = time.perf_counter()
    for name in (waveform_key, *WAVEFORM_SUBSTITUTIONS.get(waveform_key, ())):
        track = recording.trks.get(name)
        if track is not None and any(np.size(packet["val"]) for packet in track.recs):
            break
    else:
        return {"error": {"caseid": caseid, "waveform": waveform_key,
                          "error": "empty_signal_or_missing"}}, {}, {}

    rate = float(track.srate)
    if track.type != 1 or rate not in NATIVE_SOURCE_POLICY["accepted_rates_hz"][name]:
        raise ArtifactCompatibilityError(f"Case {caseid}, {name}: unsupported VitalDB waveform rate {rate}.")
    gain, offset = (track.gain, track.offset) if track.fmt > 2 else (1.0, 0.0)
    if not np.isfinite([gain, offset]).all() or gain == 0:
        raise ArtifactCompatibilityError(f"Case {caseid}, {name}: invalid waveform gain or offset.")
    start, stop = int(opstart * rate), int(opend * rate)
    values, observed_times, audit = map_waveform(
        track.recs, origin, start, stop, rate, gain, offset, 1.0,
        missing_code=waveform_missing_code(track),
    )
    del observed_times
    audit.update(source_track=name, native_rate_hz=rate, source_unit=track.unit,
                 missing_samples=int(np.count_nonzero(~np.isfinite(values))))
    load_time = time.perf_counter() - started
    result, timings = _process_segment(caseid, waveform_key, values,
                                       {**WAVEFORM_SPECS[name], "native_sr": rate})
    timings["load_case"] = load_time
    return result, timings, audit


def _restore_ecg_leads(inventory, complete: set, saved: dict[str, str]) -> dict[str, str]:
    """Rebuild the lead ledger if a checkpoint stopped between CSV and metadata writes."""
    primary = "SNUADC/ECG_II"
    leads = {}
    for caseid, waveform in complete:
        if waveform != primary:
            continue
        tracks = inventory.cases[int(caseid)]["tracks"]
        for name in (primary, *WAVEFORM_SUBSTITUTIONS.get(primary, ())):
            if tracks.get(name, {}).get("nonempty"):
                leads[str(caseid)] = name
                break
    if any(leads.get(caseid) != name for caseid, name in saved.items()):
        raise ArtifactCompatibilityError("The checkpoint ECG lead ledger differs from the native inventory.")
    return leads


def _init_native_worker(inventory):
    global _worker_inventory
    _worker_inventory = inventory


def _process_operation(task):
    caseid, start, end, channels = task
    names = tuple(dict.fromkeys(name for channel in channels
                                for name in (channel, *WAVEFORM_SUBSTITUTIONS.get(channel, ()))))
    recording, origin = open_case(_worker_inventory, caseid, names, start, end)
    return [_native_comparator(recording, origin, caseid, start, end, channel) for channel in channels]


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logging.info("Starting catch22 feature extraction...")

    # Define outputs based on configuration
    outputs_config = {}
    if GENERATE_FULL_FEATURES:
        outputs_config['full'] = {
            'file': CATCH_22_FILE,
            'error_file': CATCH_22_ERROR_FILE,
            'features': [],
            'errors': []
        }
    if GENERATE_WINDOWED_FEATURES:
        def _add_suffix(filepath, suffix):
            name, ext = os.path.splitext(filepath)
            return f"{name}{suffix}{ext}"
        
        outputs_config['windowed'] = {
            'file': CATCH_22_WINDOWED_FILE,
            'error_file': _add_suffix(CATCH_22_ERROR_FILE, '_windowed'),
            'features': [],
            'errors': []
        }

    for mode, conf in outputs_config.items():
        logging.info(f"Mode '{mode}': Output={conf['file']}, Error={conf['error_file']}")

    # Load Cohort
    try:
        cohort_df, cohort_metadata = read_versioned_csv(
            COHORT_FILE,
            artifact_role=STEP_01_COHORT_ARTIFACT,
            required_columns=COHORT_REQUIRED_COLUMNS,
        )
    except (FileNotFoundError, ArtifactCompatibilityError) as exc:
        raise SystemExit(str(exc)) from exc
    inventory = load_inventory(RAW_DIR)
    require_cohort_inventory(cohort_metadata, inventory)
    source_hashes = native_source_hashes(inventory)
    logging.info(f"Loaded {len(cohort_df)} cases from {COHORT_FILE}")

    if not outputs_config:
        raise ValueError("Enable at least one waveform feature branch.")

    # The verified source makes both successful features and signal-QC rejections resumable.
    processed_pairs_by_mode = {}
    for mode, conf in outputs_config.items():
        conf["fingerprint"] = build_extraction_fingerprint(cohort_df, mode, source_hashes=source_hashes)
        conf["requested_caseids"] = sorted(cohort_df["caseid"].tolist())
        processed_pairs = load_processed_pairs(conf["file"], conf["error_file"], conf["fingerprint"])
        conf["processed_pairs"] = processed_pairs
        errors_path = Path(conf["error_file"])
        if errors_path.exists():
            errors = pd.read_csv(errors_path, usecols=["caseid", "waveform"])
            if errors.isna().any().any() or errors.duplicated().any():
                raise ArtifactCompatibilityError(f"Invalid waveform failure checkpoint: {errors_path}")
            conf["failed_pairs"] = set(errors.itertuples(index=False, name=None))
            if not processed_pairs.isdisjoint(conf["failed_pairs"]):
                raise ArtifactCompatibilityError(f"Waveform successes and failures overlap: {errors_path}")
        else:
            conf["failed_pairs"] = set()
        metadata = metadata_path_for(conf["file"])
        saved_leads = json.loads(metadata.read_text()).get("ecg_selected_leads", {}) if metadata.exists() else {}
        conf["ecg_selected_leads"] = _restore_ecg_leads(
            inventory, processed_pairs | conf["failed_pairs"], saved_leads,
        )
        _save_mode_checkpoint(conf, conf["fingerprint"])
        processed_pairs_by_mode[mode] = processed_pairs | conf["failed_pairs"]
        logging.info(f"Mode '{mode}': Found {len(processed_pairs)} previously processed pairs.")

    # Group pending waveform pairs by operation so each recording is decoded once.
    complete = set.intersection(*processed_pairs_by_mode.values())
    cases_to_process = []
    for caseid, start, end in cohort_df[COHORT_REQUIRED_COLUMNS].itertuples(index=False, name=None):
        channels = tuple(name for name in MANDATORY_WAVEFORMS if (caseid, name) not in complete)
        if channels:
            cases_to_process.append((int(caseid), float(start), float(end), channels))
    if not cases_to_process:
        logging.info("All pairs processed in all enabled modes. Nothing to do.")
        return

    cases_to_process.sort(key=lambda task: (-(task[2] - task[1]), task[0]))
    pair_count = sum(len(task[3]) for task in cases_to_process)
    logging.info("%s waveform pairs in %s operations to process.", pair_count, len(cases_to_process))
    num_processes = extraction_worker_count(len(cases_to_process))
    checkpoint_pairs = int(os.getenv("AKI_EXTRACTION_CHECKPOINT_PAIRS", "32"))
    if checkpoint_pairs < 1:
        raise ValueError("AKI_EXTRACTION_CHECKPOINT_PAIRS must be positive.")
    
    logging.info(f"Using {num_processes} worker processes.")
    
    completed = 0
    with Pool(processes=num_processes, initializer=_init_native_worker, initargs=(inventory,)) as pool:
        with tqdm(total=pair_count, desc="Extracting Features") as pbar:
            for operation in pool.imap_unordered(_process_operation, cases_to_process):
                for result, _timing, source in operation:
                    for mode, conf in outputs_config.items():
                        row = result["error"] if "error" in result else result[mode]
                        pair = (row["caseid"], row["waveform"])
                        if pair in conf["processed_pairs"] or pair in conf["failed_pairs"]:
                            continue
                        if row["waveform"] == "SNUADC/ECG_II" and source:
                            conf["ecg_selected_leads"][str(row["caseid"])] = source["source_track"]
                        if "error" in row:
                            conf["errors"].append(row)
                            conf["failed_pairs"].add(pair)
                        else:
                            conf["features"].append(row)
                            conf["processed_pairs"].add(pair)
                    completed += 1
                    if completed % checkpoint_pairs == 0:
                        for conf in outputs_config.values():
                            _save_mode_checkpoint(conf, conf["fingerprint"])
                    pbar.update()

    for conf in outputs_config.values():
        _save_mode_checkpoint(conf, conf["fingerprint"])

    logging.info("Processing complete.")

if __name__ == "__main__":
    main()
