"""Build a verified inventory for the complete local PhysioNet VitalDB release."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable

from data_preparation import vitaldb_native as native
from data_preparation.artifact_metadata import file_sha256
from runtime_resources import available_cpu_count


def _clinical_clocks(path: Path) -> dict[int, tuple[float, float, float]]:
    clocks = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            caseid = int(row["caseid"])
            origin, start, stop, end = (
                float(row[key]) for key in ("casestart", "opstart", "opend", "caseend")
            )
            if caseid in clocks or origin != 0 or not 0 <= start < stop <= end or not math.isfinite(end):
                raise native.VitalDBSourceError(f"Invalid clinical clock for case {caseid}: {path}")
            clocks[caseid] = (start, stop, end)
    if clocks.keys() != native.CASE_IDS:
        raise native.VitalDBSourceError(f"Clinical data do not cover the complete release: {path}")
    return clocks


def _inventory_case(
    caseid: int, raw_dir: Path, checksum: str, clinical_clock: tuple[float, float, float],
) -> tuple[int, dict]:
    name = native.case_relative_path(caseid)
    path = raw_dir / name
    try:
        fingerprint = native.file_fingerprint(path)
        if file_sha256(path) != checksum:
            raise native.VitalDBSourceError(f"Checksum mismatch for {path}")
        recording = native.read_recording(path)
        if fingerprint != native.file_fingerprint(path):
            raise native.VitalDBSourceError(f"Case source changed while reading {path}")
        origin, start, stop, end = native.event_clock(recording)
        # clinical_data.csv records caseend at integer-second precision.
        for label, actual, expected, tolerance in zip(
            ("opstart", "opend", "caseend"), (start, stop, end), clinical_clock,
            (native.CLOCK_TOLERANCE_SECONDS, native.CLOCK_TOLERANCE_SECONDS, 1.0),
        ):
            if not math.isclose(actual, expected, abs_tol=tolerance, rel_tol=0):
                raise native.VitalDBSourceError(
                    f"Native EVENT {label} ({actual}) differs from clinical {label} ({expected})"
                )
        tracks = {name: native.track_metadata(track) for name, track in recording.trks.items()}
        return caseid, {
            "path": name, "bytes": fingerprint[2], "sha256": checksum,
            "origin": origin, "opstart": start, "opend": stop, "caseend": end,
            "tracks": tracks,
        }
    except (OSError, ValueError, native.VitalDBSourceError) as exc:
        raise native.VitalDBSourceError(f"Cannot inventory VitalDB case {caseid}: {exc}") from exc


def _collect_cases(results: Iterable[tuple[int, dict]]) -> dict[int, dict]:
    cases = {}
    for caseid, entry in results:
        cases[caseid] = entry
        if len(cases) % 250 == 0:
            print(f"Verified {len(cases)}/{len(native.CASE_IDS)} VitalDB recordings", flush=True)
    return cases


def build_inventory(raw_dir: Path, output: Path, workers: int) -> None:
    raw_dir, output = raw_dir.expanduser().resolve(), output.expanduser().resolve()
    if workers < 1:
        raise ValueError("Inventory workers must be positive")
    if output.is_relative_to(raw_dir):
        raise ValueError("Write the inventory outside the immutable VitalDB raw directory")
    release_digest, checksums = native.verified_release(raw_dir)
    clocks = _clinical_clocks(raw_dir / "clinical_data.csv")
    caseids = sorted(clocks)
    workers = min(workers, available_cpu_count(), len(caseids))
    hashes = [checksums[native.case_relative_path(caseid)] for caseid in caseids]
    if workers == 1:
        cases = _collect_cases(
            _inventory_case(caseid, raw_dir, digest, clocks[caseid])
            for caseid, digest in zip(caseids, hashes)
        )
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            cases = _collect_cases(pool.map(
                _inventory_case, caseids, [raw_dir] * len(caseids), hashes,
                [clocks[caseid] for caseid in caseids], chunksize=1,
            ))
    payload = {
        "schema_version": native.INVENTORY_SCHEMA_VERSION,
        "release_version": native.RELEASE_VERSION,
        "release_url": native.RELEASE_URL,
        "release_sha256": release_digest,
        "ancillary": {name: checksums[name] for name in native.ANCILLARY_FILES},
        "cases": cases,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=output.parent, prefix=f".{output.name}.", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Verified {len(cases)} VitalDB recordings and wrote {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Defaults to the inventory path for this raw directory.")
    parser.add_argument("--workers", type=int, default=min(8, available_cpu_count()))
    args = parser.parse_args()
    try:
        build_inventory(args.raw_dir, args.output or native.inventory_path(args.raw_dir), args.workers)
    except (OSError, KeyError, ValueError, native.VitalDBSourceError) as exc:
        parser.exit(1, f"VitalDB inventory: {exc}\n")


if __name__ == "__main__":
    main()
