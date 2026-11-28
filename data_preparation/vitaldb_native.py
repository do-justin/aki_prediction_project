"""Verified, local-only access to the PhysioNet VitalDB 1.0.0 release."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from struct import error as StructError
from typing import Iterable

import numpy as np
import vitaldb

from data_preparation.artifact_metadata import file_sha256


RELEASE_VERSION = "1.0.0"
RELEASE_URL = "https://physionet.org/content/vitaldb/1.0.0/"
RELEASE_SHA256 = "874732d0548b5ba4de2efe851375c4f25f45488a2a19c771e2f9ab0288a5de1d"
CASE_IDS = frozenset(range(1, 6389))
ANCILLARY_FILES = (
    "LICENSE.txt", "clinical_data.csv", "clinical_parameters.csv", "lab_data.csv",
    "lab_parameters.csv", "track_names.csv",
)
INVENTORY_SCHEMA_VERSION = 1
EVENT_TRACK = "EVENT"
EVENT_NAMES = ("Case started", "Surgery started", "Surgery finished", "Case finished")
CLOCK_TOLERANCE_SECONDS = 1e-5

# The .vital format reserves these integer codes for missing samples. Check the
# digital code before applying physical gain and offset.
INTEGER_MISSING_CODES = {
    3: -128, 4: 255, 5: -32768, 6: 65535, 7: -2147483648, 8: 4294967295,
}


class VitalDBSourceError(RuntimeError):
    """The local waveform source does not match its verified inventory."""


def case_relative_path(caseid: int) -> str:
    return f"vital_files/{caseid:04d}.vital"


def inventory_path(raw_dir: str | Path) -> Path:
    override = os.environ.get("AKI_VITALDB_INVENTORY")
    if override:
        return Path(override).expanduser()
    return Path(raw_dir).expanduser().parent / f"vitaldb-{RELEASE_VERSION}.inventory.json"


@dataclass(frozen=True)
class VitalDBInventory:
    raw_dir: Path
    digest: str
    release_sha256: str
    cases: dict[int, dict]

    def available_cases(self, name: str) -> set[int]:
        return {
            caseid for caseid, entry in self.cases.items()
            if entry["tracks"].get(name, {}).get("nonempty", False)
        }


def verified_release(raw_dir: Path) -> tuple[str, dict[str, str]]:
    """Check the release's immutable checksum catalogue and ancillary inputs."""
    catalog = raw_dir / "SHA256SUMS.txt"
    try:
        contents = catalog.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if digest != RELEASE_SHA256:
            raise VitalDBSourceError(f"Unexpected VitalDB {RELEASE_VERSION} checksum catalogue at {catalog}")
        checksums = {}
        for line in contents.decode("ascii").splitlines():
            checksum, filename = line.split(maxsplit=1)
            filename = filename.lstrip("*")
            if len(checksum) != 64 or filename in checksums:
                raise ValueError("Invalid or duplicate checksum entry")
            checksums[filename] = checksum
        expected = set(ANCILLARY_FILES) | {case_relative_path(caseid) for caseid in CASE_IDS}
        if checksums.keys() != expected:
            raise ValueError("Unexpected release file coverage")
        for filename in ANCILLARY_FILES:
            if file_sha256(raw_dir / filename) != checksums[filename]:
                raise VitalDBSourceError(f"VitalDB release checksum mismatch for {raw_dir / filename}")
    except (OSError, ValueError) as exc:
        raise VitalDBSourceError(f"Cannot verify the VitalDB release at {raw_dir}: {exc}") from exc
    return digest, checksums


def load_inventory(raw_dir: str | Path) -> VitalDBInventory:
    """Load the frozen catalogue and verify its coverage of the local release."""
    path = inventory_path(raw_dir)
    raw_dir = Path(raw_dir).expanduser().resolve()
    try:
        contents = path.read_bytes()
        payload = json.loads(contents)
        release_digest, checksums = verified_release(raw_dir)
        if (payload["schema_version"] != INVENTORY_SCHEMA_VERSION
                or payload["release_version"] != RELEASE_VERSION
                or payload["release_url"] != RELEASE_URL
                or payload["release_sha256"] != release_digest
                or payload["ancillary"] != {name: checksums[name] for name in ANCILLARY_FILES}):
            raise ValueError("Inventory version or release digest differs")
        cases = {int(key): value for key, value in payload["cases"].items()}
        if cases.keys() != CASE_IDS or len(cases) != len(payload["cases"]):
            raise ValueError("Inventory does not cover the full release")
        for caseid, entry in cases.items():
            filename = case_relative_path(caseid)
            clock = tuple(entry[key] for key in ("origin", "opstart", "opend", "caseend"))
            if (
                entry["path"] != filename or entry["sha256"] != checksums[filename]
                or not all(map(math.isfinite, clock))
                or clock[0] <= 0 or not 0 <= clock[1] < clock[2] <= clock[3]
                or not entry["tracks"][EVENT_TRACK]["nonempty"]
                or any(type(track["nonempty"]) is not bool for track in entry["tracks"].values())
                or (raw_dir / filename).stat().st_size != entry["bytes"]
            ):
                raise ValueError(f"Invalid source metadata or file size for case {caseid}")
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
        raise VitalDBSourceError(
            f"Cannot use the local VitalDB inventory at {path}: {exc}. "
            "Build it with python -m data_preparation.vitaldb_inventory."
        ) from exc
    return VitalDBInventory(raw_dir, hashlib.sha256(contents).hexdigest(), release_digest, cases)


def event_clock(recording) -> tuple[float, float, float, float]:
    """Read the case origin and relative surgery/recording bounds from EVENT."""
    event = recording.trks.get(EVENT_TRACK)
    if event is None or event.type != 5 or len(event.recs) != len(EVENT_NAMES):
        raise VitalDBSourceError("Missing or invalid native EVENT track")
    try:
        stamps = {}
        for record in event.recs:
            label = record["val"]
            if label in stamps:
                raise ValueError("Duplicate EVENT label")
            stamps[label] = float(record["dt"])
        origin, start, stop, end = (stamps[label] for label in EVENT_NAMES)
        if not all(map(math.isfinite, (origin, start, stop, end))) or not 0 < origin <= start < stop <= end:
            raise ValueError("Nonfinite or unordered EVENT timestamps")
    except (KeyError, TypeError, ValueError) as exc:
        raise VitalDBSourceError(f"Invalid native EVENT clock: {exc}") from exc
    return origin, start - origin, stop - origin, end - origin


def track_metadata(track) -> dict:
    nonempty = any(np.size(record["val"]) > 0 for record in track.recs)
    return {
        "nonempty": nonempty,
        "records": len(track.recs),
        "rate_hz": float(track.srate),
        "type": int(track.type),
        "format": int(track.fmt),
        "unit": str(track.unit),
    }


def read_recording(path: Path, names: Iterable[str] | None = None):
    try:
        tracks = None if names is None else list(dict.fromkeys((*names, EVENT_TRACK)))
        recording = vitaldb.VitalFile([])
        # The constructor drops load_vital's status and can return partial tracks.
        decoded = recording.load_vital(str(path), track_names=tracks)
    except (OSError, StructError, ValueError) as exc:
        raise VitalDBSourceError(f"Cannot decode local VitalDB recording {path}: {exc}") from exc
    if not decoded:
        raise VitalDBSourceError(f"VitalDB decoder did not finish reading {path}")
    return recording


def file_fingerprint(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def open_case(
    inventory: VitalDBInventory, caseid: int, names: Iterable[str], opstart: float, opend: float,
) -> tuple[vitaldb.VitalFile, float]:
    """Verify and decode requested tracks once, using the case-wide EVENT clock."""
    entry = inventory.cases.get(caseid)
    if entry is None:
        raise VitalDBSourceError(f"Case {caseid} is absent from the VitalDB inventory")
    names = (names,) if isinstance(names, str) else tuple(names)
    path = inventory.raw_dir / entry["path"]
    try:
        fingerprint = file_fingerprint(path)
        if fingerprint[2] != entry["bytes"] or file_sha256(path) != entry["sha256"]:
            raise VitalDBSourceError(f"VitalDB source bytes changed for case {caseid}: {path}")
        recording = read_recording(path, names)
        if file_fingerprint(path) != fingerprint:
            raise VitalDBSourceError(f"VitalDB source changed during decoding for case {caseid}: {path}")
    except OSError as exc:
        raise VitalDBSourceError(f"Cannot read local VitalDB case {caseid}: {exc}") from exc

    origin, start, stop, end = event_clock(recording)
    checks = zip(
        (origin, start, stop, end, start, stop),
        (entry["origin"], entry["opstart"], entry["opend"], entry["caseend"], opstart, opend),
    )
    if not all(math.isclose(a, b, abs_tol=CLOCK_TOLERANCE_SECONDS, rel_tol=0) for a, b in checks):
        raise VitalDBSourceError(f"Native EVENT, clinical, or inventory clock differs for case {caseid}")
    for name in names:
        track = recording.trks.get(name)
        actual = None if track is None else track_metadata(track)
        if actual != entry["tracks"].get(name):
            raise VitalDBSourceError(f"Track metadata or packet count changed for case {caseid}: {name}")
    return recording, origin


def waveform_missing_code(track) -> int | None:
    """Return the format's reserved integer missing-sample code, if any."""
    return INTEGER_MISSING_CODES.get(track.fmt)


def different_samples(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return (left != right) & ~(np.isnan(left) & np.isnan(right))


def map_waveform(
    records: list[dict], origin: float, start: int, stop: int, rate: float,
    gain: float, offset: float, scale: float, *, missing_code: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Place native packets on a nearest-sample grid and keep observed relative times."""
    if (not all(map(math.isfinite, (origin, rate, gain, offset, scale)))
            or rate <= 0 or gain == 0 or scale <= 0 or stop < start):
        raise ValueError("Invalid native waveform grid or scaling")
    count = len(records)
    packet_times = np.fromiter((rec["dt"] - origin for rec in records), dtype=float, count=count)
    lengths = np.fromiter((np.size(rec["val"]) for rec in records), dtype=np.int64, count=count)
    finite = np.isfinite(packet_times)
    rounded_slots = np.floor(packet_times * rate + 0.5)
    selected = np.flatnonzero(
        finite & (lengths > 0) & (rounded_slots < stop) & (rounded_slots + lengths > start)
    )
    raw = np.full(stop - start, np.nan)
    observed_times = np.full_like(raw, np.nan)
    audit = {
        "waveform_packets": count,
        "operative_waveform_packets": int(selected.size),
        "nonfinite_waveform_packet_timestamps": int(np.count_nonzero(~finite)),
        "nonmonotone_waveform_packet_timestamps": int(np.count_nonzero(np.diff(packet_times[finite]) < 0)),
        "observed_packet_samples": 0,
        "waveform_collision_slots": 0,
        "waveform_conflict_slots": 0,
        "max_abs_packet_grid_offset_seconds": None,
    }
    if not selected.size:
        return raw, observed_times, audit

    selected_lengths = lengths[selected]
    packet_slots = rounded_slots[selected].astype(np.int64)
    packet_offsets = np.cumsum(selected_lengths) - selected_lengths
    within_packet = np.arange(selected_lengths.sum()) - np.repeat(packet_offsets, selected_lengths)
    slots = np.repeat(packet_slots - start, selected_lengths) + within_packet
    times = np.repeat(packet_times[selected], selected_lengths) + within_packet / rate
    values = np.concatenate([records[i]["val"] for i in selected]).astype(float)
    inside = (slots >= 0) & (slots < raw.size)
    slots, times, values = slots[inside], times[inside], values[inside]
    if missing_code is not None:
        values[values == missing_code] = np.nan
    with np.errstate(over="ignore", invalid="ignore"):
        values = (values * gain + offset) * scale
    values[~np.isfinite(values)] = np.nan
    audit["observed_packet_samples"] = int(slots.size)
    audit["max_abs_packet_grid_offset_seconds"] = float(
        np.max(np.abs(packet_times[selected] - packet_slots / rate))
    )
    conflicts = np.array([], dtype=np.int64)
    if np.any(slots[1:] <= slots[:-1]):
        order = np.argsort(slots, kind="stable")
        slots, times, values = slots[order], times[order], values[order]
        duplicate = slots[1:] == slots[:-1]
        differs = different_samples(values[1:], values[:-1]) | (times[1:] != times[:-1])
        conflicts = np.unique(slots[1:][duplicate & differs])
        audit["waveform_collision_slots"] = int(np.unique(slots[1:][duplicate]).size)
        audit["waveform_conflict_slots"] = int(conflicts.size)
        keep = np.concatenate(([True], ~duplicate))
        slots, times, values = slots[keep], times[keep], values[keep]
    raw[slots] = values
    observed_times[slots] = times
    raw[conflicts] = np.nan
    observed_times[conflicts] = np.nan
    return raw, observed_times, audit
