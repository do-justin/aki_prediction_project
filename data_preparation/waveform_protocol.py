"""Select how waveform samples are presented to the two Catch24 representations."""

import os


LEGACY_SAMPLING = "legacy"
HARMONIZED_SAMPLING = "harmonized-v1"


def waveform_sampling() -> str:
    sampling = os.getenv("AKI_WAVEFORM_SAMPLING", LEGACY_SAMPLING)
    if sampling not in (LEGACY_SAMPLING, HARMONIZED_SAMPLING):
        raise ValueError(f"Unsupported AKI_WAVEFORM_SAMPLING: {sampling!r}")
    return sampling
