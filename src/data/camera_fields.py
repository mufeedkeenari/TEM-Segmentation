"""Fixed native-resolution fields shared by the Au and CdSe transfer audits."""

import numpy as np

FIELD_SIZE = 512
COORDS = (768, 2816)


def standardized_fields(raw, key, *, offsets=COORDS):
    """Yield a fixed grid of fields after one whole-camera standardization."""
    frame = raw.astype(np.float32)
    if frame.shape != (4096, 4096):
        raise ValueError(f"Unexpected camera dimensions for {key}: {frame.shape}")
    mean = frame.mean(dtype=np.float64)
    std = frame.std(dtype=np.float64)
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid camera contrast for {key}")
    for y in offsets:
        for x in offsets:
            region = np.s_[y : y + FIELD_SIZE, x : x + FIELD_SIZE]
            yield y, x, region, (frame[region] - mean) / std
