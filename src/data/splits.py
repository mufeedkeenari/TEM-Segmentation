"""Index and source-camera splits for paired HDF5 files."""

import hashlib
import json
import random
from pathlib import Path


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def split_frames(length, images, masks, manifest=None, seed=42):
    """Return indices and source hashes. Each camera stays in exactly one split."""
    if length < 2:
        raise ValueError("Need at least one training and one validation frame")
    hashes = {"images": hash_file(images), "masks": hash_file(masks)}
    if manifest is None:
        boundary = int(0.8 * length)
        return dict(
            method="legacy_contiguous",
            input_sha256=hashes,
            train_indices=list(range(boundary)),
            validation_indices=list(range(boundary, length)),
        )

    payload = Path(manifest).read_bytes()
    data = json.loads(payload)
    if data.get("input_sha256") != hashes:
        raise ValueError("Camera manifest input hashes do not match the HDF5 pair")
    cameras = {}
    for patch in data["patches"]:
        index, camera = patch["index"], patch["camera"]
        if type(index) is not int or not (0 <= index < length) or index in cameras:
            raise ValueError(f"Invalid or duplicate patch index {index}")
        if not isinstance(camera, str) or not camera.strip():
            raise ValueError(f"Missing camera identifier for index {index}")
        cameras[index] = camera
    if len(cameras) != length:
        raise ValueError("Camera manifest must cover every patch exactly once")
    groups = sorted(set(cameras.values()))
    if len(groups) < 2:
        raise ValueError("Camera split requires at least two distinct cameras")
    n_val = max(1, round(len(groups) * 0.2))
    val_cameras = set(random.Random(seed).sample(groups, n_val))
    return dict(
        method="source_camera",
        seed=seed,
        input_sha256=hashes,
        manifest_sha256=hashlib.sha256(payload).hexdigest(),
        train_cameras=sorted(set(groups) - val_cameras),
        validation_cameras=sorted(val_cameras),
        train_indices=[i for i in range(length) if cameras[i] not in val_cameras],
        validation_indices=[i for i in range(length) if cameras[i] in val_cameras],
    )
