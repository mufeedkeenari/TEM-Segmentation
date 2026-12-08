"""Prepare four fixed 512-pixel fields per camera frame from the MDF CdSe collection."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

SOURCE = "https://data.materialsdatafacility.org/foundry/hrtem_nanoparticles_generalization_v1.1/CdSe_on_UTC.h5"
SOURCE_DOI = "10.18126/z4mr-xwk5"
OBSERVED_SHA512 = (
    "b5f8bd0e0951e02c9822cc56f1f0d55ee2a67bdcebb76c829ee6040f8e0065f1"
    "0cc73effb80f48f48fe2c5cded4c7e527a49aea74901bb60649f26b583a8f729"
)


def prepare(source, destination):
    """Standardize each camera frame before taking the center of each quadrant."""
    if destination.exists():
        raise FileExistsError(destination)
    h = hashlib.sha512()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != OBSERVED_SHA512:
        raise ValueError(
            "Source content changed. Review the MDF snapshot before replay."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "fields"
        stage.mkdir()
        with h5py.File(source) as src, h5py.File(stage / "fields.h5", "w") as out:
            ids = sorted(src["image"])
            if set(ids) != set(src["label"]):
                raise ValueError("Mismatched camera image and mask keys")
            shape = (4 * len(ids), 512, 512)
            images = out.create_dataset("images", shape, dtype="f4")
            labels = out.create_dataset("labels", shape, dtype="u1")
            index = 0
            with (stage / "camera_fields.csv").open(
                "w", encoding="utf8", newline=""
            ) as f:
                rows = csv.writer(f)
                rows.writerow(["index", "camera_key", "top", "left"])
                for key in ids:
                    frame = src["image"][key][:].astype(np.float32)
                    mask = src["label"][key]
                    if frame.shape != (4096, 4096) or mask.shape != frame.shape:
                        raise ValueError(f"Unexpected camera geometry for {key}")
                    center = frame.mean(dtype=np.float64)
                    scale = frame.std(dtype=np.float64)
                    if not np.isfinite(scale) or scale <= 0:
                        raise ValueError(f"Invalid contrast in {key}")
                    for y in (768, 2816):
                        for x in (768, 2816):
                            region = np.s_[y : y + 512, x : x + 512]
                            images[index] = (frame[region] - center) / scale
                            labels[index] = mask[region]
                            rows.writerow([index, key, y, x])
                            index += 1
        info = dict(
            source=SOURCE,
            doi=SOURCE_DOI,
            sha512=h.hexdigest(),
            camera_frames=len(ids),
            fields=index,
            sampled_area_fraction=1 / 16,
            preprocessing="Whole-camera mean subtraction and population SD scaling."
            " Native pixels; no resampling or additional flat-field correction.",
        )
        (stage / "source.json").write_text(json.dumps(info, indent=2), encoding="utf8")
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.destination)
