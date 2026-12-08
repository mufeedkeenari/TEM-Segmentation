"""Compare all CdSe MDF pixels with the authors' NERSC originals.

Install ncempy==1.17, h5py, numpy and Pillow. From the project root, run

    python examples/verify_cdse_source.py CdSe_on_UTC.h5 original-files check.json --download

The optional download caches the metadata CSV, eleven DM3 files and eleven PNGs
(about 745 MB). Omit --download to verify a complete local cache offline.
"""

import argparse
import csv
import hashlib
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

import h5py
import numpy as np
from ncempy.io.dm import dmReader
from PIL import Image

DOI = "10.18126/z4mr-xwk5"
MDF = "https://data.materialsdatafacility.org/foundry/hrtem_nanoparticles_generalization_v1.1/CdSe_on_UTC.h5"
CATALOGUE = (
    "https://search.api.globus.org/v1/index/1a57bbe5-5272-477f-9d31-343b8258b7a5/"
    "search?q=CdSe_on_UTC.h5&limit=8"
)
CATALOGUED_SHA512 = (
    "5ddaae6a20dcee47653ba5340efa525dd5f39ca7fee67ac5388bf660fa339401"
    "d5a585750bb127fc11fd469e9cfc5d724fd948098d86dea9382d47619608d5a7"
)
NERSC = "https://portal.nersc.gov/project/m3795/hrtem-generalization/"
FOLDER = "2023_01_23 5nm CdSe nanoparticles on UTC"
METADATA = (
    "https://raw.githubusercontent.com/ScottLabUCB/HRTEM-Generalization/"
    "0da34bbadcad1965f26b37177ad8a166a2c7261b/dataset_creation/Dataset_metadata.csv"
)
METADATA_SHA256 = "a0b88c54bdd92870f47e3cdd34b0f7f140d849a17fe916a69d0b638c9df56935"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cached(cache, name, url, download):
    path = cache / name
    if path.is_file():
        return path
    if not download:
        raise FileNotFoundError(path)
    cache.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache, delete=False) as out:
        partial = Path(out.name)
    try:
        with urlopen(url, timeout=180) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
            n = response.headers.get("Content-Length")
            if n is not None and out.tell() != int(n):
                raise OSError(f"Incomplete download of {name}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def compare(source, cache, download):
    meta = cached(cache, "Dataset_metadata.csv", METADATA, download)
    if digest(meta) != METADATA_SHA256:
        raise ValueError("Original metadata differs from the pinned CSV")
    with meta.open(encoding="utf-8-sig", newline="") as handle:
        names = sorted(
            row["File name"]
            for row in csv.DictReader(handle)
            if row["Material"] == "CdSe" and row["Folder"] == FOLDER
        )
    expected = [
        f"20230123_CdSe_UTC_330kx_2640e_0p1596s_{i:02d}.dm3" for i in range(1, 12)
    ]
    if names != expected:
        raise ValueError("Unexpected CdSe source inventory")

    root = NERSC + quote(FOLDER) + "/"
    comparisons = []
    with h5py.File(source, "r") as h5:
        keys = [f"{i:04d}" for i in range(len(names))]
        if sorted(h5["image"]) != keys or sorted(h5["label"]) != keys:
            raise ValueError(
                "MDF camera inventory differs from authors' acquisition list"
            )
        for key, name in zip(keys, names):
            label_name = Path(name).stem + "_label.png"
            dm3 = cached(cache, name, root + name, download)
            png = cached(cache, label_name, root + "Labels/" + label_name, download)
            original = dmReader(dm3)["data"]
            with Image.open(png) as im:
                labels = np.asarray(im)
            images_h5 = h5["image"][key]
            labels_h5 = h5["label"][key]
            if (
                original.shape != (4096, 4096)
                or labels.shape != original.shape
                or images_h5.shape != original.shape
                or labels_h5.shape != labels.shape
            ):
                raise ValueError(f"Unexpected source dimensions for {key}")
            if (
                original.dtype != np.float32
                or images_h5.dtype != np.float16
                or labels_h5.dtype != np.uint8
                or labels.dtype != np.uint8
            ):
                raise ValueError(f"Unexpected source dtypes for {key}")
            image_differences = 0
            mask_differences = 0
            max_error = 0.0
            for start in range(0, original.shape[0], 128):
                rows = slice(start, start + 128)
                vals = original[rows]
                served = images_h5[rows]
                if not np.isfinite(vals).all() or not np.isfinite(served).all():
                    raise ValueError(f"Nonfinite intensities in {key}")
                image_differences += int(
                    np.count_nonzero(
                        vals.astype("<f2").view("<u2")
                        != served.astype("<f2", copy=False).view("<u2")
                    )
                )
                mask_differences += int(
                    np.count_nonzero(labels[rows] != labels_h5[rows])
                )
                max_error = max(max_error, float(np.max(np.abs(vals - served))))
            comparisons.append(
                dict(
                    camera_key=key,
                    dm3_filename=name,
                    dm3_sha256=digest(dm3),
                    mask_filename=label_name,
                    mask_sha256=digest(png),
                    pixels=int(original.size),
                    float16_image_bit_mismatches=image_differences,
                    uint8_mask_mismatches=mask_differences,
                    max_abs_original_minus_served_intensity=max_error,
                )
            )
    observed_sha512 = digest(source, "sha512")
    return dict(
        mdf_url=MDF,
        doi=DOI,
        served_h5_bytes=source.stat().st_size,
        served_h5_sha512=observed_sha512,
        catalogue_url=CATALOGUE,
        catalogued_sha512=CATALOGUED_SHA512,
        matches_catalogued_sha512=(observed_sha512 == CATALOGUED_SHA512),
        original_directory=root,
        metadata_url=METADATA,
        metadata_sha256=METADATA_SHA256,
        camera_mapping="MDF 0000 through 0010 correspond in order to author filenames 01 through 11.",
        comparison="All 4096 x 4096 pixel positions per camera. Direct PNG uint8 equality. DM3 float32 converted to little-endian float16 and compared by bit pattern. Original coordinates throughout.",
        scope="Tests image and label content of the received file. Whole-container SHA-512 is recorded separately.",
        versions={p: version(p) for p in ("ncempy", "numpy", "Pillow", "h5py")},
        camera_count=len(comparisons),
        pixel_positions_per_modality=sum(r["pixels"] for r in comparisons),
        float16_image_bit_mismatches=sum(
            r["float16_image_bit_mismatches"] for r in comparisons
        ),
        uint8_mask_mismatches=sum(r["uint8_mask_mismatches"] for r in comparisons),
        cameras=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mdf_h5", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a fresh report filename")
    result = compare(args.mdf_h5, args.cache, args.download)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        f"Checked {result['camera_count']} cameras and {result['pixel_positions_per_modality']} pixel positions per modality."
    )
    sys.exit(
        int(
            bool(
                result["float16_image_bit_mismatches"]
                or result["uint8_mask_mismatches"]
            )
        )
    )
