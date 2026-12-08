"""Recover Au patch origins by exact binary-mask matching to published camera labels."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import h5py
import numpy as np
from PIL import Image

from src.config import IMAGES_FILENAME, MASKS_FILENAME
from src.data.splits import hash_file

DRYAD = "https://doi.org/10.7941/D1SP93"
METADATA = (
    "https://raw.githubusercontent.com/ScottLabUCB/HRTEM-Generalization/"
    "0da34bbadcad1965f26b37177ad8a166a2c7261b/dataset_creation/Dataset_metadata.csv"
)
LABEL_ROOT = (
    "https://portal.nersc.gov/project/m3795/hrtem-generalization/"
    "2021_09_02%2010nm%20Au%20nanoparticles%20on%20UT%20C/Labels/"
)
PUBLISHED_HASHES = {
    "images": "25caee03c9c729a7b58ef5e78c5ecc0a558c5141e717030d53fd302f28dfd32d",
    "masks": "0a2720fb3fa29b23a3f4e182cdd234d5be7efc1d9745d0915cffa6964a3c6b11",
}


def mask_hash(mask):
    return hashlib.sha256(np.packbits(mask > 0).tobytes()).hexdigest()


def recover(raw, label_dir=None):
    observed = {
        "images": hash_file(raw / IMAGES_FILENAME),
        "masks": hash_file(raw / MASKS_FILENAME),
    }
    if observed != PUBLISHED_HASHES:
        raise ValueError("Patch files differ from Dryad version 290045")
    matches = defaultdict(list)
    png_hashes = {}
    for n in range(1, 16):
        camera = f"20210902_Au_330kX_2660e_0p1596s_{n:02}"
        filename = camera + "_label.png"
        if label_dir:
            payload = (label_dir / filename).read_bytes()
        else:
            with urlopen(LABEL_ROOT + quote(filename), timeout=45) as response:
                payload = response.read()
        png_hashes[filename] = hashlib.sha256(payload).hexdigest()
        with Image.open(BytesIO(payload)) as image:
            label = np.asarray(image)
            if label.shape != (4096, 4096) or not np.isin(label, [0, 255]).all():
                raise ValueError(f"Unexpected camera mask format in {filename}")
            for top in range(0, 4096, 512):
                for left in range(0, 4096, 512):
                    key = mask_hash(label[top : top + 512, left : left + 512])
                    matches[key].append((camera, top, left))
    patches = []
    used = set()
    with h5py.File(raw / MASKS_FILENAME) as source:
        for index, mask in enumerate(source["labels"]):
            key = mask_hash(mask)
            origins = matches.get(key, [])
            if len(origins) != 1 or origins[0] in used:
                raise ValueError(f"No unique unused origin for patch {index}")
            camera, top, left = origins[0]
            used.add(origins[0])
            patches.append(
                dict(
                    index=index,
                    camera=camera,
                    top=top,
                    left=left,
                    packed_mask_sha256=key,
                )
            )
    return dict(
        source=DRYAD,
        source_metadata=METADATA,
        raw_label_root=LABEL_ROOT,
        input_sha256=observed,
        raw_label_sha256=png_hashes,
        patches=patches,
    )


def evaluate_historical_split(manifest, frames):
    patches = manifest["patches"]
    boundary = int(len(patches) * 0.8)
    camera_at = {p["index"]: p["camera"] for p in patches}
    train = Counter(camera_at[i] for i in range(boundary))
    val = Counter(camera_at[i] for i in range(boundary, len(patches)))
    groups = defaultdict(list)
    with frames.open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if sorted(int(r["index"]) for r in rows) != list(range(boundary, len(patches))):
        raise ValueError(
            "Evaluation frame IDs do not match historical validation indices"
        )
    for row in rows:
        camera = camera_at[int(row["index"])]
        groups[camera in train].append(row)
    strata = {}
    for shared, name in ((True, "shared_camera"), (False, "unseen_camera")):
        subset = groups[shared]
        counts = {
            key: sum(int(row[key]) for row in subset)
            for key in ("tp", "fp", "fn", "tn")
        }
        denominator = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        strata[name] = dict(
            patches=len(subset),
            cameras=len({camera_at[int(row["index"])] for row in subset}),
            **counts,
            pooled_dice=2 * counts["tp"] / denominator if denominator else None,
        )
    return dict(
        frames_sha256=hash_file(frames),
        train_patches=boundary,
        validation_patches=len(rows),
        train_camera_counts=dict(sorted(train.items())),
        validation_camera_counts=dict(sorted(val.items())),
        strata=strata,
        interpretation="Both strata share the 2021-09-02 acquisition session. Historical validation informed threshold selection.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw", type=Path, help="Directory with the original curated HDF5 pair"
    )
    parser.add_argument(
        "frames", type=Path, help="Native-resolution historical validation frames.csv"
    )
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--label-dir", type=Path, help="Read the fifteen raw camera label PNGs offline"
    )
    args = parser.parse_args()
    manifest = recover(args.raw, args.label_dir)
    summary = evaluate_historical_split(manifest, args.frames)
    args.destination.mkdir(parents=True, exist_ok=False)
    for name, report in (
        ("camera_manifest", manifest),
        ("historical_overlap", summary),
    ):
        (args.destination / (name + ".json")).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
    print(json.dumps(summary["strata"], indent=2))


if __name__ == "__main__":
    main()
