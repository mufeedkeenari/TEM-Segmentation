"""Build camera-disjoint native fields for a retrospective joint-training experiment."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from src.data.audit_au_groups import PUBLISHED_HASHES, mask_hash
from src.data.camera_fields import FIELD_SIZE, standardized_fields
from src.data.prepare_au import selected_cameras
from src.data.prepare_cdse import OBSERVED_SHA512
from src.data.splits import hash_file

# Central 512 square pixels of each 1024 square cell in a 4-by-4 grid.
OFFSETS = (256, 1280, 2304, 3328)
BUDGETS = {
    "au5_205kx": (6, 2, 1),
    "au5_260kx": (9, 3, 2),
    "cdse_330kx": (11, 3, 2),
}
RETENTION = {"02", "15"}
REPORTS = Path(__file__).resolve().parents[2] / "reports"


def camera_split(condition, keys):
    keys = sorted(keys)
    expected, n_test, n_val = BUDGETS[condition]
    if len(keys) != expected or len(set(keys)) != expected:
        raise ValueError(f"Unexpected source cameras for {condition}")
    shuffled = np.random.default_rng(42).permutation(keys)
    return dict(
        zip(
            shuffled,
            ["test"] * n_test
            + ["validation"] * n_val
            + ["train"] * (expected - n_test - n_val),
        )
    )


def check(value, expected, what):
    if value != expected:
        raise ValueError(f"Unexpected {what}")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(au5, cdse, au10_images, au10_masks, destination):
    if destination.exists():
        raise FileExistsError(destination)
    au_ref = json.loads(
        (REPORTS / "au_magnification/source.json").read_text(encoding="utf8")
    )
    old_path = REPORTS / "au_camera_groups/camera_manifest.json"
    old_ref = json.loads(old_path.read_text(encoding="utf8"))
    old_files = {"images": hash_file(au10_images), "masks": hash_file(au10_masks)}
    check(old_files, PUBLISHED_HASHES, "Au 10 nm source files")
    check(old_ref["input_sha256"], old_files, "camera manifest source hashes")
    with cdse.open("rb") as handle:
        sha = hashlib.sha512()
        for block in iter(lambda: handle.read(2**20), b""):
            sha.update(block)
    check(sha.hexdigest(), OBSERVED_SHA512, "CdSe source digest")
    expected_count = 16 * sum(n for n, _, _ in BUDGETS.values()) + len(
        old_ref["patches"]
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows, cameras = [], {}
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "fields"
        stage.mkdir()
        with h5py.File(stage / "fields.h5", "w") as out:
            shape = (expected_count, FIELD_SIZE, FIELD_SIZE)
            images = out.create_dataset("images", shape, dtype="f4")
            labels = out.create_dataset("labels", shape, dtype="u1")

            def append(condition, key, split, top, left, image, label):
                i = len(rows)
                camera = f"{condition}:{key}"
                if camera not in cameras:
                    cameras[camera] = dict(
                        condition=condition,
                        camera=camera,
                        split=split,
                        fields=0,
                        foreground_pixels=0,
                    )
                summary = cameras[camera]
                check(summary["split"], split, "inconsistent camera split")
                check(image.shape, (512, 512), "image field shape")
                check(label.shape, (512, 512), "mask field shape")
                if (
                    not np.isfinite(image).all()
                    or not np.isin(label, [0, 1, 255]).all()
                ):
                    raise ValueError(f"Invalid samples at {camera}")
                images[i] = image
                labels[i] = label != 0
                summary["foreground_pixels"] += int(np.count_nonzero(label))
                summary["fields"] += 1
                rows.append(
                    dict(
                        index=i,
                        condition=condition,
                        camera=camera,
                        split=split,
                        top=top,
                        left=left,
                    )
                )

            for condition in BUDGETS:
                is_au = condition.startswith("au5")
                with h5py.File(au5 if is_au else cdse, "r") as source:
                    if is_au:
                        mag = int(condition.split("_")[1][:-2]) * 1000
                        keys = [
                            r["camera_key"]
                            for r in selected_cameras(source["metadata/table"])
                            if r["magnification"] == mag
                        ]
                    else:
                        keys = sorted(source["image"])
                        check(set(keys), set(source["label"]), "CdSe label keys")
                    splits = camera_split(condition, keys)
                    for key in sorted(keys):
                        raw = source["image"][key][:]
                        mask = source["label"][key][:]
                        check(mask.shape, (4096, 4096), "source mask dimensions")
                        if is_au:
                            record = next(
                                r for r in au_ref["cameras"] if r["camera_key"] == key
                            )
                            for array, kind in ((raw, "image"), (mask, "label")):
                                check(
                                    hashlib.sha256(array.tobytes()).hexdigest(),
                                    record[kind + "_sha256"],
                                    "Au source " + kind,
                                )
                        for y, x, region, field in standardized_fields(
                            raw, key, offsets=OFFSETS
                        ):
                            append(
                                condition, key, splits[key], y, x, field, mask[region]
                            )

            with h5py.File(au10_images) as fi, h5py.File(au10_masks) as fm:
                patches = sorted(old_ref["patches"], key=lambda p: p["index"])
                check(
                    [p["index"] for p in patches],
                    list(range(len(fi["images"]))),
                    "Au10 patch indices",
                )
                for p in patches:
                    i = p["index"]
                    mask = fm["labels"][i]
                    check(mask_hash(mask), p["packed_mask_sha256"], "Au10 matched mask")
                    key = p["camera"]
                    role = (
                        "retention" if key.rsplit("_", 1)[1] in RETENTION else "train"
                    )
                    append(
                        "au10_330kx",
                        key,
                        role,
                        p["top"],
                        p["left"],
                        fi["images"][i],
                        mask,
                    )
        check(len(rows), expected_count, "field count")
        check(
            len(set((r["camera"], r["top"], r["left"]) for r in rows)),
            len(rows),
            "duplicate coordinates",
        )
        write_csv(stage / "fields.csv", rows)
        write_csv(stage / "cameras.csv", list(cameras.values()))
        provenance = dict(
            seed=42,
            split_rule="For each transfer condition permute sorted camera keys with NumPy default_rng(42), assign test then validation then training. No outcome stratification.",
            split_counts={
                c: dict(cameras=n, test=nt, validation=nv, train=n - nt - nv)
                for c, (n, nt, nv) in BUDGETS.items()
            },
            source_dois={
                "au10": "10.7941/D1SP93",
                "au5_and_cdse": "10.18126/z4mr-xwk5",
            },
            source_hashes={
                "au10_sha256": old_files,
                "au10_camera_manifest_sha256": hash_file(old_path),
                "cdse_sha512": OBSERVED_SHA512,
                "au5_camera_digest_manifest_sha256": hash_file(
                    REPORTS / "au_magnification/source.json"
                ),
            },
            fields_per_transfer_camera=16,
            top_left_axis_offsets=list(OFFSETS),
            sampled_area_fraction=0.25,
            intensity="Transfer cameras use whole-camera mean and population SD before sampling. Au10 patches preserve Dryad intensities converted to float32.",
            retention="Camera suffix 02 and 15 from the original Au10 session; those cameras appeared in historical validation. All 21 matching patches reserved for retention only.",
            field_count=len(rows),
            camera_count=len(cameras),
            sha256={p.name: hash_file(p) for p in sorted(stage.iterdir())},
        )
        # Keep the exact bytes bound by the original run on every platform.
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf8", newline="\r\n"
        )
        stage.rename(destination)
    return provenance


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("au5", "cdse", "au10_images", "au10_masks", "destination"):
        parser.add_argument(name, type=Path)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))
