"""Verify native field values against source pixels and inspect split integrity."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np

from src.data.splits import hash_file


def read_csv(path):
    with path.open(newline="", encoding="utf8") as file:
        return list(csv.DictReader(file))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def previous_field_overlap(rows):
    reports = Path(__file__).resolve().parents[2] / "reports"
    earlier = defaultdict(list)
    for folder in ("au_magnification", "cdse_transfer"):
        for old in read_csv(reports / folder / "camera_fields.csv"):
            condition = (
                "cdse_330kx"
                if folder == "cdse_transfer"
                else f"au5_{int(old['magnification']) // 1000}kx"
            )
            camera = f"{condition}:{old['camera_key']}"
            earlier[camera].append((int(old["top"]), int(old["left"])))
    pixels = Counter()
    comparisons = Counter()
    for field in rows:
        if field["condition"] == "au10_330kx":
            continue
        y, x = int(field["top"]), int(field["left"])
        boxes = earlier[field["camera"]]
        require(len(boxes) == 4, "Incomplete historical field coordinates")
        for yy, xx in boxes:
            height = max(0, min(y + 512, yy + 512) - max(y, yy))
            width = max(0, min(x + 512, xx + 512) - max(x, xx))
            pixels[field["split"]] += height * width
            comparisons[field["split"]] += 1
    return {
        "compared_rectangle_pairs": dict(comparisons),
        "overlapping_pixels": dict(pixels),
    }


def verify(fields, au5, cdse, au10_images, au10_masks, old_camera_manifest):
    metadata = json.loads((fields / "provenance.json").read_text(encoding="utf8"))
    rows = read_csv(fields / "fields.csv")
    require(
        [int(r["index"]) for r in rows] == list(range(len(rows))),
        "Non-consecutive field indices",
    )
    for name, digest in metadata["sha256"].items():
        require(hash_file(fields / name) == digest, f"Changed input {name}")
    old = json.loads(old_camera_manifest.read_text(encoding="utf8"))["patches"]
    by_location = {(r["camera"], r["top"], r["left"]): r["index"] for r in old}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["camera"]].append(row)
    counts = {}
    field_hashes = defaultdict(set)
    duplicate_fields = 0
    raw_hashes = []
    alignments = defaultdict(list)
    # Compare unshifted foreground masks at native resolution between split roles.
    popcounts = np.array([n.bit_count() for n in range(256)], dtype=np.uint8)
    with ExitStack() as stack:
        output, au, sem, fi, fm = [
            stack.enter_context(h5py.File(p))
            for p in (fields / "fields.h5", au5, cdse, au10_images, au10_masks)
        ]
        require(
            output["images"].shape == output["labels"].shape == (len(rows), 512, 512),
            "Incorrect stack shape",
        )
        for camera, entries in grouped.items():
            condition, key = camera.split(":")
            role = entries[0]["split"]
            require({e["split"] for e in entries} == {role}, "Camera crosses splits")
            k = (condition, role)
            if k not in counts:
                counts[k] = dict(
                    cameras=0,
                    fields=0,
                    positive_fields=0,
                    positive_cameras=0,
                    foreground_pixels=0,
                )
            c = counts[k]
            c["cameras"] += 1
            camera_fg = 0
            if condition != "au10_330kx":
                source = sem if condition == "cdse_330kx" else au
                raw = source["image"][key][:]
                raw_hashes.append(hashlib.sha256(raw.tobytes()).digest())
                image = raw.astype(np.float32)
                gt = source["label"][key][:] > 0
                mean = image.mean(dtype=np.float64)
                sd = image.std(dtype=np.float64)
                alignments[condition].append(
                    (key, role, np.packbits(gt), int(gt.sum()))
                )
            for r in entries:
                y, x, i = int(r["top"]), int(r["left"]), int(r["index"])
                if condition == "au10_330kx":
                    old_idx = by_location[key, y, x]
                    expected = fi["images"][old_idx].astype(np.float32)
                    truth = fm["labels"][old_idx] > 0
                else:
                    expected = ((image[y : y + 512, x : x + 512] - mean) / sd).astype(
                        np.float32
                    )
                    truth = gt[y : y + 512, x : x + 512]
                stored = output["images"][i]
                require(
                    np.array_equal(stored, expected)
                    and np.array_equal(output["labels"][i], truth),
                    f"Pixel mismatch at {i}",
                )
                digest = hashlib.sha256(stored.tobytes()).digest()
                duplicate_fields += int(digest in field_hashes)
                field_hashes[digest].add(role)
                positives = int(truth.sum())
                camera_fg += positives
                c["foreground_pixels"] += positives
                c["positive_fields"] += int(positives > 0)
                c["fields"] += 1
            c["positive_cameras"] += int(camera_fg > 0)
    observed = {r["camera"]: r for r in read_csv(fields / "cameras.csv")}
    require(set(observed) == set(grouped), "Camera table key mismatch")
    for k, c in counts.items():
        selected = [r for r in observed.values() if (r["condition"], r["split"]) == k]
        require(
            sum(int(r["foreground_pixels"]) for r in selected)
            == c["foreground_pixels"],
            "Camera foreground mismatch",
        )
    max_overlap = {}
    for cond, cams in alignments.items():
        best = None
        for (a, ra, pa, na), (b, rb, pb, nb) in combinations(cams, 2):
            if ra == rb or (not na and not nb):
                continue
            intersection = int(popcounts[np.bitwise_and(pa, pb)].sum())
            iou = intersection / (na + nb - intersection)
            if best is None or iou > best["iou"]:
                best = {
                    "first": a,
                    "first_split": ra,
                    "second": b,
                    "second_split": rb,
                    "iou": iou,
                }
        max_overlap[cond] = best
    return dict(
        field_count=len(rows),
        historical_field_overlap=previous_field_overlap(rows),
        verified_images=len(rows),
        verified_masks=len(rows),
        duplicate_image_fields=duplicate_fields,
        duplicate_image_fields_across_roles=sum(
            len(v) > 1 for v in field_hashes.values()
        ),
        duplicate_full_transfer_frames=len(raw_hashes) - len(set(raw_hashes)),
        source_check="Verified every stored field against source coordinates, whole-frame standardization or original Au10 intensity, and binary label pixels.",
        maximum_unshifted_full_camera_mask_iou_across_roles=max_overlap,
        overlap_scope="Native-coordinate mask overlap within condition. Translation, rotation, sample identity and specimen independence are outside this check.",
        per_condition=[
            dict(condition=k[0], split=k[1], **v) for k, v in sorted(counts.items())
        ],
        input_sha256=metadata["sha256"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "fields",
        "au5",
        "cdse",
        "au10_images",
        "au10_masks",
        "old_camera_manifest",
        "report",
    ):
        parser.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    path = args.pop("report")
    result = verify(**args)
    with path.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Verified {result['field_count']} images and masks.")
