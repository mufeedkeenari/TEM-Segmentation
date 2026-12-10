"""Compare two frozen-checkpoint evaluations of the October 2021 Au acquisition."""

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import h5py
import numpy as np

from src.data.camera_fields import COORDS, FIELD_SIZE
from src.engine.train_joint import INITIAL_SHA
from src.inference.evaluate import metrics, sha256, summarize


def _csv(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def _read_inputs(fields):
    cameras = json.loads((fields / "source.json").read_text(encoding="utf8"))["cameras"]
    keys = [f"{i:04}" for i in range(199, 209)]
    if [c["camera_key"] for c in cameras] != keys or any(
        (c["date"], c["material"], c["size_nm"], c["magnification"], c["dose_e_per_A2"])
        != ("10/06/21", "Au", 5, 260000, 450)
        for c in cameras
    ):
        raise ValueError(
            "Camera metadata differs from the October acquisition protocol"
        )
    rows = _csv(fields / "camera_fields.csv")
    positions = [(k, y, x) for k in keys for y in COORDS for x in COORDS]
    if len(rows) != len(positions) or any(
        (
            int(r["index"]),
            r["camera_key"],
            int(r["magnification"]),
            int(r["top"]),
            int(r["left"]),
        )
        != (i, key, 260000, y, x)
        for i, (r, (key, y, x)) in enumerate(zip(rows, positions))
    ):
        raise ValueError("Field indices or positions differ from the protocol")
    with h5py.File(fields / "fields.h5") as f:
        labels = f["labels"]
        if f["images"].shape != labels.shape or labels.shape != (
            len(rows),
            FIELD_SIZE,
            FIELD_SIZE,
        ):
            raise ValueError("Unexpected image or annotation dimensions")
        positives = [int(np.count_nonzero(mask)) for mask in labels]
    return keys, positives


def _read_scores(folder, h5_sha, weights_sha, positives):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
    expected = dict(
        start=0,
        stop_exclusive=len(positives),
        threshold=0.80,
        tile_size=256,
        overlap=64,
        region="full_patch",
        stack_shape=[len(positives), FIELD_SIZE, FIELD_SIZE],
        hdf5_keys={"images": "/images", "masks": "/labels"},
        device="cpu",
    )
    if any(report.get(k) != v for k, v in expected.items()):
        raise ValueError("Inference settings differ from the protocol")
    frames = folder / "frames.csv"
    if report["sha256"] != dict(
        images=h5_sha,
        masks=h5_sha,
        weights=weights_sha,
        **{"frames.csv": sha256(frames)},
    ):
        raise ValueError("Evaluation digest differs from the expected inputs or scores")
    rows = _csv(frames)
    if len(rows) != len(positives):
        raise ValueError("Unexpected number of evaluated fields")
    actual = []
    for i, (row, expected_positive) in enumerate(zip(rows, positives, strict=True)):
        counts = {k: int(row[k]) for k in ("tp", "fp", "fn", "tn")}
        if (
            int(row["index"]) != i
            or min(counts.values()) < 0
            or (
                sum(counts.values()) != FIELD_SIZE**2
                or counts["tp"] + counts["fn"] != expected_positive
            )
        ):
            raise ValueError(f"Pixel counts disagree with annotation at field {i}")
        actual.append({**counts, **metrics(counts)})
    summary = summarize(actual)
    if any(report[k] != v for k, v in summary.items()):
        raise ValueError("Pooled and per-field scores disagree")
    return actual, summary


def compare(fields, original, joint, training, destination):
    if destination.exists():
        raise FileExistsError(destination)
    keys, positives = _read_inputs(fields)
    record = json.loads(training.read_text(encoding="utf8"))
    if record["sha256"]["initial_weights"] != INITIAL_SHA:
        raise ValueError("Historical starting weights differ")
    h5_sha = sha256(fields / "fields.h5")
    camera_rows = []
    pooled = {}
    for name, folder, digest in (
        ("original", original, INITIAL_SHA),
        ("joint", joint, record["sha256"]["weights.pth"]),
    ):
        scores, pooled[name] = _read_scores(folder, h5_sha, digest, positives)
        for i, key in enumerate(keys):
            camera = summarize(scores[4 * i : 4 * i + 4])
            camera_rows.append(
                dict(
                    camera_key=key,
                    checkpoint=name,
                    **camera["pixel_counts"],
                    **camera["pooled"],
                    positive_fields=camera["positive_patches"],
                    blank_fields_with_fp=camera["blank_patches_with_false_positives"],
                    blank_fp_pixels=camera["blank_patch_fp_pixels"],
                )
            )

    def change(original_value, joint_value):
        if original_value is None or joint_value is None:
            return None
        return joint_value - original_value

    camera_changes = {
        a["camera_key"]: change(a["dice"], b["dice"])
        for a, b in zip(camera_rows[: len(keys)], camera_rows[len(keys) :], strict=True)
    }
    defined = [value for value in camera_changes.values() if value is not None]
    pooled_changes = {
        metric: change(
            pooled["original"]["pooled"][metric], pooled["joint"]["pooled"][metric]
        )
        for metric in ("dice", "iou", "precision", "recall")
    }
    report = dict(
        fields_sha256=h5_sha,
        training_sha256=sha256(training),
        cameras=len(keys),
        dose_e_per_A2=450,
        results=pooled,
        joint_minus_original_pooled=pooled_changes,
        joint_minus_original_camera_dice=camera_changes,
        cameras_improved=sum(value > 0 for value in defined),
        cameras_unchanged=sum(value == 0 for value in defined),
        cameras_declined=sum(value < 0 for value in defined),
        cameras_undefined=len(keys) - len(defined),
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for filename in ("camera_fields.csv", "source.json"):
            shutil.copyfile(fields / filename, stage / filename)
        with (stage / "camera_scores.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=camera_rows[0])
            writer.writeheader()
            writer.writerows(camera_rows)
        (stage / "comparison.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        stage.rename(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fields", "original", "joint", "training", "destination"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
