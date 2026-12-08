"""Audit two preselected Au acquisition conditions with one frozen checkpoint."""

import argparse
import csv
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import h5py

from src.data.camera_fields import COORDS
from src.data.prepare_au import MAGNIFICATIONS
from src.inference.evaluate import evaluate, metrics


def run(fields, weights, destination, threads):
    if destination.exists():
        raise FileExistsError(destination)
    with (fields / "camera_fields.csv").open(newline="", encoding="utf8") as src:
        rows = list(csv.DictReader(src))
    source = json.loads((fields / "source.json").read_text(encoding="utf8"))
    cameras = source["cameras"]
    expected = [(f"{i:04}", 205000 if i < 6 else 260000) for i in range(15)]
    if [(r["camera_key"], r["magnification"]) for r in cameras] != expected:
        raise ValueError(
            "Camera provenance differs from the preselected Au acquisition"
        )
    expected_fields = [
        (k, m, y, x) for k, m in expected for y in COORDS for x in COORDS
    ]
    actual = [
        (r["camera_key"], int(r["magnification"]), int(r["top"]), int(r["left"]))
        for r in rows
    ]
    if actual != expected_fields or [int(r["index"]) for r in rows] != list(range(60)):
        raise ValueError(
            "Field indices do not match the fixed four locations per camera"
        )
    data = fields / "fields.h5"
    with h5py.File(data) as f:
        if (
            f["images"].shape != (60, 512, 512)
            or f["labels"].shape != f["images"].shape
        ):
            raise ValueError("Unexpected Au transfer input dimensions")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "audit"
        stage.mkdir()
        for f in ("camera_fields.csv", "source.json"):
            shutil.copyfile(fields / f, stage / f)
        output = []
        for mag in MAGNIFICATIONS:
            indices = [i for i, f in enumerate(actual) if f[1] == mag]
            subdir = stage / f"{mag // 1000}kx"
            evaluate(
                data,
                data,
                weights,
                subdir,
                start=min(indices),
                stop=max(indices) + 1,
                image_key="images",
                mask_key="labels",
                threads=threads,
            )
            grouped = defaultdict(lambda: dict.fromkeys(("tp", "fp", "fn", "tn"), 0))
            with (subdir / "frames.csv").open(encoding="utf8", newline="") as src:
                for field in csv.DictReader(src):
                    count = grouped[rows[int(field["index"])]["camera_key"]]
                    for k in count:
                        count[k] += int(field[k])
            for key, c in grouped.items():
                output.append(
                    {"camera_key": key, "magnification": mag, **c, **metrics(c)}
                )
        with (stage / "camera_scores.csv").open(
            "w", newline="", encoding="utf8"
        ) as out:
            writer = csv.DictWriter(out, fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fields", "weights", "destination"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(**vars(args))
