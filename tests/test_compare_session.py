import csv
import json

import pytest

from src.inference.compare_session import _read_inputs, _read_scores
from src.inference.evaluate import metrics, sha256, summarize


def test_session_comparison_checks_scored_pixels_against_mask_and_checkpoint(tmp_path):
    counts = dict(tp=3, fp=1, fn=2, tn=512**2 - 6)
    row = dict(index=0, **counts, **metrics(counts))
    frames = tmp_path / "frames.csv"
    with frames.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    report = dict(
        **summarize([row]),
        start=0,
        stop_exclusive=1,
        threshold=0.80,
        tile_size=256,
        overlap=64,
        region="full_patch",
        stack_shape=[1, 512, 512],
        hdf5_keys={"images": "/images", "masks": "/labels"},
        device="cpu",
        sha256={
            "images": "h5",
            "masks": "h5",
            "weights": "original",
            "frames.csv": sha256(frames),
        },
    )
    (tmp_path / "metrics.json").write_text(json.dumps(report))
    _, pooled = _read_scores(tmp_path, "h5", "original", [5])
    assert pooled["pooled"]["dice"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="annotation at field"):
        _read_scores(tmp_path, "h5", "original", [6])
    with pytest.raises(ValueError, match="digest"):
        _read_scores(tmp_path, "h5", "switched", [5])
    report["threshold"] = 0.81
    (tmp_path / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="settings"):
        _read_scores(tmp_path, "h5", "original", [5])


def test_october_holdout_rejects_moved_native_field_before_loading_arrays(tmp_path):
    cameras = [
        dict(
            camera_key=f"{n:04}",
            date="10/06/21",
            material="Au",
            size_nm=5,
            magnification=260000,
            dose_e_per_A2=450,
        )
        for n in range(199, 209)
    ]
    (tmp_path / "source.json").write_text(json.dumps({"cameras": cameras}))
    with (tmp_path / "camera_fields.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "camera_key", "magnification", "top", "left"])
        index = 0
        for camera in cameras:
            for top in (768, 2816):
                for left in (768, 2816):
                    writer.writerow(
                        [index, camera["camera_key"], 260000, top, left + (index == 17)]
                    )
                    index += 1
    with pytest.raises(ValueError, match="positions differ"):
        _read_inputs(tmp_path)
