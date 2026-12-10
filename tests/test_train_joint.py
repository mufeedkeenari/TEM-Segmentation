import csv
import json
import random

import h5py
import numpy as np
import pytest
import torch

from src.engine import train_joint as joint


def rows():
    records = []
    for condition in joint.CONDITIONS:
        for split in (
            ("train", "retention")
            if condition == "au10_330kx"
            else ("train", "validation", "test")
        ):
            records.append(
                dict(
                    index=len(records),
                    condition=condition,
                    camera=condition + ":" + split,
                    split=split,
                )
            )
    return records


def test_partition_rejects_duplicate_ids_and_shared_cameras():
    records = rows()
    grouped = joint.partition(records)
    assert set(grouped["train"]) == set(joint.CONDITIONS)
    records[1]["camera"] = records[0]["camera"]
    with pytest.raises(ValueError, match="different conditions or splits"):
        joint.partition(records)
    records = rows()
    records[-1]["index"] = 0
    with pytest.raises(ValueError, match="indices"):
        joint.partition(records)


def test_crop_sampler_preserves_image_mask_alignment():
    x = np.indices((512, 512)).sum(axis=0)[None].astype(np.float32)
    x = np.repeat(x, 2, axis=0)
    y = (x > 450).astype(np.uint8)
    for seed in range(5):
        a, b, i = joint.draw_crop(
            x, y, {"parent": [1]}, random.Random(seed), want_foreground=True
        )
        np.testing.assert_equal(a > 450, b.astype(bool))
        assert i == 1 and a.shape == (128, 128)


def test_normal_entry_point_reloads_first_best_and_ignores_test_pixels(
    tmp_path, monkeypatch
):
    class Pixel(torch.nn.Conv2d):
        def __init__(self):
            super().__init__(1, 1, 1)

    records = rows()
    manifest = tmp_path / "fields.csv"
    with manifest.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    with h5py.File(tmp_path / "fields.h5", "w") as f:
        shape = (len(records), 512, 512)
        x = f.create_dataset("images", shape=shape, dtype="f4", fillvalue=1)
        f.create_dataset("labels", shape=shape, dtype="u1", fillvalue=1)
        for r in records:
            if r["split"] in ("test", "retention"):
                x[r["index"]] = np.nan
    hashes = {
        name: joint.hash_file(tmp_path / name) for name in ("fields.h5", "fields.csv")
    }
    (tmp_path / "provenance.json").write_text(json.dumps({"sha256": hashes}))
    initial = tmp_path / "initial.pth"
    model = Pixel()
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.fill_(2)
    torch.save(model.state_dict(), initial)
    for k, v in {
        "INITIAL_SHA": joint.hash_file(initial),
        "UNet": Pixel,
        "EPOCHS": 2,
        "STEPS": 2,
    }.items():
        monkeypatch.setattr(joint, k, v)
    dest = tmp_path / "result"
    report = joint.run(tmp_path, initial, dest, threads=1)
    assert report["best_epoch"] == 1
    assert report["optimizer_updates"] == 4
    assert set(report["validation_indices"]) == set(joint.CONDITIONS[1:])
    assert all(r["macro_dice"] == 1 for r in report["history"])
    state = torch.load(dest / "weights.pth", weights_only=True)
    assert state["weight"].item() > 1
    assert report["sha256"]["weights.pth"] == joint.hash_file(dest / "weights.pth")


def test_validation_covers_each_field_and_both_diagonals():
    h, w = np.indices((512, 512))
    image = np.broadcast_to((h * 512 + w).astype(np.float32), (16, 512, 512))
    label = np.broadcast_to(np.uint8(1), image.shape)
    groups = {"au5_260kx": {"acquisition": list(range(16))}}
    batches, selected = joint.validation_batches(image, label, groups)
    assert selected["au5_260kx"] == list(range(16))
    first, _ = batches["au5_260kx"][0]
    np.testing.assert_equal(
        first[:, 0, 0, 0].numpy(),
        [64 * 512 + 64, 320 * 512 + 320, 64 * 512 + 320, 320 * 512 + 64],
    )
