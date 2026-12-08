import json

import h5py
import numpy as np
import pytest
import torch

from src.config import IMAGES_FILENAME, MASKS_FILENAME
from src.data.audit_au_groups import evaluate_historical_split
from src.data.splits import hash_file, split_frames
from src.engine import train


def files(tmp_path):
    images, masks = tmp_path / IMAGES_FILENAME, tmp_path / MASKS_FILENAME
    values = np.zeros((10, 256, 256), dtype=np.uint8)
    for path, key in ((images, "images"), (masks, "labels")):
        with h5py.File(path, "w") as handle:
            handle.create_dataset(key, data=values)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            dict(
                input_sha256={"images": hash_file(images), "masks": hash_file(masks)},
                patches=[dict(index=i, camera=f"camera-{i % 5}") for i in range(10)],
            )
        )
    )
    return images, masks, manifest


def test_camera_holdout_is_complete_deterministic_and_disjoint(tmp_path):
    images, masks, manifest = files(tmp_path)
    split = split_frames(10, images, masks, manifest, 42)
    data = json.loads(manifest.read_text())
    data["patches"].reverse()
    manifest.write_text(json.dumps(data))
    reordered = split_frames(10, images, masks, manifest, 42)
    assert reordered["train_indices"] == split["train_indices"]
    assert reordered["validation_indices"] == split["validation_indices"]
    a, b = split["train_indices"], split["validation_indices"]
    assert sorted(a + b) == list(range(10))
    assert {i % 5 for i in a}.isdisjoint(i % 5 for i in b)
    assert len(b) == 2
    assert split_frames(10, images, masks)["validation_indices"] == [8, 9]


@pytest.mark.parametrize("bad", ["duplicate", "omitted", "range", "empty", "hash"])
def test_bad_manifest_cannot_assign_split(tmp_path, bad):
    images, masks, manifest = files(tmp_path)
    data = json.loads(manifest.read_text())
    if bad == "duplicate":
        data["patches"][0]["index"] = 1
    elif bad == "omitted":
        data["patches"].pop()
    elif bad == "range":
        data["patches"][0]["index"] = 10
    elif bad == "empty":
        data["patches"][0]["camera"] = ""
    else:
        data["input_sha256"]["images"] = "bad"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        split_frames(10, images, masks, manifest)


def test_checkpoint_published_with_hash_bound_assignments(tmp_path, monkeypatch):
    images, masks, manifest = files(tmp_path)
    checkpoint = tmp_path / "weights.pth"
    monkeypatch.setattr(train, "UNet", lambda **kwargs: torch.nn.Conv2d(1, 1, 1))

    def fit_stub(model, train_loader, val_loader, destination, **kwargs):
        assert len(train_loader.dataset) == 8
        assert len(val_loader.dataset) == 2
        torch.save(model.state_dict(), destination)
        return 1

    monkeypatch.setattr(train, "fit", fit_stub)
    train.train_model(raw_dir=tmp_path, checkpoint=checkpoint, camera_manifest=manifest)
    digest = hash_file(checkpoint)
    summary = json.loads((tmp_path / f"weights.pth.{digest}.split.json").read_text())
    assert summary["checkpoint_sha256"] == digest
    assert summary["manifest_sha256"] == hash_file(manifest)
    assert summary["best_epoch"] == 1
    assert len(summary["validation_cameras"]) == 1


def test_camera_strata_reconcile_native_pixel_counts(tmp_path):
    patches = [dict(index=i, camera="shared" if i < 9 else "novel") for i in range(10)]
    frames = tmp_path / "frames.csv"
    frames.write_text("index,tp,fp,fn,tn\n8,4,2,1,3\n9,0,1,0,9\n")
    report = evaluate_historical_split({"patches": patches}, frames)
    assert report["strata"]["shared_camera"]["pooled_dice"] == pytest.approx(8 / 11)
    assert report["strata"]["unseen_camera"]["pooled_dice"] == 0
    frames.write_text("index,tp,fp,fn,tn\n8,4,2,1,3\n")
    with pytest.raises(ValueError, match="indices"):
        evaluate_historical_split({"patches": patches}, frames)
