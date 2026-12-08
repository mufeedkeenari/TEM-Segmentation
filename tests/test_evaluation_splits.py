import csv
import json

import h5py
import numpy as np
import pytest
import torch

from src.inference.evaluate import evaluate, sha256, validation_indices


def inputs(tmp_path):
    img, mask, weights = [
        tmp_path / name for name in ("images.h5", "masks.h5", "w.pth")
    ]
    for path in (img, mask):
        with h5py.File(path, "w") as handle:
            handle["data"] = np.zeros((5, 8, 8), dtype=np.uint8)
    torch.save(torch.nn.Identity().state_dict(), weights)
    hashes = {
        k: sha256(p)
        for k, p in (("images", img), ("masks", mask), ("weights", weights))
    }
    metadata = dict(
        input_sha256={k: hashes[k] for k in ("images", "masks")},
        checkpoint_sha256=hashes["weights"],
        method="source_camera",
        train_indices=[0, 2, 4],
        validation_indices=[1, 3],
        train_cameras=["a", "b"],
        validation_cameras=["c"],
    )
    sidecar = tmp_path / f"{weights.name}.{hashes['weights']}.split.json"
    sidecar.write_text(json.dumps(metadata))
    return img, mask, weights, sidecar, metadata, hashes


@pytest.mark.parametrize("explicit", [False, True])
def test_evaluator_scores_only_recorded_validation_ids(tmp_path, monkeypatch, explicit):
    img, mask, weights, sidecar, _, _ = inputs(tmp_path)
    monkeypatch.setattr("src.inference.evaluate.UNet", torch.nn.Identity)
    if explicit:
        sidecar = sidecar.rename(tmp_path / "training-split.json")
    output = tmp_path / "out"
    report = evaluate(
        img,
        mask,
        weights,
        output,
        split_manifest=sidecar if explicit else None,
        tile_size=8,
        overlap=0,
    )
    assert report["validation_indices"] == [1, 3]
    assert report["split_manifest_sha256"] == sha256(sidecar)
    assert report["start"] is None and report["stop_exclusive"] is None
    with (output / "frames.csv").open() as handle:
        assert [int(row["index"]) for row in csv.DictReader(handle)] == [1, 3]


@pytest.mark.parametrize(
    "issue", ["image", "mask", "weights", "duplicate", "gap", "camera", "range"]
)
def test_inconsistent_training_manifest_is_rejected(tmp_path, issue):
    _, _, weights, sidecar, metadata, hashes = inputs(tmp_path)
    if issue == "image":
        metadata["input_sha256"]["images"] = "different"
    elif issue == "mask":
        metadata["input_sha256"]["masks"] = "different"
    elif issue == "weights":
        metadata["checkpoint_sha256"] = "different"
    elif issue == "duplicate":
        metadata["train_indices"][0] = 3
    elif issue == "gap":
        metadata["validation_indices"].pop()
    elif issue == "camera":
        metadata["train_cameras"].append("c")
    sidecar.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        validation_indices(
            5, weights, hashes, sidecar, 0 if issue == "range" else None, None
        )


def test_external_stack_requires_explicit_range_if_sidecar_discovered(tmp_path):
    _, _, weights, _, _, hashes = inputs(tmp_path)
    hashes["masks"] = "other masks"
    with pytest.raises(ValueError, match="external"):
        validation_indices(5, weights, hashes, None, None, None)
    indices, selection = validation_indices(5, weights, hashes, None, 0, None)
    assert list(indices) == list(range(5))
    assert selection == {"start": 0, "stop_exclusive": 5}
