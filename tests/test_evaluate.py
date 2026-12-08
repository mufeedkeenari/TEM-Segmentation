import json

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from src.inference.evaluate import (
    confusion,
    evaluate,
    metrics,
    summarize,
    tile_probabilities,
)


@pytest.mark.parametrize("shape", [(19, 27), (1, 5), (8, 8), (8, 13)])
def test_tiled_pointwise_model_preserves_every_border_pixel(shape):
    image = np.linspace(-3, 3, np.prod(shape), dtype=np.float32).reshape(shape)
    actual = tile_probabilities(
        torch.nn.Identity(), image, device="cpu", tile_size=8, overlap=3
    )
    np.testing.assert_allclose(actual, 1 / (1 + np.exp(-image)), atol=2e-7)


def test_overlap_and_tile_geometry_checked():
    with pytest.raises(ValueError, match="multiple of 8"):
        tile_probabilities(
            torch.nn.Identity(), np.ones((8, 8)), device="cpu", tile_size=8, overlap=8
        )


def test_empty_and_nonempty_masks_are_counted_separately():
    rows = []
    for labels, predictions in [([0, 0], [0, 0]), ([0, 0], [0, 1]), ([0, 1], [0, 1])]:
        c = confusion(np.array(predictions, bool), np.array(labels, bool))
        rows.append(c | metrics(c))
    assert rows[0]["dice"] is None
    result = summarize(rows)
    assert result["pooled"]["dice"] == pytest.approx(2 / 3)
    assert result["mean_positive_patch_dice"] == 1
    assert result["blank_patches"] == 2
    assert result["blank_patches_with_false_positives"] == 1
    assert result["blank_pixel_fp_rate"] == 0.25


def test_hdf5_run_with_weights_and_saved_native_mask(tmp_path, monkeypatch):
    # A one-pixel filter lets the test check the exact confusion matrix.
    class PointModel(torch.nn.Conv2d):
        def __init__(self):
            super().__init__(1, 1, 1, bias=False)

    monkeypatch.setattr("src.inference.evaluate.UNet", PointModel)
    model = PointModel()
    model.weight.data.fill_(1.0)
    weights = tmp_path / "weights.pth"
    torch.save(model.state_dict(), weights)
    image = np.full((5, 9, 13), -4.0, dtype=np.float64)
    image[-1, 0, -1] = 4.0
    img, mask = tmp_path / "image.h5", tmp_path / "label.h5"
    with h5py.File(img, "w") as f:
        f.create_dataset("group/data", data=image)
    with h5py.File(mask, "w") as f:
        f.create_dataset("label", data=np.uint8(image[..., None] > 0) * 255)
    options = dict(tile_size=8, overlap=3, save_masks=True)
    target = tmp_path / "out"
    full = evaluate(img, mask, weights, target, **options)
    assert full["start"] == 4 and full["stop_exclusive"] == 5
    assert full["pixel_counts"] == {"tp": 1, "tn": 116, "fp": 0, "fn": 0}
    assert full["hdf5_keys"]["images"] == "/group/data"
    assert json.loads((target / "metrics.json").read_text()) == full
    np.testing.assert_array_equal(
        np.asarray(Image.open(target / "masks" / "4.png")), (image[-1] > 0) * 255
    )
    center = evaluate(
        img, mask, weights, tmp_path / "center", center_only=True, **options
    )
    assert center["pixels"] == 64 and center["blank_patches"] == 1
    assert center["pooled"]["dice"] is None
    with pytest.raises(FileExistsError):
        evaluate(img, mask, weights, target, **options)
    with h5py.File(mask, "r+") as f:
        f["label"][-1, 0, 0, 0] = 8
    invalid = tmp_path / "invalid"
    with pytest.raises(ValueError, match="Invalid binary annotation"):
        evaluate(img, mask, weights, invalid, **options)
    assert not invalid.exists()
