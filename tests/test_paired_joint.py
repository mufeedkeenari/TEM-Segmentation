"""Exercise paired test selection, packed mask reuse and camera-level aggregation."""

import json

import h5py
import pytest
import torch

from src.inference import paired_joint as pj


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return 0 * x + self.bias


def test_full_pairing_resumes_masks_and_keeps_blank_camera(tmp_path, monkeypatch):
    monkeypatch.setattr(pj.unet, "UNet", Tiny)
    folder = tmp_path / "fields"
    folder.mkdir()
    (folder / "fields.csv").write_text(
        "index,condition,camera,split,top,left\n"
        "0,au5_205kx,au5_205kx:01,train,0,0\n"
        "1,au5_205kx,au5_205kx:02,validation,0,0\n"
        "2,au5_205kx,au5_205kx:03,test,0,0\n"
        "3,au5_205kx,au5_205kx:04,test,0,0\n"
        "4,au10_330kx,au10_330kx:05,retention,0,0\n",
        encoding="utf8",
    )
    with h5py.File(folder / "fields.h5", "w") as f:
        f.create_dataset("images", (5, 512, 512), dtype="f4")
        y = f.create_dataset("labels", (5, 512, 512), dtype="u1")
        y[2, :2] = 1
        y[4, :1] = 1
    hashes = {
        name: pj.evaluate.sha256(folder / name) for name in ("fields.csv", "fields.h5")
    }
    prov = folder / "provenance.json"
    prov.write_text(json.dumps({"sha256": hashes}), encoding="utf8")
    model = Tiny()
    saved = []
    for name, bias in (("original", -4), ("joint", 4)):
        path = tmp_path / f"{name}.pt"
        model.bias.data.fill_(bias)
        torch.save(model.state_dict(), path)
        out = tmp_path / name
        record = pj.score(folder, path, out, threads=1)
        assert record["fields"] == 3
        assert pj.score(folder, path, out, threads=1) == record
        saved.append(record["context"]["weights"])
    train = tmp_path / "training.json"
    train.write_text(
        json.dumps(
            {
                "threshold": 0.8,
                "validation_indices": {"au5_205kx": [1]},
                "sha256": {
                    **hashes,
                    "initial_weights": saved[0],
                    "weights.pth": saved[1],
                    "provenance.json": pj.evaluate.sha256(prov),
                },
            }
        ),
        encoding="utf8",
    )
    report = pj.compare(
        folder, tmp_path / "original", tmp_path / "joint", train, tmp_path / "results"
    )
    old = report["primary_test"]["original"]
    new = report["primary_test"]["joint"]
    balanced = report["equal_condition_pooled_dice"]
    assert balanced["original"] == 0 and balanced["joint"] == pytest.approx(new["dice"])
    assert balanced["paired_camera_bootstrap"]["interval_95"] == pytest.approx(
        [new["dice"], new["dice"]]
    )
    assert old["fn"] == 1024 and old["precision"] is None and old["dice"] == 0
    assert new["tp"] == 1024 and new["blank_camera_fp_pixels"] == 512**2
    assert new["cameras"] == 2 and new["positive_cameras"] == 1
    expected = 2 * 1024 / (512**2 + 1024)
    assert report["paired_primary_bootstrap"]["interval_95"] == pytest.approx(
        [expected, expected]
    )
    assert report["historical_au10_retention"]["joint"]["tp"] == 512
    with h5py.File(tmp_path / "joint" / "masks.h5", "r+") as f:
        f["packed"][0, 0, 0] = 0
    with pytest.raises(ValueError, match="hash mismatch"):
        pj.compare(
            folder, tmp_path / "original", tmp_path / "joint", train, tmp_path / "other"
        )


def test_camera_cannot_cross_partitions(tmp_path):
    (tmp_path / "fields.csv").write_text(
        "index,condition,camera,split,top,left\n"
        "0,test,test:01,train,0,0\n1,test,test:01,test,512,0\n",
        encoding="utf8",
    )
    with pytest.raises(ValueError, match="assignment"):
        pj.read_fields(tmp_path)


def test_paired_bootstrap_uses_equal_condition_weight():
    rows = []
    for condition, pairs in [("c1", [(0.1, 0.4)]), ("c2", [(0.9, 0.8), (0.5, 0.4)])]:
        for camera, pair in enumerate(pairs):
            for role, score in zip(("original", "joint"), pair):
                rows.append(
                    dict(
                        condition=condition,
                        camera=camera,
                        model=role,
                        split="test",
                        positive_pixels=1,
                        dice=score,
                    )
                )
    result = pj.paired_bootstrap(rows, draws=100)
    assert result["equal_condition_mean_delta"] == pytest.approx(0.1)
    assert result["interval_95"] == pytest.approx([0.1, 0.1])
