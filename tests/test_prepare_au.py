import h5py
import numpy as np
import pytest

from src.data.prepare_au import selected_cameras


def test_au_transfer_selection_requires_all_expected_acquisitions(tmp_path):
    blocks = [
        [
            "Nanoparticle Size (nm)",
            "Pixel Scale (nm)",
            "Exposure(s)",
            "Magnification",
            "Beam_energy(kV)",
        ],
        ["Dosage (e/A2)"],
        ["Date", "Material", "Nanoparticle Shape", "Support", "Instrument"],
    ]
    dtype = [
        ("index", "i8"),
        ("values_block_0", "f8", (5,)),
        ("values_block_1", "i8", (1,)),
        ("values_block_2", "S9", (5,)),
    ]
    rows = np.zeros(16, dtype=dtype)
    for i in range(16):
        rows[i] = (
            i,
            [5.0, 0.033, 0.1596, 205000 if i < 6 else 260000, 300.0],
            [420],
            [
                b"08/26/21" if i < 15 else b"08/27/21",
                b"Au",
                b"Sphere",
                b"UT Carbon",
                b"Team05",
            ],
        )
    with h5py.File(tmp_path / "cameras.h5", "w") as source:
        ds = source.create_dataset("metadata/table", data=rows[::-1])
        for i, names in enumerate(blocks):
            ds.attrs[f"values_block_{i}_kind"] = np.bytes_(
                "\n".join("V" + v for v in names)
            )
        cameras = selected_cameras(ds)
        assert len(cameras) == 15
        assert (cameras[6]["camera_key"], cameras[6]["magnification"]) == (
            "0006",
            260000,
        )
        changed = ds[1]
        changed["values_block_2"][0] = b"08/27/21"
        ds[1] = changed
        with pytest.raises(ValueError, match="selected camera acquisition"):
            selected_cameras(ds)
        for i in range(10):
            camera = ds[i]
            camera["index"] = 199 + i
            camera["values_block_0"] = [5.0, 0.026, 0.1596, 260000, 300]
            camera["values_block_1"] = [450]
            camera["values_block_2"][0] = b"10/06/21"
            ds[i] = camera
        october = selected_cameras(ds, "october-holdout")
        assert [row["camera_key"] for row in october] == [
            f"{i:04}" for i in range(199, 209)
        ]
        assert all(row["dose_e_per_A2"] == 450 for row in october)
        wrong_support = ds[0]
        wrong_support["values_block_2"][3] = b"UTC"
        ds[0] = wrong_support
        with pytest.raises(ValueError, match="selected camera acquisition"):
            selected_cameras(ds, "october-holdout")


def test_transfer_rejects_relabelled_camera_field_before_inference(tmp_path):
    import csv
    import json
    from src.data.camera_fields import COORDS
    from src.inference.evaluate_au_transfer import run

    cameras = [
        {"camera_key": f"{i:04}", "magnification": 205000 if i < 6 else 260000}
        for i in range(15)
    ]
    (tmp_path / "source.json").write_text(json.dumps({"cameras": cameras}))
    with (tmp_path / "camera_fields.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow(["index", "camera_key", "magnification", "top", "left"])
        for i, c in enumerate(cameras):
            for j, (y, x) in enumerate((y, x) for y in COORDS for x in COORDS):
                w.writerow(
                    [i * 4 + j, c["camera_key"], c["magnification"], y, x + int(i == 4)]
                )
    with pytest.raises(ValueError, match="Field indices"):
        run(tmp_path, tmp_path / "weights", tmp_path / "out", 1)
    assert not (tmp_path / "out").exists()


def test_range_reader_preserves_bytes_across_blocks_and_checks_response(monkeypatch):
    from src.data.fetch_au_subset import RangeReader

    raw = bytes(range(251)) * 100

    class Reply:
        def __init__(self, headers, content=b"", status_code=200):
            self.headers, self.content, self.status_code = headers, content, status_code

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

    monkeypatch.setattr(
        "requests.head",
        lambda *_args, **_kwargs: Reply({"Content-Length": str(len(raw))}),
    )

    def get(_url, headers, **kwargs):
        a, b = map(int, headers["Range"].removeprefix("bytes=").split("-"))
        return Reply({"Content-Range": f"bytes {a}-{b}/*"}, raw[a : b + 1], 206)

    monkeypatch.setattr("requests.get", get)
    reader = RangeReader("https://example.invalid/data")
    reader.seek(16000)
    assert reader.read(800) == raw[16000:16800]
    reader.seek(-4, 2)
    assert reader.read(100) == raw[-4:]
    monkeypatch.setattr("requests.get", lambda *_args, **_kw: Reply({}))
    with pytest.raises(ValueError, match="byte range"):
        reader.range(0, 3)
