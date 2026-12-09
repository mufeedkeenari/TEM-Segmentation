"""Prepare the 5 nm Au, 205 kx and 260 kx transfer check from the MDF camera collection."""

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from src.data.camera_fields import standardized_fields

SOURCE = "https://data.materialsdatafacility.org/foundry/hrtem_nanoparticles_generalization_v1.1/Au_on_UTC.h5"
SOURCE_DOI = "10.18126/z4mr-xwk5"
MAGNIFICATIONS = (205000, 260000)


SESSIONS = ("august-transfer", "october-holdout")


def selected_cameras(table, session="august-transfer"):
    """Select by acquisition metadata and require the keys of the recorded release."""
    # Pandas stores column names in protocol-0 attribute text. Read as text only.
    columns = [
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
    for index, expected in enumerate(columns):
        encoded = table.attrs[f"values_block_{index}_kind"].decode()
        reported = [
            line.split("V", 1)[1] for line in encoded.splitlines() if "V" in line
        ]
        if reported != expected:
            raise ValueError(f"Unexpected metadata columns: {reported}")
    if session not in SESSIONS:
        raise ValueError(f"Unknown camera selection {session}")
    october = session == "october-holdout"
    session_date = "10/06/21" if october else "08/26/21"
    magnifications = (260000,) if october else MAGNIFICATIONS
    selected = []
    for row in table[:]:
        size, nm_per_px, exposure, mag, voltage = row["values_block_0"]
        date, material, shape, support, instrument = [
            s.decode() for s in row["values_block_2"]
        ]
        if (date, material, size, support) != (
            session_date,
            "Au",
            5.0,
            "UT Carbon",
        ) or mag not in magnifications:
            continue
        selected.append(
            {
                "camera_key": f"{row['index']:04d}",
                "magnification": int(mag),
                "nm_per_pixel": float(nm_per_px),
                "dose_e_per_A2": int(row["values_block_1"][0]),
                "exposure_s": float(exposure),
                "beam_energy_kV": float(voltage),
                "instrument": instrument,
                "date": date,
                "material": material,
                "size_nm": float(size),
            }
        )
    selected.sort(key=lambda c: (c["magnification"], c["camera_key"]))
    expected = (
        [(f"{i:04}", 260000) for i in range(199, 209)]
        if october
        else [(f"{i:04}", 205000 if i < 6 else 260000) for i in range(15)]
    )
    if [(c["camera_key"], c["magnification"]) for c in selected] != expected:
        raise ValueError(
            "The selected camera acquisition differs from the recorded MDF release"
        )
    return selected


def prepare(source, destination, session="august-transfer"):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "fields"
        stage.mkdir()
        with h5py.File(source, "r") as src, h5py.File(stage / "fields.h5", "w") as out:
            selected = selected_cameras(src["metadata/table"], session)
            shape = (4 * len(selected), 512, 512)
            images = out.create_dataset("images", shape, dtype="f4")
            labels = out.create_dataset("labels", shape, dtype="u1")
            rows = []
            for camera in selected:
                key = camera["camera_key"]
                raw = src["image"][key][:]
                mask = src["label"][key][:]
                if raw.shape != (4096, 4096) or mask.shape != raw.shape:
                    raise ValueError(f"Unexpected source geometry at camera {key}")
                if not np.isin(np.unique(mask), [0, 1, 255]).all():
                    raise ValueError(f"Expected binary annotation at camera {key}")
                camera["image_sha256"] = hashlib.sha256(raw.tobytes()).hexdigest()
                camera["label_sha256"] = hashlib.sha256(mask.tobytes()).hexdigest()
                for y, x, region, field in standardized_fields(raw, key):
                    i = len(rows)
                    images[i] = field
                    labels[i] = mask[region] != 0
                    rows.append([i, key, camera["magnification"], y, x])
        with (stage / "camera_fields.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "camera_key", "magnification", "top", "left"])
            writer.writerows(rows)
        report = {
            "source": SOURCE,
            "doi": SOURCE_DOI,
            "camera_frames": len(selected),
            "fields": len(rows),
            "sampled_area_fraction": 1 / 16,
            "preprocessing": "Whole-camera mean and population SD, native pixel spacing. No additional flat-field correction.",
            "hash_scope": "Complete contiguous image and label array bytes for each selected camera, in C order at the original dtype.",
            "cameras": selected,
        }
        (stage / "source.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf8"
        )
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="MDF Au_on_UTC.h5")
    parser.add_argument("destination", type=Path, help="Fresh directory")
    parser.add_argument("--session", choices=SESSIONS, default=SESSIONS[0])
    args = parser.parse_args()
    prepare(**vars(args))
