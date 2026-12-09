import csv
from collections import Counter, defaultdict
from pathlib import Path

import pytest

from src.data.joint_fields import BUDGETS, OFFSETS, camera_split

BASE = Path(__file__).resolve().parents[1] / "reports/joint_inputs"


@pytest.mark.parametrize("condition", BUDGETS)
def test_frozen_camera_roles_and_field_geometry(condition):
    with (BASE / "cameras.csv").open(newline="", encoding="utf8") as file:
        rows = [r for r in csv.DictReader(file) if r["condition"] == condition]
    expected = {r["camera"].split(":")[1]: r["split"] for r in rows}
    assert camera_split(condition, reversed(list(expected))) == expected
    n, t, v = BUDGETS[condition]
    assert Counter(expected.values()) == {
        "test": t,
        "validation": v,
        "train": n - t - v,
    }
    with (BASE / "fields.csv").open(newline="", encoding="utf8") as file:
        fields = [r for r in csv.DictReader(file) if r["condition"] == condition]
    coords = defaultdict(list)
    for r in fields:
        key = r["camera"].split(":")[1]
        assert r["split"] == expected[key]
        coords[key].append((int(r["top"]), int(r["left"])))
    assert set(coords) == set(expected)
    assert all(s == [(y, x) for y in OFFSETS for x in OFFSETS] for s in coords.values())


def test_retention_is_wholly_absent_from_fitting():
    with (BASE / "fields.csv").open(newline="", encoding="utf8") as file:
        rows = list(csv.DictReader(file))
    assert [int(r["index"]) for r in rows] == list(range(544))
    old = [r for r in rows if r["condition"] == "au10_330kx"]
    assert len(old) == 128
    assert Counter(r["split"] for r in old) == {"train": 107, "retention": 21}
    for r in old:
        assert (r["split"] == "retention") == (
            r["camera"].rsplit("_", 1)[1] in {"02", "15"}
        )


def test_split_rejects_incomplete_or_duplicate_camera_ids():
    with pytest.raises(ValueError, match="source cameras"):
        camera_split("au5_205kx", ["0"] * 6)
    with pytest.raises(ValueError, match="source cameras"):
        camera_split("au5_205kx", ["0"])
