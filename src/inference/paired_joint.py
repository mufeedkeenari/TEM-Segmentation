"""Score two frozen U-Nets on identical camera-held-out fields and compare paired errors."""

import argparse
import csv
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from src.data import transforms
from src.inference import evaluate
from src.models import unet

THRESHOLD = 0.80
TILE = 256
OVERLAP = 64
ROLES = ("test", "retention")


def read_fields(folder):
    with (folder / "fields.csv").open(encoding="utf8", newline="") as csvfile:
        rows = list(csv.DictReader(csvfile))
    roles = {}
    locations = set()
    for i, row in enumerate(rows):
        for name in ("index", "top", "left"):
            row[name] = int(row[name])
        camera = row["camera"]
        key = (camera, row["top"], row["left"])
        if (
            row["index"] != i
            or not camera.startswith(row["condition"] + ":")
            or row["split"] not in {"train", "validation", *ROLES}
            or roles.setdefault(camera, row["split"]) != row["split"]
            or key in locations
        ):
            raise ValueError(f"Inconsistent field or camera assignment at row {i}")
        locations.add(key)
    selected = [r for r in rows if r["split"] in ROLES]
    if not selected or any(
        r["split"] == "retention" and r["condition"] != "au10_330kx" for r in selected
    ):
        raise ValueError("Unexpected held-out cohort")
    return selected


def inputs(folder):
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf8"))
    hashes = {f: evaluate.sha256(folder / f) for f in ("fields.h5", "fields.csv")}
    if any(provenance["sha256"][f] != h for f, h in hashes.items()):
        raise ValueError("Prepared field data differs from the preparation manifest")
    return hashes


def score(folder, weights, output, threads=4):
    """Cache aligned thresholded masks. Resume interrupted runs only on identical inputs."""
    if threads < 1:
        raise ValueError("Positive CPU thread count required")
    selected = read_fields(folder)
    torch.set_num_threads(threads)
    context = dict(
        inputs=inputs(folder),
        weights=evaluate.sha256(weights),
        threshold=THRESHOLD,
        tile_size=TILE,
        overlap=OVERLAP,
        threads=threads,
        device="cpu",
        dtype="float32",
        torch_version=str(torch.__version__),
        inference_sha256=evaluate.sha256(Path(evaluate.__file__)),
        transform_sha256=evaluate.sha256(Path(transforms.__file__)),
        model_sha256=evaluate.sha256(Path(unet.__file__)),
    )
    config = json.dumps(context, sort_keys=True)
    output.mkdir(parents=True, exist_ok=True)
    meta = output / "scores.json"
    final = output / "masks.h5"
    partial = output / "masks.partial.h5"
    if meta.exists():
        old = json.loads(meta.read_text(encoding="utf8"))
        if old["context"] != context or old["mask_sha256"] != evaluate.sha256(final):
            raise ValueError("Completed cache differs from requested inference")
        return old
    if final.exists():
        # A completed rename before the small summary write is safe to resume.
        if partial.exists():
            raise FileExistsError("Found two unsealed mask caches")
        final.rename(partial)
    model = unet.UNet().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    n = len(selected)
    with h5py.File(folder / "fields.h5") as data, h5py.File(partial, "a") as cache:
        image = data["images"]
        if image.shape[1:] != (512, 512) or image.dtype != np.float32:
            raise ValueError("Expected prepared 512-pixel float32 fields")
        indices = np.array([r["index"] for r in selected], dtype=int)
        if "context" in cache.attrs:
            if cache.attrs["context"] != config or not np.array_equal(
                cache["index"][:], indices
            ):
                raise ValueError("Partial cache provenance differs")
        else:
            cache.create_dataset("index", data=indices)
            cache.create_dataset(
                "packed", (n, 512, 64), dtype="u1", chunks=(1, 512, 64)
            )
            cache.create_dataset("mask_digest", (n,), dtype="S64")
            cache.attrs["context"] = config
        for pos, i in enumerate(indices):
            if cache["mask_digest"][pos]:
                expected = cache["mask_digest"][pos].decode()
                if (
                    hashlib.sha256(cache["packed"][pos].tobytes()).hexdigest()
                    != expected
                ):
                    raise ValueError("Partial cached mask digest mismatch")
                continue
            probs = evaluate.tile_probabilities(
                model, image[i], device="cpu", tile_size=TILE, overlap=OVERLAP
            )
            bits = np.packbits(probs > THRESHOLD, axis=1, bitorder="big")
            cache["packed"][pos] = bits
            cache.flush()
            cache["mask_digest"][pos] = (
                hashlib.sha256(bits.tobytes()).hexdigest().encode()
            )
            cache.flush()
            if pos % 8 == 0 or pos + 1 == n:
                print(f"{output.name}: {pos + 1}/{n} fields", flush=True)
    partial.rename(final)
    report = dict(context=context, fields=n, mask_sha256=evaluate.sha256(final))
    tmp = output / "scores.partial.json"
    tmp.write_text(json.dumps(report, indent=2), encoding="utf8")
    os.replace(tmp, meta)
    return report


COUNT_KEYS = ("tp", "fp", "fn", "tn")


def counted(rows):
    counts = {k: sum(row[k] for row in rows) for k in COUNT_KEYS}
    return dict(
        pixels=sum(counts.values()),
        positive_pixels=counts["tp"] + counts["fn"],
        **counts,
        **evaluate.metrics(counts),
    )


def camera_scores(fields):
    groups = defaultdict(list)
    for row in fields:
        groups[(row["condition"], row["camera"], row["split"], row["model"])].append(
            row
        )
    return [
        dict(
            condition=c,
            camera=camera,
            split=role,
            model=model,
            fields=len(entries),
            **counted(entries),
        )
        for (c, camera, role, model), entries in sorted(groups.items())
    ]


def joint_summary(cameras):
    result = {}
    for model in ("original", "joint"):
        group = [r for r in cameras if r["model"] == model]
        positive = [r for r in group if r["positive_pixels"] > 0]
        blank = [r for r in group if not r["positive_pixels"]]
        result[model] = {
            "fields": sum(r["fields"] for r in group),
            "cameras": len(group),
            "positive_cameras": len(positive),
            **counted(group),
            "camera_macro_dice_positive_truth": float(
                np.mean([r["dice"] for r in positive])
            )
            if positive
            else None,
            "blank_camera_fp_pixels": sum(r["fp"] for r in blank),
            "blank_camera_pixels": sum(r["pixels"] for r in blank),
        }
    result["joint_minus_original"] = {
        k: result["joint"][k] - result["original"][k]
        if result["joint"][k] is not None and result["original"][k] is not None
        else None
        for k in (
            "dice",
            "iou",
            "precision",
            "recall",
            "camera_macro_dice_positive_truth",
        )
    }
    return result


def paired_bootstrap(cameras, *, seed=20261209, draws=20000):
    """Resample whole paired positive-reference cameras within each transfer condition."""
    grouped = defaultdict(dict)
    for row in cameras:
        if row["split"] == "test" and row["positive_pixels"] > 0:
            grouped[(row["condition"], row["camera"])][row["model"]] = row["dice"]
    differences = defaultdict(list)
    for (condition, _), pair in sorted(grouped.items()):
        differences[condition].append(pair["joint"] - pair["original"])
    if not differences:
        raise ValueError("No positive primary test cameras for paired analysis")
    rng = np.random.default_rng(seed)
    samples = []
    group_means = {}
    for condition, values in sorted(differences.items()):
        deltas = np.asarray(values)
        samples.append(
            rng.choice(deltas, (draws, len(deltas)), replace=True).mean(axis=1)
        )
        group_means[condition] = float(deltas.mean())
    sampled = np.stack(samples, axis=0).mean(axis=0)
    return {
        "estimand": "Joint minus original Dice. Average the paired Dice changes of positive-truth cameras within each test condition, then weight conditions equally.",
        "method": "Percentile bootstrap of camera pairs with replacement within each condition; fixed numbers of cameras. Blank-only cameras are reported separately. Small strata and a single split limit interpretation.",
        "seed": seed,
        "draws": draws,
        "positive_cameras": sum(map(len, differences.values())),
        "cameras_by_condition": {k: len(v) for k, v in differences.items()},
        "mean_delta_by_condition": group_means,
        "equal_condition_mean_delta": float(np.mean(list(group_means.values()))),
        "interval_95": np.quantile(sampled, [0.025, 0.975]).tolist(),
    }


def pooled_bootstrap(cameras, *, seed=20261209, draws=20000):
    """Resample paired TP/FP/FN totals within condition and truth-presence strata."""
    by_camera = defaultdict(dict)
    for row in cameras:
        if row["split"] == "test":
            key = (row["condition"], row["positive_pixels"] > 0, row["camera"])
            by_camera[key][row["model"]] = [row[k] for k in ("tp", "fp", "fn")]
    strata = defaultdict(list)
    for (condition, has_truth, _), pair in sorted(by_camera.items()):
        strata[condition, has_truth].append([pair["original"], pair["joint"]])
    rng = np.random.default_rng(seed)
    totals = {}
    for (condition, _), pairs in sorted(strata.items()):
        array = np.array(pairs)
        ids = rng.integers(0, len(array), (draws, len(array)))
        totals.setdefault(condition, np.zeros((draws, 2, 3), dtype="int64"))
        totals[condition] += array[ids].sum(axis=1)
    changes = []
    for samples in totals.values():
        tp, fp, fn = samples.transpose(2, 0, 1)
        denominators = 2 * tp + fp + fn
        if not np.all(denominators):
            raise ValueError("Undefined pooled Dice in resampled test condition")
        scores = 2 * tp / denominators
        changes.append(scores[:, 1] - scores[:, 0])
    return {
        "method": "Percentile bootstrap of equal-condition pooled Dice changes. Resample paired original/joint whole-camera confusion counts within condition and truth-presence strata, preserving numbers of blank and positive cameras.",
        "seed": seed,
        "draws": draws,
        "interval_95": np.quantile(np.mean(changes, axis=0), [0.025, 0.975]).tolist(),
        "scope": "Descriptive uncertainty conditional on these few cameras, the observed blank/positive composition and the fixed split.",
    }


def compare(folder, original, joint, training, destination):
    if destination.exists():
        raise FileExistsError(destination)
    rows = read_fields(folder)
    hashes = inputs(folder)
    paths = {"original": original, "joint": joint}
    metadata = {
        k: json.loads((v / "scores.json").read_text(encoding="utf8"))
        for k, v in paths.items()
    }
    train = json.loads(training.read_text(encoding="utf8"))
    wh = {k: v["context"]["weights"] for k, v in metadata.items()}
    training_hashes = train["sha256"]
    if (
        wh["original"] != training_hashes["initial_weights"]
        or wh["joint"] != training_hashes["weights.pth"]
        or wh["joint"] == wh["original"]
        or train["threshold"] != THRESHOLD
        or any(training_hashes.get(k) != v for k, v in hashes.items())
        or training_hashes["provenance.json"]
        != evaluate.sha256(folder / "provenance.json")
    ):
        raise ValueError("Checkpoint training lineage or operating point differs")
    same = [
        {k: v for k, v in meta["context"].items() if k != "weights"}
        for meta in metadata.values()
    ]
    if (
        same[0] != same[1]
        or same[0]["inputs"] != hashes
        or same[0]["threshold"] != THRESHOLD
    ):
        raise ValueError("Prediction contexts or prepared inputs differ")
    indices = np.array([row["index"] for row in rows])
    selected_validation = {
        i for ids in train["validation_indices"].values() for i in ids
    }
    if set(indices).intersection(selected_validation):
        raise ValueError("Held-out field used for validation")
    result = []
    for model, run in paths.items():
        path = run / "masks.h5"
        if evaluate.sha256(path) != metadata[model]["mask_sha256"]:
            raise ValueError("Prediction cache hash mismatch")
        with h5py.File(path) as cache, h5py.File(folder / "fields.h5") as source:
            if (
                not np.array_equal(cache["index"][:], indices)
                or json.loads(cache.attrs["context"]) != metadata[model]["context"]
                or cache["packed"].shape != (len(rows), 512, 64)
            ):
                raise ValueError(
                    "Prediction cache is not aligned with the selected fields"
                )
            for i, row in enumerate(rows):
                y = source["labels"][row["index"]]
                if not np.isin(y, [0, 1]).all():
                    raise ValueError(
                        f"Expected binary prepared masks at {row['index']}"
                    )
                pred = np.unpackbits(cache["packed"][i], axis=1, bitorder="big").astype(
                    bool
                )
                result.append(
                    dict(
                        **row, model=model, **counted([evaluate.confusion(pred, y > 0)])
                    )
                )
    cameras = camera_scores(result)
    primary = [r for r in cameras if r["split"] == "test"]
    retention = [r for r in cameras if r["split"] == "retention"]
    report = {
        "primary_test": joint_summary(primary),
        "conditions": {
            c: joint_summary([r for r in cameras if r["condition"] == c])
            for c in sorted({r["condition"] for r in cameras})
        },
        "historical_au10_retention": joint_summary(retention),
        "paired_primary_bootstrap": paired_bootstrap(cameras),
        "checkpoint_sha256": wh,
        "training_manifest_sha256": evaluate.sha256(training),
        "field_data_sha256": hashes,
        "mask_files_sha256": {k: v["mask_sha256"] for k, v in metadata.items()},
        "inference": {k: v for k, v in same[0].items() if k != "inputs"},
        "coverage": "Transfer: 16 disjoint native 512² fields per reserved 4096² camera at fixed 4-by-4 lattice positions. Retention: 21 available historical fields on two cameras.",
        "interpretation": "Train, validation and test fields from the joint experiment use distinct original cameras within each transfer condition. Previous audits included these transfer conditions. The retention cameras had appeared in historical validation.",
    }
    conditions = sorted({r["condition"] for r in primary})
    equal = {
        model: float(
            np.mean([report["conditions"][c][model]["dice"] for c in conditions])
        )
        for model in ("original", "joint")
    }
    report["equal_condition_pooled_dice"] = {
        "conditions": conditions,
        "paired_camera_bootstrap": pooled_bootstrap(cameras),
        **equal,
        "joint_minus_original": equal["joint"] - equal["original"],
        "definition": "Pool confusion counts within each primary test condition, compute its Dice, then take the unweighted mean across conditions.",
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "comparison"
        stage.mkdir()
        for filename, data in (("fields.csv", result), ("cameras.csv", cameras)):
            with (stage / filename).open("w", newline="", encoding="utf8") as out:
                writer = csv.DictWriter(
                    out, fieldnames=list(data[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(data)
        report["output_sha256"] = {p.name: evaluate.sha256(p) for p in stage.iterdir()}
        (stage / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        stage.rename(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(required=True, dest="command")
    s = subs.add_parser("score")
    for name in ("folder", "weights", "output"):
        s.add_argument(name, type=Path)
    s.add_argument("--threads", type=int, default=4)
    c = subs.add_parser("compare")
    for name in ("folder", "original", "joint", "training", "destination"):
        c.add_argument(name, type=Path)
    args = vars(parser.parse_args())
    if args.pop("command") == "score":
        score(**args)
    else:
        comparison = compare(**args)
        print(json.dumps(comparison["primary_test"], indent=2))
