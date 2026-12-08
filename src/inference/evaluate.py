"""Native-resolution U-Net inference and pixel-level audit of paired TEM patches."""

import argparse
import csv
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

from src.data.transforms import get_inference_transforms
from src.models.unet import UNet


def _starts(length, size, stride):
    last = length - size
    starts = list(range(0, last + 1, stride))
    if starts[-1] != last:
        starts.append(last)
    return starts


@torch.inference_mode()
def tile_probabilities(model, image, *, device, tile_size=256, overlap=64):
    """Blend aligned tile probabilities across a 2-D patch at native pixel spacing."""
    if tile_size < 8 or tile_size % 8 or not 0 <= overlap < tile_size:
        raise ValueError(
            "Tile size must be a positive multiple of 8, with 0 <= overlap < tile size"
        )
    if image.ndim != 2 or min(image.shape) == 0 or not np.isfinite(image).all():
        raise ValueError("Expected a finite, nonempty 2-D grayscale patch")
    if image.dtype not in (np.uint8, np.float32, np.float64):
        raise ValueError(
            "Expected uint8 or floating-point intensities matching training"
        )
    height, width = image.shape
    padded = np.pad(
        image,
        ((0, max(0, tile_size - height)), (0, max(0, tile_size - width))),
        mode="edge",
    )
    accumulated = np.zeros(padded.shape, dtype=np.float64)
    total_weight = np.zeros_like(accumulated)
    # Strictly positive triangular taper avoids discarding pixels at outer borders.
    t = np.arange(1, tile_size + 1, dtype=np.float64)
    w = np.minimum(t, t[::-1])
    taper = np.outer(w, w)
    transform = get_inference_transforms(tile_size)
    for y in _starts(padded.shape[0], tile_size, tile_size - overlap):
        for x in _starts(padded.shape[1], tile_size, tile_size - overlap):
            region = np.s_[y : y + tile_size, x : x + tile_size]
            tile = transform(image=padded[region])["image"].unsqueeze(0).to(device)
            probabilities = model(tile).sigmoid()[0, 0].cpu().numpy()
            if (
                probabilities.shape != taper.shape
                or not np.isfinite(probabilities).all()
            ):
                raise ValueError("Model returned invalid tile probabilities")
            accumulated[region] += probabilities * taper
            total_weight[region] += taper
    return (accumulated[:height, :width] / total_weight[:height, :width]).astype(
        np.float32
    )


def confusion(predicted, truth):
    """Count thresholded pixels against a binary reference."""
    if truth.shape != predicted.shape:
        raise ValueError("Prediction and label shapes differ")
    return {
        "tp": int(np.count_nonzero(predicted & truth)),
        "fp": int(np.count_nonzero(predicted & ~truth)),
        "fn": int(np.count_nonzero(~predicted & truth)),
        "tn": int(np.count_nonzero(~predicted & ~truth)),
    }


def ratio(a, b):
    return a / b if b else None


def metrics(counts):
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    return {
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def summarize(rows):
    counts = {k: sum(row[k] for row in rows) for k in ("tp", "fp", "fn", "tn")}
    blank = [row for row in rows if row["tp"] + row["fn"] == 0]
    positive = [row for row in rows if row["tp"] + row["fn"] > 0]
    return {
        "patches": len(rows),
        "pixels": sum(counts.values()),
        "pixel_counts": counts,
        "pooled": metrics(counts),
        "positive_patches": len(positive),
        "mean_positive_patch_dice": ratio(
            sum(row["dice"] for row in positive), len(positive)
        ),
        "blank_patches": len(blank),
        "blank_patches_with_false_positives": sum(row["fp"] > 0 for row in blank),
        "blank_patch_fp_pixels": sum(row["fp"] for row in blank),
        "blank_pixel_fp_rate": ratio(
            sum(row["fp"] for row in blank), sum(row["fp"] + row["tn"] for row in blank)
        ),
    }


def _dataset(handle, key):
    if key is None:
        keys = []
        handle.visititems(
            lambda name, obj: (
                keys.append(name) if isinstance(obj, h5py.Dataset) else None
            )
        )
        if len(keys) != 1:
            raise ValueError(
                f"Specify an explicit HDF5 key. Available datasets: {keys}"
            )
        key = keys[0]
    ds = handle[key]
    if not isinstance(ds, h5py.Dataset) or not (
        ds.ndim == 3 or (ds.ndim == 4 and ds.shape[-1] == 1)
    ):
        raise ValueError(
            "Expected an HDF5 stack of grayscale patches (N,H,W) or (N,H,W,1)"
        )
    return ds


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validation_indices(n, weights, hashes, split_manifest, start, stop):
    """Resolve an explicit range or recorded holdout before running inference."""
    if split_manifest is not None and (start is not None or stop is not None):
        raise ValueError("A split manifest and an explicit range cannot be combined")
    if split_manifest is None and start is None and stop is None:
        sidecar = weights.with_name(f"{weights.name}.{hashes['weights']}.split.json")
        if sidecar.is_file():
            split_manifest = sidecar
    if split_manifest is None:
        start = int(n * 0.80) if start is None else start
        stop = n if stop is None else stop
        if not 0 <= start < stop <= n:
            raise ValueError(f"Expected 0 <= start < stop <= {n}")
        return range(start, stop), {"start": start, "stop_exclusive": stop}

    payload = Path(split_manifest).read_bytes()
    split = json.loads(payload)
    if split.get("checkpoint_sha256") != hashes["weights"]:
        raise ValueError("Split manifest checkpoint hash mismatch")
    if split.get("input_sha256") != {k: hashes[k] for k in ("images", "masks")}:
        raise ValueError(
            "Split manifest does not match the image/mask file hashes. "
            "For an external test stack omit --split-manifest and set --start 0."
        )
    train, val = split.get("train_indices"), split.get("validation_indices")
    if not isinstance(train, list) or not train or not isinstance(val, list) or not val:
        raise ValueError("Expected nonempty training and validation index lists")
    if any(type(i) is not int for i in train + val) or sorted(train + val) != list(
        range(n)
    ):
        raise ValueError("Training and validation indices must partition the stack")
    method = split.get("method")
    if method not in {"legacy_contiguous", "source_camera"}:
        raise ValueError("Unknown training split method")
    if method == "source_camera":
        cameras = [split.get(k) for k in ("train_cameras", "validation_cameras")]
        if any(
            not isinstance(c, list)
            or not c
            or any(not isinstance(v, str) or not v for v in c)
            for c in cameras
        ):
            raise ValueError("Missing recorded source-camera assignments")
        if set(cameras[0]).intersection(cameras[1]):
            raise ValueError("Recorded training and validation cameras overlap")
    return val, {
        "start": None,
        "stop_exclusive": None,
        "split_method": method,
        "validation_indices": val,
        "split_manifest_sha256": hashlib.sha256(payload).hexdigest(),
    }


def evaluate(
    images,
    masks,
    weights,
    output,
    *,
    start=None,
    stop=None,
    split_manifest=None,
    image_key=None,
    mask_key=None,
    tile_size=256,
    overlap=64,
    threshold=0.80,
    threads=None,
    device="cpu",
    save_masks=False,
    center_only=False,
):
    """Evaluate a frozen checkpoint and emit a complete, index-addressable run."""
    if output.exists():
        raise FileExistsError(output)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")
    if threads is not None:
        if threads < 1:
            raise ValueError("Thread count must be positive")
        torch.set_num_threads(threads)
    hashes = {
        k: sha256(p)
        for k, p in {"images": images, "masks": masks, "weights": weights}.items()
    }
    model = UNet().to(device)
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
    model.eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        if save_masks:
            (stage / "masks").mkdir()
        rows = []
        with h5py.File(images) as fi, h5py.File(masks) as fm:
            imgs, labels = _dataset(fi, image_key), _dataset(fm, mask_key)
            if imgs.shape[:3] != labels.shape[:3]:
                raise ValueError(
                    "Image and label stacks must have matching N,H,W dimensions"
                )
            n, height, width = imgs.shape[:3]
            indices, selection = validation_indices(
                n, weights, hashes, split_manifest, start, stop
            )
            if "validation_indices" in selection:
                # The training dataset reads the first top-level key in each file.
                if (
                    imgs.name != fi[next(iter(fi))].name
                    or labels.name != fm[next(iter(fm))].name
                ):
                    raise ValueError(
                        "Selected HDF5 keys differ from training dataset keys"
                    )
            if center_only and min(height, width) < tile_size:
                raise ValueError("The requested center crop exceeds the input size")
            for index in indices:
                image = imgs[index].reshape(height, width)
                label = labels[index].reshape(height, width)
                if center_only:
                    y, x = (height - tile_size) // 2, (width - tile_size) // 2
                    image = image[y : y + tile_size, x : x + tile_size]
                    label = label[y : y + tile_size, x : x + tile_size]
                values = np.unique(label)
                if not (
                    np.isin(values, [0, 1]).all() or np.isin(values, [0, 255]).all()
                ):
                    raise ValueError(
                        f"Invalid binary annotation at index {index}: {values[:10]}"
                    )
                probs = tile_probabilities(
                    model, image, device=device, tile_size=tile_size, overlap=overlap
                )
                pred = probs > threshold
                counts = confusion(pred, label > 0)
                rows.append({"index": index, **counts, **metrics(counts)})
                if save_masks:
                    Image.fromarray(pred.astype(np.uint8) * 255).save(
                        stage / "masks" / f"{index}.png"
                    )
            keys = {"images": imgs.name, "masks": labels.name}
        frames = stage / "frames.csv"
        with frames.open("w", newline="", encoding="utf8") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = {
            **summarize(rows),
            **selection,
            "stack_shape": [n, height, width],
            "hdf5_keys": keys,
            "threshold": threshold,
            "tile_size": tile_size,
            "overlap": overlap,
            "region": "center_crop" if center_only else "full_patch",
            "device": str(device),
            "cpu_threads": torch.get_num_threads(),
            "versions": {
                p: version(p) for p in ("torch", "numpy", "h5py", "albumentations")
            },
            "sha256": {**hashes, "frames.csv": sha256(frames)},
        }
        (stage / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("images", "masks", "weights", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--start",
        type=int,
        help="First patch for an explicit range (default without a training sidecar: 80%% boundary)",
    )
    parser.add_argument(
        "--stop", type=int, help="Exclusive end index (default: stack length)"
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        help="Training checkpoint split sidecar; auto-detected beside its checkpoint when no range is supplied",
    )
    parser.add_argument("--image-key")
    parser.add_argument("--mask-key")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.80)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-masks", action="store_true")
    parser.add_argument(
        "--center-only",
        action="store_true",
        help="Evaluate only the central tile for comparison with the legacy debug workflow",
    )
    result = evaluate(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
