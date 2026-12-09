"""Joint fine-tuning on camera-partitioned Au and CdSe TEM fields."""

import argparse
import csv
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
import torch

from src.data.splits import hash_file
from src.engine.loss import BCEDiceLoss
from src.models.unet import UNet

INITIAL_SHA = "39c2fadd371a39f07c88f47dbc6a132f3d1174097be19665cb6bb715c64bc023"
CONDITIONS = ("au10_330kx", "au5_205kx", "au5_260kx", "cdse_330kx")
SEED = 20261209
THRESHOLD = 0.80
CROP = 128
EPOCHS, STEPS = 6, 16
LR = 5e-5


def partition(rows):
    """Index manifest records without reading pixel or annotation arrays."""
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    membership = {}
    indices = []
    for row in rows:
        i = int(row["index"])
        condition, camera, split = (row[k] for k in ("condition", "camera", "split"))
        if condition not in CONDITIONS or split not in (
            "train",
            "validation",
            "test",
            "retention",
            "exclude",
            "excluded",
        ):
            raise ValueError(f"Unrecognized condition or split at field {i}")
        if not camera or membership.setdefault(camera, (condition, split)) != (
            condition,
            split,
        ):
            raise ValueError(
                f"Camera {camera!r} occurs in different conditions or splits"
            )
        indices.append(i)
        grouped[split][condition][camera].append(i)
    if sorted(indices) != list(range(len(indices))):
        raise ValueError("Field indices must cover the stack once")
    if set(grouped["train"]) != set(CONDITIONS):
        raise ValueError("Training requires all four conditions")
    if set(grouped["validation"]) != set(CONDITIONS[1:]):
        raise ValueError(
            "Expected validation cameras from all three transfer conditions"
        )
    return grouped


def crop_pair(images, masks, i, top, left):
    region = (i, slice(top, top + CROP), slice(left, left + CROP))
    x = np.asarray(images[region], dtype=np.float32)
    y = np.asarray(masks[region])
    if (
        x.shape != (CROP, CROP)
        or not np.isfinite(x).all()
        or not np.isin(y, (0, 1, 255)).all()
    ):
        raise ValueError(f"Invalid image or label in field {i}")
    return x, (y > 0).astype(np.float32)


def draw_crop(images, masks, cameras, rng, want_foreground):
    """Sample an acquisition uniformly, then a field and native-pixel crop."""
    keys = sorted(cameras)
    for _ in range(16 if want_foreground else 1):
        field = rng.choice(cameras[rng.choice(keys)])
        top = rng.randint(0, images.shape[1] - CROP)
        left = rng.randint(0, images.shape[2] - CROP)
        x, y = crop_pair(images, masks, field, top, left)
        if not want_foreground or y.mean() >= 0.01:
            break
    k = rng.randrange(4)
    x, y = np.rot90(x, k), np.rot90(y, k)
    if rng.randrange(2):
        x, y = x[:, ::-1], y[:, ::-1]
    return x, y, field


def tensors(samples):
    return tuple(
        torch.from_numpy(np.stack(items)[:, None]).contiguous(
            memory_format=torch.channels_last
        )
        for items in zip(*samples)
    )


def validation_batches(images, masks, groups):
    """Cache four fixed 128-pixel quadrant centers on up to eight fields per camera."""
    batches, selected = {}, {}
    for condition, cameras in sorted(groups.items()):
        samples, indices = [], []
        for key, members in sorted(cameras.items()):
            members = sorted(members)
            chosen = np.linspace(0, len(members) - 1, min(8, len(members)), dtype=int)
            for j in chosen:
                i = members[j]
                indices.append(i)
                for y in (64, 320):
                    for x in (64, 320):
                        samples.append(crop_pair(images, masks, i, y, x))
        batches[condition] = [
            tensors(samples[i : i + 4]) for i in range(0, len(samples), 4)
        ]
        selected[condition] = indices
    return batches, selected


@torch.inference_mode()
def evaluate_validation(model, batches):
    model.eval()
    scores = {}
    for condition, items in batches.items():
        tp = fp = fn = 0
        for x, mask in items:
            pred = model(x).sigmoid() > THRESHOLD
            truth = mask.bool()
            tp += (pred & truth).sum().item()
            fp += (pred & ~truth).sum().item()
            fn += (~pred & truth).sum().item()
        if not tp + fn:
            raise ValueError(f"No annotated validation foreground for {condition}")
        scores[condition] = 2 * tp / (2 * tp + fp + fn)
    return scores, sum(scores.values()) / len(scores)


def run(fields_dir, initial, destination, threads=4):
    if destination.exists():
        raise FileExistsError(destination)
    if threads < 1:
        raise ValueError("threads must be positive")
    csv_path = fields_dir / "fields.csv"
    stack_path = fields_dir / "fields.h5"
    manifest_path = fields_dir / "provenance.json"
    hashes = {p.name: hash_file(p) for p in (csv_path, stack_path, manifest_path)}
    provenance = json.loads(manifest_path.read_text(encoding="utf8"))
    if any(
        provenance["sha256"].get(name) != hashes[name]
        for name in ("fields.csv", "fields.h5")
    ):
        raise ValueError("Manifest or stack hash differs from data preparation record")
    hashes["initial_weights"] = hash_file(initial)
    if hashes["initial_weights"] != INITIAL_SHA:
        raise ValueError("The initial state differs from the historical Au checkpoint")
    hashes["code"] = hash_file(Path(__file__))
    with csv_path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    grouped = partition(rows)
    rng = random.Random(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = UNet().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(initial, map_location="cpu", weights_only=True))
    # Keep stored BN running statistics stable in batches mixing physical conditions.
    # Evaluation mode leaves gradients enabled, including BN affine parameters.
    model.eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = BCEDiceLoss()
    history = []
    best = -1
    best_epoch = None
    seen = defaultdict(set)
    samples = Counter()
    positives = Counter()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
        stage = Path(scratch) / "result"
        stage.mkdir()
        checkpoint = stage / "weights.pth"
        with h5py.File(stack_path) as h:
            images, masks = h["images"], h["labels"]
            if images.shape != masks.shape or images.shape != (len(rows), 512, 512):
                raise ValueError("Field stacks must agree with the 512px manifest")
            batches, validation_ids = validation_batches(
                images, masks, grouped["validation"]
            )
            baseline, macro = evaluate_validation(model, batches)
            print(f"Initial validation macro Dice {macro:.4f}", flush=True)
            for epoch in range(1, EPOCHS + 1):
                running_loss = 0.0
                for step in range(STEPS):
                    batch = []
                    for condition in CONDITIONS:
                        x, y, i = draw_crop(
                            images,
                            masks,
                            grouped["train"][condition],
                            rng,
                            want_foreground=step % 2 == 0,
                        )
                        seen[condition].add(i)
                        samples[condition] += 1
                        positives[condition] += int(y.mean() >= 0.01)
                        batch.append((x, y))
                    x, y = tensors(batch)
                    optimizer.zero_grad(set_to_none=True)
                    loss = criterion(model(x), y)
                    lv = loss.item()
                    if not math.isfinite(lv):
                        raise ValueError("Nonfinite training loss")
                    loss.backward()
                    optimizer.step()
                    running_loss += lv
                scores, score = evaluate_validation(model, batches)
                history.append(
                    dict(
                        epoch=epoch,
                        train_loss=running_loss / STEPS,
                        condition_dice=scores,
                        macro_dice=score,
                    )
                )
                if score > best:
                    best, best_epoch = score, epoch
                    torch.save(model.state_dict(), checkpoint)
                print(
                    f"Epoch {epoch}/{EPOCHS} loss {running_loss / STEPS:.4f}, "
                    f"validation macro Dice {score:.4f}",
                    flush=True,
                )
        hashes["weights.pth"] = hash_file(checkpoint)
        report = dict(
            sha256=hashes,
            seed=SEED,
            device="cpu",
            threads=threads,
            torch_version=str(torch.__version__),
            numpy_version=np.__version__,
            threshold=THRESHOLD,
            learning_rate=LR,
            optimizer="Adam",
            epoch_count=EPOCHS,
            steps_per_epoch=STEPS,
            optimizer_updates=EPOCHS * STEPS,
            crop_size=CROP,
            trainable_parameters=sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            batch_normalization="Frozen historical running statistics, trainable affine terms.",
            training_sampler="One crop per condition per step. Uniform camera, field and origin. "
            "Alternate steps seek at least 1% foreground for up to 16 attempts. Joint D4 augmentation.",
            sample_counts=dict(samples),
            sampled_crops_with_1pct_foreground=dict(positives),
            unique_training_fields={k: len(v) for k, v in seen.items()},
            validation_sampler="Four 128px native quadrant centers on up to eight evenly spaced fields per camera.",
            validation_indices=validation_ids,
            baseline_condition_dice=baseline,
            baseline_macro_dice=macro,
            selection="Earliest maximum validation macro Dice across transfer conditions among fine-tuned epochs.",
            best_epoch=best_epoch,
            best_validation_macro_dice=best,
            history=history,
        )
        (stage / "training.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        stage.rename(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("fields_dir", "initial", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    run(**vars(parser.parse_args()))
