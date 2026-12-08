"""Train a U-Net and select weights by deterministic center-crop validation loss."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import DataLoader

from src.config import (
    IMAGES_FILENAME,
    MASKS_FILENAME,
    PROCESSED_DIR,
    RAW_DATA_DIR,
    WEIGHTS_FILENAME,
)
from src.data.dataset import LBNLTEMDataset
from src.data.splits import hash_file, split_frames
from src.data.transforms import get_train_transforms, get_val_transforms
from src.engine.loss import BCEDiceLoss
from src.models.unet import UNet

LEARNING_RATE = 1e-4
BATCH_SIZE = 4
EPOCHS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    count = 0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), masks)
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        loss_sum += value * len(images)
        count += len(images)
    return loss_sum / count


@torch.no_grad()
def validate(model, loader, criterion, device):
    """Average per-frame loss and soft Dice so a short last batch has proper weight."""
    model.eval()
    loss_sum = 0.0
    dice_sum = 0.0
    count = 0
    for images, masks in loader:
        masks = masks.to(device)
        logits = model(images.to(device))
        for logit, mask in zip(logits, masks):
            loss_sum += criterion(logit.unsqueeze(0), mask.unsqueeze(0)).item()
            probability = torch.sigmoid(logit)
            intersection = (probability * mask).sum()
            dice_sum += (
                (2 * intersection + criterion.smooth)
                / (probability.sum() + mask.sum() + criterion.smooth)
            ).item()
            count += 1
    return loss_sum / count, dice_sum / count


def fit(
    model,
    train_loader,
    val_loader,
    checkpoint,
    *,
    epochs=EPOCHS,
    lr_patience=3,
    lr_factor=0.5,
    early_stopping_patience=10,
    device=DEVICE,
):
    """Publish and restore the first state with the minimum finite validation loss."""
    if epochs < 1 or lr_patience < 0 or early_stopping_patience < 1:
        raise ValueError(
            "Require epochs >= 1, lr_patience >= 0, and early_stopping_patience >= 1"
        )
    if not 0 < lr_factor < 1:
        raise ValueError("lr_factor must be between zero and one")
    if not len(train_loader) or not len(val_loader):
        raise ValueError("Both training and validation require at least one batch")

    model.to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=lr_factor,
        patience=lr_patience,
        threshold=0,
        threshold_mode="abs",
    )
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = math.inf
    best_epoch = 0
    with TemporaryDirectory(dir=checkpoint.parent) as scratch:
        best_path = Path(scratch) / "best.pth"
        for epoch in range(1, epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, dice = validate(model, val_loader, criterion, device)
            if not math.isfinite(val_loss):
                raise ValueError(f"Non-finite validation loss at epoch {epoch}")
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                torch.save(model.state_dict(), best_path)
            scheduler.step(val_loss)
            print(
                f"Epoch [{epoch}/{epochs}] | LR: {lr:.3g} | Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | Val soft Dice: {dice:.4f}"
            )
            if epoch - best_epoch >= early_stopping_patience:
                print(
                    f"Early stopping after {epoch - best_epoch} epochs without improvement."
                )
                break
        model.load_state_dict(
            torch.load(best_path, map_location=device, weights_only=True)
        )
        best_path.replace(checkpoint)
    print(
        f"Selected epoch {best_epoch}, validation loss {best_loss:.6f}, saved {checkpoint}"
    )
    return best_epoch


def train_model(
    *,
    raw_dir=RAW_DATA_DIR,
    checkpoint=None,
    camera_manifest=None,
    split_seed=42,
    **fit_options,
) -> None:
    """Fit a U-Net using the historical index split or a camera-level holdout."""
    images = Path(raw_dir) / IMAGES_FILENAME
    masks = Path(raw_dir) / MASKS_FILENAME
    length = len(LBNLTEMDataset(images, masks))
    split = split_frames(length, images, masks, camera_manifest, split_seed)
    train_dataset = LBNLTEMDataset(
        images,
        masks,
        transform=get_train_transforms(crop_size=256),
        indices=split["train_indices"],
    )
    val_dataset = LBNLTEMDataset(
        images,
        masks,
        transform=get_val_transforms(crop_size=256),
        indices=split["validation_indices"],
    )
    print(
        f"{split['method']} training frames: {len(train_dataset)}, validation frames: {len(val_dataset)}"
    )
    checkpoint = (
        Path(checkpoint) if checkpoint is not None else PROCESSED_DIR / WEIGHTS_FILENAME
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=checkpoint.parent) as scratch:
        weights = Path(scratch) / "weights.pth"
        split["best_epoch"] = fit(
            UNet(in_channels=1, out_channels=1),
            DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True),
            DataLoader(val_dataset, batch_size=BATCH_SIZE),
            weights,
            **fit_options,
        )
        digest = hash_file(weights)
        split["checkpoint_sha256"] = digest
        # Publish the weight-specific sidecar first so readers can always recover
        # the assignments used for a successfully published checkpoint.
        manifest = checkpoint.with_name(f"{checkpoint.name}.{digest}.split.json")
        record = Path(scratch) / "split.json"
        record.write_text(json.dumps(split, indent=2) + "\n", encoding="utf8")
        record.replace(manifest)
        weights.replace(checkpoint)
    print(f"Saved {checkpoint} and {manifest.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument(
        "--checkpoint", type=Path, default=PROCESSED_DIR / WEIGHTS_FILENAME
    )
    parser.add_argument(
        "--camera-manifest",
        type=Path,
        help="Verified input hashes and a source camera per patch",
    )
    parser.add_argument(
        "--split-seed", type=int, default=42, help="Seed for camera holdout sampling"
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=3,
        help="Reduce LR after this many tolerated non-improving epochs.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=10,
        help="Stop after this many consecutive non-improving epochs.",
    )
    train_model(**vars(parser.parse_args()))
