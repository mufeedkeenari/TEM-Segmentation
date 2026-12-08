"""Render a full-patch error map alongside a measured Au HRTEM patch."""

import argparse
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle

from src.inference.evaluate import confusion, metrics, tile_probabilities
from src.models.unet import UNet


def render(images, masks, weights, index, output):
    with h5py.File(images) as hi, h5py.File(masks) as hm:
        image = hi["images"][index]
        truth = hm["labels"][index] > 0
    model = UNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    torch.set_num_threads(2)
    prediction = tile_probabilities(model, image, device="cpu") > 0.80
    counts = confusion(prediction, truth)
    scores = metrics(counts)
    colors = ["#18202a", "#67c5ac", "#ffb549", "#bd85d5"]

    classes = np.zeros(truth.shape, dtype=np.uint8)
    classes[truth & prediction] = 1
    classes[truth & ~prediction] = 2
    classes[~truth & prediction] = 3
    fig, (scan, errors) = plt.subplots(1, 2, figsize=(8, 4.9))
    fig.subplots_adjust(left=0.04, right=0.96, bottom=0.16, top=0.85, wspace=0.09)
    lo, hi = np.percentile(image, [1, 99])
    scan.imshow(image, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
    h, w = image.shape
    scan.add_patch(
        Rectangle(
            ((w - 256) // 2 - 0.5, (h - 256) // 2 - 0.5),
            256,
            256,
            fill=False,
            edgecolor="white",
            linestyle="--",
            linewidth=1,
        )
    )
    scan.set_title("Measured image and historical crop", fontsize=11)
    errors.imshow(
        classes,
        cmap=ListedColormap(colors),
        vmin=-0.5,
        vmax=3.5,
        interpolation="nearest",
    )
    errors.set_title(
        f"Dice {scores['dice']:.3f}   ·   Recall {scores['recall']:.3f}", fontsize=11
    )
    for ax in (scan, errors):
        ax.set_axis_off()
    fig.suptitle(f"Au 10 nm at 330 k×  |  HDF5 patch {index}", y=0.95, fontsize=15)
    names = ["Background", "Correct foreground", "Missed foreground", "False positive"]
    fig.legend(
        handles=[Patch(color=c, label=n) for c, n in zip(colors, names)],
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    fig.savefig(output, dpi=135, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("images", "masks", "weights", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--index", type=int, default=104)
    print(render(**vars(parser.parse_args())))
