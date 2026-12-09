"""Compare the two saved predictions on the same measured field from each condition."""

import argparse
import csv
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


CONDITIONS = {
    "au5_205kx": ("Au 5 nm", "205 k×", 0.033),
    "au5_260kx": ("Au 5 nm", "260 k×", 0.026),
    "cdse_330kx": ("CdSe 5 nm", "330 k×", 0.020),
}
COLORS = ("#15202d", "#60c5ac", "#ffbf48", "#c18fdf")


def select_field(rows, labels, condition):
    """Choose the positive test field nearest its condition's median annotated area."""
    positives = []
    for row in rows:
        if row["condition"] == condition and row["split"] == "test":
            index = int(row["index"])
            area = np.count_nonzero(labels[index])
            if area:
                positives.append((index, area, row["camera"].split(":")[-1]))
    if not positives:
        raise ValueError(f"No positive test fields for {condition}")
    median = np.median([area for _, area, _ in positives])
    return min(positives, key=lambda item: (abs(item[1] - median), item[0]))


def prediction(cache, index):
    locations = np.flatnonzero(cache["index"][:] == index)
    if len(locations) != 1:
        raise ValueError(f"Expected one cached prediction for field {index}")
    return np.unpackbits(cache["packed"][locations[0]], axis=1, bitorder="big") != 0


def render(fields_dir, scores_dir, destination):
    with (fields_dir / "fields.csv").open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fig, axes = plt.subplots(3, 3, figsize=(8.1, 8.2))
    fig.subplots_adjust(left=0.16, right=0.99, bottom=0.07, top=0.95,
                        wspace=0.045, hspace=0.10)
    for ax, title in zip(axes[0], ("Measured field", "Original U-Net", "Joint U-Net")):
        ax.set_title(title, fontsize=12, pad=7)
    with (
        h5py.File(fields_dir / "fields.h5", "r") as fields,
        h5py.File(scores_dir / "original" / "masks.h5", "r") as original,
        h5py.File(scores_dir / "joint" / "masks.h5", "r") as joint,
    ):
        for line, (key, (material, mag, nm_per_pixel)) in zip(axes, CONDITIONS.items()):
            index, _, camera = select_field(rows, fields["labels"], key)
            truth = fields["labels"][index] != 0
            image = fields["images"][index]
            lo, hi = np.percentile(image, (1, 99))
            scan = line[0]
            scan.imshow(image, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            scan.text(-0.06, 0.52, f"{material}\n{mag}\n\nCamera {camera}\nField {index}",
                      ha="right", va="center", transform=scan.transAxes, fontsize=9)
            # A bar on the actual scan remains meaningful across magnifications.
            bar_end = 20 + 3 / nm_per_pixel
            scan.plot([20, bar_end], [485, 485], color="black", lw=4.5)
            scan.plot([20, bar_end], [485, 485], color="white", lw=2.5)
            scan.text(20, 466, "3 nm", color="white", fontsize=8,
                      bbox=dict(facecolor="black", alpha=0.6, edgecolor="none", pad=1))
            for ax, cache in zip(line[1:], (original, joint)):
                pred = prediction(cache, index)
                classes = np.zeros_like(truth, dtype=np.uint8)
                classes[pred & truth] = 1
                classes[~pred & truth] = 2
                classes[pred & ~truth] = 3
                ax.imshow(classes, cmap=ListedColormap(COLORS), vmin=-0.5, vmax=3.5,
                          interpolation="nearest")
                dice = 2 * np.count_nonzero(pred & truth) / (truth.sum() + pred.sum())
                ax.text(0.03, 0.035, f"Field Dice {dice:.3f}", color="white",
                        fontsize=8, transform=ax.transAxes,
                        bbox=dict(facecolor="black", alpha=0.70, edgecolor="none", pad=2))
            for ax in line:
                ax.set_axis_off()
    labels = ("Correct background", "Correct particle", "Missed particle", "False positive")
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(COLORS, labels)],
               loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.savefig(destination, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fields_dir", "scores_dir", "destination"):
        parser.add_argument(name, type=Path)
    render(**vars(parser.parse_args()))
