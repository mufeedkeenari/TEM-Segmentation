# Nanoparticle segmentation in TEM images

A center crop can miss the hardest part of a TEM image. On gold patch 104, the crop looks empty. The hand-drawn mask puts a particle at the bottom edge. I now check the U-Net over every pixel of each 512 × 512 patch and report which source micrographs were also used for training.

The gold and CdSe images and hand-drawn masks come from Katherine Sytwu, Luis Rangel DaCosta and Mary Scott. The original checkpoint was trained on 10 nm gold nanoparticles at 330 k× magnification. [Dryad dataset](https://doi.org/10.7941/D1SP93)

## How the gold masks scored

The original checkpoint was evaluated at the recorded probability threshold of 0.80 on the last 26 Au 10 nm, 330 k× HDF5 patches (indices 102–127). Each input is 512 × 512 pixels. The debug workflow displays only the central 256 × 256 tile. The full-patch evaluator keeps the native sampling and blends overlapping tile probabilities before thresholding. [Dryad dataset](https://doi.org/10.7941/D1SP93)

| Evaluated region | Pixels | Pooled Dice | Pooled IoU | Precision | Recall | Mean Dice on positive patches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical center crops | 1,703,936 | 0.9545 | 0.9130 | 0.9897 | 0.9218 | 0.8038 (17 patches) |
| Whole HDF5 patches | 6,815,744 | 0.9457 | 0.8970 | 0.9892 | 0.9058 | 0.8829 (26 patches) |

The nine blank centers produced zero predicted foreground pixels. Every full patch contained labeled particles, so this sample cannot estimate the false-positive rate on blank full patches. Individual full-patch Dice ranged from 0.3084 to 0.9823. Patch 104 contained 14,826 labeled foreground pixels and the model recovered 2,703.

Pooled Dice weights pixels through aggregate confusion counts. The patch mean gives equal weight to every patch containing annotated foreground. An empty prediction on a blank reference is omitted from the Dice mean and counted in the blank-background audit. These are semantic mask metrics. Exact mask matching against the original camera annotations identified five validation patches from source micrograph 09, which also supplied training patches (pooled Dice 0.9284). The other 21 came from source micrographs 02 and 15, absent from training (pooled Dice 0.9484). All three micrographs came from the same acquisition session. [Camera-group audit](reports/au_camera_groups/historical_overlap.json) No uncertainty calibration or particle-size benchmark was performed.

[Full-patch metrics](reports/au_10nm_330kx/metrics.json) · [Per-patch confusion counts](reports/au_10nm_330kx/frames.csv) · [Center-crop comparison](reports/au_10nm_330kx_center/metrics.json)

On patch 104, the dashed square marks the historical crop. The yellow pixels show where the model missed the annotated particle. [Reproduce the figure](examples/show_patch_errors.py) · [Source data](https://doi.org/10.7941/D1SP93)

![Measured Au patch and full-patch error map](assets/au_patch_104_errors.jpg)

![Historical blank center crop](assets/validation_blank_no_false_positives.png)
![Historical dense center crop](assets/validation_dense_perfect_segmentation.png)

## Transfer to other conditions

At 205 k× and 260 k×, the same checkpoint produced false positives in 14/15 and 14/27 blank fields, respectively. Pooled Dice on these 5 nm Au fields was 0.388 and 0.554. Particle size and acquisition conditions differed from the historical Au data, and dose and foreground prevalence differed between the transfer sets. [Au magnification comparison and reproduction](reports/au_magnification/README.md)

At the original threshold, the Au checkpoint recovered 4.16% of labeled particle pixels across 44 prespecified CdSe fields. Material, particle diameter, acquisition session and preprocessing changed together. The source check verified every image and mask against the original camera files. [CdSe transfer results and reproduction](reports/cdse_transfer/README.md)

## Reproduce the gold evaluation

The reports identify the historical checkpoint and the two Dryad HDF5 files by SHA-256. Use the matching `unet_tem_weights.pth` from the [model release](https://github.com/mufeedkeenari/TEM-Segmentation/releases/tag/tem-joint-2026-12-09) to reproduce the table. Training again produces a separate checkpoint.

### Set up and train a checkpoint

```bash
# Clone and setup
git clone https://github.com/mufeedkeenari/TEM-Segmentation.git
cd TEM-Segmentation
python -m venv .venv
source .venv/bin/activate  # Or .venv\Scripts\activate on Windows
pip install -r requirements.txt

# Place your HDF5 data files in data/raw/
# - au_10nm_images.h5
# - au_10nm_labels.h5

# Train a new checkpoint with source-micrograph-disjoint validation
python -m src.engine.train --camera-manifest reports/au_camera_groups/camera_manifest.json --split-seed 42 --checkpoint data/processed/grouped.pth
```

The data loader reads one image and mask at a time from the paired HDF5 stacks. Each random crop, rotation or flip is applied to both. The training loop monitors mean per-patch validation BCE + Dice loss on deterministic center crops. It halves Adam's learning rate after four consecutive non-improving epochs and stops after ten. The inference-compatible checkpoint contains the earliest epoch achieving the lowest validation loss. Seed 42 assigns 95 patches from 12 source micrographs to training and 33 from three other micrographs to validation. The checkpoint-specific split sidecar preserves the membership. Other controls include `--raw-dir`, `--checkpoint`, `--epochs`, `--lr-factor`, `--lr-patience` and `--early-stopping-patience`.

### Evaluate the historical checkpoint

The following command evaluates the historical checkpoint on patches 102–127. Place the HDF5 pair in `data/raw` and the checkpoint in `data/processed`.

```bash
python -m src.inference.evaluate --images data/raw/au_10nm_images.h5 --masks data/raw/au_10nm_labels.h5 --weights data/processed/unet_tem_weights.pth --start 102 --stop 128 --threads 4 --output data/processed/full-patch-audit
```

The evaluator uses 256-pixel tiles with a 64-pixel requested overlap, anchors the last tile to each far edge, and weights central pixels more heavily where tiles overlap. Inputs smaller than a tile receive edge padding, removed after blending. Tile inputs use the same intensity transform as training. Use `--save-masks` for native-size binary PNGs, `--center-only` for the historical crop, or `--image-key` and `--mask-key` to select named HDF5 datasets. The report records all confusion counts, tensor stack dimensions, threshold, software versions and input hashes. With a training split sidecar beside the checkpoint, omitting both range options evaluates its recorded validation indices. Supply `--split-manifest PATH` to locate a moved sidecar. For an external stack, select its range explicitly (e.g., `--start 0` for the entire stack). Use a fresh output directory for each evaluation.

`python -m src.inference.predict` still produces the original center-crop debug figures.

The historical threshold marks a pixel as foreground when its probability is greater than 0.80. For a different acquisition, select a threshold on separate calibration images.

### Check the data loader and masks

Run the tests from the repository root. The notebook overlays the annotations on their corresponding TEM images.

```bash
python -m pytest tests/
jupyter notebook notebooks/01_eda.ipynb
```

The joint U-Net also trained on 5 nm gold at 205 and 260 k× and 5 nm CdSe at 330 k×. On eight held-out micrographs, mean Dice across those three conditions rose from 0.0320 to 0.2002. The largest gain was on CdSe, from 0.0234 to 0.5159. On ten gold micrographs from a separate 260 k× session, Dice fell from 0.7480 to 0.6784 as false positives increased. [Joint training and paired results](reports/joint_training/README.md) · [Model weights and predicted masks](https://github.com/mufeedkeenari/TEM-Segmentation/releases/tag/tem-joint-results-2026-12-10)

## License

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

Copies previously distributed under the [BSD-2-Clause license](licenses/BSD-2-Clause.txt) retain those terms. [Previous revision](https://github.com/mufeedkeenari/TEM-Segmentation/tree/27fed6bcd4cd08a7aca22c6bf8368fbb2827904e)

The source micrographs and segmentation masks are from Katherine Sytwu, Luis Rangel DaCosta and Mary Scott's Dryad dataset, released under CC0 1.0. [Dataset and terms](https://doi.org/10.7941/D1SP93)

## Contact

**Mufeed Keenari** · [GitHub](https://github.com/mufeedkeenari) · [LinkedIn](https://www.linkedin.com/in/mufeed-keenari/)
