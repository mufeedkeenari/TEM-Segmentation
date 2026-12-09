# TEM Image Segmentation Engine

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![Materials Informatics](https://img.shields.io/badge/Domain-Materials_Informatics-8A2BE2.svg)]()

A computer vision pipeline for the automated segmentation of nanoparticles in High-Resolution Transmission Electron Microscopy (HRTEM) imagery.

The U-Net produces a binary foreground mask. The evaluation measures agreement with human annotations at the pixel, patch and source-micrograph levels.

## 🔬 Dataset & Data Engineering

The original checkpoint was trained on 10 nm Au at 330 k×. The joint checkpoint adds 5 nm Au at 205 and 260 k× and 5 nm CdSe at 330 k×. The source data contain measured HRTEM images with human particle masks. [LBNL dataset](https://doi.org/10.7941/D1SP93) · [Multi-condition training and comparison](reports/joint_training/README.md)

**Engineering Highlights:**
* **Lazy-Loading HDF5 Architecture:** The dataset opens the HDF5 image and mask stacks on first access and reads one indexed pair at a time.
* **Geometric Augmentation:** Random crops, rotations by multiples of 90°, and flips transform each training image and its mask together.
* **Automated Mathematical Verification:** Features a comprehensive `pytest` suite utilizing mocked HDF5 matrices to assert tensor geometries (`CxHxW`) and categorical normalizations before forward-pass execution.

## ️ Project Architecture

```text
TEM-Segmentation/
├── data/
│   ├── raw/               # Immutable LBNL HDF5 physical data
│   └── processed/         # Pipeline outputs (git-ignored)
├── notebooks/
│   └── 01_eda.ipynb       # Visual verification of human-annotated masks
├── src/
│   ├── config.py          # Environment-aware path configuration
│   ├── data/
│   │   ├── dataset.py     # Dual-h5 ingestion engine with validation split support
│   │   └── transforms.py  # Albumentations CV augmentation logic
│   ├── models/
│   │   └── unet.py        # U-Net neural network architecture
│   ├── engine/
│   │   ├── loss.py        # BCE + Dice hybrid loss function
│   │   └── train.py       # Training loop with validation metrics
│   └── inference/
│       └── predict.py     # High-throughput inference script
├── assets/                # Historical center-crop examples
├── tests/
│   ├── test_dataset.py    # Pytest sanity checks for tensor bounds
│   └── test_unet.py       # Architecture validation tests
├── pyproject.toml         # Environment configurations
├── requirements.txt       # Frozen dependencies
└── README.md              # This file
```

## 📊 Validation Results

The original checkpoint was evaluated at the recorded probability threshold of 0.80 on the last 26 Au 10 nm, 330 k× HDF5 patches (indices 102–127). Each input is 512 × 512 pixels. The debug workflow displays only the central 256 × 256 tile. The full-patch evaluator keeps the native sampling and blends overlapping tile probabilities before thresholding. [Dryad dataset](https://doi.org/10.7941/D1SP93)

| Evaluated region | Pixels | Pooled Dice | Pooled IoU | Precision | Recall | Mean Dice on positive patches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical center crops | 1,703,936 | 0.9545 | 0.9130 | 0.9897 | 0.9218 | 0.8038 (17 patches) |
| Whole HDF5 patches | 6,815,744 | 0.9457 | 0.8970 | 0.9892 | 0.9058 | 0.8829 (26 patches) |

The nine blank centers produced zero predicted foreground pixels. Every full patch contained labeled particles, so this sample cannot estimate the false-positive rate on blank full patches. Individual full-patch Dice ranged from 0.3084 to 0.9823. Patch 104 contained 14,826 labeled foreground pixels and the model recovered 2,703.

Pooled Dice weights pixels through aggregate confusion counts. The patch mean gives equal weight to every patch containing annotated foreground. An empty prediction on a blank reference is omitted from the Dice mean and counted in the blank-background audit. These are semantic mask metrics. Exact mask matching against the original camera annotations identified five validation patches from source micrograph 09, which also supplied training patches (pooled Dice 0.9284). The other 21 came from source micrographs 02 and 15, absent from training (pooled Dice 0.9484). All three micrographs came from the same acquisition session. [Camera-group audit](reports/au_camera_groups/historical_overlap.json) No uncertainty calibration or particle-size benchmark was performed.

[Full-patch metrics](reports/au_10nm_330kx/metrics.json) · [Per-patch confusion counts](reports/au_10nm_330kx/frames.csv) · [Center-crop comparison](reports/au_10nm_330kx_center/metrics.json)

Patch 104 shows the cost of evaluating only the center. The labeled particle is at the bottom edge, outside the dashed historical crop. Yellow pixels were missed by the frozen model. [Reproduce the figure](examples/show_patch_errors.py) · [Source data](https://doi.org/10.7941/D1SP93)

![Measured Au patch and full-patch error map](assets/au_patch_104_errors.jpg)

![Historical blank center crop](assets/validation_blank_no_false_positives.png)
![Historical dense center crop](assets/validation_dense_perfect_segmentation.png)

## Transfer to other conditions

At 205 k× and 260 k×, the same checkpoint produced false positives in 14/15 and 14/27 blank fields, respectively. Pooled Dice on these 5 nm Au fields was 0.388 and 0.554. Particle size and acquisition conditions differed from the historical Au data, and dose and foreground prevalence differed between the transfer sets. [Au magnification comparison and reproduction](reports/au_magnification/README.md)

At the original threshold, the Au checkpoint recovered 4.16% of labeled particle pixels across 44 prespecified CdSe fields. Material, particle diameter, acquisition session and preprocessing changed together. The source check verified every image and mask against the original camera files. [CdSe transfer results and reproduction](reports/cdse_transfer/README.md)

## 🔄 Reproducing the Results

The reports identify the original local checkpoint and both Dryad HDF5 files by SHA-256. Reproduce the recorded scores with those exact bytes. Fresh training runs produce separate checkpoints. Model weights and raw arrays are excluded from version control.

### Setup and Training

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

The training loop monitors mean per-patch validation BCE + Dice loss on deterministic center crops. It halves Adam's learning rate after four consecutive non-improving epochs and stops after ten. The inference-compatible checkpoint contains the earliest epoch achieving the lowest validation loss. Seed 42 assigns 95 patches from 12 source micrographs to training and 33 from three other micrographs to validation. The checkpoint-specific split sidecar preserves the membership. Other controls include `--raw-dir`, `--checkpoint`, `--epochs`, `--lr-factor`, `--lr-patience` and `--early-stopping-patience`.

### Running inference and evaluation

With the HDF5 pair in `data/raw` and the historical checkpoint in `data/processed`, run:

```bash
python -m src.inference.evaluate --images data/raw/au_10nm_images.h5 --masks data/raw/au_10nm_labels.h5 --weights data/processed/unet_tem_weights.pth --start 102 --stop 128 --threads 4 --output data/processed/full-patch-audit
```

The evaluator uses 256-pixel tiles with a 64-pixel requested overlap, anchors the last tile to each far edge, and weights central pixels more heavily where tiles overlap. Inputs smaller than a tile receive edge padding, removed after blending. Tile inputs use the same intensity transform as training. Use `--save-masks` for native-size binary PNGs, `--center-only` for the historical crop, or `--image-key` and `--mask-key` to select named HDF5 datasets. The report records all confusion counts, tensor stack dimensions, threshold, software versions and input hashes. With a training split sidecar beside the checkpoint, omitting both range options evaluates its recorded validation indices. Supply `--split-manifest PATH` to locate a moved sidecar. For an external stack, select its range explicitly (e.g., `--start 0` for the entire stack). Use a fresh output directory for each evaluation.

`python -m src.inference.predict` still produces the original center-crop debug figures.

## 🚀 Getting Started

**1. Clone and Configure**

```bash
git clone https://github.com/mufeedkeenari/TEM-Segmentation.git
cd TEM-Segmentation
python -m venv .venv
source .venv/bin/activate  # Or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

**2. Run the Test Suite**

Verify the ingestion engine is mathematically sound on your local hardware:

```bash
pytest tests/
```

**3. Visual Inspection**

Launch Jupyter to verify mask alignment on the physical TEM data:

```bash
jupyter notebook notebooks/01_eda.ipynb
```

##  Roadmap

* [x] **Phase 1:** Scaffold modular architecture and strict `.gitignore` protocol.
* [x] **Phase 2:** Implement lazy-loading HDF5 data ingestion and Pytest verification.
* [x] **Phase 3:** Integrate CV augmentation and perform EDA mask alignment.
* [x] **Phase 4:** Construct PyTorch U-Net architecture.
* [x] **Phase 5:** Implement custom BCE+Dice loss functions and training loops with validation metrics.
* [x] **Phase 6:** Evaluate masks on all pixels of the historical validation patches.
* [x] **Phase 7:** Audit the historical threshold on the available blank centers and full patches.
* [x] **Phase 8:** Implement environment-aware configuration for local/cloud parallel workflow.
* [x] **Phase 9 evaluation:** Test the frozen checkpoint on a second material and two additional magnifications.
* [ ] **Phase 9 training:** Train and validate a joint multi-condition model with acquisition-separated evaluation.
* [x] **Phase 10:** Schedule the learning rate, stop on a validation plateau and restore the best checkpoint.

## 🛠️ Technical Details

### Loss Function

The pipeline uses a hybrid **BCE + Dice Loss**:
- **Binary Cross Entropy (BCE):** Provides stable pixel-wise gradient signals.
- **Dice Loss:** Optimizes for segmentation overlap, handling class imbalance.

This combination is more robust than Dice loss alone, which can be unstable during early training epochs.

### Threshold Selection

The threshold parameter (currently set to 0.80) converts probability maps into binary masks:
- The model outputs a probability value (0.0 to 1.0) for each pixel.
- If probability > threshold, the pixel is classified as foreground (nanoparticle).
- If probability ≤ threshold, the pixel is classified as background.

The recorded runs use the historical threshold of 0.80. Threshold selection on a different acquisition condition requires a separate calibration set.

## 📄 License

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

Copies previously distributed under the [BSD-2-Clause license](licenses/BSD-2-Clause.txt) retain those terms. [Previous revision](https://github.com/mufeedkeenari/TEM-Segmentation/tree/27fed6bcd4cd08a7aca22c6bf8368fbb2827904e)

The source micrographs and segmentation masks are from Katherine Sytwu, Luis Rangel DaCosta and Mary Scott's Dryad dataset, released under CC0 1.0. [Dataset and terms](https://doi.org/10.7941/D1SP93)

## 🤝 Contributing

This is a portfolio project demonstrating ML engineering best practices. For questions or discussions, please open an issue on GitHub.

## 📧 Contact

**Mufeed KEENARI**  
GitHub: [@mufeedkeenari](https://github.com/mufeedkeenari)
linkedIn: https://www.linkedin.com/in/mufeed-keenari/
