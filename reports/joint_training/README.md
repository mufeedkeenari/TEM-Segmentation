# Multi-condition TEM segmentation

## December 9 checkpoint

Training and the independent October test are complete. The original checkpoint has predictions for all 149 evaluation fields (128 primary test fields and 21 historical retention fields). Its condition-specific primary Dice was 0.0565 for 205 k× Au, 0.0161 for 260 k× Au and 0.0234 for CdSe. The 21 historical Au fields reproduced the earlier Dice of 0.9484. The primary joint-versus-original comparison is pending.

The joint scorer stopped after **111 of 149** fields. Each saved mask passed its SHA-256 check. The next field has global index 351. **38 fields remain.** The progress archive on the release contains the complete original predictions and the partial joint predictions. Its two directories can be extracted into the same score directory used by the commands below. The cache is tied to the recorded inputs, software and source-file bytes. [Checkpoints and progress archive](https://github.com/mufeedkeenari/TEM-Segmentation/releases/tag/tem-joint-2026-12-09)

From the existing experiment checkout, these commands resume the joint scorer and produce the paired report.

```bash
python -m src.inference.paired_joint score ../verification-data/joint-fields data/processed/joint-20261209/weights.pth ../verification-data/joint-scores/joint --threads 4
python -m src.inference.paired_joint compare ../verification-data/joint-fields ../verification-data/joint-scores/original ../verification-data/joint-scores/joint reports/joint_training/training.json reports/joint_paired
```

The scorer checks the input and checkpoint digests and reuses individually verified predictions. The original run and the October results are already saved. After the comparison, publish the per-condition scores and the historical Au retention result in this pull request. [Experiment pull request](https://github.com/mufeedkeenari/TEM-Segmentation/pull/2)

## Independent acquisition

On 5 nm Au at 260 k× from **6 October 2021**, the joint model scored **0.6784 Dice**, down from **0.7480** for the original. Dice declined on nine of ten micrographs. The joint model recovered 10,350 additional particle pixels and introduced 198,013 additional false-positive pixels. Precision fell from 0.6723 to 0.5618 while recall rose from 0.8428 to 0.8562. It predicted foreground on nine of twelve blank fields, up from six. This comparison covers all ten qualifying cameras from that acquisition and four fixed fields per camera. Training and model selection used other sessions. [October session results and source checks](../au_session_holdout/README.md) · [Prespecified protocol](../au_session_holdout/PROTOCOL.md)

## Experiment

The original U-Net was trained on 10 nm gold at 330 k×. We fine-tuned its weights on four conditions, then compared both checkpoints against human masks on the same fields. The primary test reserves whole source micrographs within each of three transfer conditions. A separate microscope session tests whether performance on 5 nm gold at 260 k× carries over to another acquisition date. [Dryad data](https://doi.org/10.7941/D1SP93) · [Materials Data Facility data](https://doi.org/10.18126/z4mr-xwk5)

| Condition | Training micrographs | Validation micrographs | Primary test micrographs | Historical retention micrographs |
| --- | ---: | ---: | ---: | ---: |
| Au 5 nm, 205 k× | 3 | 1 | 2 | — |
| Au 5 nm, 260 k× | 4 | 2 | 3 | — |
| CdSe 5 nm, 330 k× | 6 | 2 | 3 | — |
| Au 10 nm, 330 k× | 13 | — | — | 2 |

The split used a seeded permutation of camera identifiers within each transfer condition. Every field from a camera stayed in the same partition. From each 4096 × 4096 transfer image we took the central 512 × 512 field of each cell in a 4 × 4 grid. This covers 25% of the camera area. These fields occupy different pixels from the earlier frozen-model transfer benchmark, which sampled the same source cameras. Transfer images retained native pixel spacing and were standardized using that camera's mean and population standard deviation. The 10 nm Au inputs retained the original Dryad processing. [Camera assignments](../joint_inputs/cameras.csv) · [Field coordinates](../joint_inputs/fields.csv) · [Source checks](../joint_inputs/audit.json)

Fine-tuning used 96 Adam updates at a learning rate of 0.00005. Each batch contained one 128 × 128 crop per condition. On alternating steps, the sampler sought a crop with at least 1% annotated foreground for up to 16 draws. Each image and mask received the same random flips and rotations. All weights could change, including batch-normalization scales and offsets. Batch-normalization running statistics stayed fixed.

We selected the earliest fine-tuned epoch with the highest mean of the three condition-specific validation Dice scores. Epoch 4 scored 0.3422, compared with 0.2084 for the starting checkpoint and 0.2704 for epoch 6. The released weights therefore reflect 64 optimizer updates and 64 sampled crops per condition. The first validation crop layout missed all annotated particles in the 260 k× gold validation sample. Before the first weight update, we changed the layout to sample two opposite quadrants from every validation field. The final 160 validation crops included foreground in all three conditions. Both checkpoints used the historical threshold of 0.80. [Training history](training.json)

At test time both models use overlapping 256 × 256 tiles and the same blending rule across each selected field. Pooled Dice is twice the number of correctly labeled particle pixels divided by the sum of predicted and annotated particle pixels. Background errors on blank fields count in the pooled score. The planned primary comparison weights the three condition-specific pooled Dice scores equally. [Paired evaluation implementation](../../src/inference/paired_joint.py)

## Reproduce

Run from the repository root with the environment in `requirements.txt`. The recorded run used Python 3.14.6, CPU PyTorch 2.12.0 and NumPy 2.4.6 on Windows. The trainer source digest in the training log includes the Windows checkout's CRLF line endings. [Training code used for this run](https://github.com/mufeedkeenari/TEM-Segmentation/blob/847febcbae304d7fd51413d87e089feb6e4624be/src/engine/train_joint.py)

Create `data/raw` and `data/processed`. Download the 10 nm gold image and label files named `Au_10nm_330kx_425e_Std_UTC_FFCorr_Team05_Images.h5` and `Au_10nm_330kx_425e_Std_UTC_FFCorr_Team05_Labels.h5` from Dryad and save them as `data/raw/au_10nm_images.h5` and `data/raw/au_10nm_labels.h5`. The preparation command verifies their hashes and checks the gold and CdSe sources. [Dryad files](https://datadryad.org/dataset/doi:10.7941/D1SP93) · [Recorded input hashes](../joint_inputs/provenance.json)

```bash
python -m src.data.fetch_au_subset data/raw/au_transfer.h5
curl -fL https://data.materialsdatafacility.org/foundry/hrtem_nanoparticles_generalization_v1.1/CdSe_on_UTC.h5 -o data/raw/cdse.h5
python -m src.data.joint_fields data/raw/au_transfer.h5 data/raw/cdse.h5 data/raw/au_10nm_images.h5 data/raw/au_10nm_labels.h5 data/processed/joint-fields
```

Download both checkpoints from the experiment release into `data/processed`. To fit another checkpoint with the frozen recipe, use a fresh output directory. The release contains the exact weights used for the reported comparison. [Model weights](https://github.com/mufeedkeenari/TEM-Segmentation/releases/tag/tem-joint-2026-12-09)

```bash
python -m src.engine.train_joint data/processed/joint-fields data/processed/unet_tem_weights.pth data/processed/joint-retrain --threads 4
```

To score the released checkpoints and compare them with the published training record, run the following commands. The score commands can resume interrupted inference on matching inputs. The comparison requires a fresh output directory.

```bash
python -m src.inference.paired_joint score data/processed/joint-fields data/processed/unet_tem_weights.pth data/processed/joint-scores/original --threads 4
python -m src.inference.paired_joint score data/processed/joint-fields data/processed/joint_tem_unet.pth data/processed/joint-scores/joint --threads 4
python -m src.inference.paired_joint compare data/processed/joint-fields data/processed/joint-scores/original data/processed/joint-scores/joint reports/joint_training/training.json data/processed/joint-comparison
python -m examples.show_joint_errors data/processed/joint-fields data/processed/joint-scores data/processed/joint-errors.jpg
```
