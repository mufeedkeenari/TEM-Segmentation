# Does the joint model transfer to another 5 nm gold acquisition?

The 6 October 2021 acquisition provides ten annotated micrographs of 5 nm Au on ultrathin carbon at 260 k×, 450 e/Å² and 0.026 nm/pixel. The joint model used four 260 k× Au micrographs acquired on 26 August 2021. Three had the same dose as October and one had 447 e/Å². The camera keys, native field positions, inference settings and comparison were fixed before scoring the October images. [Selection and scoring protocol](PROTOCOL.md) · [Source collection](https://doi.org/10.18126/z4mr-xwk5)

## Results on the October session

Fine-tuning reduced pooled Dice from **0.7480 to 0.6784** at the fixed 0.80 threshold. Camera 0200 improved by 0.0554 Dice. Each of the other nine cameras declined. The joint checkpoint recovered 10,350 additional foreground pixels and introduced 198,013 additional false-positive pixels. This raised recall by 1.34 percentage points and reduced precision by 11.05 points. [Paired comparisons](comparison/comparison.json) · [Per-camera scores](comparison/camera_scores.csv)

| Metric | Historical Au checkpoint | Joint checkpoint |
|---|---:|---:|
| Pooled Dice | 0.7480 | 0.6784 |
| Pooled IoU | 0.5974 | 0.5133 |
| Pixel precision | 0.6723 | 0.5618 |
| Pixel recall | 0.8428 | 0.8562 |
| Mean Dice across the 28 positive fields | 0.7082 | 0.6990 |
| Blank fields with any prediction | 6 of 12 | 9 of 12 |
| False-positive pixels on blank fields | 100,781 | 165,509 |
| Fraction of blank pixels marked positive | 3.20% | 5.26% |

Each method used the same 40 fields and annotations. The repository includes the source camera keys and hashes, native field coordinates and field-level confusion counts for both checkpoints. [Camera sources](comparison/source.json) · [Field coordinates](comparison/camera_fields.csv) · [Historical field scores](original/frames.csv) · [Joint field scores](joint/frames.csv)

## Reproduce the comparison

From the repository root, create `data/raw` and `data/processed` if necessary. Place the two released weights in `data/processed/unet_tem_weights.pth` and `data/processed/joint_tem_unet.pth`. The following commands use fresh output directories. The source fetch reads the ten complete image and annotation pairs by HTTPS byte range. [Released checkpoints](https://github.com/mufeedkeenari/TEM-Segmentation/releases/tag/tem-joint-2026-12-09)

```bash
python -m src.data.fetch_au_subset data/raw/au_october.h5 --session october-holdout
python -m src.data.prepare_au data/raw/au_october.h5 data/processed/au-october --session october-holdout
python -m src.inference.evaluate --images data/processed/au-october/fields.h5 --masks data/processed/au-october/fields.h5 --image-key images --mask-key labels --start 0 --stop 40 --weights data/processed/unet_tem_weights.pth --output data/processed/october-original --threads 2
python -m src.inference.evaluate --images data/processed/au-october/fields.h5 --masks data/processed/au-october/fields.h5 --image-key images --mask-key labels --start 0 --stop 40 --weights data/processed/joint_tem_unet.pth --output data/processed/october-joint --threads 2
python -m src.inference.compare_session data/processed/au-october data/processed/october-original data/processed/october-joint reports/joint_training/training.json data/processed/october-comparison
```

## Data checks and scope

The comparison checks the two checkpoint hashes against the training record, both evaluation input hashes against the field stack, and all 40 field confusion totals against the reference masks. Each camera contributes four 512 × 512 fields, covering 6.25% of its area. The ten full-camera image hashes are distinct from each other and from all fifteen August 5 nm Au image hashes. A separate read sampled 4,096 bytes from each of the twenty public source arrays and matched the local bytes. Recomputing the cropped images and masks independently reproduced all 40 pairs pixel for pixel. Repeating preparation in a fresh directory reproduced the source manifest, field coordinates and HDF5 file byte for byte.

The masks contain 770,061 foreground pixels out of 10,485,760 (7.34%). Of 40 fields, 28 contain foreground and 12 are blank. Each of the ten cameras contributes foreground. The same geometric sampling rule in August gave 3.59% foreground and 9 positive fields out of 36, so a comparison across sessions also changes foreground prevalence. [August camera audit](../au_magnification/README.md)

The maximum unshifted full-camera mask IoU across the nine August and ten October 260 k× frames was 0.1163. Comparing the 45 pairs within October gave a maximum of 0.0966. These comparisons use the native pixel coordinates.

This is a single microscope session on the same material, microscope and support. The camera count describes the replication scale. The metadata provide no particle-level or specimen-level identity across sessions.
