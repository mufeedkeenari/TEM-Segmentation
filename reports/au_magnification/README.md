# Frozen Au checkpoint at two additional magnifications

On 26 August 2021, TEAM 0.5 acquired the 5 nm Au/ultrathin-carbon images in this comparison at 300 kV and 0.1596 s exposure. All six original frames at 205 k× and all nine at 260 k× meeting these acquisition criteria were included. The physical sampling was 0.033 and 0.026 nm/pixel, respectively. The original checkpoint was trained on processed 10 nm Au at 330 k×. [Source dataset](https://doi.org/10.18126/z4mr-xwk5) · [Selected camera metadata and array hashes](source.json)

For each 4096 × 4096 frame, the calculation subtracted the whole-frame mean and divided by its population standard deviation. It extracted four fixed 512 × 512 fields centered in the quadrants with top and left positions of 768 and 2816 pixels. That samples 1/16 of each camera area at native spacing. The identical checkpoint, tile size of 256, overlap of 64 and probability threshold of 0.80 were used for both conditions. Field selection and threshold were fixed before scoring. [Field indices](camera_fields.csv)

| Magnification | Camera frames | Fields | Pooled Dice | Pooled IoU | Precision | Recall | Mean positive-field Dice | Blank fields with any FP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 205 k× | 6 | 24 | 0.3879 | 0.2406 | 0.2423 | 0.9717 | 0.6613 (9) | 14/15 |
| 260 k× | 9 | 36 | 0.5538 | 0.3829 | 0.4057 | 0.8722 | 0.8081 (9) | 14/27 |

Positive-field Dice gives equal weight to fields that contain annotated foreground. Pooled Dice combines all pixel counts, including false positives on blank fields. A blank field has no annotated foreground in its sampled area. [205 k× per-field counts](205kx/frames.csv) · [260 k× per-field counts](260kx/frames.csv) · [Counts pooled by original camera](camera_scores.csv)

The 205 k× fields contained 7.32% labeled foreground and the 260 k× fields contained 3.59%. The electron doses were 420 e/Å² at 205 k× and 426–450 e/Å² at 260 k×. The camera fields of view also differed. All 15 frames came from one acquisition session. These measurements describe transfer across the sampled acquisition conditions. Attributing a change to magnification alone would require matched fields and dose. The training comparison additionally changes particle size, acquisition session and preprocessing. The sampled-area calculation applied no additional flat-field correction.

## Reproduce

From the repository root, prepare the subset, then evaluate the frozen checkpoint. Each output path must be new. The downloader reads the selected arrays by HTTP range. A complete local copy of the MDF Au file can be passed directly to the preparation command.

```bash
python -m src.data.fetch_au_subset data/raw/au_transfer_subset.h5
python -m src.data.prepare_au data/raw/au_transfer_subset.h5 data/processed/au_transfer_fields
python -m src.inference.evaluate_au_transfer data/processed/au_transfer_fields data/processed/unet_tem_weights.pth data/processed/au_transfer_run --threads 6
```

Compare the 30 complete source-array digests in the replayed `source.json` with the published camera manifest before interpreting the comparison. The per-condition reports record checkpoint, field-stack and output digests as well as library versions. [205 k× audit](205kx/metrics.json) · [260 k× audit](260kx/metrics.json)
