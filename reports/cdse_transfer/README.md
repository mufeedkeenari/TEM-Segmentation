# Transfer to CdSe nanoparticles

The frozen Au checkpoint detected **65,458 of 1,571,725 labeled CdSe pixels** at the historical threshold of 0.80. Pooled recall was **0.04165**, precision **0.99501** and Dice **0.07995**. Only 328 background pixels were marked as particles. An empty prediction on these fields would therefore look accurate on many background pixels while missing every particle. [Pixel counts](metrics.json) · [Per-field results](frames.csv)

The evaluation covers 11 camera frames of 5 nm CdSe on ultrathin carbon at 330 k× (0.020 nm/pixel), recorded on 23 January 2023. From each 4096 × 4096 frame, four predetermined 512 × 512 fields were centered in its quadrants before examining labels or predictions. This samples 6.25% of each frame, 44 fields in total, including 23 with labeled particles. The field offsets are listed in camera coordinates. [Field map](camera_fields.csv) · [Materials Data Facility dataset](https://doi.org/10.18126/z4mr-xwk5)

Each raw camera frame was standardized using its own mean and population standard deviation. The fields retain their native pixel spacing. The 10 nm Au checkpoint, 256-pixel tile size, 64-pixel overlap and threshold stayed fixed. The transfer changes particle material, diameter and acquisition session together. The source Au input also had flat-field correction, whereas this replay applies only camera-level standardization. This experiment measures transfer under that whole combination of conditions.

## Source verification

Two independent downloads yielded the same 553,743,535-byte HDF5 file. Its SHA-512 differs from the MDF search catalogue. We independently decoded all 11 original DigitalMicrograph images and label PNGs from the authors’ NERSC collection. All 184,549,376 image positions matched the received HDF5 after conversion to its float16 representation, and every corresponding uint8 mask value matched exactly. [Source-level verification](../cdse_source_check.json) · [Authors’ original files](https://portal.nersc.gov/project/m3795/hrtem-generalization/)

## Reproduce

Run from the repository root with the historical checkpoint (SHA-256 `39c2fadd371a39f07c88f47dbc6a132f3d1174097be19665cb6bb715c64bc023`) and a fresh output directory.

```shell
curl -fL https://data.materialsdatafacility.org/foundry/hrtem_nanoparticles_generalization_v1.1/CdSe_on_UTC.h5 -o CdSe_on_UTC.h5
python -m src.data.prepare_cdse CdSe_on_UTC.h5 data/processed/cdse-fields
python -m src.inference.evaluate --images data/processed/cdse-fields/fields.h5 --masks data/processed/cdse-fields/fields.h5 --image-key images --mask-key labels --weights data/processed/unet_tem_weights.pth --start 0 --threads 2 --output data/processed/cdse-evaluation
```
