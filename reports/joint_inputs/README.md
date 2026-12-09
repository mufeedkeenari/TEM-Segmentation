# Joint-training inputs and camera splits

The training set contains 315 native 512 × 512 fields across four conditions. The three transfer conditions have 80 validation and 128 test fields. All fields from a transfer camera stay in one split. The historical Au10 material contributes 107 rehearsal fields, with 21 fields on cameras 02 and 15 reserved for a secondary retention audit. Those cameras previously appeared in the historical checkpoint's validation cohort. [Field membership](fields.csv) · [Camera membership](cameras.csv)

| Condition | Training cameras | Validation cameras | Test cameras | Test fields containing foreground | Test foreground pixels |
| --- | ---: | ---: | ---: | ---: | ---: |
| Au 5 nm, 205 k× | 3 | 1 | 2 | 7 / 32 | 80,797 |
| Au 5 nm, 260 k× | 4 | 2 | 3 | 2 / 48 | 19,946 |
| CdSe, 330 k× | 6 | 2 | 3 | 28 / 48 | 1,786,913 |

Within each condition, a NumPy generator seeded with 42 permutes the sorted camera keys. The first keys fill the test quota, the next fill validation and the rest enter training. The split uses camera identifiers alone. Training, validation and test share acquisition conditions. Camera holdout alone cannot establish performance on a new acquisition session or specimen.

Each transfer camera contributes the central 512 pixels of each cell in a 4 × 4 lattice over its 4096 × 4096 image. The 16 disjoint fields cover 25% of the camera. They share zero pixels with the four quadrant-center fields used by the earlier transfer audit. Intensities use whole-camera mean subtraction and population standard-deviation scaling before slicing. The source arrays retain native spacing. Au10 uses the original Dryad preprocessing, and its source rows are identified by the recovered camera and coordinates. [Camera-origin audit](../au_camera_groups/camera_manifest.json)

A second implementation verified every output image and mask against its source coordinates. All 544 field images were byte-distinct. The 26 full transfer images were distinct. The fixture was regenerated in a fresh directory and all four artifact SHA-256 values matched, including the complete HDF5 file. The recorded environment used Windows, h5py 3.16.0, HDF5 2.0.0 and NumPy 2.4.6. The binary digest identifies this serialization in the recorded environment. [Verification report](audit.json) · [Input and output digests](provenance.json)

## Reproduce

With the two MDF source HDF5s (a complete or August-selected Au file and the complete CdSe file) and original Au10 Dryad pair available, run the following from the repository root, substituting the corresponding local paths:

```bash
python -m src.data.joint_fields AU5_MDF.h5 CdSe_on_UTC.h5 au_10nm_images.h5 au_10nm_labels.h5 data/processed/joint-fields
python -m src.data.verify_joint_fields data/processed/joint-fields AU5_MDF.h5 CdSe_on_UTC.h5 au_10nm_images.h5 au_10nm_labels.h5 reports/au_camera_groups/camera_manifest.json data/processed/joint_input_audit.json
```

The checked-in manifests contain identities, coordinates, split roles and digests. The local HDF5 includes only model inputs and binary ground-truth arrays. [Au transfer source retrieval](../au_magnification/README.md) · [MDF dataset](https://doi.org/10.18126/z4mr-xwk5) · [Dryad dataset](https://doi.org/10.7941/D1SP93)
