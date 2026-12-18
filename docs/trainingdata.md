## Training Data and Reproducibility

This repository provides source code, dataset preparation scripts, training configurations, and trained RAISR filter coefficients.

The original training images and derived image datasets are not included or redistributed.

The dataset preparation scripts retrieve selected images directly from their official upstream sources:

- GameIR
- Open Images Dataset
- PD12M

Each upstream dataset and its individual images remain subject to their respective licenses, terms of use, and applicable laws.

The repository's software license does not grant any additional rights to third-party datasets or images.

Users must comply with the applicable upstream terms when downloading and using the datasets.

The training procedure computes generic numerical reconstruction filter coefficients from image statistics. The exported filter packages do not contain the original training images or image patches.

Dataset provenance, license information, source identifiers, and integrity hashes are retained in the generated dataset manifests to support reproducibility and attribution.
