# CDS-xDA

### Contrastive Diffusion Representation Learning for Cross-Domain Segmentation of Heterogeneous Anatomical Structures

CDS-xDA addresses binary medical image segmentation when the source and target domains contain different anatomical structures. The framework supports both semi-supervised and unsupervised domain adaptation by combining cross-domain representation learning with conditional diffusion.

This repository contains the current research implementation of CDS-xDA; the complete code will be released after publication.

[![Dataset](https://img.shields.io/badge/Dataset-ELLSeg-2ea44f?logo=github&logoColor=white)](https://github.com/HAOoO-DC/ELLseg-Dataset)

## Overview

![Graphical overview of CDS-xDA](Graphical_abstract.png)

The released code covers the main learning components of CDS-xDA, including cross-domain conditional encoding, progress-aware domain mixing, instance- and feature-level alignment, pseudo-label management, online augmentation, and diffusion-based mask generation.

## Highlights

- Cross-domain segmentation across heterogeneous anatomical structures
- Semi-supervised and unsupervised adaptation settings
- Joint segmentation, representation alignment, and conditional diffusion
- Multi-GPU training with visible training, validation, inference, and sampling progress

- We propose CDS-xDA to investigate whether labeled source images can support target domain segmentation when target annotations are limited or unavailable and the source and target domains represent different anatomical structures.
- We design PDMG to progressively construct intermediate samples across heterogeneous domains and DCCE to maintain separate domain-specific normalization paths. Complementary instance-level imitation and intra-class feature alignment, together with PLFC, improve cross-domain representation learning and target supervision.
- A multicenter cardiac CT dataset, ELLSeg, is constructed and combined with four public datasets to establish four heterogeneous domain adaptation tasks. These tasks provide a broad evaluation across different segmentation targets and imaging conditions, supporting the feasibility of CDS-xDA.
## Repository structure

```text
.
├── cds_xda/
│   ├── adaptation/
│   │   ├── pdmg.py          # Progress-aware domain mixing
│   │   └── plfc.py          # Pseudo-label filtering and caching
│   ├── data/
│   │   ├── augmentation.py  # Online augmentation
│   │   ├── myDataset.py     # Dataset base class
│   │   └── preprocessing.py # Image and label preprocessing
│   ├── losses/
│   │   ├── cicfca.py        # Feature-level alignment
│   │   └── ciica.py         # Segmentation and instance-level objectives
│   ├── models/
│   │   ├── dcce.py          # Cross-domain conditional encoder
│   │   ├── diffusion.py     # Diffusion training and sampling
│   │   ├── network.py       # Cross-domain diffusion model
│   │   └── normalization.py # Domain-specific normalization
│   ├── utils/
│   │   └── schedules.py     # Optimization schedules
│   ├── method.py            # Joint CDS-xDA objective
│   └── settings.py          # Method settings
├── train.py                 # CDS-SSDA and CDS-UDA training
├── infer.py                 # Target-domain inference
├── requirements.txt
└── README.md
```

## Installation

Python 3.10 or later is required. Install the dependencies with:

```bash
pip install -r requirements.txt
```

The current code was validated with Python 3.10.18, PyTorch 2.7.1, NumPy 2.0.1, tqdm 4.67.1, and CUDA 12.8.

GPU training requires a CUDA-enabled PyTorch installation compatible with the local driver and CUDA runtime.

## Included modules

- PDMG for progress-aware cross-domain sample generation
- DCCE and domain-specific normalization for cross-domain feature encoding
- CIICA and CICFCA for prediction- and feature-level alignment
- PLFC for target-domain pseudo-label management


## Acknowledgements

This work builds on the DDPM and the diffusion-based medical image segmentation framework introduced in MedSegDiff. We thank the authors for making their work publicly available.

### Third-Party Code

| File(s) | Origin | License |
|---|---|---|
| `cds_xda/models/diffusion.py` | [med-seg-diff-pytorch](https://github.com/lucidrains/med-seg-diff-pytorch), Copyright (c) 2022 Phil Wang | MIT |
