# ASCD

Official implementation of [ASCD: An Adaptive Framework for Long-Tailed Cognitive Diagnosis](https://doi.org/10.1145/3786591) (ACM Transactions on Information Systems, 2026).

ASCD is the journal extension of [SCD (AAAI 2023)](../README.md). It combines cognitive diagnosis with contrastive learning on two degree-adaptive graph views and supports the RCD and LightGCN backbones.

## Install

Run from the repository root on Linux with an NVIDIA GPU. The environment uses CUDA 12.1.

```sh
conda env create -f ascd/environment.yml
conda activate ascd
```

## Train and evaluate

Both models use the bundled ASSIST 6:4 split by default. [Other datasets and splits](data/README.md#other-processed-splits)

```sh
# RCD
python -m ascd.main train --backbone rcd --epochs 4 --device cuda:0
python -m ascd.main eval --backbone rcd --device cuda:0 --checkpoint ascd/outputs/assist/64/rcd/epoch-4.pt

# LightGCN
python -m ascd.main train --backbone lightgcn --epochs 10 --device cuda:0
python -m ascd.main eval --backbone lightgcn --device cuda:0 --checkpoint ascd/outputs/assist/64/lightgcn/epoch-10.pt
```

Training saves one checkpoint per epoch.
