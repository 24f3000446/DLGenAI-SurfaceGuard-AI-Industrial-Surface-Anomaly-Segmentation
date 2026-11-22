# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

(keep the name and ID lines of the existing README here)

## Overview

Every image is an 800x128 strip photo of a steel surface. For each image the system predicts a pixel mask for four defect types (defect_a to defect_d); an image can contain several types at once. The competition score combines the Dice overlap on pairs that contain a defect (70%), a false-positive score (20%) and the accuracy on empty pairs (10%). Three models are compared under the same protocol:

| Model | Description | Parameters |
|---|---|---|
| scratch U-Net | small U-Net written from scratch, random weights | 0.23 M |
| pretrained U-Net | U-Net with an ImageNet-pretrained ResNet34 encoder | 24.4 M |
| SegFormer-B2 | transformer with an ImageNet-pretrained MiT-B2 encoder (final model) | 24.7 M |

## Results

Validation fold 0 (2,279 images), flip test-time augmentation and per-class post-processing. The proxy score is 0.7 x Dice + 0.3 x empty accuracy, a local stand-in for the competition metric.

| Model | Dice | Empty accuracy | Proxy score |
|---|---|---|---|
| scratch U-Net | 0.443 | 0.758 | 0.538 |
| pretrained U-Net | 0.625 | 0.878 | 0.701 |
| SegFormer-B2 | 0.694 | 0.923 | 0.763 |

Kaggle leaderboard: 0.71578 (best submission, SegFormer-B2). The run-to-run noise of the tuned proxy score is about 0.004. The local proxy score exceeds the leaderboard score by 0.044 to 0.050, and ranks models in the same order.

## Repository structure

    src/
      config.py        settings, paths, seeds, training recipes
      utils.py         RLE encoding, metric components, loss function
      data.py          preprocessing: folds, datasets, augmentation, data loaders
      models.py        the three models
      train.py         training with Weights & Biases logging
      postprocess.py   flip test-time augmentation, per-class rules and their tuning
      inference.py     saved weights + rules -> submission.csv
    tests/             unit tests (pytest)
    notebooks/         milestone notebooks and the final notebook
    reports/           milestone and final reports
    models/            weights and tuned rules (weights are not stored in git)

## Setup

    pip install -r requirements.txt

The competition data goes to `data/public` (train.csv, sample_submission.csv, train/, test/). Another folder can be set with the environment variable `SURFACEGUARD_DATA`. On Kaggle the input folder is found automatically.

## Usage

Run all commands from the root folder of the repository.

    python -m pytest -q                                              # unit tests
    python -m src.train --model segformer_b2                         # train (scratch_unet, pretrained_unet, segformer_b2)
    python -m src.postprocess --model segformer_b2 --weights models/segformer_b2_v3_last.pth
    python -m src.inference --model segformer_b2 --weights models/segformer_b2_v3_last.pth \
        --settings models/tuned_segformer_b2.json --out submission.csv

`--no-wandb` switches off the logging; `--epochs` and `--max-batches` allow a quick check.

## Experiment tracking

All runs are logged in the Weights & Biases project `24f3000446-t32026` (runs ending in `_v3` belong to the final notebook; `model_comparison_v3` holds the comparison table).

## Reproducibility

The seed is fixed (42) and the five folds are made per image and stratified by the combination of defect types, so the split is identical in every run. Library versions are pinned in `requirements.txt`. GPU training is not bit-wise deterministic: repeating a training changes the tuned proxy score by about 0.003 to 0.004, so differences smaller than 0.005 are not interpreted.

## Limitations and future work

One validation fold and one trained model per architecture; a local proxy for the false-positive part of the metric; a test set that differs from the validation images (an adversarial classifier separates them with an AUC of 0.82). Not tested: larger MiT encoders (B3, B4), training on all five folds and ensembling them, an image-level presence head.

## References

- Ronneberger, Fischer, Brox: U-Net: Convolutional Networks for Biomedical Image Segmentation, 2015.
- He, Zhang, Ren, Sun: Deep Residual Learning for Image Recognition, 2016.
- Xie et al.: SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers, 2021.
- Iakubovskii: Segmentation Models PyTorch. Buslaev et al.: Albumentations. Weights & Biases.