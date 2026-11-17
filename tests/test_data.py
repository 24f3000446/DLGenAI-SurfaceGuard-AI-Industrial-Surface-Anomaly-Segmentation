import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2

from src.config import CLASSES
from src.data import VALID_TFMS, SurfaceDataset, make_folds
from src.utils import rle_encode


def _toy_table(n=100):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        row = {"image_id": f"img{i:03d}"}
        for k, cls in enumerate(CLASSES):
            row[cls] = "11 5 139 5" if rng.random() < (0.5 if k == 2 else 0.2) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _one_image_table(tmp_path):
    img = np.random.default_rng(1).integers(0, 255, (128, 800, 3), dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "img000.jpg"), img)
    mask = np.zeros((128, 800), dtype=np.uint8)
    mask[20:60, 100:110] = 1  # a thin vertical defect_b
    row = {"image_id": "img000", "defect_a": np.nan, "defect_b": rle_encode(mask),
           "defect_c": np.nan, "defect_d": np.nan}
    return pd.DataFrame([row]), mask


def test_folds_cover_every_image_and_are_reproducible():
    folds_a = make_folds(_toy_table(), n_folds=5, seed=42)["fold"].to_numpy()
    folds_b = make_folds(_toy_table(), n_folds=5, seed=42)["fold"].to_numpy()
    assert set(folds_a) == {0, 1, 2, 3, 4}
    assert (folds_a == folds_b).all()
    assert np.bincount(folds_a).min() >= 15


def _structured_table():
    """420 images in five defect combinations, each large enough to be stratified."""
    patterns = [((), 200), (("defect_c",), 120), (("defect_d",), 60),
                (("defect_a", "defect_c"), 30), (("defect_b",), 10)]
    rows = []
    for present, count in patterns:
        for _ in range(count):
            row = {"image_id": f"img{len(rows):04d}", **{cls: np.nan for cls in CLASSES}}
            for cls in present:
                row[cls] = "11 5"
            rows.append(row)
    return pd.DataFrame(rows)


def test_stratification_spreads_every_defect_combination_evenly():
    wide = make_folds(_structured_table(), n_folds=5, seed=42)
    combo = wide[CLASSES].notna().astype(int).astype(str).agg("".join, axis=1)
    per_fold = pd.crosstab(combo, wide["fold"])  # images of every combination in every fold
    assert (per_fold.max(axis=1) - per_fold.min(axis=1)).max() <= 1


def test_dataset_returns_an_image_and_four_masks(tmp_path):
    table, mask = _one_image_table(tmp_path)
    x, y = SurfaceDataset(table, tmp_path, VALID_TFMS)[0]
    assert tuple(x.shape) == (3, 128, 800) and x.dtype == torch.float32
    assert tuple(y.shape) == (4, 128, 800) and y.dtype == torch.float32
    assert set(torch.unique(y).tolist()) <= {0.0, 1.0}
    assert y[1].sum().item() == mask.sum() and y[0].sum().item() == 0


def test_flip_moves_image_and_masks_together(tmp_path):
    table, _ = _one_image_table(tmp_path)
    flip = A.Compose([A.HorizontalFlip(p=1.0), A.Normalize(), ToTensorV2()])
    x, y = SurfaceDataset(table, tmp_path, VALID_TFMS)[0]
    x_flipped, y_flipped = SurfaceDataset(table, tmp_path, flip)[0]
    assert torch.equal(x_flipped, torch.flip(x, dims=[2]))
    assert torch.equal(y_flipped, torch.flip(y, dims=[2]))
