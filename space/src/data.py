"""Preprocessing: the training table, image-level folds, augmentations, datasets and data loaders."""
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from .config import CFG, CLASSES
from .utils import rle_decode

# Flips only: defects are mostly vertical, so a rotation would change them. Normalize uses the
# ImageNet mean and std of the pretrained encoders. One call transforms the image and all four
# masks, so that a random flip always moves the image and its masks together.
TRAIN_TFMS = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.Normalize(), ToTensorV2()])
VALID_TFMS = A.Compose([A.Normalize(), ToTensorV2()])


def load_train_table(data_dir=None):
    """train.csv -> one row per image, with the RLE of every defect type in its own column."""
    data_dir = Path(data_dir or CFG["data_dir"])
    df = pd.read_csv(data_dir / "train.csv")
    wide = df.pivot(index="image_id", columns="defect_type", values="mask_rle").reset_index()
    wide.columns.name = None
    return wide


def make_folds(wide, n_folds=None, seed=None):
    """Return a copy of the table with a `fold` column.

    The folds are made per image (the four rows of an image never end up in different folds) and are
    stratified by the combination of defect types in the image, so that every fold has the same share
    of every defect type. Combinations with fewer than 2 * n_folds images form one "rare" group.
    """
    n_folds = n_folds or CFG["n_folds"]
    seed = CFG["seed"] if seed is None else seed
    present = np.stack([wide[c].notna().to_numpy().astype(int) for c in CLASSES], axis=1)
    combo = pd.Series(["".join(map(str, row)) for row in present], index=wide.index)
    strat = combo.where(combo.map(combo.value_counts()) >= 2 * n_folds, "rare")

    folds = np.full(len(wide), -1)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, val_idx) in enumerate(skf.split(wide, strat)):
        folds[val_idx] = fold
    wide = wide.copy()
    wide["fold"] = folds
    return wide


class SurfaceDataset(Dataset):
    """Returns (image, masks): image (3, 128, 800) float, masks (4, 128, 800) float in {0, 1}."""

    def __init__(self, wide, img_dir, transform):
        self.ids = wide["image_id"].to_numpy()
        self.rles = wide[CLASSES].to_numpy()  # one RLE string (or NaN) per defect type
        self.img_dir = Path(img_dir)
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(str(self.img_dir / f"{self.ids[idx]}.jpg")), cv2.COLOR_BGR2RGB)
        masks = np.stack([rle_decode(r) for r in self.rles[idx]], axis=-1)  # (128, 800, 4)
        out = self.transform(image=img, mask=masks)  # the same random flip for image and masks
        return out["image"], out["mask"].permute(2, 0, 1).float()


class InferenceDataset(Dataset):
    """Returns (image tensor, image_id) for the test images."""

    def __init__(self, ids, img_dir, transform):
        self.ids, self.img_dir, self.transform = list(ids), Path(img_dir), transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img = cv2.cvtColor(cv2.imread(str(self.img_dir / f"{self.ids[idx]}.jpg")), cv2.COLOR_BGR2RGB)
        assert img.shape[:2] == (CFG["img_h"], CFG["img_w"]), img.shape
        return self.transform(image=img)["image"], self.ids[idx]


def make_loaders(wide, fold, batch_size=None, img_dir=None):
    """Train and validation loaders for one fold of the table made by make_folds."""
    batch_size = batch_size or CFG["batch_size"]
    img_dir = Path(img_dir or CFG["data_dir"] / "train")
    pin = torch.cuda.is_available()
    train_ds = SurfaceDataset(wide[wide["fold"] != fold], img_dir, TRAIN_TFMS)
    valid_ds = SurfaceDataset(wide[wide["fold"] == fold], img_dir, VALID_TFMS)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=CFG["num_workers"], pin_memory=pin)
    valid_dl = DataLoader(valid_ds, batch_size=batch_size, shuffle=False,
                          num_workers=CFG["num_workers"], pin_memory=pin)
    return train_dl, valid_dl


def make_test_loader(ids, data_dir=None, batch_size=32):
    """Loader for the test images, in the order of `ids`."""
    img_dir = Path(data_dir or CFG["data_dir"]) / "test"
    return DataLoader(InferenceDataset(ids, img_dir, VALID_TFMS), batch_size=batch_size, shuffle=False,
                      num_workers=CFG["num_workers"], pin_memory=torch.cuda.is_available())
