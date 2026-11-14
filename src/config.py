"""Global settings shared by all modules: paths, image size, folds, training recipes and seeds."""
import os
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]  # the root folder of the repository
CLASSES = ["defect_a", "defect_b", "defect_c", "defect_d"]


def find_data_dir():
    """The competition data: environment variable, else the Kaggle input folder, else data/public."""
    env = os.environ.get("SURFACEGUARD_DATA")
    if env:
        return Path(env)
    kaggle = Path("/kaggle/input/competitions/industrial-surface-defect-detection/public")
    return kaggle if kaggle.exists() else ROOT / "data" / "public"


CFG = {
    "seed": 42,
    "data_dir": find_data_dir(),
    "models_dir": ROOT / "models",  # saved weights and tuned settings
    "img_h": 128,
    "img_w": 800,
    "n_folds": 5,
    "val_fold": 0,
    "batch_size": 16,
    "num_workers": min(4, os.cpu_count() or 1),
}

# Local proxy score: 0.7 * Dice (pairs with a defect) + 0.3 * empty accuracy (empty pairs)
W_DICE, W_EMPTY = 0.7, 0.3

# Training recipes of the three models (identical to the notebook)
TRAIN_CFG = {
    "scratch_unet":    {"pretrained": False, "epochs": 30, "lr": 1e-3, "weight_decay": 1e-4},
    "pretrained_unet": {"pretrained": True,  "epochs": 25, "lr": 3e-4, "weight_decay": 1e-4},
    "segformer_b2":    {"pretrained": True,  "epochs": 25, "lr": 1e-4, "weight_decay": 1e-2},
}


def seed_everything(seed=None):
    """Fix the random seeds so that runs are easier to compare."""
    seed = CFG["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
