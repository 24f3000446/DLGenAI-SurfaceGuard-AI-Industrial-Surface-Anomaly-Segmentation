"""Helpers: run-length encoding, metric components and the loss function.

All functions are small and pure, and are covered by the unit tests in tests/test_utils.py.
"""
import numpy as np
import torch
import torch.nn as nn

from .config import CFG, CLASSES, W_DICE, W_EMPTY


# ---------------------------------------------------------------- run-length encoding
def rle_decode(rle, height=CFG["img_h"], width=CFG["img_w"]):
    """RLE string -> binary mask of shape (height, width). Empty or NaN -> all zeros."""
    flat = np.zeros(height * width, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        nums = np.array(rle.split(), dtype=np.int64)
        starts = nums[0::2] - 1  # RLE is 1-indexed
        lengths = nums[1::2]
        for start, length in zip(starts, lengths):
            flat[start:start + length] = 1
    return flat.reshape((height, width), order="F")  # column-major


def rle_encode(mask):
    """Binary mask -> RLE string. An all-zero mask gives an empty string."""
    pixels = np.concatenate([[0], mask.flatten(order="F"), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


# ---------------------------------------------------------------- metric
@torch.no_grad()
def pair_stats(pred, gt):
    """Statistics per (image, class) from binary masks of shape (B, 4, H, W).

    Returns a tensor of shape (B, 4, 3): intersection, predicted area, true area.
    """
    pred, gt = pred.float(), gt.float()
    return torch.stack([(pred * gt).sum(dim=(2, 3)),
                        pred.sum(dim=(2, 3)),
                        gt.sum(dim=(2, 3))], dim=-1)


def score_from_stats(stats):
    """Dice (pairs with a defect), empty accuracy (empty pairs), proxy score, and both per class."""
    inter, p_area, g_area = stats[..., 0], stats[..., 1], stats[..., 2]
    pos, neg = g_area > 0, g_area == 0
    dice_all = 2 * inter / (p_area + g_area).clamp(min=1)  # Dice of every pair, used where pos is True
    dice = dice_all[pos].mean().item()
    empty = (p_area[neg] == 0).float().mean().item()
    return {
        "dice": dice,
        "empty_acc": empty,
        "proxy": W_DICE * dice + W_EMPTY * empty,
        "dice_per_class": [dice_all[:, k][pos[:, k]].mean().item() for k in range(len(CLASSES))],
        "alarm_per_class": [(p_area[:, k][neg[:, k]] > 0).float().mean().item() for k in range(len(CLASSES))],
    }


# ---------------------------------------------------------------- loss
def dice_loss_positive(logits, targets, smooth=1.0):
    """Soft Dice loss, averaged only over the (image, class) pairs that contain a defect.

    For an empty pair the Dice term is almost constant at 1 and gives no useful gradient,
    which is why empty pairs are left out (see section 7 of the notebook).
    """
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(2, 3))
    denom = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    dice = (2 * inter + smooth) / (denom + smooth)
    pos = (targets.sum(dim=(2, 3)) > 0).float()
    return ((1 - dice) * pos).sum() / pos.sum().clamp(min=1)


class SegLoss(nn.Module):
    """BCE over all pixels plus Dice over the pairs that really contain a defect."""

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        return self.bce(logits, targets) + dice_loss_positive(logits, targets)
