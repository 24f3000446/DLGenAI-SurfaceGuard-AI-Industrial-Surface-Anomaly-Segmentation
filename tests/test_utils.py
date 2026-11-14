import numpy as np
import torch

from src.utils import SegLoss, dice_loss_positive, pair_stats, rle_decode, rle_encode, score_from_stats


# ---------------------------------------------------------------- RLE
def test_tiny_example():
    mask = rle_decode("6 2 10 2", height=4, width=4)
    expected = np.array([[0, 0, 0, 0],
                         [0, 1, 1, 0],
                         [0, 1, 1, 0],
                         [0, 0, 0, 0]], dtype=np.uint8)
    assert np.array_equal(mask, expected)
    assert rle_encode(mask) == "6 2 10 2"


def test_empty_mask():
    mask = rle_decode(float("nan"))  # an empty mask is NaN in train.csv
    assert mask.shape == (128, 800) and mask.sum() == 0
    assert rle_encode(mask) == ""


def test_round_trip_random_mask():
    rng = np.random.default_rng(0)
    mask = (rng.random((128, 800)) > 0.97).astype(np.uint8)
    assert np.array_equal(rle_decode(rle_encode(mask)), mask)


# ---------------------------------------------------------------- metric
def _targets():
    gt = torch.zeros(2, 4, 8, 8)
    gt[0, 0, :4, :4] = 1  # one defect pair, all other pairs are empty
    return gt


def test_perfect_prediction():
    gt = _targets()
    s = score_from_stats(pair_stats(gt.clone(), gt))
    assert s["dice"] == 1.0 and s["empty_acc"] == 1.0 and s["proxy"] == 1.0


def test_always_empty_prediction_scores_the_floor():
    gt = _targets()
    s = score_from_stats(pair_stats(torch.zeros_like(gt), gt))
    assert s["dice"] == 0.0 and s["empty_acc"] == 1.0
    assert abs(s["proxy"] - 0.3) < 1e-9


# ---------------------------------------------------------------- loss
def test_dice_loss_has_no_gradient_on_empty_pairs():
    logits = torch.full((1, 1, 8, 8), -7.0, requires_grad=True)
    loss = dice_loss_positive(logits, torch.zeros(1, 1, 8, 8))
    loss.backward()
    assert loss.item() == 0.0 and logits.grad.abs().sum().item() == 0.0


def test_loss_ranks_perfect_below_random():
    gt = _targets()
    criterion = SegLoss()
    assert criterion(gt * 20 - 10, gt).item() < criterion(torch.randn_like(gt), gt).item()
