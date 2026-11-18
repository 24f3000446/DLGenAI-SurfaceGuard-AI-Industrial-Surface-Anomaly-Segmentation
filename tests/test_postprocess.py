import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import CLASSES
from src.postprocess import (PLAIN, apply_rules, load_settings, predict_probs, save_settings,
                             score_with_rules, tune_all)

CPU = torch.device("cpu")


def test_apply_rules_keeps_a_blob_and_removes_it_by_gate_or_area():
    probs = torch.zeros(1, 4, 128, 800)
    probs[0, 0, 10:20, 10:20] = 0.9  # a 100-pixel blob of defect_a
    rules = {c: {"thr": 0.5, "min_area": 50, "gate": 0.8} for c in CLASSES}
    assert int(apply_rules(probs, rules)[0, 0].sum()) == 100
    rules["defect_a"]["gate"] = 0.95  # the highest probability (0.9) does not reach the gate
    assert int(apply_rules(probs, rules)[0, 0].sum()) == 0
    rules["defect_a"].update(gate=0.8, min_area=200)  # the blob is smaller than the minimum area
    assert int(apply_rules(probs, rules)[0, 0].sum()) == 0
    assert int(apply_rules(probs, rules)[0, 1:].sum()) == 0  # the other types stay empty


def test_flip_tta_equals_the_plain_prediction_for_a_flip_equivariant_model():
    torch.manual_seed(0)
    model = nn.Conv2d(3, 4, kernel_size=1)  # a pointwise convolution does not care about flips
    x = torch.randn(3, 3, 128, 800)
    loader = DataLoader(TensorDataset(x, torch.zeros(3)), batch_size=2)
    plain = predict_probs(model, loader, CPU, tta=False).float()
    tta = predict_probs(model, loader, CPU, tta=True).float()
    assert torch.allclose(plain, tta, atol=2e-3)  # fails if the flipped predictions are not flipped back


def _toy_probs_and_masks():
    masks = torch.zeros(20, 4, 128, 800, dtype=torch.uint8)
    probs = torch.full((20, 4, 128, 800), 0.05)
    masks[:10, :, 20:60, 100:140] = 1       # a defect of every type in the first 10 images
    probs[:10, :, 20:60, 100:140] = 0.9
    probs[10:, :, 5:7, 5:7] = 0.6           # a tiny false alarm in every empty pair
    return probs.half(), masks


def test_tuning_removes_small_false_alarms():
    probs, masks = _toy_probs_and_masks()
    plain = score_with_rules(probs, masks, PLAIN, CPU)["proxy"]
    settings, searched = tune_all(probs, masks, CPU)
    tuned = score_with_rules(probs, masks, settings, CPU)["proxy"]
    assert abs(plain - 0.7) < 1e-6        # perfect Dice, but every empty pair has a false alarm
    assert tuned > 0.95                   # a minimum area removes the tiny false alarms
    assert abs(tuned - searched) < 1e-6   # the search and the rules give the same score


def test_settings_survive_a_json_round_trip(tmp_path):
    settings = {cls: {"thr": 0.4, "min_area": 100, "gate": 0.9} for cls in CLASSES}
    save_settings(settings, tmp_path / "rules.json")
    assert load_settings(tmp_path / "rules.json") == settings
