import math

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models import build_model
from src.train import fit


def test_fit_runs_end_to_end_and_saves_the_last_weights(tmp_path):
    torch.manual_seed(0)
    x = torch.randn(4, 3, 128, 800)
    y = (torch.rand(4, 4, 128, 800) > 0.99).float()
    y[:, :2] = 0  # two defect types are empty in every image, so that empty pairs exist
    loader = DataLoader(TensorDataset(x, y), batch_size=2)

    cfg = {"epochs": 2, "lr": 1e-3, "weight_decay": 1e-4}
    history = fit(build_model("scratch_unet"), "unit_test", cfg, loader, loader,
                  torch.device("cpu"), tmp_path, use_wandb=False)

    assert len(history) == 2
    assert all(math.isfinite(h["train_loss"]) and math.isfinite(h["val_loss"]) for h in history)
    assert "dice/defect_a" in history[0] and "false_alarm/defect_d" in history[0]
    assert (tmp_path / "unit_test_last.pth").exists()
    assert (tmp_path / "history_unit_test.csv").exists()
