import pytest
import torch

from src.models import build_model, count_params, load_model


@pytest.mark.parametrize("name", ["scratch_unet", "pretrained_unet", "segformer_b2"])
def test_every_model_returns_one_map_per_defect_type(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 128, 800))
    assert tuple(out.shape) == (1, 4, 128, 800)


def test_scratch_model_is_small():
    assert count_params(build_model("scratch_unet")) < 0.3


def test_saved_weights_load_back_into_a_fresh_model(tmp_path):
    model = build_model("scratch_unet").eval()
    path = tmp_path / "weights.pth"
    torch.save(model.state_dict(), path)
    loaded = load_model("scratch_unet", path, torch.device("cpu"))
    x = torch.randn(1, 3, 128, 800)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
