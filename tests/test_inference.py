import pandas as pd
import pytest
import torch

from src.config import CLASSES
from src.inference import build_submission, check_submission
from src.postprocess import PLAIN
from src.utils import rle_decode


def _sample(ids):
    rows = [{"ID": i * 4 + k + 1, "image_id": image_id, "defect_type": cls, "mask_rle": " "}
            for i, image_id in enumerate(ids) for k, cls in enumerate(CLASSES)]
    return pd.DataFrame(rows)


def test_submission_has_the_format_of_the_sample_file():
    ids = ["aaa", "bbb", "ccc"]
    sample = _sample(ids)
    probs = torch.zeros(3, 4, 128, 800)
    probs[1, 2, 10:20, 30:40] = 0.9  # a 100-pixel defect_c in the second image
    submission = build_submission(sample, ids, probs, PLAIN, torch.device("cpu"))

    report = check_submission(submission, sample)
    assert report["rows"] == 12 and report["non_empty_masks"] == 1
    row = submission[(submission["image_id"] == "bbb") & (submission["defect_type"] == "defect_c")]
    assert rle_decode(row["mask_rle"].iloc[0]).sum() == 100


def test_the_check_rejects_an_empty_string_instead_of_one_space():
    sample = _sample(["aaa"])
    broken = sample.copy()
    broken.loc[0, "mask_rle"] = ""
    with pytest.raises(AssertionError):
        check_submission(broken, sample)
