"""Inference: saved weights + tuned rules -> submission.csv in the competition format.

Usage (from the root folder of the repository):
    python -m src.inference --model segformer_b2 --weights models/segformer_b2_v3_last.pth \
        --settings models/tuned_segformer_b2.json --out submission.csv --workers 0
"""
import argparse
from pathlib import Path

import pandas as pd

from .config import CFG, CLASSES, get_device
from .data import make_test_loader
from .models import MODEL_NAMES, load_model
from .postprocess import apply_rules, load_settings, predict_probs
from .utils import rle_decode, rle_encode


def build_submission(sample_sub, test_ids, probs, settings, device):
    """One row per (image, defect type), in the order of the sample file. An empty mask is one space."""
    rle = {}
    for s in range(0, len(test_ids), 64):
        masks = apply_rules(probs[s:s + 64].to(device), settings).cpu().numpy()  # (B, 4, H, W)
        for b in range(masks.shape[0]):
            for k, cls in enumerate(CLASSES):
                m = masks[b, k]
                rle[(test_ids[s + b], cls)] = rle_encode(m) if m.any() else " "
    submission = sample_sub.copy()
    submission["mask_rle"] = [rle[(i, d)] for i, d in zip(submission["image_id"], submission["defect_type"])]
    return submission


def check_submission(submission, sample_sub):
    """Raise an AssertionError if the file would be rejected; return a few numbers for the log."""
    assert submission.shape == sample_sub.shape, "wrong number of rows or columns"
    assert submission.columns.tolist() == sample_sub.columns.tolist(), "wrong columns"
    keys = ["ID", "image_id", "defect_type"]
    assert submission[keys].equals(sample_sub[keys]), "ID, image_id or defect_type differ from the sample file"
    assert (submission["mask_rle"].str.len() > 0).all(), "every pair needs a value (one space for an empty mask)"
    nonempty = submission[submission["mask_rle"].str.strip() != ""]
    mismatches = sum(rle_encode(rle_decode(r)) != r.strip() for r in nonempty["mask_rle"])
    assert mismatches == 0, f"{mismatches} masks do not survive decode and encode"
    share = (submission["mask_rle"].str.strip() != "").groupby(submission["defect_type"]).mean()
    return {"rows": len(submission), "non_empty_masks": len(nonempty), "share_per_class": share.round(3).to_dict()}


def main():
    parser = argparse.ArgumentParser(description="Predict the test images and write submission.csv.")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--settings", required=True, help="json file with the rules, made by src.postprocess")
    parser.add_argument("--data-dir", default=None, help="competition folder (default: from the config)")
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--no-tta", action="store_true")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    if args.workers is not None:
        CFG["num_workers"] = args.workers
    data_dir = Path(args.data_dir or CFG["data_dir"])

    device = get_device()
    sample_sub = pd.read_csv(data_dir / "sample_submission.csv", keep_default_na=False)
    test_ids = sample_sub["image_id"].unique()

    model = load_model(args.model, args.weights, device)
    probs = predict_probs(model, make_test_loader(test_ids, data_dir), device, tta=not args.no_tta)
    submission = build_submission(sample_sub, test_ids, probs, load_settings(args.settings), device)
    submission.to_csv(args.out, index=False)

    # check the file that was really written
    print(check_submission(pd.read_csv(args.out, keep_default_na=False), sample_sub))
    print("written:", args.out)


if __name__ == "__main__":  # the guard is needed for the data loader workers on Windows
    main()
