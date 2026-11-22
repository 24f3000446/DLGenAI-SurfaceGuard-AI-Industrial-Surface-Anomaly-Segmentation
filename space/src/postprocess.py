"""Post-processing: flip test-time augmentation, per-class rules and their tuning on the validation fold.

Usage (tune the rules of a trained model on its validation fold and save them as json):
    python -m src.postprocess --model segformer_b2 --weights models/segformer_b2_v3_last.pth --workers 0

Three settings per defect type decide the final mask:
  thr       pixel threshold: how large the mask becomes
  min_area  the mask is dropped if it has fewer pixels (removes small noisy blobs)
  gate      the mask is dropped if the highest probability in the image is below it
            (an image-level decision: does the image contain this defect at all?)
"""
import argparse
import json
from pathlib import Path

import torch

from .config import CFG, CLASSES, W_DICE, W_EMPTY, get_device
from .data import load_train_table, make_folds, make_loaders
from .models import MODEL_NAMES, load_model
from .utils import pair_stats, score_from_stats

THRESHOLDS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9]
MIN_AREAS = [0, 50, 100, 200, 300, 400, 600, 800, 1200, 1600]
GATES = [0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99]
PLAIN = {cls: {"thr": 0.5, "min_area": 0, "gate": 0.0} for cls in CLASSES}  # a plain threshold of 0.5


@torch.no_grad()
def predict_probs(model, loader, device, tta=True):
    """Sigmoid probabilities (N, 4, H, W) as float16 on the CPU.

    With tta=True the probabilities of the image and of its flipped copies (horizontal, vertical,
    both) are averaged; every prediction is flipped back before the average, so that the pixels
    line up again.
    """
    model.eval()
    use_amp = device.type == "cuda"
    views = [[], [3], [2], [2, 3]] if tta else [[]]  # tensors are (B, C, H, W)
    out = []
    for xb, _ in loader:  # the second element (mask or image id) is not needed
        xb = xb.to(device)
        acc = 0
        for dims in views:
            x = torch.flip(xb, dims=dims) if dims else xb
            with torch.autocast(device.type, enabled=use_amp):
                p = torch.sigmoid(model(x).float())
            acc = acc + (torch.flip(p, dims=dims) if dims else p)
        out.append((acc / len(views)).half().cpu())
    return torch.cat(out)


@torch.no_grad()
def apply_rules(probs, settings):
    """Probabilities (B, 4, H, W) -> binary masks, using the settings of every defect type.

    A mask is kept only if the highest probability in the image reaches the gate and the
    thresholded area reaches the minimum area; otherwise the mask of that type is empty.
    """
    masks = torch.zeros(probs.shape, dtype=torch.uint8, device=probs.device)
    for k, cls in enumerate(CLASSES):
        s = settings[cls]
        p = probs[:, k].float()
        m = p > s["thr"]
        keep = (p.amax(dim=(1, 2)) >= s["gate"]) & (m.sum(dim=(1, 2)) >= max(s["min_area"], 1))
        masks[:, k] = (m & keep[:, None, None]).to(torch.uint8)
    return masks


def score_with_rules(probs, masks, settings, device, chunk=128):
    """Score the probabilities against the true masks after applying the rules."""
    stats = []
    for s in range(0, probs.shape[0], chunk):
        pred = apply_rules(probs[s:s + chunk].to(device), settings)
        stats.append(pair_stats(pred, masks[s:s + chunk].to(device)).cpu())
    return score_from_stats(torch.cat(stats))


def class_stats(probs, masks, k, device):
    """Per-image numbers of one defect type at every pixel threshold (the expensive part, done once)."""
    p = probs[:, k].to(device).float()
    g = masks[:, k].to(device).float()
    st = {"g_area": g.sum(dim=(1, 2)), "max_prob": p.amax(dim=(1, 2)), "inter": {}, "p_area": {}}
    for thr in THRESHOLDS:
        pred = (p > thr).float()
        st["inter"][thr] = (pred * g).sum(dim=(1, 2))
        st["p_area"][thr] = pred.sum(dim=(1, 2))
    return st


def objective(st, thr, min_area, gate, n_pos, n_neg):
    """Contribution of one defect type to the proxy score for one setting (n_pos, n_neg count all types)."""
    pos = st["g_area"] > 0
    keep = (st["p_area"][thr] >= max(min_area, 1)) & (st["max_prob"] >= gate)
    area = st["p_area"][thr] * keep
    dice = 2 * (st["inter"][thr] * keep) / (area + st["g_area"]).clamp(min=1)
    empty_ok = (area[~pos] == 0).float().sum().item()
    return W_DICE * dice[pos].sum().item() / n_pos + W_EMPTY * empty_ok / n_neg


def tune_all(probs, masks, device):
    """Grid search per defect type. Returns the settings and the tuned proxy score."""
    has = masks.sum(dim=(2, 3)) > 0
    n_pos, n_neg = int(has.sum()), int((~has).sum())
    settings, total = {}, 0.0
    for k, cls in enumerate(CLASSES):
        st = class_stats(probs, masks, k, device)
        best = max((objective(st, thr, ma, gate, n_pos, n_neg), thr, ma, gate)
                   for thr in THRESHOLDS for ma in MIN_AREAS for gate in GATES)
        settings[cls] = {"thr": best[1], "min_area": best[2], "gate": best[3]}
        total += best[0]
    return settings, total


def save_settings(settings, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def load_settings(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def collect_masks(loader):
    """True masks of a loader as one uint8 tensor (N, 4, H, W)."""
    return torch.cat([yb.byte() for _, yb in loader])


def main():
    parser = argparse.ArgumentParser(description="Tune the per-class rules of a trained model on its validation fold.")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--weights", required=True, help="weights file made by src.train")
    parser.add_argument("--fold", type=int, default=CFG["val_fold"])
    parser.add_argument("--no-tta", action="store_true", help="do not average flipped copies")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--out", default=None, help="json file for the rules (default models/tuned_<model>.json)")
    args = parser.parse_args()
    if args.workers is not None:
        CFG["num_workers"] = args.workers

    device = get_device()
    _, valid_dl = make_loaders(make_folds(load_train_table()), args.fold)
    model = load_model(args.model, args.weights, device)
    probs = predict_probs(model, valid_dl, device, tta=not args.no_tta)
    masks = collect_masks(valid_dl)

    plain = score_with_rules(probs, masks, PLAIN, device)
    settings, searched = tune_all(probs, masks, device)
    tuned = score_with_rules(probs, masks, settings, device)
    print(f"plain threshold 0.5: dice {plain['dice']:.4f} | empty {plain['empty_acc']:.4f} | proxy {plain['proxy']:.4f}")
    print(f"tuned rules        : dice {tuned['dice']:.4f} | empty {tuned['empty_acc']:.4f} | proxy {tuned['proxy']:.4f}"
          f" (search said {searched:.4f})")
    for cls in CLASSES:
        s = settings[cls]
        print(f"  {cls}: threshold {s['thr']}, min_area {s['min_area']}, gate {s['gate']}")
    out = Path(args.out) if args.out else CFG["models_dir"] / f"tuned_{args.model}.json"
    save_settings(settings, out)
    print("rules saved to", out)


if __name__ == "__main__":  # the guard is needed for the data loader workers on Windows
    main()
