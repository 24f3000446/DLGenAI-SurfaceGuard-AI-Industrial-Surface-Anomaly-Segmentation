"""Training: one fit() for all three models, with Weights & Biases logging.

Usage (from the root folder of the repository):
    python -m src.train --model segformer_b2
    python -m src.train --model scratch_unet --epochs 1 --max-batches 3 --no-wandb --workers 0 --suffix check

The weights of the LAST epoch are saved: choosing the best epoch by the score at a fixed threshold
failed for badly calibrated models (it picked an almost untrained epoch of the scratch model).
"""
import argparse
import os
import time
from pathlib import Path

import pandas as pd
import torch

from .config import CFG, CLASSES, TRAIN_CFG, get_device, seed_everything
from .data import load_train_table, make_folds, make_loaders
from .models import MODEL_NAMES, build_model, count_params
from .utils import SegLoss, pair_stats, score_from_stats

WANDB_ENTITY = os.environ.get("WANDB_ENTITY", "24f3000446-indian-institute-of-technology-madras")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "24f3000446-t32026")


def _wandb_login():
    """On Kaggle the key comes from the notebook secret; elsewhere `wandb login` or WANDB_API_KEY is used."""
    import wandb
    try:
        from kaggle_secrets import UserSecretsClient
        wandb.login(key=UserSecretsClient().get_secret("WANDB_API_KEY"))
    except Exception:
        pass
    return wandb


def train_epoch(model, loader, optimizer, scaler, criterion, device, max_batches=None):
    """One pass over the training data. Returns the mean loss per image."""
    model.train()
    use_amp = device.type == "cuda"
    total, n = 0.0, 0
    for i, (xb, yb) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=use_amp):  # mixed precision: faster, less memory
            logits = model(xb)
        loss = criterion(logits.float(), yb)  # the loss is computed in full precision
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * xb.size(0)
        n += xb.size(0)
    return total / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, threshold=0.5, max_batches=None):
    """Validation loss and the metric components at one fixed threshold (monitoring only)."""
    model.eval()
    use_amp = device.type == "cuda"
    all_stats, total, n = [], 0.0, 0
    for i, (xb, yb) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        xb, yb = xb.to(device), yb.to(device)
        with torch.autocast(device.type, enabled=use_amp):
            logits = model(xb)
        logits = logits.float()
        total += criterion(logits, yb).item() * xb.size(0)
        n += xb.size(0)
        all_stats.append(pair_stats((torch.sigmoid(logits) > threshold).float(), yb).cpu())
    result = score_from_stats(torch.cat(all_stats))
    result["val_loss"] = total / n
    return result


def fit(model, run_name, cfg, train_dl, valid_dl, device, out_dir,
        use_wandb=True, max_batches=None, extra_config=None):
    """Train one model for cfg["epochs"] epochs and save the weights of the last epoch.

    cfg needs: epochs, lr, weight_decay. Returns the history (one dict per epoch).
    """
    seed_everything()
    model = model.to(device)
    criterion = SegLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run = None
    if use_wandb:
        wandb = _wandb_login()
        run = wandb.init(entity=WANDB_ENTITY, project=WANDB_PROJECT, name=run_name,
                         config={**cfg, **(extra_config or {}), "seed": CFG["seed"],
                                 "batch_size": CFG["batch_size"], "params_million": count_params(model)})
    history = []
    try:
        for epoch in range(1, cfg["epochs"] + 1):
            t0 = time.time()
            train_loss = train_epoch(model, train_dl, optimizer, scaler, criterion, device, max_batches)
            res = evaluate(model, valid_dl, criterion, device, max_batches=max_batches)
            lr_now = optimizer.param_groups[0]["lr"]
            scheduler.step()

            log = {"epoch": epoch, "train_loss": train_loss, "val_loss": res["val_loss"],
                   "dice": res["dice"], "empty_acc": res["empty_acc"], "proxy_score": res["proxy"],
                   "lr": lr_now, "epoch_seconds": time.time() - t0}
            for k, cls in enumerate(CLASSES):
                log[f"dice/{cls}"] = res["dice_per_class"][k]
                log[f"false_alarm/{cls}"] = res["alarm_per_class"][k]
            history.append(log)
            if run is not None:
                run.log(log)
            print(f"Ep {epoch:02d}/{cfg['epochs']} | {log['epoch_seconds']:.0f}s | "
                  f"train {train_loss:.3f} val {res['val_loss']:.3f} | "
                  f"dice {res['dice']:.4f} empty {res['empty_acc']:.4f} proxy {res['proxy']:.4f}")
        torch.save(model.state_dict(), out_dir / f"{run_name}_last.pth")
        pd.DataFrame(history).to_csv(out_dir / f"history_{run_name}.csv", index=False)
    finally:
        if run is not None:
            run.finish()  # always close the run, even if the training crashes
    return history


def main():
    parser = argparse.ArgumentParser(description="Train one of the three models on one fold.")
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--fold", type=int, default=CFG["val_fold"], help="validation fold (default 0)")
    parser.add_argument("--epochs", type=int, default=None, help="override the epochs of the recipe")
    parser.add_argument("--max-batches", type=int, default=None, help="use only the first N batches (quick check)")
    parser.add_argument("--workers", type=int, default=None, help="data loader workers (0 on Windows for a quick check)")
    parser.add_argument("--no-wandb", action="store_true", help="do not log to Weights & Biases")
    parser.add_argument("--suffix", default="v3", help="appended to the run name and the weights file")
    parser.add_argument("--out-dir", default=str(CFG["models_dir"]))
    args = parser.parse_args()

    if args.workers is not None:
        CFG["num_workers"] = args.workers
    recipe = dict(TRAIN_CFG[args.model])
    if args.epochs:
        recipe["epochs"] = args.epochs

    device = get_device()
    wide = make_folds(load_train_table())
    train_dl, valid_dl = make_loaders(wide, args.fold)
    print(f"model {args.model} | fold {args.fold} | device {device} | "
          f"train {len(train_dl.dataset)} images, validation {len(valid_dl.dataset)} images")

    model = build_model(args.model, pretrained=recipe["pretrained"])
    fit(model, f"{args.model}_{args.suffix}", {**recipe, "model": args.model}, train_dl, valid_dl,
        device, args.out_dir, use_wandb=not args.no_wandb, max_batches=args.max_batches,
        extra_config={"fold": args.fold, "loss": "bce + dice on defect pairs", "augmentation": "hflip + vflip"})


if __name__ == "__main__":  # the guard is needed for the data loader workers on Windows
    main()
