"""Train the U-Net on the Earth Engine dataset (run on a GPU machine, e.g. JupyterLab).

Input:  data/manifest.csv and the .npz tiles made by gee_dataset.py
Output: models/best.pth (best validation IoU) and models/training_history.json

Usage (terminal or a JupyterLab cell with "!"):
    python train.py                  # settings from config.py
    python train.py --epochs 5       # short run to check everything works
    python train.py --test-only      # evaluate models/best.pth on the test split

Method (same as the original notebook, now on real data):
    loss      = 0.5 * cross-entropy + 0.5 * Dice
    optimiser = AdamW, learning rate decreasing along a cosine curve
    metric    = IoU = TP / (TP + FP + FN) on the "urban" class
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import config
from model import UNet


# ---------------------------------------------------------------- data
class TileDataset(Dataset):
    """Each item: image (3, 256, 256) float in [0, 1] and mask (256, 256) of 0/1."""

    def __init__(self, paths, augment=False):
        self.paths = paths
        self.augment = augment

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i]) as d:
            x = torch.from_numpy(d["rgb"]).permute(2, 0, 1).float() / 255.0   # same scaling as app.py
            y = torch.from_numpy(d["built"]).long()
        if self.augment:
            k = random.randint(0, 3)                       # rotate 0/90/180/270 degrees
            x, y = torch.rot90(x, k, (1, 2)), torch.rot90(y, k, (0, 1))
            if random.random() < 0.5:                      # mirror left-right
                x, y = x.flip(2), y.flip(1)
            if random.random() < 0.3:                      # small brightness/contrast change
                x = ((x - 0.5) * random.uniform(0.85, 1.15) + 0.5 + random.uniform(-0.05, 0.05)).clamp(0, 1)
        return x.contiguous(), y.contiguous()


def load_splits():
    with open(config.MANIFEST) as f:
        rows = list(csv.DictReader(f))
    splits = {"train": [], "val": [], "test": []}
    for r in rows:
        splits[r["split"]].append(r["path"])
    return splits


# ---------------------------------------------------------------- loss and metrics
class CombinedLoss(nn.Module):
    """0.5 * cross-entropy (per pixel) + 0.5 * Dice (overlap of the urban class)."""

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target)
        p = torch.softmax(logits, 1)[:, 1]
        t = target.float()
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        return 0.5 * ce + 0.5 * dice


def confusion(logits, target, threshold):
    pred = (torch.softmax(logits, 1)[:, 1] > threshold).long()
    tp = ((pred == 1) & (target == 1)).sum().item()
    fp = ((pred == 1) & (target == 0)).sum().item()
    fn = ((pred == 0) & (target == 1)).sum().item()
    tn = ((pred == 0) & (target == 0)).sum().item()
    return np.array([tp, fp, fn, tn], dtype=np.int64)


def scores(c):
    tp, fp, fn, tn = c
    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy = (tp + tn) / max(c.sum(), 1)
    # Urban area found by the model vs. Dynamic World (positive = model finds more)
    area_error = (tp + fp - (tp + fn)) / max(tp + fn, 1)
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": accuracy, "area_error": area_error}


# ---------------------------------------------------------------- loops
def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, conf = 0.0, np.zeros(4, dtype=np.int64)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = loss_fn(logits.float(), y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()
            conf += confusion(logits.float(), y, config.THRESHOLD)
    return total_loss / max(len(loader), 1), scores(conf)


def evaluate_test(model, splits, device, workers):
    """Scores on the test cities (never seen in training): all together, then city by city."""
    if not splits["test"]:
        print("No test tiles.")
        return None
    model.load_state_dict(torch.load(config.CHECKPOINT, map_location=device))
    groups = {"all test cities": splits["test"]}
    for path in splits["test"]:
        groups.setdefault(path.split(os.sep)[-2], []).append(path)
    results = {}
    for name, paths in groups.items():
        loader = DataLoader(TileDataset(paths), batch_size=config.BATCH_SIZE, num_workers=workers)
        _, s = run_epoch(model, loader, CombinedLoss(), device)
        results[name] = s
        print(f"Test {name:16s} ({len(paths):3d} tile-years): " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--test-only", action="store_true")
    a = p.parse_args()

    random.seed(config.SEED); np.random.seed(config.SEED); torch.manual_seed(config.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else
                                 "  -- no GPU found, training will be very slow"))

    splits = load_splits()
    print({k: len(v) for k, v in splits.items()}, "tile-years")
    model = UNet(in_ch=3, out_ch=2).to(device)
    os.makedirs(os.path.dirname(config.CHECKPOINT), exist_ok=True)

    if a.test_only:
        evaluate_test(model, splits, device, a.workers)
        return

    train_loader = DataLoader(TileDataset(splits["train"], augment=True), batch_size=a.batch_size,
                              shuffle=True, drop_last=True, num_workers=a.workers, pin_memory=True)
    val_loader = DataLoader(TileDataset(splits["val"]), batch_size=a.batch_size,
                            num_workers=a.workers, pin_memory=True)

    loss_fn = CombinedLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs, eta_min=1e-7)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    history, best_iou = [], -1.0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        tr_loss, tr = run_epoch(model, train_loader, loss_fn, device, optimizer, scaler)
        va_loss, va = run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss,
                        "train_iou": tr["iou"], "val_iou": va["iou"], "val_f1": va["f1"],
                        "lr": optimizer.param_groups[0]["lr"]})
        mark = ""
        if va["iou"] > best_iou:
            best_iou = va["iou"]
            torch.save(model.state_dict(), config.CHECKPOINT)   # same format app.py loads
            mark = "  <- best, saved"
        print(f"epoch {epoch:3d}/{a.epochs}  train loss {tr_loss:.4f} IoU {tr['iou']:.3f} | "
              f"val loss {va_loss:.4f} IoU {va['iou']:.3f} F1 {va['f1']:.3f}  ({time.time() - t0:.0f}s){mark}")
        with open(config.HISTORY, "w") as f:
            json.dump(history, f, indent=1)

    print(f"Best validation IoU: {best_iou:.3f}  -> {config.CHECKPOINT}")
    evaluate_test(model, splits, device, a.workers)


if __name__ == "__main__":
    main()
