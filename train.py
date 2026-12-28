"""Train the lightweight U-Net on a GPU (NVIDIA L40S) with the Earth Engine dataset.

GPU only: the script stops if no CUDA GPU is found. The whole dataset is loaded into
GPU memory (~1 GB for Berrechid), augmentation runs on the GPU, mixed precision bfloat16.

Input:  data/<dataset>/manifest.csv + tiles made by gee_dataset.py
Output: models/urban_lite.pt   weights + feature list + normalisation + tuned threshold
        models/training_history.json, reports/train_<dataset>/ (curves, test report)

Usage:
    python train.py --dataset berrechid                 # settings from config.py
    python train.py --dataset berrechid --epochs 3      # quick check
    python train.py --dataset berrechid --test-only     # evaluate models/urban_lite.pt

Method:
    input     = config.FEATURES (bands + NDVI/NDBI/MNDWI + radar), standardised
    model     = U-Net, base width config.MODEL_BASE (~0.84 M parameters for 16)
    labels    = Dynamic World built class, temporally filtered per tile (EDA: raw labels flicker)
    loss      = 0.5 * weighted cross-entropy + 0.5 * Dice   (pixels without data ignored)
    optimiser = AdamW + one-cycle learning rate, gradient clipping
    selection = best validation IoU of the "built" class; threshold tuned on validation (max F1)
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config
import features
import urban_stats
from gee_dataset import load_tile
from model import UNet, count_parameters

IGNORE = 255


# ---------------------------------------------------------------- data (all on GPU)
def load_split(rows, device, filtered=True):
    """Tiles of one split -> dict of GPU tensors: raw (N,C,H,W) float16, label (N,H,W) uint8.

    filtered=True: the yearly Dynamic World built masks of each tile go through
    urban_stats.temporal_filter first (the EDA found that ~49 % of ever-built pixels flicker
    built -> not built -> built, which is label noise)."""
    raws, built, missing = [], [], []
    for r in rows:
        t = load_tile(r["path"])
        raw = features.raw_from_arrays(t["s2"], t["s1"])
        raws.append(raw.astype(np.float16))
        built.append(t["dw_label"] == config.DW_BUILT_CLASS)
        # no Dynamic World observation, or no Sentinel-2 value -> pixel ignored by the loss
        missing.append((t["dw_label"] == 255) | (np.abs(raw[: len(config.S2_BANDS)]).sum(0) == 0))
    if not raws:
        return None
    if filtered:
        n_years = len({r["year"] for r in rows})
        for tile in {r["tile"] for r in rows}:
            idx = sorted([i for i, r in enumerate(rows) if r["tile"] == tile], key=lambda i: rows[i]["year"])
            if len(idx) == n_years:
                for i, b in zip(idx, urban_stats.temporal_filter(np.stack([built[i] for i in idx]))):
                    built[i] = b
    labels = []
    for b, m in zip(built, missing):
        lab = b.astype(np.uint8)
        lab[m] = IGNORE
        labels.append(lab)
    return {"raw": torch.from_numpy(np.stack(raws)).to(device),
            "label": torch.from_numpy(np.stack(labels)).to(device),
            "rows": rows}


def read_manifest(dataset):
    with open(os.path.join(config.DATA_ROOT, dataset, "manifest.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["year"] = int(r["year"])
    return rows


def make_inputs(raw, names, mean, std, augment=False):
    """raw float16 batch -> standardised features (float32). Intensity augmentation on raw values."""
    x = raw.float()
    if augment:
        b = x.shape[0]
        n2 = len(config.S2_BANDS)
        gain = torch.empty(b, 1, 1, 1, device=x.device).uniform_(0.9, 1.1)
        offset = torch.empty(b, 1, 1, 1, device=x.device).uniform_(-0.01, 0.01)
        valid = (x[:, :n2].abs().sum(1, keepdim=True) > 0).float()
        x[:, :n2] = (x[:, :n2] * gain + offset * valid).clamp_min(0)
        if x.shape[1] > n2:                                   # radar: +-0.5 dB calibration noise
            x[:, n2:] = x[:, n2:] + torch.randn(b, x.shape[1] - n2, 1, 1, device=x.device) * 0.5
    return features.normalise(features.compute_features(x, names), mean, std)


def geometric_augment(x, y):
    """Random rotation by 0/90/180/270 degrees and left-right mirror, per sample, on GPU."""
    k = torch.randint(0, 4, (x.shape[0],), device=x.device)
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            x[m] = torch.rot90(x[m], r, (2, 3))
            y[m] = torch.rot90(y[m], r, (1, 2))
    f = torch.rand(x.shape[0], device=x.device) < 0.5
    if f.any():
        x[f] = x[f].flip(3)
        y[f] = y[f].flip(2)
    return x, y


# ---------------------------------------------------------------- loss and metrics
class CombinedLoss(nn.Module):
    """0.5 * weighted cross-entropy + 0.5 * Dice on the built class; IGNORE pixels left out."""

    def __init__(self, pos_weight=1.0):
        super().__init__()
        self.register_buffer("w", torch.tensor([1.0, pos_weight]))

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, weight=self.w.to(logits.device), ignore_index=IGNORE)
        valid = (target != IGNORE).float()
        p = torch.softmax(logits, 1)[:, 1] * valid
        t = (target == 1).float()
        dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        return 0.5 * ce + 0.5 * dice


THRESHOLDS = torch.linspace(0.05, 0.95, 19)


def confusion_by_threshold(prob, target):
    """(19, 4) counts [tp, fp, fn, tn] for each threshold in THRESHOLDS; IGNORE pixels left out."""
    valid = target != IGNORE
    p, t = prob[valid], target[valid] == 1
    out = []
    for th in THRESHOLDS.tolist():
        pr = p > th
        tp = (pr & t).sum(); fp = (pr & ~t).sum(); fn = (~pr & t).sum()
        out.append(torch.stack([tp, fp, fn, t.numel() - tp - fp - fn]))
    return torch.stack(out).cpu().numpy().astype(np.int64)


def scores(c):
    tp, fp, fn, tn = [int(v) for v in c]
    iou = tp / max(tp + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)
    area_error = (fp - fn) / max(tp + fn, 1)     # built area found by the model vs Dynamic World
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": accuracy, "area_error": area_error}


@torch.no_grad()
def predict_split(model, data, names, mean, std, batch=64):
    """Built probability for every tile of a split: (N, H, W) float16 on GPU."""
    model.eval()
    out = []
    for i in range(0, data["raw"].shape[0], batch):
        x = make_inputs(data["raw"][i:i + batch], names, mean, std).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        out.append(torch.softmax(logits.float(), 1)[:, 1].half())
    return torch.cat(out)


def evaluate(model, data, names, mean, std, loss_fn, threshold, batch=64):
    prob = predict_split(model, data, names, mean, std, batch)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        losses = []
        for i in range(0, data["raw"].shape[0], batch):
            x = make_inputs(data["raw"][i:i + batch], names, mean, std).contiguous(memory_format=torch.channels_last)
            losses.append(loss_fn(model(x).float(), data["label"][i:i + batch].long()).item())
    conf = confusion_by_threshold(prob.float(), data["label"])
    k = int(np.argmin(np.abs(THRESHOLDS.numpy() - threshold)))
    return float(np.mean(losses)), scores(conf[k]), conf, prob


def tune_threshold(conf):
    f1 = [scores(c)["f1"] for c in conf]
    k = int(np.argmax(f1))
    return float(THRESHOLDS[k]), f1[k]


# ---------------------------------------------------------------- test report
def test_report(prob, data, threshold, out_dir):
    """Scores on the test tiles: overall, per year, and built km2 per year (model vs Dynamic World),
    raw and after the temporal filter (the way the app computes growth)."""
    lab = data["label"].cpu().numpy()
    pred = (prob.float() > threshold).cpu().numpy()
    rows = data["rows"]
    years = sorted({r["year"] for r in rows})
    report = {"threshold": threshold, "overall": scores(_conf(pred, lab)), "per_year": {}}
    for y in years:
        idx = [i for i, r in enumerate(rows) if r["year"] == y]
        report["per_year"][y] = scores(_conf(pred[idx], lab[idx]))

    # growth curve on complete tile series
    km2 = {"model": np.zeros(len(years)), "model_filtered": np.zeros(len(years)),
           "dw": np.zeros(len(years)), "dw_filtered": np.zeros(len(years))}
    for tile in sorted({r["tile"] for r in rows}):
        idx = sorted([i for i, r in enumerate(rows) if r["tile"] == tile], key=lambda i: rows[i]["year"])
        if len(idx) != len(years):
            continue
        m, d = pred[idx], lab[idx] == 1
        km2["model"] += m.sum((1, 2)) * urban_stats.PX_KM2
        km2["dw"] += d.sum((1, 2)) * urban_stats.PX_KM2
        km2["model_filtered"] += urban_stats.temporal_filter(m).sum((1, 2)) * urban_stats.PX_KM2
        km2["dw_filtered"] += urban_stats.temporal_filter(d).sum((1, 2)) * urban_stats.PX_KM2
    report["built_km2"] = {k: dict(zip(map(int, years), np.round(v, 3).tolist())) for k, v in km2.items()}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, style in (("dw", "o--"), ("dw_filtered", "o-"), ("model", "s--"), ("model_filtered", "s-")):
        ax.plot(years, km2[k], style, label=k)
    ax.set_title("Tuiles de test : surface bâtie (km²) modèle vs Dynamic World")
    ax.legend()
    fig.savefig(os.path.join(out_dir, "test_growth.png"), dpi=130, bbox_inches="tight")
    with open(os.path.join(out_dir, "test_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return report


def _conf(pred, lab):
    v = lab != IGNORE
    p, t = pred[v], lab[v] == 1
    tp = int((p & t).sum()); fp = int((p & ~t).sum()); fn = int((~p & t).sum())
    return np.array([tp, fp, fn, int(t.size) - tp - fp - fn])


def plot_history(history, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot(e, [h["train_loss"] for h in history], label="train")
    ax[0].plot(e, [h["val_loss"] for h in history], label="val"); ax[0].set_title("Perte"); ax[0].legend()
    ax[1].plot(e, [h["val_iou"] for h in history], label="IoU val")
    ax[1].plot(e, [h["val_f1"] for h in history], label="F1 val"); ax[1].set_title("Validation"); ax[1].legend()
    ax[2].plot(e, [h["lr"] for h in history]); ax[2].set_title("Taux d'apprentissage")
    fig.savefig(os.path.join(out_dir, "curves.png"), dpi=130, bbox_inches="tight")


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="berrechid", choices=list(config.DATASETS))
    p.add_argument("--features", nargs="*", default=config.FEATURES)
    p.add_argument("--base", type=int, default=config.MODEL_BASE)
    p.add_argument("--epochs", type=int, default=config.EPOCHS)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--repeats", type=int, default=config.REPEATS)
    p.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    p.add_argument("--pos-weight", type=float, default=None,
                   help="weight of the built class in the cross-entropy (default: sqrt of the class ratio)")
    p.add_argument("--checkpoint", default=config.CHECKPOINT)
    p.add_argument("--compile", action="store_true", help="torch.compile the model (faster on long runs)")
    p.add_argument("--raw-labels", action="store_true",
                   help="train on raw yearly Dynamic World masks instead of temporally filtered ones")
    p.add_argument("--test-only", action="store_true")
    a = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("No CUDA GPU found. Training runs on the GPU server (NVIDIA L40S) only.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)
    print(f"GPU: {torch.cuda.get_device_name(0)} | bf16: {torch.cuda.is_bf16_supported()}")

    rows = read_manifest(a.dataset)
    t0 = time.time()
    data = {s: load_split([r for r in rows if r["split"] == s], device, filtered=not a.raw_labels)
            for s in ("train", "val", "test")}
    print({s: (0 if d is None else d["raw"].shape[0]) for s, d in data.items()}, "tile-years loaded on GPU",
          f"in {time.time() - t0:.0f}s, {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    out_dir = os.path.join("reports", f"train_{a.dataset}")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(a.checkpoint), exist_ok=True)

    if a.test_only:
        ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
        model = UNet(len(ck["features"]), 2, ck["base"], ck.get("dropout", 0)).to(device)
        model.load_state_dict(ck["state_dict"])
        model = model.to(memory_format=torch.channels_last)
        prob = predict_split(model, data["test"], ck["features"], ck["mean"], ck["std"])
        rep = test_report(prob, data["test"], ck["threshold"], out_dir)
        print(json.dumps({"overall": rep["overall"], "built_km2": rep["built_km2"]}, indent=1))
        return

    names = list(a.features)
    mean, std = features.feature_stats(data["train"]["raw"][:, :, ::4, ::4], names)
    lab = data["train"]["label"]
    pos = ((lab == 1).sum() / (lab != IGNORE).sum()).item()
    pos_weight = a.pos_weight if a.pos_weight is not None else float(min(max(math.sqrt((1 - pos) / pos), 1.0), 5.0))
    print(f"features ({len(names)}): {names}\nbuilt share in train: {100 * pos:.1f} % -> pos_weight {pos_weight:.2f}")

    model = UNet(len(names), 2, a.base, config.MODEL_DROPOUT).to(device).to(memory_format=torch.channels_last)
    print(f"U-Net base={a.base}: {count_parameters(model):,} parameters")
    fwd = torch.compile(model) if a.compile else model
    loss_fn = CombinedLoss(pos_weight).to(device)
    n_train = data["train"]["raw"].shape[0]
    steps = max(1, (n_train * a.repeats) // a.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps, pct_start=0.1)

    history, best_iou, best_epoch = [], -1.0, 0
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        total = 0.0
        for _ in range(steps):
            idx = torch.randint(0, n_train, (a.batch_size,), device=device)
            x = make_inputs(data["train"]["raw"][idx], names, mean, std, augment=True)
            y = data["train"]["label"][idx].long()
            x, y = geometric_augment(x, y)
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = fwd(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()

        va_loss, va, _, _ = evaluate(model, data["val"], names, mean, std, loss_fn, config.THRESHOLD)
        history.append({"epoch": epoch, "train_loss": total / steps, "val_loss": va_loss,
                        "val_iou": va["iou"], "val_f1": va["f1"], "lr": sched.get_last_lr()[0]})
        mark = ""
        if va["iou"] > best_iou:
            best_iou, best_epoch = va["iou"], epoch
            torch.save({"state_dict": model.state_dict(), "features": names, "mean": mean, "std": std,
                        "base": a.base, "dropout": config.MODEL_DROPOUT, "threshold": config.THRESHOLD,
                        "dataset": a.dataset, "epoch": epoch, "s2_collection": config.S2_COLLECTION,
                        "season": config.SEASON, "scale_m": config.SCALE_M,
                        "labels": "raw" if a.raw_labels else "temporal_filter"}, a.checkpoint)
            mark = "  <- best"
        print(f"epoch {epoch:3d}/{a.epochs}  train loss {total / steps:.4f} | val loss {va_loss:.4f} "
              f"IoU {va['iou']:.3f} F1 {va['f1']:.3f}  ({time.time() - t0:.1f}s){mark}", flush=True)
        with open(config.HISTORY, "w") as f:
            json.dump(history, f, indent=1)
        if epoch - best_epoch >= config.PATIENCE:
            print(f"Early stop: no better validation IoU for {config.PATIENCE} epochs.")
            break
    plot_history(history, out_dir)

    # best model: tune the threshold on validation, then test
    ck = torch.load(a.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    _, _, conf, _ = evaluate(model, data["val"], names, mean, std, loss_fn, config.THRESHOLD)
    th, f1 = tune_threshold(conf)
    ck["threshold"] = th
    ck["val_scores"] = scores(conf[int(np.argmin(np.abs(THRESHOLDS.numpy() - th)))])
    torch.save(ck, a.checkpoint)
    print(f"Best epoch {best_epoch}: val IoU {best_iou:.3f}; tuned threshold {th:.2f} (val F1 {f1:.3f})")
    if data["test"] is not None:
        prob = predict_split(model, data["test"], names, mean, std)
        rep = test_report(prob, data["test"], th, out_dir)
        print("Test:", "  ".join(f"{k}={v:.3f}" for k, v in rep["overall"].items()))
    print(f"Model saved: {a.checkpoint} ({os.path.getsize(a.checkpoint) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
