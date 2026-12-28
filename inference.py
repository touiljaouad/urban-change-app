"""Run the trained lightweight U-Net on an area of any size (used by the app and analyses).

The checkpoint (models/urban_lite.pt) carries everything needed to prepare the inputs the
same way as in training: feature list, normalisation, threshold.
Inference runs on the GPU if there is one, otherwise on the CPU (fine: ~0.84 M parameters).
"""
import numpy as np
import torch

import config
import features
from model import UNet


def load_bundle(path=config.CHECKPOINT, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = torch.load(path, map_location=device, weights_only=False)
    model = UNet(len(ck["features"]), 2, ck["base"], ck.get("dropout", 0)).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ck["model"], ck["device"] = model, device
    return ck


def _weights(tile):
    """2-D blending window: high in the centre, low at the edges (hides tile seams)."""
    w = np.hanning(tile + 2)[1:-1]
    return np.outer(w, w).astype(np.float32) + 1e-3


@torch.no_grad()
def predict_proba(raw, bundle, tile=config.TILE_PX, overlap=64, batch=16):
    """raw float32 (C, H, W) from features.raw_from_arrays -> built probability (H, W) float32."""
    c, h, w = raw.shape
    step = tile - overlap
    ph = max(tile, int(np.ceil((h - overlap) / step)) * step + overlap)
    pw = max(tile, int(np.ceil((w - overlap) / step)) * step + overlap)
    padded = np.pad(raw, ((0, 0), (0, ph - h), (0, pw - w)), mode="reflect" if min(h, w) > 1 else "edge")
    acc = np.zeros((ph, pw), np.float32)
    norm = np.zeros((ph, pw), np.float32)
    win = _weights(tile)
    coords = [(y, x) for y in range(0, ph - tile + 1, step) for x in range(0, pw - tile + 1, step)]
    model, dev = bundle["model"], bundle["device"]
    for i in range(0, len(coords), batch):
        part = coords[i:i + batch]
        x = torch.from_numpy(np.stack([padded[:, y:y + tile, x:x + tile] for y, x in part])).to(dev)
        x = features.normalise(features.compute_features(x, bundle["features"]), bundle["mean"], bundle["std"])
        if dev.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
        else:
            logits = model(x)
        prob = torch.softmax(logits.float(), 1)[:, 1].cpu().numpy()
        for (y, x0), p in zip(part, prob):
            acc[y:y + tile, x0:x0 + tile] += p * win
            norm[y:y + tile, x0:x0 + tile] += win
    out = (acc / norm)[:h, :w]
    out[features.nodata_mask(torch.from_numpy(raw[None]))[0].numpy()] = np.nan
    return out


def predict_mask(raw, bundle, **kw):
    """Built mask (H, W) bool with the threshold tuned during training; NaN (no data) -> False."""
    p = predict_proba(raw, bundle, **kw)
    return np.nan_to_num(p, nan=0.0) > bundle["threshold"]
