"""Turn downloaded bands into model inputs. Shared by EDA, training (on GPU) and the app.

raw tensor, shape (N, C, H, W), float:
    channels 0-5  Sentinel-2 reflectance (B2, B3, B4, B8, B11, B12), 0..~1
    channels 6-7  Sentinel-1 backscatter VV, VH in dB (NaN where no radar image)  [if USE_S1]
features: the channels named in config.FEATURES (raw bands and spectral indices),
then standardised: z = (x - mean) / std, with mean/std measured on the training set.
"""
import numpy as np
import torch

import config

RAW_BANDS = config.S2_BANDS + (config.S1_BANDS if config.USE_S1 else [])
_IDX = {b: i for i, b in enumerate(RAW_BANDS)}
INDICES = {                         # name: (a, b) -> (a - b) / (a + b)
    "NDVI": ("B8", "B4"),
    "NDBI": ("B11", "B8"),
    "MNDWI": ("B3", "B11"),
}


def raw_from_arrays(s2, s1=None):
    """Arrays saved by gee_fetch (s2 uint16 (H,W,6), s1 int16 (H,W,2) or None) -> float32 (C,H,W)."""
    parts = [np.moveaxis(s2.astype(np.float32) / config.S2_SCALE, -1, 0)]
    if config.USE_S1:
        if s1 is None:
            parts.append(np.full((2,) + s2.shape[:2], np.nan, np.float32))
        else:
            v = s1.astype(np.float32)
            v[s1 == config.S1_MISSING] = np.nan
            parts.append(np.moveaxis(v / 100.0, -1, 0))
    return np.concatenate(parts, 0)


def nodata_mask(raw):
    """True where Sentinel-2 has no value (all bands 0): masked by clouds in every image."""
    return raw[:, : len(config.S2_BANDS)].abs().sum(1) == 0


def compute_features(raw, names=config.FEATURES):
    """raw (N,C,H,W) tensor -> (N,F,H,W) float32 tensor in the order of `names`."""
    raw = raw.float()
    out = []
    for n in names:
        if n in INDICES:
            a, b = (raw[:, _IDX[k]] for k in INDICES[n])
            out.append((a - b) / (a + b).clamp_min(1e-6))
        else:
            out.append(raw[:, _IDX[n]])
    return torch.stack(out, 1)


def normalise(feat, mean, std):
    """Standardise, then put 0 (= the mean) where a value is missing (no radar image)."""
    m = torch.as_tensor(mean, dtype=feat.dtype, device=feat.device).view(1, -1, 1, 1)
    s = torch.as_tensor(std, dtype=feat.dtype, device=feat.device).view(1, -1, 1, 1)
    return torch.nan_to_num((feat - m) / s, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def feature_stats(raw, names=config.FEATURES, max_pixels=5_000_000, seed=0):
    """Mean and standard deviation of each feature over valid pixels (random sample)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    feats, valid = [], []
    for i in range(0, raw.shape[0], 16):                 # in chunks to bound memory
        f = compute_features(raw[i:i + 16], names)
        feats.append(f.permute(1, 0, 2, 3).reshape(len(names), -1))
        valid.append((~nodata_mask(raw[i:i + 16])).reshape(-1))
    f, v = torch.cat(feats, 1), torch.cat(valid)
    f = f[:, v]
    if f.shape[1] > max_pixels:
        f = f[:, torch.randperm(f.shape[1], generator=g)[:max_pixels].to(f.device)]
    mean = torch.nanmean(f, 1)
    std = torch.sqrt(torch.nanmean((f - mean[:, None]) ** 2, 1)).clamp_min(1e-6)
    return mean.cpu().tolist(), std.cpu().tolist()


def rgb8(s2):
    """Display image (H,W,3) uint8 from Sentinel-2 uint16 (H,W,6)."""
    rgb = s2[..., [2, 1, 0]].astype(np.float32) / config.RGB_MAX * 255
    return np.clip(rgb, 0, 255).astype(np.uint8)
