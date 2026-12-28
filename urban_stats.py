"""Urban statistics on a time series of built-up masks. Shared by the EDA and the app.

Masks are stacked as (T, H, W) booleans, one per year, on a 10 m grid (1 pixel = 100 m2).
"""
import numpy as np

import config

PX_KM2 = config.SCALE_M ** 2 / 1e6          # 0.0001 km2 per pixel


def temporal_filter(stack):
    """Make a yearly series of built masks consistent over time.

    Urbanisation is almost never reversed, but yearly maps flicker (clouds, crops at
    harvest look like bare soil...). Two steps:
      1. majority over a 3-year moving window: built_t = (b_{t-1} + b_t + b_{t+1}) >= 2
         (the first and last years repeat themselves as their missing neighbour);
      2. a pixel counts as built in year t only if it stays built in at least half of the
         following years, and once built it stays built (cumulative maximum).
    Result: a monotonic series (built area can only grow), shape (T, H, W) bool.
    """
    s = np.asarray(stack).astype(np.uint8)
    if s.shape[0] < 3:
        return np.maximum.accumulate(s.astype(bool), axis=0)
    pad = np.concatenate([s[:1], s, s[-1:]], 0)
    maj = (pad[:-2] + pad[1:-1] + pad[2:]) >= 2
    T = maj.shape[0]
    # share of years from t to the end that are built (reverse cumulative mean)
    rev_cum = np.cumsum(maj[::-1].astype(np.int32), 0)[::-1]
    remaining = np.arange(T, 0, -1).reshape(-1, *[1] * (maj.ndim - 1))
    stays = maj & (rev_cum / remaining >= 0.5)
    return np.maximum.accumulate(stays, axis=0)


def flicker_rate(stack):
    """Share of ever-built pixels that go built -> not built at least once (raw label noise)."""
    s = np.asarray(stack).astype(bool)
    ever = s.any(0)
    reverted = (s[:-1] & ~s[1:]).any(0)
    return float((reverted & ever).sum() / max(ever.sum(), 1))


def urbanisation_year(stack, years):
    """Year each pixel first becomes built in a monotonic stack; 0 = never, years[0] = already built."""
    s = np.asarray(stack).astype(bool)
    first = np.argmax(s, 0)
    out = np.asarray(years)[first]
    out[~s.any(0)] = 0
    return out


def yearly_table(stack, years, valid=None):
    """Built / non-built area for each year and growth figures. Returns list of dict rows."""
    s = np.asarray(stack).astype(bool)
    if valid is None:
        valid = np.ones(s.shape[1:], bool)
    total = valid.sum() * PX_KM2
    rows, prev = [], None
    for t, y in enumerate(years):
        built = (s[t] & valid).sum() * PX_KM2
        rural = total - built
        row = {"year": int(y), "built_km2": built, "non_built_km2": rural,
               "urban_share_pct": 100 * built / total if total else 0.0,
               "urban_rural_ratio": built / rural if rural > 0 else float("inf")}
        if prev is not None:
            dy = y - prev["year"]
            row["new_built_km2"] = built - prev["built_km2"]
            row["growth_pct_per_year"] = (100 * ((built / prev["built_km2"]) ** (1 / dy) - 1)
                                          if prev["built_km2"] > 0 else float("nan"))
        rows.append(row)
        prev = row
    return rows


def cagr(a0, a1, years):
    """Compound annual growth rate: (A1 / A0)^(1/n) - 1."""
    return (a1 / a0) ** (1 / years) - 1 if a0 > 0 and years > 0 else float("nan")


def transition_matrix(label_start, label_end, n_classes=len(config.DW_CLASSES)):
    """Pixel counts from class i (first year) to class j (last year); label 255 = no data, ignored."""
    a, b = np.asarray(label_start).ravel(), np.asarray(label_end).ravel()
    ok = (a < n_classes) & (b < n_classes)
    m = np.bincount(a[ok].astype(np.int64) * n_classes + b[ok], minlength=n_classes ** 2)
    return m.reshape(n_classes, n_classes)


def land_take_by_class(built_start, built_end, label_start):
    """Area (km2) of new built-up land by its land cover in the first year (Dynamic World class)."""
    new = np.asarray(built_end, bool) & ~np.asarray(built_start, bool)
    lab = np.asarray(label_start)[new]
    out = {}
    for k, name in enumerate(config.DW_CLASSES):
        n = int((lab == k).sum())
        if n:
            out[name] = n * PX_KM2
    n_unknown = int((lab >= len(config.DW_CLASSES)).sum())
    if n_unknown:
        out["no_data"] = n_unknown * PX_KM2
    return out
