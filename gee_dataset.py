"""Build a dataset from Google Earth Engine (see config.DATASETS).

For each region, 2.56 km x 2.56 km tiles are placed on a grid around the centre.
For each tile it saves:
  data/<dataset>/tiles/<region>/<tile>_<year>.npz   s2, s1, dw_label, built_prob + metadata
  data/<dataset>/tiles/<region>/<tile>_static.npz   elevation, slope, water_occ, wc_built
and then writes data/<dataset>/manifest.csv (one row per tile-year, with its split).

The script can be stopped and restarted: files already on disk are skipped.

Usage:
    python gee_dataset.py --dataset berrechid              # Berrechid, every year 2016-2026
    python gee_dataset.py --dataset berrechid --limit 3    # quick test: 3 tiles
    python gee_dataset.py --dataset berrechid --years 2016 2026
"""
import argparse
import csv
import glob
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import config


def tile_centres(lat0, lon0, radius_km, step_km=config.GRID_STEP_KM):
    """Grid of tile centres within radius_km of (lat0, lon0). Returns [(name, i, j, lat, lon)]."""
    n = int(radius_km // step_km)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(lat0))
    out = []
    for i in range(-n, n + 1):          # rows, south -> north
        for j in range(-n, n + 1):      # columns, west -> east
            if math.hypot(i * step_km, j * step_km) > radius_km:
                continue
            out.append((f"r{i:+d}c{j:+d}", i, j,
                        lat0 + i * step_km / km_per_deg_lat, lon0 + j * step_km / km_per_deg_lon))
    return out


def block_splits(tiles, block=config.SPLIT_BLOCK, fractions=config.SPLIT_FRACTIONS, seed=config.SEED):
    """Spatial split: group tiles in block x block squares, then share the squares train/val/test."""
    blocks = sorted({(i // block, j // block) for _, i, j, _, _ in tiles})
    random.Random(seed).shuffle(blocks)
    n = len(blocks)
    n_val = max(1, round(fractions[1] * n))
    n_test = max(1, round(fractions[2] * n))
    split_of = {}
    for k, b in enumerate(blocks):
        split_of[b] = "test" if k < n_test else "val" if k < n_test + n_val else "train"
    return {name: split_of[(i // block, j // block)] for name, i, j, _, _ in tiles}


def tile_dir(dataset, region):
    return os.path.join(config.DATA_ROOT, dataset, "tiles", region)


def download_year(dataset, region, split, tile, lat, lon, year):
    import gee_fetch
    path = os.path.join(tile_dir(dataset, region), f"{tile}_{year}.npz")
    if os.path.exists(path):
        return "skipped"
    t = gee_fetch.fetch_tile(lat, lon, year)
    no_data = float((t["s2"].sum(axis=2) == 0).mean())
    if no_data > 0.2:                   # mostly masked (clouds in every image)
        return "empty"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    s1 = t["s1"]
    np.savez_compressed(
        path, s2=t["s2"], s1=s1 if s1 is not None else np.zeros((0,), np.int16),
        dw_label=t["dw_label"], built_prob=t["built_prob"],
        dataset=dataset, region=region, split=split, tile=tile, year=year, lat=lat, lon=lon,
        n_s2=t["n_s2"], n_s1=t.get("n_s1", 0), n_dw=t["n_dw"], no_data=no_data,
        crs=t["crs"], x0=t["x0"], y0=t["y0"],
    )
    return "saved"


def download_static(dataset, region, tile, lat, lon):
    import gee_fetch
    path = os.path.join(tile_dir(dataset, region), f"{tile}_static.npz")
    if os.path.exists(path):
        return "skipped"
    grid, _ = gee_fetch.make_grid(lat, lon)
    s = gee_fetch.fetch_static(grid)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **s)
    return "saved"


def load_tile(path):
    """Read one tile-year file. s1 is None when there was no radar image."""
    with np.load(path) as d:
        out = {k: d[k] for k in d.files}
    if out["s1"].size == 0:
        out["s1"] = None
    for k in ("dataset", "region", "split", "tile", "crs"):
        out[k] = str(out[k])
    return out


def write_manifest(dataset):
    """One row per saved tile-year, rebuilt from the files on disk."""
    rows = []
    pattern = os.path.join(config.DATA_ROOT, dataset, "tiles", "*", "*_[0-9][0-9][0-9][0-9].npz")
    for path in sorted(glob.glob(pattern)):
        with np.load(path) as d:
            lab = d["dw_label"]
            rows.append({
                "path": path, "region": str(d["region"]), "split": str(d["split"]),
                "tile": str(d["tile"]), "year": int(d["year"]),
                "lat": float(d["lat"]), "lon": float(d["lon"]),
                "n_s2": int(d["n_s2"]), "n_s1": int(d["n_s1"]), "n_dw": int(d["n_dw"]),
                "no_data": float(d["no_data"]),
                "built_frac": float((lab == config.DW_BUILT_CLASS).mean()),
            })
    out = os.path.join(config.DATA_ROOT, dataset, "manifest.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["path"])
        w.writeheader()
        w.writerows(rows)
    return out, rows


def plan(dataset, years=None, limit=None):
    """Jobs: ('static', dataset, region, tile, lat, lon) and ('year', dataset, region, split, tile, lat, lon, year)."""
    spec = config.DATASETS[dataset]
    years = years or spec["years"]
    jobs = []
    for region, info in spec["regions"].items():
        tiles = tile_centres(*info["center"], info["radius_km"])
        if info["split"] == "blocks":
            splits = block_splits(tiles)
        else:
            splits = {t[0]: info["split"] for t in tiles}
        if limit:
            tiles = tiles[:limit]
        for name, _, _, lat, lon in tiles:
            jobs.append(("static", dataset, region, name, lat, lon))
            for y in years:
                jobs.append(("year", dataset, region, splits[name], name, lat, lon, y))
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="berrechid", choices=list(config.DATASETS))
    p.add_argument("--years", nargs="*", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="max tiles per region (quick test)")
    p.add_argument("--workers", type=int, default=8, help="parallel Earth Engine requests")
    p.add_argument("--project", default=None)
    a = p.parse_args()

    import gee_fetch
    gee_fetch.init(a.project)
    jobs = plan(a.dataset, a.years, a.limit)
    print(f"{len(jobs)} downloads for dataset '{a.dataset}'")

    counts = {"saved": 0, "skipped": 0, "empty": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {}
        for job in jobs:
            fn = download_static if job[0] == "static" else download_year
            futures[pool.submit(fn, *job[1:])] = job
        for k, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                status = fut.result()
            except Exception as e:      # one failed tile should not stop the whole run
                status = "error"
                print(f"  error {job}: {e}")
            counts[status] += 1
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}  {counts}", flush=True)

    path, rows = write_manifest(a.dataset)
    by_split = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"Manifest: {path} ({len(rows)} tile-years) {by_split}")
    if counts["error"]:
        print("Some downloads failed: run the same command again to retry only the missing files.")


if __name__ == "__main__":
    main()
