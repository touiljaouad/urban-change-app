"""Build the training dataset from Google Earth Engine.

For each city in config.CITIES, tiles of 2.56 km x 2.56 km are placed on a grid
around the centre. For each tile and each year in config.YEARS it saves:
  - rgb:   Sentinel-2 RGB image, uint8 (256, 256, 3)   -> model input
  - built: Dynamic World built-up mask, uint8 (256, 256) -> training target
into DATA_DIR/<city>/<tile>_<year>.npz, then writes a manifest CSV.

The script can be stopped and restarted: tiles already on disk are skipped.

Usage:
    python gee_dataset.py                      # everything in config.py
    python gee_dataset.py --limit 5            # quick test: 5 tiles per city
    python gee_dataset.py --cities casablanca --years 2018 2024
"""
import argparse
import csv
import glob
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

import config
import gee_fetch


def tile_centres(lat0, lon0, radius_km, step_km):
    """Grid of tile centres within radius_km of (lat0, lon0). Returns [(name, lat, lon)]."""
    n = int(radius_km // step_km)
    km_per_deg_lat = 111.32
    km_per_deg_lon = 111.32 * math.cos(math.radians(lat0))
    out = []
    for i in range(-n, n + 1):          # north-south
        for j in range(-n, n + 1):      # east-west
            if math.hypot(i * step_km, j * step_km) > radius_km:
                continue
            lat = lat0 + i * step_km / km_per_deg_lat
            lon = lon0 + j * step_km / km_per_deg_lon
            out.append((f"r{i:+d}c{j:+d}", lat, lon))
    return out


def download_one(city, split, tile, lat, lon, year):
    path = os.path.join(config.DATA_DIR, city, f"{tile}_{year}.npz")
    if os.path.exists(path):
        return "skipped", path
    t = gee_fetch.fetch_tile(lat, lon, year)
    no_data = (t["rgb"].sum(axis=2) == 0).mean()
    if no_data > 0.2:                   # mostly masked (clouds everywhere or outside coverage)
        return "empty", path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path, rgb=t["rgb"], built=t["built"],
        city=city, split=split, tile=tile, year=year, lat=lat, lon=lon, n_images=t["n_images"],
    )
    return "saved", path


def write_manifest():
    """One row per saved tile-year, rebuilt from the files on disk."""
    rows = []
    for path in sorted(glob.glob(os.path.join(config.DATA_DIR, "*", "*.npz"))):
        with np.load(path) as d:
            rows.append({
                "path": path, "city": str(d["city"]), "split": str(d["split"]),
                "tile": str(d["tile"]), "year": int(d["year"]),
                "lat": float(d["lat"]), "lon": float(d["lon"]),
                "n_images": int(d["n_images"]), "built_frac": float(d["built"].mean()),
            })
    os.makedirs(os.path.dirname(config.MANIFEST), exist_ok=True)
    with open(config.MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["path"])
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cities", nargs="*", default=list(config.CITIES))
    p.add_argument("--years", nargs="*", type=int, default=config.YEARS)
    p.add_argument("--limit", type=int, default=None, help="max tiles per city (for a quick test)")
    p.add_argument("--workers", type=int, default=8, help="parallel Earth Engine requests")
    a = p.parse_args()

    gee_fetch.init()
    jobs = []
    for city in a.cities:
        info = config.CITIES[city]
        tiles = tile_centres(*info["center"], info.get("radius_km", config.GRID_RADIUS_KM), config.GRID_STEP_KM)
        tiles = tiles[: a.limit] if a.limit else tiles
        for tile, lat, lon in tiles:
            for year in a.years:
                jobs.append((city, info["split"], tile, lat, lon, year))
    print(f"{len(jobs)} tile-years to process ({len(a.cities)} cities, years {a.years})")

    counts = {"saved": 0, "skipped": 0, "empty": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(download_one, *job): job for job in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                status, _ = fut.result()
            except Exception as e:      # one failed tile should not stop the whole run
                status = "error"
                print(f"  error {job[0]} {job[2]} {job[5]}: {e}")
            counts[status] += 1
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)}  {counts}")

    rows = write_manifest()
    by_split = {}
    for r in rows:
        by_split[r["split"]] = by_split.get(r["split"], 0) + 1
    print(f"Manifest: {config.MANIFEST} ({len(rows)} tile-years) {by_split}")


if __name__ == "__main__":
    main()
