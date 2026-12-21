"""Fetch real satellite data from Google Earth Engine for one location and one year.

Returns, on an exact 10 m grid (256 x 256 pixels = 2.56 km x 2.56 km):
  - an 8-bit RGB image built from a cloud-free Sentinel-2 median composite
  - a built-up mask from Google Dynamic World (1 = built, 0 = not built)

Because the grid is fixed at 10 m per pixel, every pixel covers exactly 100 m2,
so the areas computed by the app are real.

Quick test from the command line:
    python gee_fetch.py --project YOUR_GCP_PROJECT --lat 33.5564 --lon -7.4856 --year 2018
"""
import argparse
import os

import ee
import numpy as np

S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
DYNAMIC_WORLD_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"

TILE_PX = 256           # tile width and height in pixels (same as the model input)
SCALE_M = 10            # metres per pixel (Sentinel-2 RGB resolution)
RGB_MAX = 3000          # Sentinel-2 reflectance mapped to 255 (same for training and app)
SEASON = (6, 9)         # June to September: same months every year, few clouds in Morocco
CLEAR_THRESHOLD = 0.6   # Cloud Score+: keep pixels at least 60 % "clear"
DW_BUILT_CLASS = 6      # Dynamic World class index for "built"


def init(project=None):
    """Connect to Earth Engine. The project id comes from the argument or EE_PROJECT."""
    project = project or os.environ.get("EE_PROJECT")
    if not project:
        raise ValueError("Earth Engine project id missing: pass project= or set EE_PROJECT.")
    ee.Initialize(project=project)


def _utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def make_grid(lat, lon):
    """A 256 x 256 grid of 10 m pixels in local UTM, centred on (lat, lon)."""
    epsg = _utm_epsg(lat, lon)
    x, y = ee.Geometry.Point([lon, lat]).transform(epsg, 1).coordinates().getInfo()
    size = TILE_PX * SCALE_M
    # Snap the upper-left corner to the 10 m grid so pixels line up between years.
    x0 = round((x - size / 2) / SCALE_M) * SCALE_M
    y0 = round((y + size / 2) / SCALE_M) * SCALE_M
    grid = {
        "dimensions": {"width": TILE_PX, "height": TILE_PX},
        "affineTransform": {
            "scaleX": SCALE_M, "shearX": 0, "translateX": x0,
            "shearY": 0, "scaleY": -SCALE_M, "translateY": y0,
        },
        "crsCode": epsg,
    }
    region = ee.Geometry.Rectangle([x0, y0 - size, x0 + size, y0], epsg, False)
    return grid, region


def s2_composite(region, year, months=SEASON):
    """Cloud-masked median of all Sentinel-2 images over the season. Returns (image, count)."""
    start = ee.Date.fromYMD(year, months[0], 1)
    end = ee.Date.fromYMD(year, months[1], 1).advance(1, "month")
    collection = (
        ee.ImageCollection(S2_COLLECTION)
        .filterBounds(region)
        .filterDate(start, end)
        .linkCollection(ee.ImageCollection(CLOUD_SCORE_COLLECTION), ["cs"])
    )
    clear = collection.map(lambda img: img.updateMask(img.select("cs").gte(CLEAR_THRESHOLD)))
    rgb = clear.select(["B4", "B3", "B2"]).median()
    rgb8 = rgb.divide(RGB_MAX).multiply(255).clamp(0, 255).toUint8()
    return rgb8, collection.size()


def dw_built_mask(region, year):
    """1 where the most frequent Dynamic World label over the year is 'built'."""
    labels = (
        ee.ImageCollection(DYNAMIC_WORLD_COLLECTION)
        .filterBounds(region)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .select("label")
    )
    return labels.mode().eq(DW_BUILT_CLASS).rename("built").toUint8()


def _pixels(image, grid):
    return ee.data.computePixels({
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": grid,
    })


def fetch_tile(lat, lon, year, months=SEASON, with_mask=True):
    """Download one tile for one year.

    Returns a dict with:
      rgb      uint8 array (256, 256, 3)
      built    uint8 array (256, 256) of 0/1, or None if with_mask is False
      n_images number of Sentinel-2 scenes used in the composite
      crs      the UTM projection of the grid
    """
    grid, region = make_grid(lat, lon)
    rgb_img, count = s2_composite(region, year, months)
    n_images = count.getInfo()
    if n_images == 0:
        raise ValueError(f"No Sentinel-2 image for {year} (months {months[0]}-{months[1]}) here.")

    arr = _pixels(rgb_img, grid)
    rgb = np.dstack([arr["B4"], arr["B3"], arr["B2"]]).astype(np.uint8)

    built = None
    if with_mask:
        built = _pixels(dw_built_mask(region, year), grid)["built"].astype(np.uint8)

    return {"rgb": rgb, "built": built, "n_images": n_images, "crs": grid["crsCode"]}


def _main():
    from PIL import Image

    p = argparse.ArgumentParser(description="Download one Sentinel-2 tile and its built-up mask.")
    p.add_argument("--project", help="Google Cloud project id (or set EE_PROJECT)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--out", default="gee_samples", help="output folder")
    a = p.parse_args()

    init(a.project)
    tile = fetch_tile(a.lat, a.lon, a.year)
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.lat:.4f}_{a.lon:.4f}_{a.year}"
    Image.fromarray(tile["rgb"]).save(os.path.join(a.out, f"{name}_rgb.png"))
    Image.fromarray(tile["built"] * 255).save(os.path.join(a.out, f"{name}_built.png"))
    built_km2 = tile["built"].sum() * SCALE_M ** 2 / 1e6
    print(f"{name}: {tile['n_images']} scenes, built-up {built_km2:.3f} km2 "
          f"({tile['built'].mean() * 100:.1f} % of the tile), saved in {a.out}/")


if __name__ == "__main__":
    _main()
