"""Download real satellite data from Google Earth Engine on an exact 10 m grid.

For one location and one year (composite over config.SEASON):
  s2          Sentinel-2 L1C bands B2 B3 B4 B8 B11 B12, reflectance x 10000, uint16 (H, W, 6)
  s1          Sentinel-1 VV, VH in dB x 100, int16 (H, W, 2); None if no radar image that year
  dw_label    Dynamic World most frequent class over the calendar year, uint8 (H, W), 0..8
  built_prob  Dynamic World mean probability of "built" over the year, 0..100, uint8 (H, W)
Static layers (once per place): elevation (m), slope (degrees x 10), surface-water
occurrence (%), ESA WorldCover 2021 built mask.

Every pixel covers exactly 10 m x 10 m = 100 m2, so the areas computed later are real.

Quick test from the command line (saves PNG previews in gee_samples/):
    python gee_fetch.py --lat 33.2655 --lon -7.5875 --year 2026
"""
import argparse
import os

import ee
import numpy as np

import config

CLOUD_SCORE_COLLECTION = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
DYNAMIC_WORLD_COLLECTION = "GOOGLE/DYNAMICWORLD/V1"
S1_COLLECTION = "COPERNICUS/S1_GRD"
DEM = "NASA/NASADEM_HGT/001"
SURFACE_WATER = "JRC/GSW1_4/GlobalSurfaceWater"
WORLDCOVER_2021 = "ESA/WorldCover/v200"
GHSL_POP = "JRC/GHSL/P2023A/GHS_POP"
LANDSAT_L2 = ["LANDSAT/LC08/C02/T1_L2", "LANDSAT/LC09/C02/T1_L2"]


def init(project=None):
    """Connect to Earth Engine: argument, then $EE_PROJECT, then config.EE_PROJECT."""
    ee.Initialize(project=project or os.environ.get("EE_PROJECT") or config.EE_PROJECT)


# ---------------------------------------------------------------- grids
def utm_epsg(lat, lon):
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def utm_origin(lat, lon, size_px):
    """Upper-left corner (x0, y0) in UTM of a size_px square centred on (lat, lon), snapped to 10 m."""
    epsg = utm_epsg(lat, lon)
    x, y = ee.Geometry.Point([lon, lat]).transform(epsg, 1).coordinates().getInfo()
    half = size_px * config.SCALE_M / 2
    x0 = round((x - half) / config.SCALE_M) * config.SCALE_M
    y0 = round((y + half) / config.SCALE_M) * config.SCALE_M
    return epsg, x0, y0


def grid_at(epsg, x0, y0, width, height):
    """computePixels grid + matching ee.Geometry for a block whose upper-left corner is (x0, y0)."""
    s = config.SCALE_M
    grid = {
        "dimensions": {"width": width, "height": height},
        "affineTransform": {"scaleX": s, "shearX": 0, "translateX": x0,
                            "shearY": 0, "scaleY": -s, "translateY": y0},
        "crsCode": epsg,
    }
    region = ee.Geometry.Rectangle([x0, y0 - height * s, x0 + width * s, y0], epsg, False)
    return grid, region


def make_grid(lat, lon, size_px=config.TILE_PX):
    """A size_px x size_px grid of 10 m pixels in local UTM, centred on (lat, lon)."""
    epsg, x0, y0 = utm_origin(lat, lon, size_px)
    return grid_at(epsg, x0, y0, size_px, size_px)


def _season(year, months):
    start = ee.Date.fromYMD(year, months[0], 1)
    return start, ee.Date.fromYMD(year, months[1], 1).advance(1, "month")


# ---------------------------------------------------------------- images
def s2_collection(region, year, months=config.SEASON):
    start, end = _season(year, months)
    return (ee.ImageCollection(config.S2_COLLECTION)
            .filterBounds(region).filterDate(start, end)
            .linkCollection(ee.ImageCollection(CLOUD_SCORE_COLLECTION), ["cs"]))


def s2_image(collection):
    """Cloud-masked median; 0 where every image was cloudy."""
    clear = collection.map(lambda img: img.updateMask(img.select("cs").gte(config.CLEAR_THRESHOLD)))
    return clear.select(config.S2_BANDS).median().clamp(0, 65535).unmask(0).toUint16()


def s1_collection(region, year, months=config.SEASON):
    start, end = _season(year, months)
    return (ee.ImageCollection(S1_COLLECTION)
            .filterBounds(region).filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
            .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))


def s1_image(collection):
    return (collection.select(config.S1_BANDS).median().multiply(100).round()
            .clamp(-32767, 32767).unmask(config.S1_MISSING).toInt16())


def dw_collection(region, year):
    return (ee.ImageCollection(DYNAMIC_WORLD_COLLECTION)
            .filterBounds(region).filterDate(f"{year}-01-01", f"{year + 1}-01-01"))


def dw_image(collection):
    """Most frequent class over the year (255 = no observation) and mean built probability (%)."""
    label = collection.select("label").mode().unmask(255).rename("dw_label").toUint8()
    prob = (collection.select("built").mean().multiply(100).round()
            .unmask(0).rename("built_prob").toUint8())
    return label.addBands(prob)


def static_image():
    dem = ee.Image(DEM).select("elevation")
    slope = ee.Terrain.slope(dem).multiply(10).round().toInt16().rename("slope")
    water = ee.Image(SURFACE_WATER).select("occurrence").unmask(0).toInt16().rename("water_occ")
    wc_built = (ee.ImageCollection(WORLDCOVER_2021).first().select("Map")
                .eq(50).unmask(0).toInt16().rename("wc_built"))
    return dem.toInt16().rename("elevation").addBands([slope, water, wc_built])


def lst_image(region, year, months=config.SEASON):
    """Landsat 8/9 land surface temperature (deg C x 100), cloud-masked summer median, int16."""
    start, end = _season(year, months)
    col = ee.ImageCollection(LANDSAT_L2[0]).merge(ee.ImageCollection(LANDSAT_L2[1]))
    col = col.filterBounds(region).filterDate(start, end)

    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = qa.bitwiseAnd(1 << 3).eq(0).And(qa.bitwiseAnd(1 << 4).eq(0))
        st = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
        return st.updateMask(clear)

    return col.map(prep).median().multiply(100).round().unmask(-32768).toInt16().rename("lst"), col.size()


def _pixels(image, grid):
    return ee.data.computePixels({"expression": image, "fileFormat": "NUMPY_NDARRAY", "grid": grid})


def _stack(arr, names):
    return np.dstack([arr[n] for n in names])


# ---------------------------------------------------------------- download
def fetch_block(grid, region, year, months=config.SEASON, with_s1=config.USE_S1, with_dw=True):
    """All yearly layers for one grid block. Returns a dict of numpy arrays and image counts."""
    s2c = s2_collection(region, year, months)
    counts = {"n_s2": s2c.size()}
    if with_s1:
        s1c = s1_collection(region, year, months)
        counts["n_s1"] = s1c.size()
    if with_dw:
        dwc = dw_collection(region, year)
        counts["n_dw"] = dwc.size()
    counts = ee.Dictionary(counts).getInfo()          # one round-trip for all counts
    if counts["n_s2"] == 0:
        raise ValueError(f"No Sentinel-2 image in {year} (months {months[0]}-{months[1]}).")

    out = dict(counts)
    out["s2"] = _stack(_pixels(s2_image(s2c), grid), config.S2_BANDS).astype(np.uint16)
    out["s1"] = None
    if with_s1 and counts["n_s1"] > 0:
        out["s1"] = _stack(_pixels(s1_image(s1c), grid), config.S1_BANDS).astype(np.int16)
    if with_dw:
        if counts["n_dw"] == 0:
            raise ValueError(f"No Dynamic World image in {year}.")
        a = _pixels(dw_image(dwc), grid)
        out["dw_label"] = a["dw_label"].astype(np.uint8)
        out["built_prob"] = a["built_prob"].astype(np.uint8)
    return out


def fetch_static(grid):
    a = _pixels(static_image(), grid)
    return {k: a[k].astype(np.int16) for k in ("elevation", "slope", "water_occ", "wc_built")}


def fetch_lst(grid, region, year, months=config.SEASON):
    """Land surface temperature in deg C (float32, NaN where cloudy), or None if no Landsat image."""
    img, n = lst_image(region, year, months)
    if n.getInfo() == 0:
        return None
    v = _pixels(img, grid)["lst"].astype(np.float32)
    v[v == -32768] = np.nan
    return v / 100.0


def fetch_tile(lat, lon, year, months=config.SEASON):
    """One 256 x 256 tile (used by gee_dataset.py). Adds grid info to fetch_block's output."""
    epsg, x0, y0 = utm_origin(lat, lon, config.TILE_PX)
    grid, region = grid_at(epsg, x0, y0, config.TILE_PX, config.TILE_PX)
    out = fetch_block(grid, region, year, months)
    out.update(crs=epsg, x0=x0, y0=y0)
    return out


def population(region, epochs=(2015, 2020, 2025, 2030)):
    """Residential population inside region for GHSL epochs (2025/2030 are GHSL projections)."""
    col = ee.ImageCollection(GHSL_POP)
    out = {}
    for e in epochs:
        img = col.filterDate(f"{e}-01-01", f"{e + 1}-01-01").first().select("population_count")
        out[e] = img.reduceRegion(ee.Reducer.sum(), region, 100, maxPixels=1e9).get("population_count")
    res = ee.Dictionary({str(k): v for k, v in out.items()}).getInfo()
    return {int(k): float(v or 0) for k, v in res.items()}


# ---------------------------------------------------------------- CLI
def _main():
    from PIL import Image

    from features import rgb8

    p = argparse.ArgumentParser(description="Download one tile and save previews.")
    p.add_argument("--project", help="Google Cloud project id (default: config.EE_PROJECT)")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--out", default="gee_samples", help="output folder")
    a = p.parse_args()

    init(a.project)
    t = fetch_tile(a.lat, a.lon, a.year)
    os.makedirs(a.out, exist_ok=True)
    name = f"{a.lat:.4f}_{a.lon:.4f}_{a.year}"
    Image.fromarray(rgb8(t["s2"])).save(os.path.join(a.out, f"{name}_rgb.png"))
    built = (t["dw_label"] == config.DW_BUILT_CLASS).astype(np.uint8)
    Image.fromarray(built * 255).save(os.path.join(a.out, f"{name}_built.png"))
    km2 = built.sum() * config.SCALE_M ** 2 / 1e6
    print(f"{name}: {t['n_s2']} Sentinel-2, {t.get('n_s1', 0)} Sentinel-1, {t['n_dw']} Dynamic World images; "
          f"built-up {km2:.3f} km2 ({built.mean() * 100:.1f} % of the tile); saved in {a.out}/")


if __name__ == "__main__":
    _main()
