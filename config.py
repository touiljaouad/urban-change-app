"""Project configuration shared by data download, EDA, training and the app.

Change values here, not in the scripts. Training and the app must use the same
image settings (bands, season, scale), or the model will see different images
in the app than it saw in training.
"""

# --- Google Earth Engine -------------------------------------------------
EE_PROJECT = "exp-urbain"          # Cloud project registered for non-commercial use (expires 2028-06-21)

# --- Image settings (must be identical for training and the app) -------------
TILE_PX = 256                      # tile width/height in pixels = model input size
SCALE_M = 10                       # metres per pixel (Sentinel-2 10 m grid)
SEASON = (6, 9)                    # months used for the composites: June to September (dry, few clouds)
CLEAR_THRESHOLD = 0.6              # Cloud Score+: minimum "clear" score to keep a pixel

# Sentinel-2 Level-1C (top of atmosphere), not Level-2A: in Earth Engine, L2A is not
# global before 2019, while L1C starts in June 2015. Dynamic World (our labels) is also
# computed from L1C, so inputs and labels come from the same images for all 10+ years.
S2_COLLECTION = "COPERNICUS/S2_HARMONIZED"
S2_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]   # blue, green, red, NIR, SWIR-1, SWIR-2
S2_SCALE = 10000                   # stored as reflectance x 10000 (uint16)
RGB_MAX = 3000                     # reflectance x 10000 mapped to 255 for display

# Sentinel-1 radar (VV, VH in dB): sees buildings through clouds (strong double-bounce echo).
USE_S1 = True
S1_BANDS = ["VV", "VH"]            # stored as dB x 100 (int16); -32768 = no radar image
S1_MISSING = -32768

# Model inputs: raw bands + spectral indices computed on the fly (features.py).
#   NDVI  = (B8 - B4) / (B8 + B4)     vegetation
#   NDBI  = (B11 - B8) / (B11 + B8)   built-up / bare soil
#   MNDWI = (B3 - B11) / (B3 + B11)   water
FEATURES = ["B2", "B3", "B4", "B8", "B11", "B12", "NDVI", "NDBI", "MNDWI", "VV", "VH"]

# Dynamic World classes (label band), used for labels, EDA and impact analysis.
DW_CLASSES = ["water", "trees", "grass", "flooded_vegetation", "crops",
              "shrub_and_scrub", "built", "bare", "snow_and_ice"]
DW_BUILT_CLASS = 6

# --- Datasets ----------------------------------------------------------------
# A dataset = regions (grid of 2.56 km tiles around a centre) x years.
#   split "blocks": tiles are grouped in blocks of SPLIT_BLOCK x SPLIT_BLOCK tiles and the
#                   blocks are shared out train/val/test (spatial split inside one area,
#                   so neighbouring tiles never end up on both sides).
#   split "train"/"val"/"test": the whole region goes to that split (split by city).
SPLIT_BLOCK = 2
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
DATASETS = {
    # Study area: Berrechid and its rural belt, every year 2016-2026.
    "berrechid": {
        "years": list(range(2016, 2027)),
        "regions": {
            "berrechid": {"center": (33.2655, -7.5875), "radius_km": 10, "split": "blocks"},
        },
    },
    # Optional, for a model that generalises to other Moroccan cities.
    "morocco": {
        "years": [2017, 2020, 2023, 2026],
        "regions": {
            "marrakech":  {"center": (31.6295, -7.9811), "radius_km": 12, "split": "train"},
            "fes":        {"center": (34.0331, -5.0003), "radius_km": 12, "split": "train"},
            "agadir":     {"center": (30.4278, -9.5981), "radius_km": 12, "split": "train"},
            "tanger":     {"center": (35.7595, -5.8340), "radius_km": 12, "split": "train"},
            "rabat_sale": {"center": (34.0209, -6.8416), "radius_km": 12, "split": "val"},
            "casablanca": {"center": (33.5731, -7.5898), "radius_km": 12, "split": "test"},
        },
    },
}
GRID_STEP_KM = 2.56                # one tile width, so tiles do not overlap
DATA_ROOT = "data"                 # data/<dataset>/tiles/<region>/<tile>_<year>.npz, data/<dataset>/manifest.csv

# Study cities shown in the app
STUDY_SITES = {
    "Berrechid": (33.2655, -7.5875),
    "Casablanca": (33.5731, -7.5898),
}

# --- Training (GPU only) -----------------------------------------------------
# Target GPU: NVIDIA L40S (48 GB, Ada). The whole dataset (~1 GB as float16) is loaded
# into GPU memory, augmentation runs on the GPU, mixed precision uses bfloat16.
SEED = 42
MODEL_BASE = 16                    # channels of the first U-Net level: 16 -> ~0.85 M parameters (lightweight)
MODEL_DROPOUT = 0.1
BATCH_SIZE = 32
EPOCHS = 80
REPEATS = 8                        # each training tile is seen REPEATS times per epoch (random augmentations)
LEARNING_RATE = 2e-3               # peak of the one-cycle schedule
WEIGHT_DECAY = 1e-4
PATIENCE = 20                      # early stopping: epochs without a better validation IoU
THRESHOLD = 0.5                    # default; train.py tunes it on the validation set
CHECKPOINT = "models/urban_lite.pt"   # weights + bands + normalisation + threshold (read by the app)
HISTORY = "models/training_history.json"

# --- Analysis in the app -------------------------------------------------------
AREA_KM_DEFAULT = 8.0              # side of the analysed square
AREA_KM_MAX = 20.0
CHUNK_PX = 1024                    # Earth Engine download block (1024 px = 10.24 km)
FORECAST_HORIZONS = (5, 10)        # years after the last observed year
RUNOFF_COEFF = {"built": 0.85, "other": 0.25}   # rational-method coefficients (indicative values)
DESIGN_STORM_MM = 30               # rain event used for the runoff indicator
