"""Project configuration shared by data download, training and the app.

Change values here, not in the scripts. Training and the app must use the same
image settings (TILE_PX, SCALE_M, RGB_MAX, SEASON), or the model will see
different images in the app than it saw in training.
"""

# --- Google Earth Engine -------------------------------------------------
EE_PROJECT = "exp-urbain"          # Cloud project registered for non-commercial use (expires 2028-06-21)

# --- Image settings (must be identical for training and the app) -------------
TILE_PX = 256                      # tile width/height in pixels = model input size
SCALE_M = 10                       # metres per pixel (Sentinel-2 RGB)
RGB_MAX = 3000                     # Sentinel-2 reflectance mapped to 255
SEASON = (6, 9)                    # months used for the composite: June to September
CLEAR_THRESHOLD = 0.6              # Cloud Score+: minimum "clear" score to keep a pixel

# --- Training dataset ------------------------------------------------------
# City centre (lat, lon), which split the city belongs to, and optional radius (km).
# Splitting by city means the test score measures cities the model never saw.
# Study cities: Casablanca and Berrechid are kept out of training (test split),
# so the results shown for them are an honest measure of the model.
CITIES = {
    "marrakech":  {"center": (31.6295, -7.9811), "split": "train"},
    "fes":        {"center": (34.0331, -5.0003), "split": "train"},
    "agadir":     {"center": (30.4278, -9.5981), "split": "train"},
    "tanger":     {"center": (35.7595, -5.8340), "split": "train"},
    "rabat_sale": {"center": (34.0209, -6.8416), "split": "val"},
    "casablanca": {"center": (33.5731, -7.5898), "split": "test"},
    "berrechid":  {"center": (33.2655, -7.5875), "split": "test", "radius_km": 6},
}
YEARS = [2018, 2021, 2024]         # one image + mask per tile per year
GRID_RADIUS_KM = 12                # default: tiles on a grid within this distance of the centre
GRID_STEP_KM = 2.56                # one tile width, so tiles do not overlap
DATA_DIR = "data/tiles"            # one .npz file per tile and year
MANIFEST = "data/manifest.csv"

# --- Training ----------------------------------------------------------------
SEED = 42
BATCH_SIZE = 16
EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
THRESHOLD = 0.5                    # probability above which a pixel is "urban"
CHECKPOINT = "models/best.pth"     # new weights; copy to ./best.pth once validated (used by the app)
HISTORY = "models/training_history.json"
