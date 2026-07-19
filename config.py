"""Central configuration: paths, model settings and experiment parameters."""
from pathlib import Path

# --- Paths ------------------------------------------------------------------
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
CLAY_DIR = ROOT / "clay-model"
CLAY_CKPT = ROOT / "clay-v1.5.ckpt"
CLAY_METADATA = CLAY_DIR / "configs" / "metadata.yaml"
EMBEDDINGS_NPZ = ROOT / "eurosat_clay_embeddings.npz"
PLOT_OUT = ROOT / "viz" / "fewshot_curve.png"

# --- Clay backbone ----------------------------------------------------------
CLAY_MODEL_SIZE = "large"                       # -> 1024-d embeddings

# EuroSAT RGB maps to Sentinel-2 bands B04 (red), B03 (green), B02 (blue).
# Wavelengths in micrometres, in [R, G, B] order.
WAVES_RGB = [0.665, 0.560, 0.493]
GSD = 10.0                                      # Sentinel-2 ground sample distance (m/pixel)

# Per-band normalization, in [R, G, B] order.
#
# EuroSAT (torchvision) ships RGB uint8 JPEGs with values in [0, 255], not
# Sentinel-2 reflectance. Normalizing with the reflectance statistics from Clay's
# metadata.yaml (means ~1500) collapses the input near a constant and degrades the
# embeddings. Instead we standardize with EuroSAT's own pixel statistics, so the
# encoder receives roughly zero-mean, unit-variance input as it expects.
MEAN_RGB = [87.2, 96.8, 103.7]
STD_RGB = [51.0, 34.5, 29.3]

# Nominal metadata for EuroSAT (no per-image lat/lon or acquisition date available).
NOMINAL_LAT = 48.0
NOMINAL_LON = 10.0
NOMINAL_YEAR, NOMINAL_MONTH, NOMINAL_DAY, NOMINAL_HOUR = 2020, 7, 1, 10

# --- Few-shot experiment ----------------------------------------------------
# Embedding extraction on CPU runs at a few images/second, so we work with a
# balanced subset (N per class). Set to None to use the full dataset.
SUBSET_PER_CLASS = 300                          # 300 * 10 = 3000 images
LABEL_BUDGETS = [10, 50, 200]                   # total number of labeled images
N_SEEDS = 5                                     # repeats for mean +/- std
TEST_SIZE = 0.2                                 # fraction held out for testing
RANDOM_STATE = 0
