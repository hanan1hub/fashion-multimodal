from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"
FEATURES_DIR = ROOT / "features"
MODEL_CACHE_DIR = RAW_DIR / "models"
FIGURES_DIR = ROOT / "results" / "figures"
TABLES_DIR = ROOT / "results" / "tables"
MODELS_DIR = ROOT / "results" / "models"
PREDICTIONS_DIR = ROOT / "results" / "predictions"

DATASET_NAME = "ashraq/fashion-product-images-small"
DATASET_URL = f"https://huggingface.co/datasets/{DATASET_NAME}"
DATASET_REVISION = "3859c76db2f6f3d3b9a3863345e3ccdbff75879d"
SEED = 42
SUBSET_SIZE = 10_000
SPLIT_RATIOS = (0.70, 0.15, 0.15)
TARGET = "usage"
USAGE_CLASSES = ("Casual", "Sports", "Ethnic", "Formal")
TEXT_COLUMN = "productDisplayName"
TABULAR_COLUMNS = ("gender", "baseColour", "season", "year")
EXCLUDED_COLUMNS = ("articleType", "subCategory", "masterCategory")
