from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TABLE_DIR = ROOT / "output" / "tables"
FIGURE_DIR = ROOT / "output" / "figures"
MODEL_DIR = ROOT / "models"

DATASET_PATH = PROCESSED_DIR / "dataset.csv"
BEST_PARAMS_PATH = TABLE_DIR / "best_params.json"
MODEL_PATH = MODEL_DIR / "lightgbm.txt"

# 期間で区切る（時系列なので、ランダムに混ぜると未来の情報が学習に入ってしまう）
TRAIN_END = "2025-05-31 23:00"
VALID_START, VALID_END = "2025-06-01 00:00", "2025-11-30 23:00"
TEST_START, TEST_END = "2025-12-01 00:00", "2026-11-30 23:00"

SEED = 42
