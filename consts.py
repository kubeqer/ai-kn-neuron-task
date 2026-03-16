from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

DATASET_DIR = ROOT_DIR / "dataset"
CSV_PATH = DATASET_DIR / "adhdata.csv"

TENSORBOARD_LOGS_DIR = ROOT_DIR / "tb_logs"

CHECKPOINT_DIR = ROOT_DIR / "checkpoint"
