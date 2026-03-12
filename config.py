from dataclasses import dataclass, field
from pathlib import Path
from consts import CSV_PATH, TENSORBOARD_LOGS_DIR


@dataclass
class PathConfig:
    csv_path: Path = CSV_PATH
    log_dir: Path = TENSORBOARD_LOGS_DIR


@dataclass
class DataConfig:
    target_col: str = "Class"
    id_col: str = "ID"
    positive_label: str = "ADHD"
    val_size: float = 0.2
    test_size: float = 0.2
    batch_size: int = 64
    num_workers: int = 4
    window_size: int = 256
    stride: int = 256


@dataclass
class TrainerConfig:
    epochs: int = 100
    patience: int = 10
    monitor: str = "val/loss"
    monitor_mode: str = "min"


@dataclass
class Config:
    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
