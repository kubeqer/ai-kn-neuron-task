import json
from pathlib import Path

from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
)
from pytorch_lightning.loggers import TensorBoardLogger
from config import Config
from datamodule import EEGDataModule
from model import ADHDClassifier


config = Config()

data_module = EEGDataModule(config)
model = ADHDClassifier()

trainer = Trainer(
    max_epochs=config.trainer.epochs,
    accelerator="auto",
    logger=TensorBoardLogger(config.paths.log_dir),
    callbacks=[
        EarlyStopping(
            monitor=config.trainer.monitor,
            patience=config.trainer.patience,
            mode=config.trainer.monitor_mode,
        ),
        ModelCheckpoint(
            monitor=config.trainer.monitor,
            mode=config.trainer.monitor_mode,
            save_top_k=1,
        ),
    ],
)

trainer.fit(model, data_module)
trainer.test(model, data_module, ckpt_path="best")

split_path = Path(trainer.logger.log_dir) / "splits.json"
with open(split_path, "w") as f:
    json.dump(data_module.splits, f, indent=2)
