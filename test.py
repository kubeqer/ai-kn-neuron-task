from pytorch_lightning import Trainer
from config import Config
from consts import CHECKPOINT_DIR
from datamodule import EEGDataModule
from model import ADHDClassifier

CKPT_PATH = CHECKPOINT_DIR / "epoch=6-step=567.ckpt"
SPLIT_PATH = CHECKPOINT_DIR / "splits.json"
config = Config()
data_module = EEGDataModule(config, split_path=SPLIT_PATH)
model = ADHDClassifier.load_from_checkpoint(CKPT_PATH)

trainer = Trainer(
    accelerator="auto",
    logger=False,
)
trainer.test(model, data_module, verbose=True)
