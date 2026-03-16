import torch
import torch.nn as nn
import pytorch_lightning as pl
from torchmetrics import Accuracy
from torchmetrics.classification import BinaryConfusionMatrix


class ADHDClassifier(pl.LightningModule):
    def __init__(self, n_channels=19, lr=1e-3, weight_decay=1e-4):
        super().__init__()
        self.save_hyperparameters()

        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Linear(32, 1)
        self.criterion = nn.BCEWithLogitsLoss()
        self.train_accuracy = Accuracy(task="binary")
        self.val_accuracy = Accuracy(task="binary")
        self.test_accuracy = Accuracy(task="binary")
        self.test_confusion_matrix = BinaryConfusionMatrix()

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.features(x).squeeze(-1)
        return self.classifier(x).squeeze(-1)

    def __shared_step(self, batch):
        features, labels = batch
        logits = self(features)
        loss = self.criterion(logits, labels)
        preds = torch.sigmoid(logits)
        return loss, preds, labels

    def training_step(self, batch, batch_idx):
        loss, preds, labels = self.__shared_step(batch)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, preds, labels = self.__shared_step(batch)
        self.val_accuracy(preds, labels.int())
        self.log_dict(
            {
                "val/loss": loss,
            },
            on_epoch=True,
            prog_bar=True,
        )

    def test_step(self, batch, batch_idx):
        loss, preds, labels = self.__shared_step(batch)
        self.test_accuracy(preds, labels.int())
        self.test_confusion_matrix.update(preds, labels.int())
        self.log_dict(
            {
                "test/acc": self.test_accuracy,
            },
            on_epoch=True,
        )

    def on_test_epoch_end(self):
        cm = self.test_confusion_matrix.compute()
        tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        control_accuracy = tn / (tn + fp)
        adhd_accuracy = tp / (tp + fn)
        print(
            f"\nControl (0) accuracy: {control_accuracy:.4f}  ({tn:.0f}/{tn + fp:.0f})"
        )
        print(f"ADHD    (1) accuracy: {adhd_accuracy:.4f}  ({tp:.0f}/{tp + fn:.0f})")
        self.test_confusion_matrix.reset()

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"},
        }
