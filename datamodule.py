import json
import pandas as pd
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from dataset import EEGDataset


class EEGDataModule(pl.LightningDataModule):
    def __init__(self, config, split_path=None):
        super().__init__()
        self.config = config
        self.split_path = split_path
        self.scaler = StandardScaler()
        self.input_dim = None

    def __load_dataset(self, df):
        labels = (
            (df[self.config.data.target_col] == self.config.data.positive_label)
            .astype(int)
            .values
        )
        groups = df[self.config.data.id_col].values
        features = df.drop(
            columns=[self.config.data.target_col, self.config.data.id_col]
        ).values
        return labels, groups, features

    def __split_by_group(self, features, labels, groups):
        train_holdout_split = GroupShuffleSplit(
            n_splits=1, test_size=self.config.data.val_size + self.config.data.test_size
        )
        train_idx, holdout_idx = next(
            train_holdout_split.split(features, labels, groups)
        )

        relative_test = self.config.data.test_size / (
            self.config.data.val_size + self.config.data.test_size
        )
        val_test_split = GroupShuffleSplit(n_splits=1, test_size=relative_test)
        val_idx, test_idx = next(
            val_test_split.split(
                features[holdout_idx], labels[holdout_idx], groups[holdout_idx]
            )
        )
        val_idx, test_idx = holdout_idx[val_idx], holdout_idx[test_idx]
        self.splits = {
            "train": sorted(set(groups[train_idx].tolist())),
            "val": sorted(set(groups[val_idx].tolist())),
            "test": sorted(set(groups[test_idx].tolist())),
        }
        return train_idx, val_idx, test_idx

    def __load_splits(self, df):
        with open(self.split_path) as f:
            splits = json.load(f)
        train_idx = df[df[self.config.data.id_col].isin(splits["train"])].index.values
        val_idx = df[df[self.config.data.id_col].isin(splits["val"])].index.values
        test_idx = df[df[self.config.data.id_col].isin(splits["test"])].index.values
        return train_idx, val_idx, test_idx

    def setup(self, stage=None):
        df = pd.read_csv(self.config.paths.csv_path)
        labels, groups, features = self.__load_dataset(df)
        self.input_dim = features.shape[1]
        if self.split_path:
            train_idx, val_idx, test_idx = self.__load_splits(df)
        else:
            train_idx, val_idx, test_idx = self.__split_by_group(
                features, labels, groups
            )
        features[train_idx] = self.scaler.fit_transform(features[train_idx])
        features[val_idx] = self.scaler.transform(features[val_idx])
        features[test_idx] = self.scaler.transform(features[test_idx])
        self.train_ds = EEGDataset(
            features[train_idx],
            labels[train_idx],
            groups[train_idx],
            window_size=self.config.data.window_size,
            stride=self.config.data.stride,
        )
        self.val_ds = EEGDataset(
            features[val_idx],
            labels[val_idx],
            groups[val_idx],
            window_size=self.config.data.window_size,
            stride=self.config.data.stride,
        )
        self.test_ds = EEGDataset(
            features[test_idx],
            labels[test_idx],
            groups[test_idx],
            window_size=self.config.data.window_size,
            stride=self.config.data.stride,
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.config.data.batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.config.data.batch_size,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_ds,
            batch_size=self.config.data.batch_size,
            num_workers=self.config.data.num_workers,
            pin_memory=True,
        )
