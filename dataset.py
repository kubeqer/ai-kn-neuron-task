import torch
from torch.utils.data import Dataset
import numpy as np


class EEGDataset(Dataset):
    def __init__(self, features, labels, groups, window_size, stride):
        windows = []
        window_labels = []

        for subject_id in np.unique(groups):
            mask = groups == subject_id
            subject_signals = features[mask]
            subject_label = labels[mask][0]

            for start in range(0, len(subject_signals) - window_size + 1, stride):
                windows.append(subject_signals[start : start + window_size])
                window_labels.append(subject_label)

        self.windows = torch.tensor(np.array(windows), dtype=torch.float32)
        self.labels = torch.tensor(np.array(window_labels), dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.windows[idx], self.labels[idx]
