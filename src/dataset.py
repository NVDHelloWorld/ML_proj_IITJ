import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split


class RadioMLDataset(Dataset):
    """
    PyTorch Dataset wrapper for RadioML I/Q signals, class labels, and SNR values.
    """

    def __init__(self, X, y, snr):
        self.X = torch.from_numpy(np.asarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.snr = torch.from_numpy(np.asarray(snr, dtype=np.float32))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.X[index], self.y[index], self.snr[index]


def load_radioml_dataset(path):
    """
    Loads and parses the RadioML 2016.10A pickle dictionary.
    Returns:
        X: (220000, 2, 128) float32 array
        y: (220000,) int64 array of class indices
        snr: (220000,) int64 array of SNR in dB
        classes: sorted list of 11 modulation scheme strings
        class_mapping: dict mapping modulation name -> integer index
    """
    print(f"Loading RadioML dataset from {path}...")
    with open(path, "rb") as f:
        data = pickle.load(f, encoding="latin1")

    X_list, modulation_list, snr_list = [], [], []

    for key, values in data.items():
        modulation, snr_val = key
        if isinstance(modulation, bytes):
            modulation = modulation.decode("utf-8")

        values = np.asarray(values, dtype=np.float32)
        X_list.append(values)
        modulation_list.extend([str(modulation)] * len(values))
        snr_list.extend([int(snr_val)] * len(values))

    X = np.concatenate(X_list, axis=0)
    modulation_list = np.asarray(modulation_list)
    snr = np.asarray(snr_list, dtype=np.int64)

    classes = sorted(np.unique(modulation_list))
    class_mapping = {name: idx for idx, name in enumerate(classes)}
    y = np.array([class_mapping[name] for name in modulation_list], dtype=np.int64)

    return X, y, snr, classes, class_mapping


def split_dataset(X, y, snr, seed=42, train_size=0.70, val_size=0.15, test_size=0.15):
    """
    Performs joint-stratified splitting across both modulation class AND SNR level.
    Ensures identical distribution of (class, SNR) combinations across train, val, and test partitions.
    """
    indices = np.arange(len(X))
    unique_snr = np.sort(np.unique(snr))
    snr_mapping = {val: idx for idx, val in enumerate(unique_snr)}
    snr_ids = np.array([snr_mapping[val] for val in snr])

    joint_strata = y * len(unique_snr) + snr_ids

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=(val_size + test_size),
        random_state=seed,
        stratify=joint_strata
    )

    relative_test_ratio = test_size / (val_size + test_size)
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=joint_strata[temp_idx]
    )

    X_train, X_val, X_test = np.ascontiguousarray(X[train_idx]), np.ascontiguousarray(X[val_idx]), np.ascontiguousarray(X[test_idx])
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    snr_train, snr_val, snr_test = snr[train_idx], snr[val_idx], snr[test_idx]

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        snr_train, snr_val, snr_test,
        train_idx, val_idx, test_idx
    )
