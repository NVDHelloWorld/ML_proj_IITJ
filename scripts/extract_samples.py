#!/usr/bin/env python3
"""
Sample Extractor Script.
Extracts individual I/Q signal test samples from RadioML dataset for quick UI testing.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_radioml_dataset, split_dataset


def extract_samples(dataset_path, output_dir, seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    X, y, snr, classes, _ = load_radioml_dataset(str(dataset_path))
    *_, X_test, _, _, y_test, _, snr_test, _, _, _ = split_dataset(X, y, snr, seed=seed)

    target_snrs = [-10, 0, 8, 18]
    for target_snr in target_snrs:
        indices = np.where(snr_test == target_snr)[0]
        if len(indices) == 0:
            continue
        idx = indices[0]
        signal = X_test[idx]
        mod_name = classes[y_test[idx]]

        sig_name = f"test_signal_{target_snr}db.npy" if target_snr != 0 else "test_signal.npy"
        meta_name = f"test_signal_{target_snr}db_metadata.json" if target_snr != 0 else "test_signal_metadata.json"

        np.save(output_dir / sig_name, signal)
        with open(output_dir / meta_name, "w") as f:
            json.dump({
                "true_modulation": mod_name,
                "snr_db": int(target_snr),
                "test_index": int(idx)
            }, f, indent=4)

        print(f"Extracted {mod_name} @ {target_snr} dB -> {sig_name}")


if __name__ == "__main__":
    ds_path = PROJECT_ROOT / "RML2016.10a_dict_optimized.pkl"
    out_dir = PROJECT_ROOT / "sample_signals"
    if ds_path.exists():
        extract_samples(ds_path, out_dir)
    else:
        print(f"Dataset not found at {ds_path}. Skipping extraction.")
