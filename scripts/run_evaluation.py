#!/usr/bin/env python3
"""
Full Test Set Evaluation Script.
Evaluates SVM, Ordinary CNN, and SNR-Aware CNN on 33,000 test samples.
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import load_radioml_dataset, split_dataset
from src.models import ModulationCNN
from src.evaluate import (
    predict_cnn_batched,
    predict_svm_batched,
    calculate_overall_metrics,
    calculate_per_snr_metrics,
    calculate_snr_group_metrics
)
from src.utils import plot_accuracy_vs_snr, plot_confusion_matrix


def main():
    dataset_path = PROJECT_ROOT / "RML2016.10a_dict_optimized.pkl"
    if not dataset_path.exists():
        print(f"[ERROR] Dataset file not found at {dataset_path}")
        print("Please download RML2016.10a_dict_optimized.pkl or see README.md for instructions.")
        sys.exit(1)

    X, y, snr, classes, class_mapping = load_radioml_dataset(str(dataset_path))
    (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        snr_train, snr_val, snr_test,
        _, _, _
    ) = split_dataset(X, y, snr, seed=42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    # 1. Load models
    print("\nLoading models from checkpoints...")
    svm_model = joblib.load(checkpoints_dir / "svm_baseline.pkl")

    def load_cnn(filename):
        ckpt = torch.load(checkpoints_dir / filename, map_location=device, weights_only=False)
        m = ModulationCNN(num_classes=len(classes)).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        m.eval()
        return m

    ordinary_cnn = load_cnn("ordinary_cnn.pth")
    snr_aware_cnn = load_cnn("snr_aware_cnn.pth")

    # 2. Run batched inference on test set (33,000 samples)
    print("\nRunning SVM test evaluation...")
    svm_preds = predict_svm_batched(svm_model, X_test)

    print("Running Ordinary CNN test evaluation...")
    ord_preds = predict_cnn_batched(ordinary_cnn, X_test, device=device)

    print("Running SNR-Aware CNN test evaluation...")
    snr_preds = predict_cnn_batched(snr_aware_cnn, X_test, device=device)

    models_preds = {
        "SVM": svm_preds,
        "Ordinary CNN": ord_preds,
        "SNR-Aware CNN": snr_preds
    }

    # 3. Overall metrics
    overall_list = []
    per_snr_list = []
    group_list = []

    print("\n" + "=" * 65)
    print("FULL TEST BENCHMARK RESULTS (N = 33,000)")
    print("=" * 65)

    for name, preds in models_preds.items():
        m_overall = calculate_overall_metrics(y_test, preds, name)
        overall_list.append(m_overall)
        print(f"{name:<15} Accuracy: {m_overall['Accuracy']*100:.2f}% | Precision: {m_overall['Macro Precision']*100:.2f}% | Macro-F1: {m_overall['Macro F1']:.4f}")

        df_snr = calculate_per_snr_metrics(y_test, preds, snr_test, name)
        per_snr_list.append(df_snr)

        df_grp = calculate_snr_group_metrics(y_test, preds, snr_test, name)
        group_list.append(df_grp)

        # Plot confusion matrix
        plot_confusion_matrix(
            y_test, preds, classes, name,
            save_path=str(results_dir / f"{name.replace(' ', '_')}_confusion_matrix.png")
        )

    # Save CSVs
    pd.DataFrame(overall_list).to_csv(results_dir / "overall_model_comparison.csv", index=False)
    all_per_snr = pd.concat(per_snr_list, ignore_index=True)
    all_per_snr.to_csv(results_dir / "per_snr_results.csv", index=False)
    all_group = pd.concat(group_list, ignore_index=True)
    all_group.to_csv(results_dir / "snr_group_results.csv", index=False)

    # Plot Accuracy vs SNR
    plot_accuracy_vs_snr(all_per_snr, save_path=str(results_dir / "accuracy_vs_snr.png"))

    print("\nAll evaluation artifacts regenerated successfully in results/")


if __name__ == "__main__":
    main()
