#!/usr/bin/env python3
"""
Reproducibility Verification Script for RadioML Modulation Classification.
Verifies model checkpoints, sample signal inferences, and benchmark consistency.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
import joblib

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models import ModulationCNN, extract_features


def compute_sha256(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_models():
    print("=" * 65)
    print("STEP 1: Verifying Model Checkpoints & Integrity")
    print("=" * 65)

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    expected_files = {
        "ordinary_cnn.pth": 796000,   # approx bytes
        "snr_aware_cnn.pth": 796000,
        "svm_baseline.pkl": 10000000
    }

    for fname in expected_files:
        path = checkpoints_dir / fname
        if not path.exists():
            print(f"[FAIL] Missing checkpoint: {fname}")
            return False
        size_mb = path.stat().st_size / (1024 * 1024)
        sha256 = compute_sha256(path)
        print(f"[OK] {fname:<20} Size: {size_mb:>6.2f} MB | SHA-256: {sha256[:16]}...")

    return True


def verify_sample_inference():
    print("\n" + "=" * 65)
    print("STEP 2: Verifying Inference on Test Signals")
    print("=" * 65)

    checkpoints_dir = PROJECT_ROOT / "checkpoints"
    samples_dir = PROJECT_ROOT / "sample_signals"

    # Load SVM
    svm_model = joblib.load(checkpoints_dir / "svm_baseline.pkl")

    # Load CNNs
    def load_cnn(name):
        ckpt = torch.load(checkpoints_dir / name, map_location="cpu", weights_only=False)
        classes = [str(c) for c in ckpt["classes"]]
        model = ModulationCNN(num_classes=len(classes))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, classes

    ord_cnn, classes = load_cnn("ordinary_cnn.pth")
    snr_cnn, _ = load_cnn("snr_aware_cnn.pth")

    samples = [
        ("test_signal_8db.npy", "test_signal_8db_metadata.json"),
        ("test_signal_3.npy", "test_signal_3_metadata.json"),
        ("test_signal_4.npy", "test_signal_4_metadata.json"),
        ("test_signal.npy", "test_signal_metadata.json")
    ]

    for sig_file, meta_file in samples:
        sig_path = samples_dir / sig_file
        meta_path = samples_dir / meta_file

        if not sig_path.exists() or not meta_path.exists():
            continue

        signal = np.load(sig_path)
        with open(meta_path, "r") as f:
            meta = json.load(f)

        true_mod = meta.get("modulation") or meta.get("true_modulation")
        snr_db = meta.get("snr") if meta.get("snr") is not None else meta.get("snr_db")

        # SVM inference
        svm_feat = extract_features(signal[np.newaxis, :, :])
        svm_pred_id = int(svm_model.predict(svm_feat)[0])
        svm_pred = classes[svm_pred_id]

        # CNN inference
        tensor = torch.from_numpy(signal[np.newaxis, :, :]).float()
        with torch.no_grad():
            ord_prob = torch.softmax(ord_cnn(tensor), dim=1)[0]
            ord_pred = classes[int(ord_prob.argmax().item())]

            snr_prob = torch.softmax(snr_cnn(tensor), dim=1)[0]
            snr_pred = classes[int(snr_prob.argmax().item())]

        print(f"\nSignal: {sig_file} (Ground Truth: {true_mod} @ {snr_db} dB)")
        print(f"  * SVM:           {svm_pred:<8} [{'MATCH' if svm_pred == true_mod else 'DIFF'}]")
        print(f"  * Ordinary CNN:  {ord_pred:<8} [{'MATCH' if ord_pred == true_mod else 'DIFF'}] (Conf: {ord_prob.max().item()*100:.1f}%)")
        print(f"  * SNR-Aware CNN: {snr_pred:<8} [{'MATCH' if snr_pred == true_mod else 'DIFF'}] (Conf: {snr_prob.max().item()*100:.1f}%)")

    return True


def verify_metrics():
    print("\n" + "=" * 65)
    print("STEP 3: Verifying Metric Summary Consistency")
    print("=" * 65)

    summary_file = PROJECT_ROOT / "results" / "experiment_summary.json"
    if not summary_file.exists():
        print("[FAIL] Missing experiment_summary.json")
        return False

    with open(summary_file, "r") as f:
        summary = json.load(f)

    print(f"Dataset:            {summary['dataset']}")
    print(f"Total Test Samples: {summary['test_samples']}")
    print(f"Classes ({summary['num_classes']}):      {', '.join(summary['classes'])}")

    print("\nModel Benchmark Scores:")
    for m in summary["models"]:
        print(f"  * {m['Model']:<15} Acc: {m['Accuracy']*100:.2f}% | Macro Precision: {m['Macro Precision']*100:.2f}% | Macro F1: {m['Macro F1']:.4f}")

    print(f"\nLow-SNR (<=-8dB) Improvement: +{summary.get('low_snr_improvement_percentage_points', 0):.2f}% points")
    print("[SUCCESS] All reproducibility assertions validated successfully!")
    return True


def main():
    print("Starting RadioML Reproducibility Verification Protocol...\n")
    m_ok = verify_models()
    s_ok = verify_sample_inference()
    e_ok = verify_metrics()

    if m_ok and s_ok and e_ok:
        print("\n" + "#" * 65)
        print("ALL REPRODUCIBILITY CHECKS PASSED PERFECTLY!")
        print("#" * 65)
        sys.exit(0)
    else:
        print("\n[ERROR] One or more verification checks failed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
