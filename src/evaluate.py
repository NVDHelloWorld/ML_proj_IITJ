import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from .models import extract_features


def predict_cnn_batched(model, X_data, batch_size=512, device=None):
    """
    Batched inference for PyTorch CNN model.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions = []
    for start in range(0, len(X_data), batch_size):
        end = min(start + batch_size, len(X_data))
        batch = torch.from_numpy(X_data[start:end]).float().to(device)
        with torch.no_grad():
            output = model(batch)
            batch_preds = output.argmax(dim=1).cpu().numpy()
        predictions.extend(batch_preds)
    return np.asarray(predictions, dtype=int)


def predict_svm_batched(svm_model, X_data, batch_size=512):
    """
    Batched feature extraction and inference for scikit-learn SVM.
    """
    predictions = []
    for start in range(0, len(X_data), batch_size):
        end = min(start + batch_size, len(X_data))
        batch = X_data[start:end]
        features = extract_features(batch)
        preds = svm_model.predict(features)
        predictions.extend(preds)
    return np.asarray(predictions, dtype=int)


def calculate_overall_metrics(y_true, y_pred, model_name):
    """
    Computes overall Accuracy, Macro Precision, Macro Recall, and Macro F1.
    """
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "Model": model_name,
        "Accuracy": float(acc),
        "Macro Precision": float(prec),
        "Macro Recall": float(rec),
        "Macro F1": float(f1)
    }


def calculate_per_snr_metrics(y_true, y_pred, snr_array, model_name):
    """
    Computes Accuracy and Macro-F1 for each unique SNR level.
    """
    unique_snrs = np.sort(np.unique(snr_array))
    records = []
    for snr_val in unique_snrs:
        mask = (snr_array == snr_val)
        sub_true = y_true[mask]
        sub_pred = y_pred[mask]
        acc = accuracy_score(sub_true, sub_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            sub_true, sub_pred, average="macro", zero_division=0
        )
        records.append({
            "Model": model_name,
            "SNR": int(snr_val),
            "Accuracy": float(acc),
            "Macro_F1": float(f1),
            "Samples": int(len(sub_true))
        })
    return pd.DataFrame(records)


def calculate_snr_group_metrics(y_true, y_pred, snr_array, model_name):
    """
    Groups SNR levels into Low (-20 to -10 dB), Medium (-8 to 2 dB), and High (4 to 18 dB).
    """
    groups = {
        "Low": snr_array <= -10,
        "Medium": (snr_array >= -8) & (snr_array <= 2),
        "High": snr_array >= 4
    }
    records = []
    for group_name, mask in groups.items():
        sub_true = y_true[mask]
        sub_pred = y_pred[mask]
        acc = accuracy_score(sub_true, sub_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            sub_true, sub_pred, average="macro", zero_division=0
        )
        records.append({
            "Model": model_name,
            "SNR Group": group_name,
            "Accuracy": float(acc),
            "Macro-F1": float(f1),
            "Samples": int(len(sub_true))
        })
    return pd.DataFrame(records)
