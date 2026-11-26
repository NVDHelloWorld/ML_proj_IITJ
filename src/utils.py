import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_accuracy_vs_snr(per_snr_df, save_path=None):
    """
    Generates comparative Accuracy vs. SNR curves.
    """
    plt.figure(figsize=(10, 6))
    for model_name, group in per_snr_df.groupby("Model"):
        plt.plot(group["SNR"], group["Accuracy"] * 100.0, marker="o", label=model_name, linewidth=2)

    plt.xlabel("Signal-to-Noise Ratio (dB)", fontsize=12)
    plt.ylabel("Classification Accuracy (%)", fontsize=12)
    plt.title("Modulation Classification Accuracy vs. Channel SNR", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, classes, model_name, save_path=None):
    """
    Renders normalized confusion matrix heatmap.
    """
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(9, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True
    )
    plt.xlabel("Predicted Modulation Class", fontsize=11)
    plt.ylabel("True Modulation Class", fontsize=11)
    plt.title(f"{model_name} Normalized Confusion Matrix", fontsize=13)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()


def plot_training_history(history, model_name, save_dir=None):
    """
    Plots training loss and validation accuracy/Macro-F1 curves over epochs.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, history["train_loss"], label="Training Loss", color="crimson", linewidth=2)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Cross-Entropy Loss", fontsize=11)
    plt.title(f"{model_name} Training Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/{model_name.lower().replace(' ', '_')}_loss.png", dpi=300)
    plt.close()

    # Accuracy / F1 curve
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Accuracy (%)", color="navy", linestyle="--")
    plt.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Accuracy (%)", color="royalblue", linewidth=2)
    plt.plot(epochs, [f * 100 for f in history["val_f1"]], label="Val Macro-F1 (×100)", color="darkgreen", linewidth=2)
    plt.xlabel("Epoch", fontsize=11)
    plt.ylabel("Score (%)", fontsize=11)
    plt.title(f"{model_name} Validation Trajectory", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    if save_dir:
        plt.savefig(f"{save_dir}/{model_name.lower().replace(' ', '_')}_accuracy.png", dpi=300)
    plt.close()
