import os
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import joblib

from .models import ModulationCNN, extract_features
from .loss import SNRAwareCrossEntropyLoss
from .dataset import RadioMLDataset


def evaluate_model(model, loader, device):
    """
    Computes validation accuracy and Macro-F1 score.
    """
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for signals, targets, _ in loader:
            signals = signals.to(device)
            logits = model(signals)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy())

    accuracy = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    return accuracy, macro_f1


def train_cnn(train_loader, val_loader, num_classes=11, epochs=50, lr=1e-3,
              weight_decay=1e-4, patience=10, weighted=False, alpha=1.0,
              device=None, output_path=None, classes=None):
    """
    Trains a ModulationCNN model with optional SNR-Aware Loss Weighting.
    Tracks validation Macro-F1 with early stopping.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ModulationCNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    if weighted:
        criterion = SNRAwareCrossEntropyLoss(alpha=alpha)
    else:
        criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_state = None
    patience_counter = 0

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_f1": []
    }

    print(f"\nInitiating Training: {'SNR-Aware CNN' if weighted else 'Ordinary CNN'}")
    print(f"Device: {device} | Epochs: {epochs} | Batch Size: {train_loader.batch_size}")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        train_preds, train_targets = [], []

        for signals, targets, snrs in train_loader:
            signals = signals.to(device)
            targets = targets.to(device)
            snrs = snrs.to(device)

            optimizer.zero_grad()
            logits = model(signals)

            if weighted:
                loss = criterion(logits, targets, snrs)
            else:
                loss = criterion(logits, targets)

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(targets)
            preds = logits.argmax(dim=1).cpu().numpy()
            train_preds.extend(preds)
            train_targets.extend(targets.cpu().numpy())

        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = accuracy_score(train_targets, train_preds)
        val_acc, val_f1 = evaluate_model(model, val_loader, device)

        history["train_loss"].append(epoch_loss)
        history["train_acc"].append(epoch_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(f"Epoch [{epoch+1:02d}/{epochs}] Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping activated after {epoch+1} epochs.")
            break

    model.load_state_dict(best_state)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        torch.save({
            "model_state_dict": best_state,
            "classes": classes,
            "best_validation_macro_f1": best_f1,
            "weighted": weighted
        }, output_path)
        print(f"Model saved to {output_path}")

    return model, history


def train_svm(X_train, y_train, output_path=None):
    """
    Extracts statistical domain features and fits a StandardScaler + RBF SVM pipeline.
    """
    print("\nExtracting features for SVM training...")
    start_t = time.time()
    features = extract_features(X_train)
    print(f"Extracted {features.shape[1]} features for {features.shape[0]} samples in {time.time()-start_t:.2f}s")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42))
    ])

    print("Fitting SVM model...")
    pipeline.fit(features, y_train)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        joblib.dump(pipeline, output_path)
        print(f"SVM baseline saved to {output_path}")

    return pipeline
