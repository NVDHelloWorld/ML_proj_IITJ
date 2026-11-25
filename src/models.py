import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ModulationCNN(nn.Module):
    """
    1D Convolutional Neural Network backbone for RadioML modulation classification.
    Processes dual-channel I/Q time-series signals of shape (B, 2, 128).
    """

    def __init__(self, num_classes=11):
        super(ModulationCNN, self).__init__()

        # Conv Block 1: receptive field 7, captures initial low-level temporal features
        self.conv1 = nn.Conv1d(2, 64, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(64)

        # Conv Block 2: receptive field 5
        self.conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)  # Downsamples 128 -> 64

        # Conv Block 3: channel expansion to 128
        self.conv3 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)  # Downsamples 64 -> 32

        # Conv Block 4: high-level modulation representation
        self.conv4 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(256)

        # Global average pooling yields translation-invariant representation
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Dense classification head
        self.fc1 = nn.Linear(256, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool2(x)

        x = F.relu(self.bn4(self.conv4(x)))

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def calculate_statistics(x):
    """
    Computes 9 summary statistics along the time dimension for a 2D matrix (B, N):
    mean, std, skewness, kurtosis, min, max, 25th percentile, median, 75th percentile.
    """
    mean = np.mean(x, axis=1)
    std = np.std(x, axis=1) + 1e-8
    centered = x - mean[:, None]

    skewness = np.mean(centered ** 3, axis=1) / (std ** 3)
    kurtosis = np.mean(centered ** 4, axis=1) / (std ** 4) - 3.0

    minimum = np.min(x, axis=1)
    maximum = np.max(x, axis=1)
    q25 = np.percentile(x, 25, axis=1)
    median = np.percentile(x, 50, axis=1)
    q75 = np.percentile(x, 75, axis=1)

    return np.stack([mean, std, skewness, kurtosis, minimum, maximum, q25, median, q75], axis=1)


def extract_features(X):
    """
    Extracts handcrafted expert domain features for SVM baseline:
    - Summary statistics on In-Phase channel (I) [9 features]
    - Summary statistics on Quadrature channel (Q) [9 features]
    - Summary statistics on instantaneous Amplitude (sqrt(I^2 + Q^2)) [9 features]
    - Summary statistics on instantaneous Phase Difference [9 features]
    - Normalized log-magnitude FFT spectrum (first 64 positive frequencies) [64 features]
    - Complex Autocorrelation magnitudes across 8 temporal lags [8 features]
    Total feature dimensionality = 9 + 9 + 9 + 9 + 64 + 8 = 108 features.
    """
    I = X[:, 0, :]
    Q = X[:, 1, :]

    amplitude = np.sqrt(I ** 2 + Q ** 2 + 1e-12)
    phase = np.arctan2(Q, I)
    phase_difference = np.angle(np.exp(1j * np.diff(phase, axis=1)))

    complex_signal = I + 1j * Q

    # Fast Fourier Transform spectrum
    spectrum = np.abs(np.fft.fft(complex_signal, axis=1))
    spectrum = np.log1p(spectrum[:, :64])
    spectrum = spectrum / (np.linalg.norm(spectrum, axis=1, keepdims=True) + 1e-8)

    # Autocorrelation across lags 1 through 8
    autocorrelation = []
    for lag in range(1, 9):
        corr = np.mean(
            complex_signal[:, :-lag] * np.conj(complex_signal[:, lag:]),
            axis=1
        )
        autocorrelation.append(np.abs(corr))
    autocorrelation = np.stack(autocorrelation, axis=1)

    features = np.concatenate([
        calculate_statistics(I),
        calculate_statistics(Q),
        calculate_statistics(amplitude),
        calculate_statistics(phase_difference),
        spectrum,
        autocorrelation
    ], axis=1)

    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
