import torch
import torch.nn as nn
import torch.nn.functional as F


def calculate_snr_weights(snr_values, alpha=1.0, min_snr=-20.0, max_snr=18.0):
    """
    Computes cost-sensitive weights for signal samples inversely proportional to SNR.
    w(gamma) = 1.0 + alpha * ( (max_snr - gamma) / (max_snr - min_snr) )

    For gamma = -20 dB (worst channel noise): w = 1.0 + 1.0 * (38 / 38) = 2.0
    For gamma = 18 dB (cleanest signal):      w = 1.0 + 1.0 * (0 / 38) = 1.0
    This forces gradient updates to penalize misclassifications in high-noise regimes.
    """
    snr_float = snr_values.float()
    weights = 1.0 + alpha * ((max_snr - snr_float) / (max_snr - min_snr))
    return weights


class SNRAwareCrossEntropyLoss(nn.Module):
    """
    Custom Cross-Entropy loss incorporating per-sample SNR importance weighting.
    """

    def __init__(self, alpha=1.0, min_snr=-20.0, max_snr=18.0, reduction='mean'):
        super(SNRAwareCrossEntropyLoss, self).__init__()
        self.alpha = alpha
        self.min_snr = min_snr
        self.max_snr = max_snr
        self.reduction = reduction

    def forward(self, logits, targets, snr_values):
        # Base per-sample cross entropy
        ce_loss = F.cross_entropy(logits, targets, reduction='none')

        # Compute sample weights
        weights = calculate_snr_weights(
            snr_values,
            alpha=self.alpha,
            min_snr=self.min_snr,
            max_snr=self.max_snr
        ).to(logits.device)

        weighted_loss = ce_loss * weights

        if self.reduction == 'mean':
            return weighted_loss.mean()
        elif self.reduction == 'sum':
            return weighted_loss.sum()
        else:
            return weighted_loss
