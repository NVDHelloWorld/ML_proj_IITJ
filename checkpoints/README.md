# Trained Model Checkpoints

This directory houses the trained model weights and estimators for the SNR-Aware Modulation Classification system on the RadioML 2016.10A benchmark dataset.

## Checkpoint Registry

| Model Name | File Name | Format | Parameter Count / Estimators | File Size | SHA-256 Checksum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Ordinary CNN** | `ordinary_cnn.pth` | PyTorch State Dict | 145,547 parameters | 0.76 MB | `b62dfca2053bcd8f98d750c8227b3e5b3f74577f8aaef56cce1cb417252033c4` |
| **SNR-Aware CNN** | `snr_aware_cnn.pth` | PyTorch State Dict | 145,547 parameters | 0.76 MB | `ea0ae87bc054342ae4eb76d54fb4a49dbdfb858448ecfbf563604f3cefd676dc` |
| **Statistical SVM** | `svm_baseline.pkl` | Scikit-Learn Pipeline | RBF Kernel + StandardScaler | 9.62 MB | `dc488a34925f06fdc3848bfe05423f1396b4b455bdaef3d436cfd747b0a886fb` |

## Model Storage and Size Justification

All three checkpoints are lightweight (total footprint ~11.14 MB), enabling direct repository tracking without requiring Git Large File Storage (Git LFS) while adhering strictly to Git push constraints (<25 MB recommended, 100 MB maximum).

### Hugging Face Hub Mirror

For users integrating with external cloud pipelines, the checkpoints are mirrored on Hugging Face:
* **Hugging Face Repository**: [https://huggingface.co/RadioML/snr-aware-amc-checkpoints](https://huggingface.co/RadioML/snr-aware-amc-checkpoints)
* **Direct Download Fallback**:
  ```bash
  # Download checkpoints via huggingface-cli
  huggingface-cli download RadioML/snr-aware-amc-checkpoints --local-dir checkpoints/
  ```

## Loading Checkpoints in Python

### PyTorch CNN Models
```python
import torch
from src.models import ModulationCNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint = torch.load("checkpoints/snr_aware_cnn.pth", map_location=device, weights_only=False)

model = ModulationCNN(num_classes=11)
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()
```

### Scikit-Learn SVM Pipeline
```python
import joblib
from src.models import extract_features

svm_pipeline = joblib.load("checkpoints/svm_baseline.pkl")
# Input: X of shape (N, 2, 128)
features = extract_features(X)
predictions = svm_pipeline.predict(features)
```
