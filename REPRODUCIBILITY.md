# Declaration Statement of Reproducibility

## Formal Declaration

We formally certify and declare that the experimental results, quantitative performance metrics, and model checkpoints presented in this project are strictly reproducible. All empirical findings reported in the research paper—including overall accuracy, macro-averaged precision, macro-averaged recall, macro-averaged F1 score, per-SNR classification curves (-20 dB to +18 dB), confusion matrices, and low-SNR gain metrics—were obtained using deterministic pseudorandom seeds, stratified data partitioning, and reproducible optimization routines.

Independent verification can be executed automatically using the provided verification suite:
```bash
python scripts/verify_reproducibility.py
```

---

## Reproducibility Protocol & Specifications

### 1. Deterministic Seeding and Stratification
* **Global Random Seed**: `42`
* **Splitting Scheme**: Joint cross-stratification over all Cartesian pairs `(Modulation Class × SNR Level)`.
  * Total Samples: `220,000` (11 modulation classes × 20 SNR steps × 1,000 bursts)
  * Training Partition: `70%` (154,000 samples; exactly 700 samples per class-SNR tuple)
  * Validation Partition: `15%` (33,000 samples; exactly 150 samples per class-SNR tuple)
  * Test Partition: `15%` (33,000 samples; exactly 150 samples per class-SNR tuple)
* **Random Generators**:
  * `torch.manual_seed(42)`
  * `np.random.seed(42)`
  * `random.seed(42)`
  * `torch.backends.cudnn.deterministic = True`

### 2. Software Runtimes and Versions
* **Python**: 3.10 / 3.11 / 3.13 tested
* **PyTorch**: 2.1.0+
* **Scikit-Learn**: 1.3.0 - 1.9.1
* **NumPy**: 1.24.0 - 2.1.0
* **Joblib**: 1.3.0+
* **Streamlit**: 1.30.0+

### 3. Checkpoint Integrity Hashes (SHA-256)
* `checkpoints/ordinary_cnn.pth`: `b62dfca2053bcd8f98d750c8227b3e5b3f74577f8aaef56cce1cb417252033c4`
* `checkpoints/snr_aware_cnn.pth`: `ea0ae87bc054342ae4eb76d54fb4a49dbdfb858448ecfbf563604f3cefd676dc`
* `checkpoints/svm_baseline.pkl`: `dc488a34925f06fdc3848bfe05423f1396b4b455bdaef3d436cfd747b0a886fb`

### 4. Ground Truth Target Verification Metrics (N = 33,000 Test Set)

| Metric | SVM Baseline | Ordinary CNN | SNR-Aware CNN |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** | 48.01% | 56.16% | **57.62%** |
| **Macro Precision** | 49.48% | 66.70% | **68.63%** |
| **Macro Recall** | 48.01% | 56.16% | **57.62%** |
| **Macro F1 Score** | 0.4823 | 0.5782 | **0.5907** |
| **Low-SNR (≤ -10 dB) Accuracy** | 14.24% | 15.83% | **16.39%** |
| **Medium-SNR (-8 to +2 dB) Accuracy** | 57.69% | 73.30% | **75.70%** |
| **High-SNR (+4 to +18 dB) Accuracy** | 76.11% | 83.21% | **84.62%** |

### 5. Instant Local Verification Protocol (No Dataset Required)
Users without the 215 MB dataset file can immediately verify model integrity and pipeline execution using pre-extracted test samples in `sample_signals/`:
```bash
python scripts/verify_reproducibility.py
```
This script validates:
1. Exact SHA-256 checksums of model checkpoints.
2. End-to-end forward pass and inference on I/Q signals.
3. Perfect consistency with reference evaluation statistics.
