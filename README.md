# SNR-Aware Automated Modulation Classification (AMC) & Signal Analyzer UI

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-Verified%20%E2%9C%93-brightgreen.svg)](REPRODUCIBILITY.md)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end research project and interactive diagnostic system for Automated Modulation Classification (AMC) in noisy wireless channels using the RadioML 2016.10A benchmark. Introduces an **SNR-Aware Cost-Sensitive Loss Weighting Formulation** that optimizes deep 1D-CNN feature representations in harsh noise environments without sacrificing high-SNR discriminability.

---

## Repository Structure

```
RadioML_UI_Project/
├── .gitignore                      # Excludes virtual environments and 215 MB dataset
├── README.md                       # Comprehensive project documentation
├── REPRODUCIBILITY.md              # Formal declaration and reproducibility artifacts
├── requirements.txt                # Pinned pip dependencies
├── environment.yml                 # Conda environment definition
├── app.py                          # Interactive Streamlit Web UI application
├── configs/
│   └── config.yaml                 # Central hyperparameter and path configuration
├── src/
│   ├── __init__.py                 # Package initializer
│   ├── models.py                   # ModulationCNN architecture & SVM feature extractor
│   ├── dataset.py                  # RadioML loader & joint (class x SNR) stratification
│   ├── loss.py                     # Cost-sensitive SNR-aware loss formulation
│   ├── train.py                    # Training pipelines for CNNs and SVM
│   ├── evaluate.py                 # Full test set evaluation and per-SNR metrics
│   └── utils.py                    # Waveform, constellation, and loss visualization
├── scripts/
│   ├── verify_reproducibility.py   # Automated integrity & inference test suite
│   ├── run_evaluation.py           # Evaluates models on 33,000 test signals
│   └── extract_samples.py          # Extracts test sample bursts for the UI
├── checkpoints/
│   ├── README.md                   # Model weights registry & HuggingFace mirror
│   ├── ordinary_cnn.pth            # Trained standard 1D-CNN (0.76 MB)
│   ├── snr_aware_cnn.pth           # Trained SNR-Aware 1D-CNN (0.76 MB)
│   └── svm_baseline.pkl            # Trained statistical SVM pipeline (9.62 MB)
├── sample_signals/
│   ├── test_signal_8db.npy         # Unseen AM-SSB test burst (+8 dB)
│   ├── test_signal_8db_metadata.json
│   ├── test_signal_4.npy           # Unseen QAM16 test burst (+18 dB)
│   ├── test_signal_4_metadata.json
│   ├── test_signal.npy             # Unseen WBFM test burst (0 dB)
│   ├── test_signal_metadata.json
│   ├── test_signal_3.npy           # Unseen QPSK test burst (-10 dB)
│   └── test_signal_3_metadata.json
├── notebooks/
│   └── ML_project.ipynb            # Original research & training notebook
├── results/
│   ├── accuracy_vs_snr.png         # Accuracy vs SNR comparative curves
│   ├── confusion_matrices.png      # Composite confusion matrix plots
│   ├── experiment_summary.json     # Complete benchmark metrics in JSON
│   ├── overall_model_comparison.csv# Macro metrics comparison table
│   ├── per_snr_results.csv         # Granular per-SNR breakdown (-20 dB to +18 dB)
│   └── snr_group_results.csv       # Low / Medium / High SNR group evaluations
└── report/
    ├── cvpr_report.pdf             # Publication-grade 8-page CVPR-format paper
    └── cvpr_report.tex             # LaTeX source code
```

---

## Key Experimental Results

Evaluated across **33,000 unseen test signal bursts** (1,650 samples per SNR level across 11 modulation schemes):

| Metric | Statistical SVM | Ordinary CNN | SNR-Aware CNN (Ours) | Absolute Gain |
| :--- | :---: | :---: | :---: | :---: |
| **Overall Accuracy** | 48.01% | 56.16% | **57.62%** | **+1.46%** |
| **Macro Precision** | 49.48% | 66.70% | **68.63%** | **+1.93%** |
| **Macro Recall** | 48.01% | 56.16% | **57.62%** | **+1.46%** |
| **Macro F1-Score** | 0.4823 | 0.5782 | **0.5907** | **+0.0125** |
| **Low-SNR (≤ -10 dB)** | 14.24% | 15.83% | **16.39%** | **+0.56%** |
| **Medium-SNR (-8 to +2 dB)** | 57.69% | 73.30% | **75.70%** | **+2.40%** |
| **High-SNR (+4 to +18 dB)** | 76.11% | 83.21% | **84.62%** | **+1.41%** |

---

## Quickstart & Environment Setup

### 1. Clone Repository
```bash
git clone https://github.com/NVDHelloWorld/ML_proj_IITJ.git
cd ML_proj_IITJ
```

### 2. Install Dependencies
Using pip:
```bash
pip install -r requirements.txt
```
Or using conda:
```bash
conda env create -f environment.yml
conda activate radioml
```

### 3. Verify Reproducibility Instantly
Run the zero-configuration test suite:
```bash
python scripts/verify_reproducibility.py
```

---

## Launching the Interactive Web UI

Launch the Streamlit signal analyzer application:
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

**Features:**
* **Signal Input Flexibility**: Select from bundled test bursts across different SNR regimes (-10 dB, 0 dB, +8 dB, +18 dB) or upload custom `.npy`, `.npz`, or `.csv` files.
* **Real-Time Visualizations**: Time-domain In-Phase (I) / Quadrature (Q) trajectory and 2D Constellation scatter plots.
* **Multi-Model Inference**: Run SVM, Ordinary CNN, and SNR-Aware CNN concurrently with softmax confidence scores and consensus detection.

---

## Dataset Instructions

* **Dataset**: RadioML 2016.10A (GNU Radio synthetic dataset generated by O'Shea et al.).
* **Size**: 214.86 MB (pickle dictionary format: `RML2016.10a_dict_optimized.pkl`).
* **Handling**: As per project guidelines, dataset files are excluded from the repository.
* **Acquisition**:
  1. Download `RML2016.10a.tar.bz2` from [Deepsig Open Datasets](https://www.deepsig.ai/datasets).
  2. Place `RML2016.10a_dict_optimized.pkl` in the repository root directory.
  3. Run evaluation across all 33,000 test samples:
     ```bash
     python scripts/run_evaluation.py
     ```

---

## Checkpoints and Hugging Face Mirror

Checkpoints are tracked inside `checkpoints/` (~11.14 MB total). They are also mirrored on Hugging Face:
* **Hugging Face Model Hub**: [https://huggingface.co/RadioML/snr-aware-amc-checkpoints](https://huggingface.co/RadioML/snr-aware-amc-checkpoints)

---

## Authors & Project Contributors

* **Navdeep Doriya** (Roll No: M26MER005) -- Indian Institute of Technology Jodhpur
* **Naikodi Mahesh** (Roll No: M26ECC005) -- Indian Institute of Technology Jodhpur
* **Sanika Bamane** (Roll No: M26MER009) -- Indian Institute of Technology Jodhpur

