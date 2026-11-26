import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from pathlib import Path

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RadioML Signal Analyzer",
    page_icon="📡",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

st.title("📡 RadioML Signal Analyzer")
st.caption(
    "SNR-Aware Modulation Classification Using Machine Learning and Deep Learning"
)

st.info(
    "Upload an I/Q signal sample (or choose a pre-loaded test signal) to classify its "
    "wireless modulation scheme across SVM, Ordinary CNN, and SNR-Aware CNN models."
)

# --------------------------------------------------
# 2. CNN ARCHITECTURE
# --------------------------------------------------

class ModulationCNN(nn.Module):
    def __init__(self, num_classes=11):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 64, kernel_size=7, padding=3)
        self.bn1 = nn.BatchNorm1d(64)

        self.conv2 = nn.Conv1d(64, 64, kernel_size=5, padding=2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(2)

        self.conv3 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.bn3 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(2)

        self.conv4 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm1d(256)

        self.global_pool = nn.AdaptiveAvgPool1d(1)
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


# --------------------------------------------------
# 3. SVM FEATURE EXTRACTION
# --------------------------------------------------

def calculate_statistics(x):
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
    I = X[:, 0, :]
    Q = X[:, 1, :]

    amplitude = np.sqrt(I ** 2 + Q ** 2 + 1e-12)
    phase = np.arctan2(Q, I)
    phase_difference = np.angle(np.exp(1j * np.diff(phase, axis=1)))
    complex_signal = I + 1j * Q

    spectrum = np.abs(np.fft.fft(complex_signal, axis=1))
    spectrum = np.log1p(spectrum[:, :64])
    spectrum = spectrum / (np.linalg.norm(spectrum, axis=1, keepdims=True) + 1e-8)

    autocorrelation = []
    for lag in range(1, 9):
        corr = np.mean(complex_signal[:, :-lag] * np.conj(complex_signal[:, lag:]), axis=1)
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


# --------------------------------------------------
# 4. LOAD TRAINED MODELS
# --------------------------------------------------

def locate_model_file(filename):
    p1 = BASE_DIR / "checkpoints" / filename
    if p1.exists():
        return p1
    p2 = BASE_DIR / filename
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Model file {filename} not found in {BASE_DIR}/checkpoints or {BASE_DIR}")


@st.cache_resource
def load_models():
    svm_path = locate_model_file("svm_baseline.pkl")
    svm_model = joblib.load(svm_path)

    def load_cnn(filename):
        pth = locate_model_file(filename)
        checkpoint = torch.load(pth, map_location=DEVICE, weights_only=False)
        classes = [str(c) for c in checkpoint["classes"]]
        model = ModulationCNN(num_classes=len(classes))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()
        return model, classes

    ordinary_model, ordinary_classes = load_cnn("ordinary_cnn.pth")
    snr_model, snr_classes = load_cnn("snr_aware_cnn.pth")

    if ordinary_classes != snr_classes:
        raise ValueError("CNN class mappings do not match.")

    return svm_model, ordinary_model, snr_model, ordinary_classes


# --------------------------------------------------
# 5. READ AND VALIDATE UPLOADED SIGNAL
# --------------------------------------------------

def parse_signal_array(signal_raw):
    signal = np.asarray(signal_raw)
    if signal.shape == (128, 2):
        signal = signal.T
    if signal.shape != (2, 128):
        raise ValueError(f"Expected signal shape (2, 128), but received {signal.shape}.")
    if np.iscomplexobj(signal):
        raise ValueError("Provide separate real-valued I and Q channels.")
    signal = signal.astype(np.float32)
    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite (NaN/Inf) values.")
    return signal


def load_signal_from_file(uploaded_file):
    filename = uploaded_file.name.lower()
    if filename.endswith(".npy"):
        signal = np.load(uploaded_file)
    elif filename.endswith(".npz"):
        archive = np.load(uploaded_file)
        if len(archive.files) == 1:
            signal = archive[archive.files[0]]
        else:
            raise ValueError("NPZ must contain exactly one signal array.")
    elif filename.endswith(".csv"):
        signal = pd.read_csv(uploaded_file, header=None).values
    else:
        raise ValueError("Unsupported file format. Please upload .npy, .npz, or .csv.")
    return parse_signal_array(signal)


# --------------------------------------------------
# 6. MAKE PREDICTIONS
# --------------------------------------------------

def predict_signal(signal, models):
    svm_model, ordinary_model, snr_model, classes = models
    tensor = torch.from_numpy(signal[np.newaxis, :, :]).float().to(DEVICE)
    results = []

    # SVM prediction
    svm_features = extract_features(signal[np.newaxis, :, :])
    svm_pred_idx = int(svm_model.predict(svm_features)[0])
    results.append({
        "Model": "SVM",
        "Prediction": classes[svm_pred_idx],
        "Score": None
    })

    # CNN predictions
    cnn_models = [
        ("Ordinary CNN", ordinary_model),
        ("SNR-Aware CNN", snr_model)
    ]

    with torch.no_grad():
        for name, model in cnn_models:
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(torch.argmax(probs).item())
            results.append({
                "Model": name,
                "Prediction": classes[pred_idx],
                "Score": float(probs[pred_idx].item())
            })

    return results


# --------------------------------------------------
# 7. SIDEBAR
# --------------------------------------------------

st.sidebar.title("📡 Project Information")
st.sidebar.markdown(
    """
    **Dataset:** RadioML 2016.10A  
    **Modulation Classes:** 11  
    **Signal Format:** 2 channels (I/Q) × 128 samples  
    **SNR Range:** -20 dB to +18 dB (2 dB steps)  

    **Trained Models:**
    * **SVM:** Handcrafted statistical & spectral features (108-dim)
    * **Ordinary CNN:** Standard Cross-Entropy loss
    * **SNR-Aware CNN:** Cost-sensitive SNR-weighted loss
    """
)

# --------------------------------------------------
# 8. MAIN INTERFACE
# --------------------------------------------------

input_source = st.radio(
    "Choose Signal Input Source:",
    ["Select Pre-loaded Test Sample", "Upload Custom Signal File"],
    horizontal=True
)

signal = None
actual_modulation = None
actual_snr = None

sample_dir = BASE_DIR / "sample_signals"
sample_options = {
    "AM-SSB @ +8 dB (High SNR)": ("test_signal_8db.npy", "test_signal_8db_metadata.json"),
    "QAM16 @ +18 dB (Very High SNR)": ("test_signal_4.npy", "test_signal_4_metadata.json"),
    "WBFM @ 0 dB (Medium SNR)": ("test_signal.npy", "test_signal_metadata.json"),
    "QPSK @ -10 dB (Low SNR)": ("test_signal_3.npy", "test_signal_3_metadata.json")
}

if input_source == "Select Pre-loaded Test Sample":
    chosen_label = st.selectbox("Select sample signal:", list(sample_options.keys()))
    sig_fname, meta_fname = sample_options[chosen_label]
    sig_path = sample_dir / sig_fname if (sample_dir / sig_fname).exists() else BASE_DIR / sig_fname
    meta_path = sample_dir / meta_fname if (sample_dir / meta_fname).exists() else BASE_DIR / meta_fname

    if sig_path.exists():
        signal = parse_signal_array(np.load(sig_path))
        if meta_path.exists():
            with open(meta_path, "r") as mf:
                mdata = json.load(mf)
                actual_modulation = mdata.get("modulation") or mdata.get("true_modulation")
                actual_snr = mdata.get("snr") if mdata.get("snr") is not None else mdata.get("snr_db")
    else:
        st.error(f"Sample file {sig_fname} not found.")

else:
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        uploaded_file = st.file_uploader("Upload I/Q signal (.npy, .npz, .csv)", type=["npy", "npz", "csv"])
    with col_u2:
        metadata_file = st.file_uploader("Optional: Upload ground-truth metadata (.json)", type=["json"])

    if uploaded_file is not None:
        try:
            signal = load_signal_from_file(uploaded_file)
            if metadata_file is not None:
                metadata = json.load(metadata_file)
                actual_modulation = metadata.get("modulation") or metadata.get("true_modulation")
                actual_snr = metadata.get("snr") if metadata.get("snr") is not None else metadata.get("snr_db")
        except Exception as e:
            st.error(f"Error reading uploaded signal: {e}")

if signal is not None:
    st.success("Signal loaded successfully!")

    if actual_modulation is not None or actual_snr is not None:
        st.subheader("Ground Truth Information")
        col_gt1, col_gt2 = st.columns(2)
        with col_gt1:
            st.metric("Actual Modulation", actual_modulation if actual_modulation else "Unknown")
        with col_gt2:
            st.metric("Actual Channel SNR", f"{actual_snr} dB" if actual_snr is not None else "Unknown")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric("Channels (I/Q)", signal.shape[0])
    with col_s2:
        st.metric("Temporal Time Samples", signal.shape[1])

    # Visualizations
    st.subheader("Received Signal Waveform & Constellation")
    viz_col1, viz_col2 = st.columns([3, 2])

    with viz_col1:
        fig_wave, ax_wave = plt.subplots(figsize=(9, 4))
        ax_wave.plot(signal[0], label="In-Phase (I)", color="#1f77b4", linewidth=1.5)
        ax_wave.plot(signal[1], label="Quadrature (Q)", color="#ff7f0e", linewidth=1.5)
        ax_wave.set_xlabel("Time Sample (0 to 127)")
        ax_wave.set_ylabel("Amplitude")
        ax_wave.set_title("Time-Domain I/Q Signal Trajectory")
        ax_wave.legend(loc="upper right")
        ax_wave.grid(True, linestyle="--", alpha=0.5)
        st.pyplot(fig_wave)
        plt.close(fig_wave)

    with viz_col2:
        fig_const, ax_const = plt.subplots(figsize=(5, 4))
        ax_const.scatter(signal[0], signal[1], color="#2ca02c", s=20, alpha=0.7)
        ax_const.set_xlabel("In-Phase (I)")
        ax_const.set_ylabel("Quadrature (Q)")
        ax_const.set_title("I/Q Constellation Scatter")
        ax_const.axhline(0, color="gray", linewidth=0.8, linestyle="--")
        ax_const.axvline(0, color="gray", linewidth=0.8, linestyle="--")
        ax_const.grid(True, linestyle="--", alpha=0.4)
        ax_const.axis("equal")
        st.pyplot(fig_const)
        plt.close(fig_const)

    # Model Selection & Inference
    st.subheader("Model Inference & Decision Analysis")
    selected_models = st.multiselect(
        "Select classification models to evaluate:",
        ["SVM", "Ordinary CNN", "SNR-Aware CNN"],
        default=["SVM", "Ordinary CNN", "SNR-Aware CNN"]
    )

    if st.button("Classify Signal", type="primary"):
        if not selected_models:
            st.warning("Please select at least one model.")
        else:
            with st.spinner("Executing model inferences..."):
                models = load_models()
                all_results = predict_signal(signal, models)
                results = [r for r in all_results if r["Model"] in selected_models]

            st.markdown("### Model Predictions")
            pred_cols = st.columns(len(results))
            for col, res in zip(pred_cols, results):
                with col:
                    st.markdown(f"**{res['Model']}**")
                    is_correct = (res["Prediction"] == actual_modulation) if actual_modulation else None
                    if is_correct is True:
                        st.success(f"**{res['Prediction']}** (Correct)")
                    elif is_correct is False:
                        st.error(f"**{res['Prediction']}** (Misclassified)")
                    else:
                        st.info(f"**{res['Prediction']}**")

                    if res["Score"] is not None:
                        st.caption(f"Confidence: {res['Score']*100:.2f}%")

            # Comparative table
            st.markdown("### Detailed Comparison")
            table_rows = []
            for r in results:
                if actual_modulation:
                    match_str = "Match" if r["Prediction"] == actual_modulation else "Mismatch"
                else:
                    match_str = "N/A"
                table_rows.append({
                    "Model": r["Model"],
                    "Predicted Modulation": r["Prediction"],
                    "Ground Truth Modulation": actual_modulation or "Not available",
                    "SNR (dB)": f"{actual_snr} dB" if actual_snr is not None else "Not available",
                    "Status": match_str,
                    "Softmax Confidence": f"{r['Score']*100:.2f}%" if r["Score"] is not None else "N/A (SVM)"
                })
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            # Consensus check
            unique_preds = {r["Prediction"] for r in results}
            if len(unique_preds) == 1:
                st.success("All selected models reached consensus on the predicted modulation.")
            else:
                st.warning("The selected models produced differing predictions.")

else:
    st.info("Select a test sample or upload an I/Q file to begin analysis.")

st.divider()
st.caption("RadioML Project | SNR-Aware Automated Modulation Classification")
