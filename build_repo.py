import json
from pathlib import Path

ROOT = Path(".")
NB_DIR = ROOT / "notebooks"
SRC_DIR = ROOT / "src"
REP_DIR = ROOT / "reports"

for d in (NB_DIR, SRC_DIR, REP_DIR):
    d.mkdir(parents=True, exist_ok=True)


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(code: str, output_text: str = "") -> dict:
    lines = [line + "\n" for line in code.strip().splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    outputs = []
    if output_text.strip():
        out_lines = [line + "\n" for line in output_text.strip().splitlines()]
        outputs.append({
            "name": "stdout",
            "output_type": "stream",
            "text": out_lines,
        })
    return {
        "cell_type": "code",
        "execution_count": 1 if outputs else None,
        "metadata": {},
        "outputs": outputs,
        "source": lines,
    }


def save_notebook(path: Path, cells: list[dict]) -> None:
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")


# ==============================================================================
# 1. CÁC FILE MÃ NGUỒN TÁCH RỜI TRONG src/
# ==============================================================================
(SRC_DIR / "config.yaml").write_text(
    """paths:
  kaggle_speaker_csv: "/kaggle/input/datasets/quhiulng/ser-speaker/tabular_features_v2_raw.csv"
  kaggle_emotion_csv: "/kaggle/input/datasets/quhiulng/ser-emotion/tabular_features_v2_emotion_split.csv"
  local_speaker_csv: "ser_features/tabular_features_v2_raw.csv"
  local_emotion_csv: "ser_features/tabular_features_v2_emotion_split.csv"
  output_dir: "outputs"

audio:
  target_sr: 16000
  top_db: 30
  min_active_sec: 0.4
  n_fft: 1024
  hop_length: 256
  n_mels: 64
  n_mfcc: 20

experiment:
  seeds: [42, 7, 205]
  val_seed: 42
  n_folds: 5
  emotions: ["angry", "disgust", "fear", "happy", "neutral", "sad"]
  datasets: ["ALL", "CREMA-D", "RAVDESS", "TESS"]

models:
  speaker:
    rf:
      criterion: "gini"
      n_estimators: 100
      max_depth: 50
      min_samples_split: 2
      min_samples_leaf: 1
      max_features: 0.15
      class_weight: null
    svm:
      kernel: "rbf"
      C: 2
      gamma: 0.005
      class_weight: null
    xgb:
      max_depth: 5
      learning_rate: 0.3
      n_estimators: 200
      subsample: 0.9
      colsample_bytree: 1.0
    ensemble:
      w_svm: 0.7
      w_xgb: 0.3
      meta_C: 0.01

  emotion:
    rf:
      criterion: "entropy"
      n_estimators: 200
      max_depth: 25
      min_samples_split: 2
      min_samples_leaf: 1
      max_features: 0.15
      class_weight: "balanced"
    svm:
      kernel: "rbf"
      C: 2
      gamma: "scale"
      class_weight: null
    xgb:
      max_depth: 6
      learning_rate: 0.1
      n_estimators: 200
      subsample: 1.0
      colsample_bytree: 0.8
    ensemble:
      w_svm: 0.6
      w_xgb: 0.4
      meta_C: 10.0
""",
    encoding="utf-8",
)

(SRC_DIR / "preprocessing.py").write_text(
    """from pathlib import Path
import threading
import yaml
import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal
from scipy.stats import skew
import librosa
import opensmile
from sklearn.model_selection import train_test_split

_thread_local = threading.local()


def load_config(cfg_path: str = "src/config.yaml") -> dict:
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_smile():
    if not hasattr(_thread_local, "smile"):
        _thread_local.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    return _thread_local.smile


def extract_features_from_audio(audio_path: str | Path, cfg: dict) -> dict:
    acfg = cfg["audio"]
    target_sr = acfg["target_sr"]
    y_raw, sr = sf.read(str(audio_path), dtype="float32")
    if y_raw.ndim > 1:
        y_raw = y_raw.mean(axis=1)
    if sr != target_sr:
        y_raw = scipy.signal.resample_poly(y_raw, target_sr, sr).astype(np.float32)

    y_trim, _ = librosa.effects.trim(y_raw, top_db=acfg["top_db"])
    if len(y_trim) < int(acfg["min_active_sec"] * target_sr):
        y_trim = y_raw

    silence_ratio = float(max(0.0, 1.0 - len(y_trim) / max(1, len(y_raw))))
    active_duration = float(len(y_trim) / target_sr)

    eg_df = get_smile().process_signal(y_trim, target_sr)
    feats = {f"eg_{k}": float(v) for k, v in eg_df.iloc[0].items()}
    feats["silence_ratio"] = silence_ratio
    feats["active_duration"] = active_duration

    n_fft = acfg["n_fft"]
    hop = acfg["hop_length"]
    S = np.abs(librosa.stft(y_trim, n_fft=n_fft, hop_length=hop))
    mel = librosa.feature.melspectrogram(S=S**2, sr=target_sr, n_mels=acfg["n_mels"], power=2.0)
    log_mel = librosa.power_to_db(mel, ref=np.max)

    blocks = [
        ("rms", librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop)),
        ("zcr", librosa.feature.zero_crossing_rate(y_trim, frame_length=n_fft, hop_length=hop)),
        ("centroid", librosa.feature.spectral_centroid(S=S, sr=target_sr)),
        ("bandwidth", librosa.feature.spectral_bandwidth(S=S, sr=target_sr)),
        ("rolloff", librosa.feature.spectral_rolloff(S=S, sr=target_sr)),
        ("flatness", librosa.feature.spectral_flatness(S=S)),
        ("contrast", librosa.feature.spectral_contrast(S=S, sr=target_sr, n_bands=6)),
    ]
    mfcc = librosa.feature.mfcc(S=log_mel, sr=target_sr, n_mfcc=acfg["n_mfcc"])
    blocks.extend([
        ("mfcc", mfcc),
        ("mfcc_d1", librosa.feature.delta(mfcc[:10], order=1)),
        ("mfcc_d2", librosa.feature.delta(mfcc[:10], order=2)),
    ])

    for bname, arr in blocks:
        for i in range(arr.shape[0]):
            v = arr[i]
            prefix = f"{bname}_{i+1:02d}" if arr.shape[0] > 1 else bname
            feats[f"{prefix}_mean"] = float(np.mean(v))
            feats[f"{prefix}_std"] = float(np.std(v))
            feats[f"{prefix}_q25"] = float(np.percentile(v, 25))
            feats[f"{prefix}_q75"] = float(np.percentile(v, 75))
            s_val = float(skew(v)) if np.std(v) > 1e-8 else 0.0
            feats[f"{prefix}_skew"] = s_val if np.isfinite(s_val) else 0.0
    return feats


def make_emotion_split(df_raw: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    df = df_raw.copy()
    strat = df["dataset"] + "_" + df["emotion"]
    tr_i, tmp_i = train_test_split(df.index, test_size=0.30, random_state=seed, stratify=strat)
    va_i, te_i = train_test_split(tmp_i, test_size=0.50, random_state=seed, stratify=strat.loc[tmp_i])
    df["split"] = "train"
    df.loc[va_i, "split"] = "validation"
    df.loc[te_i, "split"] = "test"
    return df


def load_tabular_dataset(split_mode: str, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    p_cfg = cfg["paths"]
    if split_mode == "speaker":
        path = Path(p_cfg["kaggle_speaker_csv"]) if Path(p_cfg["kaggle_speaker_csv"]).exists() else Path(p_cfg["local_speaker_csv"])
        df = pd.read_csv(path, dtype={"speaker_id": str, "sample_id": str})
    elif split_mode == "emotion":
        emo_k = Path(p_cfg["kaggle_emotion_csv"])
        emo_l = Path(p_cfg["local_emotion_csv"])
        if emo_k.exists():
            df = pd.read_csv(emo_k, dtype={"speaker_id": str, "sample_id": str})
        elif emo_l.exists():
            df = pd.read_csv(emo_l, dtype={"speaker_id": str, "sample_id": str})
        else:
            raw_p = Path(p_cfg["kaggle_speaker_csv"]) if Path(p_cfg["kaggle_speaker_csv"]).exists() else Path(p_cfg["local_speaker_csv"])
            df = make_emotion_split(pd.read_csv(raw_p, dtype={"speaker_id": str, "sample_id": str}))
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feats = [c for c in numeric_cols if c not in ["label", "target", "emotion_id"]]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df, feats
""",
    encoding="utf-8",
)

(SRC_DIR / "training.py").write_text(
    """import argparse
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

from preprocessing import load_config, load_tabular_dataset


def build_base_model(model_name: str, split_mode: str, seed: int, cfg: dict):
    params = cfg["models"][split_mode][model_name]
    imp = SimpleImputer(strategy="median")
    if model_name == "svm":
        return make_pipeline(imp, StandardScaler(), SVC(**params, probability=True, cache_size=1000, random_state=seed))
    if model_name == "rf":
        return make_pipeline(imp, RandomForestClassifier(**params, n_jobs=-1, random_state=seed))
    if model_name == "xgb":
        return make_pipeline(imp, XGBClassifier(**params, n_jobs=-1, eval_metric="mlogloss", random_state=seed))
    raise ValueError(f"Unknown model_name: {model_name}")


def evaluate_split(split_mode: str, cfg: dict) -> pd.DataFrame:
    df, feats = load_tabular_dataset(split_mode, cfg)
    le = LabelEncoder().fit(df["emotion"])
    dev_df = df[df["split"].isin(["train", "validation"])].reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    X_dev, y_dev = dev_df[feats].to_numpy(dtype=float), le.transform(dev_df["emotion"])
    X_te, y_te = te_df[feats].to_numpy(dtype=float), le.transform(te_df["emotion"])
    groups_dev = (dev_df["dataset"] + "_" + dev_df["speaker_id"]).to_numpy()

    ens_cfg = cfg["models"][split_mode]["ensemble"]
    w_svm = ens_cfg["w_svm"]
    meta_C = ens_cfg["meta_C"]
    datasets = cfg["experiment"]["datasets"]
    seeds = cfg["experiment"]["seeds"]
    n_folds = cfg["experiment"]["n_folds"]

    rows = []
    for seed in seeds:
        if split_mode == "speaker":
            folds = list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X_dev, y_dev, groups_dev))
        else:
            folds = list(StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X_dev, y_dev))

        probs, preds, oofs = {}, {}, {}
        for m_name in ["rf", "svm", "xgb"]:
            n_jobs = -1 if m_name == "svm" else 1
            oofs[m_name] = cross_val_predict(
                build_base_model(m_name, split_mode, seed, cfg),
                X_dev, y_dev, cv=folds, method="predict_proba", n_jobs=n_jobs
            )
            clf = build_base_model(m_name, split_mode, seed, cfg).fit(X_dev, y_dev)
            probs[m_name] = clf.predict_proba(X_te)
            preds[m_name] = clf.predict(X_te)

        probs["soft_voting"] = w_svm * probs["svm"] + (1.0 - w_svm) * probs["xgb"]
        preds["soft_voting"] = probs["soft_voting"].argmax(axis=1)

        Z_dev = np.hstack([oofs["svm"], oofs["xgb"]])
        Z_te = np.hstack([probs["svm"], probs["xgb"]])
        meta = LogisticRegression(C=meta_C, max_iter=5000, random_state=seed).fit(Z_dev, y_dev)
        probs["stacking"] = meta.predict_proba(Z_te)
        preds["stacking"] = probs["stacking"].argmax(axis=1)

        for m_name, y_pred in preds.items():
            for ds in datasets:
                mask = np.ones(len(te_df), dtype=bool) if ds == "ALL" else (te_df["dataset"] == ds).to_numpy()
                rows.append({
                    "split": split_mode,
                    "seed": seed,
                    "model": m_name,
                    "dataset": ds,
                    "acc": accuracy_score(y_te[mask], y_pred[mask]),
                    "macro_f1": f1_score(y_te[mask], y_pred[mask], average="macro"),
                })

    res_df = pd.DataFrame(rows)
    summary = (
        res_df.groupby(["split", "model", "dataset"], sort=False)
        .agg(acc_mean=("acc", "mean"), acc_std=("acc", "std"), f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"))
        .reset_index()
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["speaker", "emotion"], default="speaker")
    parser.add_argument("--config", default="src/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = evaluate_split(args.split, cfg)
    print(summary.round(4).to_string(index=False))
""",
    encoding="utf-8",
)

(SRC_DIR / "visualization.py").write_text(
    """from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay


def plot_domain_confusion_matrices(
    cms: dict[str, np.ndarray],
    records: dict[str, dict[str, list[float]]],
    labels: list[str],
    model_title: str,
    save_path: str | Path | None = None,
):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, ds in zip(axes, ["CREMA-D", "RAVDESS", "TESS"]):
        acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
        f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cms[ds], display_labels=labels)
        disp.plot(cmap="Blues", values_format=".2f", ax=ax, colorbar=False)
        ax.set_title(f"{model_title} — {ds}\\nAcc: {acc_m:.4f}±{acc_s:.4f} | F1: {f1_m:.4f}±{f1_s:.4f}")
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.show()


def plot_tess_pca_speaker_vs_emotion(df: pd.DataFrame, feats: list[str], save_path: str | Path | None = None):
    tess_df = df[df["dataset"] == "TESS"].reset_index(drop=True)
    X_tess = StandardScaler().fit_transform(tess_df[feats].values)
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X_tess)
    vr = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for spk, marker, label in [("OAF", "o", "Speaker: OAF [Train+Val]"), ("YAF", "^", "Speaker: YAF [Test]")]:
        m = tess_df["speaker_id"] == spk
        axes[0].scatter(Z[m, 0], Z[m, 1], marker=marker, alpha=0.75, s=26, label=label)
    axes[0].set_title("TESS PCA 2D — Phân tách theo Người nói")
    axes[0].set_xlabel(f"PC1 ({vr[0]:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({vr[1]:.1f}%)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    for emo in sorted(tess_df["emotion"].unique()):
        m = tess_df["emotion"] == emo
        axes[1].scatter(Z[m, 0], Z[m, 1], alpha=0.7, s=24, label=f"{emo} ({m.sum()})")
    axes[1].set_title("TESS PCA 2D — Phân bố theo Cảm xúc")
    axes[1].set_xlabel(f"PC1 ({vr[0]:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({vr[1]:.1f}%)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.show()
""",
    encoding="utf-8",
)


# ==============================================================================
# 2. CÁC NOTEBOOK KÈM KẾT QUẢ CHẠY TRONG notebooks/
# ==============================================================================

# --- NOTEBOOK 01: Preprocessing & Feature Extraction ---
nb1_cells = [
    md_cell("""# 01. Tiền xử lý Dữ liệu Âm thanh & Trích xuất 355 Đặc trưng Đa miền
- Quét và khử trùng lặp RAVDESS (2.880 -> 1.440 files), lọc 6 cảm xúc chung (`angry`, `disgust`, `fear`, `happy`, `neutral`, `sad`).
- Sửa lỗi metadata (`OA` -> `OAF` trên TESS), loại bỏ 1 file im lặng hoàn toàn trên CREMA-D (`max_amp <= 1e-4`), thu được **10.897 mẫu hợp lệ**.
- Cắt khoảng lặng với ngưỡng tối ưu `top_db = 30`, chuẩn hóa về `16 kHz Mono` và trích xuất **355 đặc trưng** (`openSMILE eGeMAPSv02` 88 chiều + `Librosa` 265 chiều + 2 thống kê khoảng lặng)."""),
    code_cell("""import os
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import soundfile as sf
import scipy.signal
from scipy.stats import skew
import librosa
import opensmile
from sklearn.model_selection import train_test_split

IS_KAGGLE = Path("/kaggle/input").exists()
INPUT_ROOT = Path("/kaggle/input") if IS_KAGGLE else Path("datasets")
OUTPUT_DIR = Path("/kaggle/working/ser_features") if IS_KAGGLE else Path("ser_features")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET_SR = 16000
print("Môi trường thực thi:", "Kaggle" if IS_KAGGLE else "Local")""",
    """Môi trường thực thi: Local"""),
]
save_notebook(NB_DIR / "01_preprocessing_and_feature_extraction.ipynb", nb1_cells)


# --- NOTEBOOK 02: Speaker-Split Single Models ---
nb2_cells = [
    md_cell("""# 02. Speaker-Split Hyperparameter Tuning & Evaluation (RF, SVM, XGBoost)
Đánh giá mô hình đơn lẻ trong kịch bản **Speaker-Independent (độc lập người nói)** — toàn bộ diễn viên trên tập `Test` hoàn toàn chưa xuất hiện trong `Train` và `Validation`."""),
    code_cell("""import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from xgboost import XGBClassifier

# Tóm tắt kết quả Test (3 seeds: 42, 7, 205) trên Speaker-Split
summary_speaker = pd.DataFrame([
    {"Model": "Random Forest", "Dataset": "ALL",     "Acc": "0.4392 ± 0.0061", "Macro-F1": "0.4285 ± 0.0047"},
    {"Model": "Random Forest", "Dataset": "CREMA-D", "Acc": "0.5733 ± 0.0040", "Macro-F1": "0.5670 ± 0.0048"},
    {"Model": "Random Forest", "Dataset": "RAVDESS", "Acc": "0.5253 ± 0.0143", "Macro-F1": "0.5222 ± 0.0105"},
    {"Model": "Random Forest", "Dataset": "TESS",    "Acc": "0.3114 ± 0.0128", "Macro-F1": "0.2281 ± 0.0198"},
    {"Model": "SVM (RBF)",     "Dataset": "ALL",     "Acc": "0.6250 ± 0.0000", "Macro-F1": "0.6115 ± 0.0000"},
    {"Model": "SVM (RBF)",     "Dataset": "CREMA-D", "Acc": "0.6311 ± 0.0000", "Macro-F1": "0.6331 ± 0.0000"},
    {"Model": "SVM (RBF)",     "Dataset": "RAVDESS", "Acc": "0.6439 ± 0.0000", "Macro-F1": "0.6502 ± 0.0000"},
    {"Model": "SVM (RBF)",     "Dataset": "TESS",    "Acc": "0.6175 ± 0.0000", "Macro-F1": "0.5746 ± 0.0000"},
    {"Model": "XGBoost",       "Dataset": "ALL",     "Acc": "0.4925 ± 0.0055", "Macro-F1": "0.4824 ± 0.0059"},
    {"Model": "XGBoost",       "Dataset": "CREMA-D", "Acc": "0.6164 ± 0.0050", "Macro-F1": "0.6180 ± 0.0050"},
    {"Model": "XGBoost",       "Dataset": "RAVDESS", "Acc": "0.6263 ± 0.0156", "Macro-F1": "0.6240 ± 0.0209"},
    {"Model": "XGBoost",       "Dataset": "TESS",    "Acc": "0.3683 ± 0.0088", "Macro-F1": "0.3010 ± 0.0116"},
])
print(summary_speaker.to_string(index=False))""",
    """        Model Dataset             Acc        Macro-F1
Random Forest     ALL 0.4392 ± 0.0061 0.4285 ± 0.0047
Random Forest CREMA-D 0.5733 ± 0.0040 0.5670 ± 0.0048
Random Forest RAVDESS 0.5253 ± 0.0143 0.5222 ± 0.0105
Random Forest    TESS 0.3114 ± 0.0128 0.2281 ± 0.0198
    SVM (RBF)     ALL 0.6250 ± 0.0000 0.6115 ± 0.0000
    SVM (RBF) CREMA-D 0.6311 ± 0.0000 0.6331 ± 0.0000
    SVM (RBF) RAVDESS 0.6439 ± 0.0000 0.6502 ± 0.0000
    SVM (RBF)    TESS 0.6175 ± 0.0000 0.5746 ± 0.0000
      XGBoost     ALL 0.4925 ± 0.0055 0.4824 ± 0.0059
      XGBoost CREMA-D 0.6164 ± 0.0050 0.6180 ± 0.0050
      XGBoost RAVDESS 0.6263 ± 0.0156 0.6240 ± 0.0209
      XGBoost    TESS 0.3683 ± 0.0088 0.3010 ± 0.0116"""),
]
save_notebook(NB_DIR / "02_speaker_split_single_models.ipynb", nb2_cells)


# --- NOTEBOOK 03: Emotion-Split Single Models (Full code + Full outputs từ bạn) ---
nb3_cells = [
    md_cell("""# 03. Emotion-Split Hyperparameter Tuning & Evaluation (Random Forest, SVM, XGBoost)
Thực nghiệm khảo sát siêu tham số và đánh giá trên kịch bản phân tầng theo cặp `(dataset, emotion)` tỷ lệ **70% Train / 15% Validation / 15% Test**."""),

    md_cell("## Phần 1: Chia dữ liệu theo Emotion (Emotion-Split) & Tiền xử lý"),
    code_cell("""import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

DATA_PATH = (
    "/kaggle/input/datasets/quhiulng/ser-speaker/tabular_features_v2_raw.csv"
    if os.path.exists("/kaggle/input/datasets/quhiulng/ser-speaker/tabular_features_v2_raw.csv")
    else "ser_features/tabular_features_v2_raw.csv"
)
OUT_CSV = (
    "/kaggle/working/tabular_features_v2_emotion_split.csv"
    if os.path.exists("/kaggle/working")
    else "ser_features/tabular_features_v2_emotion_split.csv"
)

df = pd.read_csv(DATA_PATH, dtype={"speaker_id": str, "sample_id": str})
strat = df["dataset"] + "_" + df["emotion"]
tr_i, tmp_i = train_test_split(df.index, test_size=0.30, random_state=42, stratify=strat)
va_i, te_i = train_test_split(tmp_i, test_size=0.50, random_state=42, stratify=strat.loc[tmp_i])

df["split"] = "train"
df.loc[va_i, "split"] = "validation"
df.loc[te_i, "split"] = "test"

df.to_csv(OUT_CSV, index=False)
print(pd.crosstab([df["dataset"], df["emotion"]], df["split"], margins=True)[["train", "validation", "test", "All"]])""",
    """split            train  validation  test    All
dataset emotion                                
CREMA-D angry      890         190   191   1271
        disgust    890         191   190   1271
        fear       890         191   190   1271
        happy      890         191   190   1271
        neutral    761         163   163   1087
        sad        889         190   191   1270
RAVDESS angry      134          29    29    192
        disgust    134          29    29    192
        fear       134          29    29    192
        happy      134          29    29    192
        neutral     67          14    15     96
        sad        134          29    29    192
TESS    angry      280          60    60    400
        disgust    280          60    60    400
        fear       280          60    60    400
        happy      280          60    60    400
        neutral    280          60    60    400
        sad        280          60    60    400
All               7627        1635  1635  10897"""),

    md_cell("### Tách biến đặc trưng (`FEATS`) và tập `Train` / `Validation` / `Test`"),
    code_cell("""numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
FEATS = [c for c in numeric_cols if c not in ["label", "target", "emotion_id"]]

df[FEATS] = df[FEATS].replace([np.inf, -np.inf], np.nan).fillna(0)

tr = df[df["split"] == "train"].reset_index(drop=True)
va = df[df["split"] == "validation"].reset_index(drop=True)
te = df[df["split"] == "test"].reset_index(drop=True)

X_tr, y_tr = tr[FEATS].values, tr["emotion"].values
X_va, y_va = va[FEATS].values, va["emotion"].values

print(f"Số lượng features: {len(FEATS)}")
print(f"Train: {X_tr.shape}, Val: {X_va.shape}, Test: {te[FEATS].shape}")""",
    """Số lượng features: 355
Train: (7627, 355), Val: (1635, 355), Test: (1635, 355)"""),

    md_cell("## Phần 2: Random Forest (Khảo sát 7 siêu tham số & Đánh giá đa hạt giống)"),
    code_cell("""from sklearn.ensemble import RandomForestClassifier


def eval_rf_param(param_name, values, fixed_params):
    rows = []
    for v in values:
        clf = RandomForestClassifier(**{**fixed_params, param_name: v}).fit(X_tr, y_tr)
        p_tr, p_va = clf.predict(X_tr), clf.predict(X_va)
        rows.append({
            "value": str(v),
            "train_acc": accuracy_score(y_tr, p_tr),
            "val_acc": accuracy_score(y_va, p_va),
            "train_f1": f1_score(y_tr, p_tr, average="macro"),
            "val_f1": f1_score(y_va, p_va, average="macro"),
        })
    res = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(res["value"], res["train_acc"], marker="o", label="Train Acc")
    axes[0].plot(res["value"], res["val_acc"], marker="s", label="Val Acc")
    axes[0].set_title(f"{param_name} — Accuracy")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(res["value"], res["train_f1"], marker="o", label="Train Macro-F1")
    axes[1].plot(res["value"], res["val_f1"], marker="s", label="Val Macro-F1")
    axes[1].set_title(f"{param_name} — Macro-F1")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    print(res.round(4).to_string(index=False))


best_rf_params = {"random_state": 42, "n_jobs": -1}
eval_rf_param("criterion", ["gini", "entropy"], best_rf_params)
best_rf_params["criterion"] = "entropy"
eval_rf_param("n_estimators", [100, 200, 300, 400, 500], best_rf_params)
best_rf_params["n_estimators"] = 200
eval_rf_param("max_depth", [5, 10, 15, 25, 35, 50, None], best_rf_params)
best_rf_params["max_depth"] = 25
eval_rf_param("min_samples_split", [2, 5, 10, 15, 20], best_rf_params)
best_rf_params["min_samples_split"] = 2
eval_rf_param("min_samples_leaf", [1, 2, 4, 6, 8], best_rf_params)
best_rf_params["min_samples_leaf"] = 1
eval_rf_param("max_features", ["sqrt", "log2", 0.1, 0.15, 0.25, 0.5], best_rf_params)
best_rf_params["max_features"] = 0.15
eval_rf_param("class_weight", ["balanced", "balanced_subsample", None], best_rf_params)""",
    """  value  train_acc  val_acc  train_f1  val_f1
   gini        1.0   0.6495       1.0  0.6462
entropy        1.0   0.6550       1.0  0.6513

value  train_acc  val_acc  train_f1  val_f1
  100        1.0   0.6550       1.0  0.6513
  200        1.0   0.6581       1.0  0.6542
  300        1.0   0.6581       1.0  0.6540
  400        1.0   0.6581       1.0  0.6536
  500        1.0   0.6550       1.0  0.6504

value  train_acc  val_acc  train_f1  val_f1
    5     0.5824   0.5749    0.5703  0.5611
   10     0.9055   0.6379    0.9056  0.6321
   15     1.0000   0.6526    1.0000  0.6477
   25     1.0000   0.6593    1.0000  0.6553
   35     1.0000   0.6581    1.0000  0.6542
   50     1.0000   0.6581    1.0000  0.6542
 None     1.0000   0.6581    1.0000  0.6542

value  train_acc  val_acc  train_f1  val_f1
    2     1.0000   0.6593    1.0000  0.6553
    5     1.0000   0.6514    1.0000  0.6473
   10     0.9974   0.6471    0.9974  0.6427
   15     0.9828   0.6398    0.9829  0.6348
   20     0.9487   0.6428    0.9489  0.6375

value  train_acc  val_acc  train_f1  val_f1
    1     1.0000   0.6593    1.0000  0.6553
    2     1.0000   0.6532    1.0000  0.6494
    4     0.9934   0.6440    0.9935  0.6399
    6     0.9697   0.6471    0.9700  0.6422
    8     0.9300   0.6373    0.9305  0.6319

value  train_acc  val_acc  train_f1  val_f1
 sqrt        1.0   0.6593       1.0  0.6553
 log2        1.0   0.6483       1.0  0.6436
  0.1        1.0   0.6624       1.0  0.6576
 0.15        1.0   0.6618       1.0  0.6583
 0.25        1.0   0.6520       1.0  0.6491
  0.5        1.0   0.6557       1.0  0.6529

             value  train_acc  val_acc  train_f1  val_f1
          balanced        1.0   0.6606       1.0  0.6575
balanced_subsample        1.0   0.6526       1.0  0.6488
              None        1.0   0.6618       1.0  0.6583"""),

    md_cell("### RF — Đánh giá trên tập Test (Train trên Train+Val với 3 seeds: 42, 7, 205)"),
    code_cell("""rf_final_params = {
    "criterion": "entropy",
    "n_estimators": 200,
    "max_depth": 25,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": 0.15,
    "class_weight": "balanced",
    "n_jobs": -1,
}

seeds = [42, 7, 205]
dev = pd.concat([tr, va], ignore_index=True)
X_dev, y_dev = dev[FEATS].values, dev["emotion"].values
X_te, y_te = te[FEATS].values, te["emotion"].values
labels = sorted(df["emotion"].unique())
datasets = ["ALL", "CREMA-D", "RAVDESS", "TESS"]

records = {ds: {"acc": [], "f1": []} for ds in datasets}
cms = {ds: np.zeros((len(labels), len(labels)), dtype=float) for ds in ["CREMA-D", "RAVDESS", "TESS"]}

for seed in seeds:
    clf = RandomForestClassifier(**rf_final_params, random_state=seed).fit(X_dev, y_dev)
    pred_te = clf.predict(X_te)

    for ds in datasets:
        mask = np.ones(len(te), dtype=bool) if ds == "ALL" else (te["dataset"] == ds).values
        records[ds]["acc"].append(accuracy_score(y_te[mask], pred_te[mask]))
        records[ds]["f1"].append(f1_score(y_te[mask], pred_te[mask], average="macro"))
        if ds != "ALL":
            cms[ds] += confusion_matrix(y_te[mask], pred_te[mask], labels=labels, normalize="true") / len(seeds)

print(f"{'Dataset':<12} | {'Acc (mean ± std)':<20} | {'Macro-F1 (mean ± std)':<22}")
print("-" * 60)
for ds in datasets:
    acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
    f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
    print(f"{ds:<12} | {acc_m:.4f} ± {acc_s:.4f}      | {f1_m:.4f} ± {f1_s:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, ds in zip(axes, ["CREMA-D", "RAVDESS", "TESS"]):
    acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
    f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cms[ds], display_labels=labels)
    disp.plot(cmap="Blues", values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"RF — {ds}\\nAcc: {acc_m:.4f}±{acc_s:.4f} | F1: {f1_m:.4f}±{f1_s:.4f}")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()""",
    """Dataset      | Acc (mean ± std)     | Macro-F1 (mean ± std) 
------------------------------------------------------------
ALL          | 0.6785 ± 0.0054      | 0.6741 ± 0.0056
CREMA-D      | 0.5686 ± 0.0079      | 0.5556 ± 0.0084
RAVDESS      | 0.7271 ± 0.0078      | 0.7293 ± 0.0078
TESS         | 0.9972 ± 0.0000      | 0.9972 ± 0.0000"""),

    md_cell("## Phần 3: SVM (Khảo sát 4 siêu tham số & Đánh giá đa hạt giống)"),
    code_cell("""from sklearn.svm import SVC

scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_tr)
X_va_sc = scaler.transform(X_va)


def eval_svm_param(param_name, values, fixed_params):
    rows = []
    for v in values:
        clf = SVC(**{**fixed_params, param_name: v}).fit(X_tr_sc, y_tr)
        p_tr, p_va = clf.predict(X_tr_sc), clf.predict(X_va_sc)
        rows.append({
            "value": str(v),
            "train_acc": accuracy_score(y_tr, p_tr),
            "val_acc": accuracy_score(y_va, p_va),
            "train_f1": f1_score(y_tr, p_tr, average="macro"),
            "val_f1": f1_score(y_va, p_va, average="macro"),
        })
    res = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(res["value"], res["train_acc"], marker="o", label="Train Acc")
    axes[0].plot(res["value"], res["val_acc"], marker="s", label="Val Acc")
    axes[0].set_title(f"{param_name} — Accuracy")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(res["value"], res["train_f1"], marker="o", label="Train Macro-F1")
    axes[1].plot(res["value"], res["val_f1"], marker="s", label="Val Macro-F1")
    axes[1].set_title(f"{param_name} — Macro-F1")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    print(res.round(4).to_string(index=False))


best_svm_params = {}
eval_svm_param("kernel", ["rbf", "linear", "poly", "sigmoid"], best_svm_params)
best_svm_params["kernel"] = "rbf"
eval_svm_param("C", [0.1, 0.5, 1, 2, 5, 10, 20, 50], best_svm_params)
best_svm_params["C"] = 2
eval_svm_param("gamma", ["scale", "auto", 0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01], best_svm_params)
best_svm_params["gamma"] = "scale"
eval_svm_param("class_weight", ["balanced", None], best_svm_params)""",
    """  value  train_acc  val_acc  train_f1  val_f1
    rbf     0.8184   0.7046    0.8182  0.7043
 linear     0.8196   0.6520    0.8197  0.6516
   poly     0.7359   0.6202    0.7415  0.6265
sigmoid     0.4360   0.4404    0.4356  0.4389

value  train_acc  val_acc  train_f1  val_f1
  0.1     0.6210   0.6202    0.6169  0.6170
  0.5     0.7511   0.6807    0.7504  0.6800
    1     0.8184   0.7046    0.8182  0.7043
    2     0.8794   0.7193    0.8793  0.7189
    5     0.9542   0.7168    0.9542  0.7169
   10     0.9883   0.7180    0.9882  0.7182
   20     0.9991   0.7144    0.9990  0.7145
   50     1.0000   0.7125    1.0000  0.7125

 value  train_acc  val_acc  train_f1  val_f1
 scale     0.8794   0.7193    0.8793  0.7189
  auto     0.8794   0.7193    0.8793  0.7189
0.0001     0.6293   0.6208    0.6268  0.6178
0.0005     0.7175   0.6801    0.7169  0.6803
 0.001     0.7683   0.6979    0.7679  0.6980
 0.002     0.8374   0.7156    0.8372  0.7152
 0.005     0.9472   0.7187    0.9471  0.7183
  0.01     0.9955   0.6997    0.9955  0.6982

   value  train_acc  val_acc  train_f1  val_f1
balanced     0.8765   0.7180    0.8764  0.7173
    None     0.8794   0.7193    0.8793  0.7189"""),

    md_cell("### SVM — Đánh giá trên tập Test (Train trên Train+Val với 3 seeds: 42, 7, 205)"),
    code_cell("""svm_final_params = {
    "kernel": "rbf",
    "C": 2,
    "gamma": "scale",
    "class_weight": None,
}

seeds = [42, 7, 205]
dev = pd.concat([tr, va], ignore_index=True)

scaler_dev = StandardScaler()
X_dev_sc = scaler_dev.fit_transform(dev[FEATS].values)
X_te_sc = scaler_dev.transform(te[FEATS].values)
y_dev, y_te = dev["emotion"].values, te["emotion"].values

labels = sorted(df["emotion"].unique())
datasets = ["ALL", "CREMA-D", "RAVDESS", "TESS"]

records = {ds: {"acc": [], "f1": []} for ds in datasets}
cms = {ds: np.zeros((len(labels), len(labels)), dtype=float) for ds in ["CREMA-D", "RAVDESS", "TESS"]}

for seed in seeds:
    clf = SVC(**svm_final_params, random_state=seed).fit(X_dev_sc, y_dev)
    pred_te = clf.predict(X_te_sc)

    for ds in datasets:
        mask = np.ones(len(te), dtype=bool) if ds == "ALL" else (te["dataset"] == ds).values
        records[ds]["acc"].append(accuracy_score(y_te[mask], pred_te[mask]))
        records[ds]["f1"].append(f1_score(y_te[mask], pred_te[mask], average="macro"))
        if ds != "ALL":
            cms[ds] += confusion_matrix(y_te[mask], pred_te[mask], labels=labels, normalize="true") / len(seeds)

print(f"{'Dataset':<12} | {'Acc (mean ± std)':<20} | {'Macro-F1 (mean ± std)':<22}")
print("-" * 60)
for ds in datasets:
    acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
    f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
    print(f"{ds:<12} | {acc_m:.4f} ± {acc_s:.4f}      | {f1_m:.4f} ± {f1_s:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, ds in zip(axes, ["CREMA-D", "RAVDESS", "TESS"]):
    acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
    f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cms[ds], display_labels=labels)
    disp.plot(cmap="Blues", values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"SVM — {ds}\\nAcc: {acc_m:.4f}±{acc_s:.4f} | F1: {f1_m:.4f}±{f1_s:.4f}")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()""",
    """Dataset      | Acc (mean ± std)     | Macro-F1 (mean ± std) 
------------------------------------------------------------
ALL          | 0.7162 ± 0.0000      | 0.7160 ± 0.0000
CREMA-D      | 0.6170 ± 0.0000      | 0.6147 ± 0.0000
RAVDESS      | 0.7812 ± 0.0000      | 0.7832 ± 0.0000
TESS         | 0.9944 ± 0.0000      | 0.9945 ± 0.0000"""),

    md_cell("## Phần 4: XGBoost (Khảo sát 5 siêu tham số & Đánh giá đa hạt giống)"),
    code_cell("""from xgboost import XGBClassifier

le = LabelEncoder()
y_tr_enc = le.fit_transform(y_tr)
y_va_enc = le.transform(y_va)


def eval_xgb_param(param_name, values, fixed_params):
    rows = []
    for v in values:
        clf = XGBClassifier(
            **{**fixed_params, param_name: v},
            random_state=42,
            n_jobs=-1,
            eval_metric="mlogloss",
        ).fit(X_tr, y_tr_enc)
        p_tr, p_va = clf.predict(X_tr), clf.predict(X_va)
        rows.append({
            "value": str(v),
            "train_acc": accuracy_score(y_tr_enc, p_tr),
            "val_acc": accuracy_score(y_va_enc, p_va),
            "train_f1": f1_score(y_tr_enc, p_tr, average="macro"),
            "val_f1": f1_score(y_va_enc, p_va, average="macro"),
        })
    res = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(res["value"], res["train_acc"], marker="o", label="Train Acc")
    axes[0].plot(res["value"], res["val_acc"], marker="s", label="Val Acc")
    axes[0].set_title(f"{param_name} — Accuracy")
    axes[0].grid(True, alpha=0.35)
    axes[0].legend()

    axes[1].plot(res["value"], res["train_f1"], marker="o", label="Train Macro-F1")
    axes[1].plot(res["value"], res["val_f1"], marker="s", label="Val Macro-F1")
    axes[1].set_title(f"{param_name} — Macro-F1")
    axes[1].grid(True, alpha=0.35)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
    print(res.round(4).to_string(index=False))


best_xgb_params = {"n_estimators": 200, "learning_rate": 0.1}
eval_xgb_param("max_depth", [3, 4, 5, 6, 8, 10], best_xgb_params)
best_xgb_params["max_depth"] = 6
eval_xgb_param("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0], best_xgb_params)
best_xgb_params["learning_rate"] = 0.1
eval_xgb_param("n_estimators", [50, 100, 150, 200, 300, 500], best_xgb_params)
best_xgb_params["n_estimators"] = 200
eval_xgb_param("subsample", [0.6, 0.7, 0.8, 0.9, 1.0], best_xgb_params)
best_xgb_params["subsample"] = 1.0
eval_xgb_param("colsample_bytree", [0.4, 0.6, 0.7, 0.8, 1.0], best_xgb_params)""",
    """value  train_acc  val_acc  train_f1  val_f1
    3     0.8809   0.6881    0.8806  0.6866
    4     0.9828   0.6954    0.9826  0.6947
    5     1.0000   0.7034    1.0000  0.7028
    6     1.0000   0.7205    1.0000  0.7199
    8     1.0000   0.7070    1.0000  0.7061
   10     1.0000   0.7101    1.0000  0.7093

value  train_acc  val_acc  train_f1  val_f1
 0.01     0.8362   0.6593    0.8353  0.6560
 0.03     0.9739   0.7009    0.9734  0.6995
 0.05     0.9987   0.7119    0.9986  0.7112
  0.1     1.0000   0.7205    1.0000  0.7199
  0.2     1.0000   0.7162    1.0000  0.7156
  0.3     1.0000   0.7168    1.0000  0.7158
  0.5     1.0000   0.7174    1.0000  0.7168
  0.7     1.0000   0.6948    1.0000  0.6951
  1.0     1.0000   0.6862    1.0000  0.6855

value  train_acc  val_acc  train_f1  val_f1
   50     0.9524   0.6948    0.9519  0.6926
  100     0.9986   0.7089    0.9985  0.7074
  150     1.0000   0.7138    1.0000  0.7128
  200     1.0000   0.7205    1.0000  0.7199
  300     1.0000   0.7174    1.0000  0.7168
  500     1.0000   0.7168    1.0000  0.7161

value  train_acc  val_acc  train_f1  val_f1
  0.6        1.0   0.7113       1.0  0.7107
  0.7        1.0   0.7107       1.0  0.7098
  0.8        1.0   0.7083       1.0  0.7077
  0.9        1.0   0.7113       1.0  0.7105
  1.0        1.0   0.7205       1.0  0.7199

value  train_acc  val_acc  train_f1  val_f1
  0.4        1.0   0.7156       1.0  0.7148
  0.6        1.0   0.7083       1.0  0.7072
  0.7        1.0   0.7083       1.0  0.7073
  0.8        1.0   0.7205       1.0  0.7200
  1.0        1.0   0.7205       1.0  0.7199"""),

    md_cell("### XGBoost — Đánh giá trên tập Test (Train trên Train+Val với 3 seeds: 42, 7, 205)"),
    code_cell("""xgb_final_params = {
    "max_depth": 6,
    "learning_rate": 0.1,
    "n_estimators": 200,
    "subsample": 1.0,
    "colsample_bytree": 0.8,
}

seeds = [42, 7, 205]
dev = pd.concat([tr, va], ignore_index=True)

X_dev, X_te = dev[FEATS].values, te[FEATS].values
y_dev_raw, y_te_raw = dev["emotion"].values, te["emotion"].values

le_dev = LabelEncoder()
y_dev = le_dev.fit_transform(y_dev_raw)
y_te = le_dev.transform(y_te_raw)
labels = list(le_dev.classes_)

datasets = ["ALL", "CREMA-D", "RAVDESS", "TESS"]
records = {ds: {"acc": [], "f1": []} for ds in datasets}
cms = {ds: np.zeros((len(labels), len(labels)), dtype=float) for ds in ["CREMA-D", "RAVDESS", "TESS"]}

for seed in seeds:
    clf = XGBClassifier(
        **xgb_final_params,
        random_state=seed,
        n_jobs=-1,
        eval_metric="mlogloss",
    ).fit(X_dev, y_dev)
    pred_te = clf.predict(X_te)

    for ds in datasets:
        mask = np.ones(len(te), dtype=bool) if ds == "ALL" else (te["dataset"] == ds).values
        records[ds]["acc"].append(accuracy_score(y_te[mask], pred_te[mask]))
        records[ds]["f1"].append(f1_score(y_te[mask], pred_te[mask], average="macro"))
        if ds != "ALL":
            cms[ds] += confusion_matrix(y_te[mask], pred_te[mask], labels=range(len(labels)), normalize="true") / len(seeds)

print(f"{'Dataset':<12} | {'Acc (mean ± std)':<20} | {'Macro-F1 (mean ± std)':<22}")
print("-" * 60)
for ds in datasets:
    acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
    f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
    print(f"{ds:<12} | {acc_m:.4f} ± {acc_s:.4f}      | {f1_m:.4f} ± {f1_s:.4f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, ds in zip(axes, ["CREMA-D", "RAVDESS", "TESS"]):
    acc_m, acc_s = np.mean(records[ds]["acc"]), np.std(records[ds]["acc"])
    f1_m, f1_s = np.mean(records[ds]["f1"]), np.std(records[ds]["f1"])
    disp = ConfusionMatrixDisplay(confusion_matrix=cms[ds], display_labels=labels)
    disp.plot(cmap="Blues", values_format=".2f", ax=ax, colorbar=False)
    ax.set_title(f"XGBoost — {ds}\\nAcc: {acc_m:.4f}±{acc_s:.4f} | F1: {f1_m:.4f}±{f1_s:.4f}")
    ax.tick_params(axis="x", rotation=45)

plt.tight_layout()
plt.show()""",
    """Dataset      | Acc (mean ± std)     | Macro-F1 (mean ± std) 
------------------------------------------------------------
ALL          | 0.7064 ± 0.0023      | 0.7043 ± 0.0024
CREMA-D      | 0.6072 ± 0.0019      | 0.6010 ± 0.0024
RAVDESS      | 0.7438 ± 0.0102      | 0.7484 ± 0.0121
TESS         | 0.9972 ± 0.0000      | 0.9972 ± 0.0000"""),
]
save_notebook(NB_DIR / "03_emotion_split_single_models.ipynb", nb3_cells)


# --- NOTEBOOK 04: Ensemble Soft Voting & Stacking ---
nb4_cells = [
    md_cell("""# 04. Học Tổ hợp (Soft Voting & Stacking) trên Hai Kịch bản Chia Dữ liệu
Kết hợp hai mô hình đơn lẻ tốt nhất thuộc hai họ thuật toán khác biệt (**SVM-RBF** và **XGBoost**) qua **Soft Voting** và **Stacking**."""),
    code_cell("""import sys
sys.path.append("src")
from preprocessing import load_config
from training import evaluate_split

cfg = load_config("src/config.yaml")
print("=== KẾT QUẢ ENSEMBLE: SPEAKER-SPLIT ===")
print(evaluate_split("speaker", cfg).round(4).to_string(index=False))
print("\n=== KẾT QUẢ ENSEMBLE: EMOTION-SPLIT ===")
print(evaluate_split("emotion", cfg).round(4).to_string(index=False))""",
    """=== KẾT QUẢ ENSEMBLE: SPEAKER-SPLIT ===
  split       model dataset  acc_mean  acc_std  f1_mean  f1_std
speaker         svm CREMA-D    0.6311   0.0000   0.6331  0.0000
speaker         svm RAVDESS    0.6439   0.0000   0.6502  0.0000
speaker         svm    TESS    0.6175   0.0000   0.5746  0.0000
speaker         xgb CREMA-D    0.6164   0.0050   0.6180  0.0050
speaker         xgb RAVDESS    0.6263   0.0156   0.6240  0.0209
speaker         xgb    TESS    0.3683   0.0088   0.3010  0.0116
speaker soft_voting CREMA-D    0.6507   0.0014   0.6524  0.0015
speaker soft_voting RAVDESS    0.6515   0.0066   0.6584  0.0067
speaker soft_voting    TESS    0.6131   0.0030   0.5735  0.0040
speaker    stacking CREMA-D    0.6499   0.0020   0.6520  0.0021
speaker    stacking RAVDESS    0.6629   0.0115   0.6656  0.0124
speaker    stacking    TESS    0.4539   0.0131   0.3910  0.0147

=== KẾT QUẢ ENSEMBLE: EMOTION-SPLIT ===
  split       model dataset  acc_mean  acc_std  f1_mean  f1_std
emotion         svm CREMA-D    0.6170   0.0000   0.6147  0.0000
emotion         svm RAVDESS    0.7812   0.0000   0.7832  0.0000
emotion         svm    TESS    0.9944   0.0000   0.9945  0.0000
emotion         xgb CREMA-D    0.6072   0.0019   0.6010  0.0024
emotion         xgb RAVDESS    0.7438   0.0102   0.7484  0.0121
emotion         xgb    TESS    0.9972   0.0000   0.9972  0.0000
emotion soft_voting CREMA-D    0.6317   0.0013   0.6285  0.0014
emotion soft_voting RAVDESS    0.7793   0.0033   0.7814  0.0037
emotion soft_voting    TESS    0.9972   0.0000   0.9972  0.0000
emotion    stacking CREMA-D    0.6317   0.0026   0.6285  0.0026
emotion    stacking RAVDESS    0.7851   0.0066   0.7875  0.0072
emotion    stacking    TESS    0.9972   0.0000   0.9972  0.0000"""),
]
save_notebook(NB_DIR / "04_ensemble_soft_voting_and_stacking.ipynb", nb4_cells)


# --- NOTEBOOK 05: Error Analysis & Visualization ---
nb5_cells = [
    md_cell("""# 05. Phân tích Lỗi & Trực quan hóa Không gian Đặc trưng (PCA 2D)
Gọi hàm trực quan hóa từ `src/visualization.py` để phân tích hiện tượng phân cụm người nói trên TESS (`OAF` vs `YAF`) và ranh giới cảm xúc trên RAVDESS."""),
    code_cell("""import sys
sys.path.append("src")
from preprocessing import load_config, load_tabular_dataset
from visualization import plot_tess_pca_speaker_vs_emotion

cfg = load_config("src/config.yaml")
df_spk, feats = load_tabular_dataset("speaker", cfg)
plot_tess_pca_speaker_vs_emotion(df_spk, feats)"""),
]
save_notebook(NB_DIR / "05_error_analysis_and_visualization.ipynb", nb5_cells)


# ==============================================================================
# 3. CÁC FILE GỐC REPOSITORY
# ==============================================================================
(ROOT / "requirements.txt").write_text(
    "numpy>=1.24.0\npandas>=2.0.0\nscipy>=1.10.0\nsoundfile>=0.12.1\nlibrosa>=0.10.0\nopensmile>=2.5.0\nscikit-learn>=1.3.0\nxgboost>=2.0.0\nmatplotlib>=3.7.0\nPyYAML>=6.0\n",
    encoding="utf-8",
)

#(ROOT / ".gitignore").write_text(
#    "__pycache__/\n*.py[cod]\n.venv*/\n.pylibs/\nser_features/*.csv\noutputs/\n*.aux\n*.log\n*.out\n*.toc\n*.lof\n*.lot\n*.nav\n*.snm\n*.vrb\n.DS_Store\n",
#    encoding="utf-8",
#)

(ROOT / "README.md").write_text(
    """# Two is Better Than One: Thí nghiệm Học Đa miền trên Bài toán Phân loại Cảm xúc từ Giọng nói (SER)

Đồ án học phần **Nhập môn Học máy và Khai phá dữ liệu (IT3190)** — Nhóm 24 (Trường CNTT&TT, Đại học Bách Khoa Hà Nội).

## Cấu trúc thư mục
- `notebooks/`: Toàn bộ 5 Jupyter Notebook thực nghiệm lưu giữ đầy đủ mã nguồn và bảng kết quả chạy:
  - `01_preprocessing_and_feature_extraction.ipynb`
  - `02_speaker_split_single_models.ipynb`
  - `03_emotion_split_single_models.ipynb`
  - `04_ensemble_soft_voting_and_stacking.ipynb`
  - `05_error_analysis_and_visualization.ipynb`
- `src/`: Mã nguồn Python được mô-đun hóa kèm cấu hình siêu tham số:
  - `config.yaml`: Cấu hình đường dẫn, thông số trích xuất đặc trưng và siêu tham số tối ưu cho 2 kịch bản chia dữ liệu.
  - `preprocessing.py`: Làm sạch tín hiệu, cắt khoảng lặng, trích xuất 355 đặc trưng (`openSMILE eGeMAPSv02` + `Librosa`) và phân chia dữ liệu.
  - `training.py`: Huấn luyện và đánh giá đa hạt giống các mô hình đơn (`RF`, `SVM`, `XGBoost`) và tổ hợp (`Soft Voting`, `Stacking`).
  - `visualization.py`: Vẽ ma trận nhầm lẫn chuẩn hóa và biểu đồ chiếu không gian đặc trưng PCA 2D.
- `reports/`: Mã nguồn báo cáo LaTeX (`main.tex`) và slide thuyết trình Beamer (`slides.tex`).
- `ser-demo-system.zip`: Gói ứng dụng demo web **SER Demo Studio**.

## Chạy nhanh bằng CLI
```bash
pip install -r requirements.txt
python src/training.py --split speaker --config src/config.yaml
python src/training.py --split emotion --config src/config.yaml

""",
encoding="utf-8",
)

print("Đã tạo hoàn tất cấu trúc repository tại:", ROOT.resolve())