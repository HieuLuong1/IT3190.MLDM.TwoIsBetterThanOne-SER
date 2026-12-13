from pathlib import Path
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
