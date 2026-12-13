from pathlib import Path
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
        ax.set_title(f"{model_title} — {ds}\nAcc: {acc_m:.4f}±{acc_s:.4f} | F1: {f1_m:.4f}±{f1_s:.4f}")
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
