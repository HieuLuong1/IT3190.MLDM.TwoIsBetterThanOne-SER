import argparse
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
