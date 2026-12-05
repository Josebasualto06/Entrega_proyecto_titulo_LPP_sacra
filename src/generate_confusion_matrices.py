"""
Genera matrices de confusion para los modelos baseline sobre el test set.

Entradas:
  - data/splits/test.parquet
  - models/lr_baseline.pkl
  - models/rf_baseline.pkl
  - models/xgb_baseline.pkl
  - results/metrics_baseline.json

Salidas:
  - results/confusion_matrices_test.csv
  - results/confusion_matrix_xgb_test_youden.csv
  - results/figures/confusion_matrices_test.png

Ejecutar:
  python src/generate_confusion_matrices.py
"""

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from utils import ROOT, get_config


cfg = get_config()
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
MODELS_DIR = ROOT / cfg["paths"]["models"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def rates_from_counts(tn: int, fp: int, fn: int, tp: int) -> dict:
    return {
        "specificity": round(tn / (tn + fp), 6) if (tn + fp) else np.nan,
        "sensitivity_recall": round(tp / (tp + fn), 6) if (tp + fn) else np.nan,
        "precision_ppv": round(tp / (tp + fp), 6) if (tp + fp) else np.nan,
        "npv": round(tn / (tn + fn), 6) if (tn + fn) else np.nan,
        "f1": round((2 * tp) / (2 * tp + fp + fn), 6)
        if (2 * tp + fp + fn)
        else 0.0,
    }


def load_model_artifact(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def main() -> None:
    with open(RESULTS_DIR / "metrics_baseline.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    y_true = test["target_sacro"].astype(int).to_numpy()

    model_files = {
        "LR": MODELS_DIR / "lr_baseline.pkl",
        "RF": MODELS_DIR / "rf_baseline.pkl",
        "XGB": MODELS_DIR / "xgb_baseline.pkl",
    }

    rows = []
    matrices = []

    for model_name, model_path in model_files.items():
        artifact = load_model_artifact(model_path)
        model = artifact["model"]
        feature_cols = artifact["feature_cols"]
        X_test = test[feature_cols].to_numpy(dtype=np.float32)
        y_prob = model.predict_proba(X_test)[:, 1]

        thresholds = [
            ("0.5", 0.5),
            ("Youden", float(metrics[model_name]["test"]["youden_thr"])),
        ]

        for threshold_type, threshold in thresholds:
            y_pred = (y_prob >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(
                y_true, y_pred, labels=[0, 1]
            ).ravel()
            total = tn + fp + fn + tp
            row = {
                "model": model_name,
                "threshold_type": threshold_type,
                "threshold": round(float(threshold), 6),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                **rates_from_counts(int(tn), int(fp), int(fn), int(tp)),
                "n_total": int(total),
                "n_positive": int(tp + fn),
                "n_negative": int(tn + fp),
            }
            rows.append(row)
            matrices.append(
                (model_name, threshold_type, threshold, np.array([[tn, fp], [fn, tp]]))
            )

    summary = pd.DataFrame(rows)
    out_csv = RESULTS_DIR / "confusion_matrices_test.csv"
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")

    xgb_youden = summary[
        (summary["model"] == "XGB") & (summary["threshold_type"] == "Youden")
    ]
    out_xgb = RESULTS_DIR / "confusion_matrix_xgb_test_youden.csv"
    xgb_youden.to_csv(out_xgb, index=False, encoding="utf-8-sig")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), constrained_layout=True)
    for ax, (model_name, threshold_type, threshold, cm) in zip(
        axes.ravel(), matrices
    ):
        ax.imshow(cm, cmap="Blues")
        ax.set_title(f"{model_name} | umbral {threshold_type}\n({threshold:.4f})")
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
        ax.set_xticks([0, 1], ["No sacra", "Sacra"])
        ax.set_yticks([0, 1], ["No sacra", "Sacra"])
        max_value = cm.max()
        for i in range(2):
            for j in range(2):
                color = "white" if cm[i, j] > max_value / 2 else "black"
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]:,}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12,
                )

    fig.suptitle("Matrices de confusion - test set (target_sacro)", fontsize=14)
    out_fig = FIGURES_DIR / "confusion_matrices_test.png"
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(summary.to_string(index=False))
    print("\nGuardado:")
    print(out_csv)
    print(out_xgb)
    print(out_fig)


if __name__ == "__main__":
    main()
