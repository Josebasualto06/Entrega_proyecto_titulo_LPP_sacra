"""
shap_analysis_multi.py — SHAP para los TRES modelos base (LR, RF, XGB).

Extensión paralela a shap_analysis.py, que NO se modifica: aquel calcula SHAP solo
para XGBoost M3 y genera las figuras del Seminario. Este produce un parquet por
modelo, con esquema idéntico, para poder comparar las explicaciones entre modelos.

Explainer por familia:
  - XGBoost / RandomForest -> TreeExplainer (exacto para ensambles de árboles).
  - LogisticRegression     -> LinearExplainer (exacto para modelos lineales:
                              phi_j = coef_j * (x_j - E[x_j]); no requiere el
                              muestreo aproximado de KernelExplainer, que sería
                              órdenes de magnitud más lento y además innecesario).

Nota: los tres modelos se evalúan sobre data/splits/test.parquet, que ya viene
escalado e imputado con los artefactos ajustados SOLO en train (export_splits.py).
Es el mismo input con el que fueron entrenados, así que los SHAP son comparables
entre modelos: cambia el modelo, no los datos.

Salidas (mismo esquema que results/shap_values_sacro.parquet):
    results/shap_values_sacro_lr.parquet
    results/shap_values_sacro_rf.parquet
    results/shap_values_sacro_xgb.parquet

Ejecutar:
    python -m src.shap_analysis_multi
"""

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()

SPLITS_DIR = ROOT / cfg["paths"]["splits"]
MODELS_DIR = ROOT / cfg["paths"]["models"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]

# Los tres modelos base del Seminario, con el sufijo de salida de cada uno.
MODELOS = {
    "lr": "lr_baseline.pkl",
    "rf": "rf_baseline.pkl",
    "xgb": "xgb_baseline.pkl",
}


def _cargar(nombre_pkl: str):
    with open(MODELS_DIR / nombre_pkl, "rb") as f:
        obj = pickle.load(f)
    return obj["model"], obj["feature_cols"]


def _a_matriz_clase_positiva(sv) -> np.ndarray:
    """
    Normaliza la salida de shap a una matriz (n_muestras, n_features) de la clase
    positiva. Las versiones de shap difieren: algunas devuelven lista [neg, pos],
    otras un array 3D (n, f, n_clases), otras ya un 2D.
    """
    if isinstance(sv, list):
        return np.asarray(sv[1] if len(sv) > 1 else sv[0])
    sv = np.asarray(sv)
    if sv.ndim == 3:
        return sv[:, :, 1] if sv.shape[2] > 1 else sv[:, :, 0]
    return sv


def calcular(nombre: str, nombre_pkl: str, test: pd.DataFrame) -> pd.DataFrame:
    import shap

    model, feature_cols = _cargar(nombre_pkl)
    X = test[feature_cols].values.astype(np.float32)
    log.info(f"\n[{nombre}] {type(model).__name__} — {X.shape[0]:,} filas x {X.shape[1]} features")

    t0 = time.time()
    if type(model).__name__ == "LogisticRegression":
        # Modelo lineal: LinearExplainer es exacto y no necesita muestreo.
        # El background define E[x_j]; se usa el propio test set (ya escalado).
        # max_samples explícito: por defecto shap submuestrea el background a 100
        # filas para estimar E[x_j]. En un modelo lineal el cálculo es trivial, así
        # que se usa el test set completo y se elimina esa aproximación.
        masker = shap.maskers.Independent(X, max_samples=X.shape[0])
        explainer = shap.LinearExplainer(model, masker)
        sv = explainer.shap_values(X)
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X, check_additivity=False)

    sv = _a_matriz_clase_positiva(sv)
    log.info(f"[{nombre}] SHAP calculado en {time.time() - t0:.1f}s — shape {sv.shape}")

    df = pd.DataFrame(sv, columns=feature_cols)
    df.insert(0, "hadm_id", test["hadm_id"].values)
    df.insert(1, "target_sacro", test["target_sacro"].values)
    return df


def run():
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    log.info(f"Test set: {len(test):,} admisiones")

    for nombre, pkl in MODELOS.items():
        df = calcular(nombre, pkl, test)
        out = RESULTS_DIR / f"shap_values_sacro_{nombre}.parquet"
        df.to_parquet(out, index=False)
        log.info(f"[{nombre}] Guardado: {out.name}  ({out.stat().st_size / 1e6:.1f} MB)")

        # Chequeo de coherencia: el top-5 global por |SHAP| medio debe ser
        # clínicamente plausible, no ruido.
        cols = [c for c in df.columns if c not in ("hadm_id", "target_sacro")]
        top = df[cols].abs().mean().sort_values(ascending=False).head(5)
        log.info(f"[{nombre}] Top-5 por |SHAP| medio: {list(top.index)}")


if __name__ == "__main__":
    run()
