"""
punto_operativo_carga_fija.py — Los tres modelos comparados con la misma carga de alertas.

Por qué: con el umbral de Youden, cada modelo elige su propio punto operativo, y
las diferencias de "detecta más" o "alerta menos" pueden venir del criterio del
umbral y no del modelo.  Aquí se fija la proporción de la unidad que se alerta
(15, 20, 25 y 30 %), se elige el umbral en VALIDACIÓN para cada modelo, y se mide
en prueba cuánto detecta cada uno con esa misma carga.

No entrena nada: usa los modelos ya guardados de la versión indicada.

Salida: tables/punto_operativo_carga_fija.csv

Ejecutar:
    LPP_VERSION=v2_1 python src/punto_operativo_carga_fija.py
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from modelos import as_matrix

log = setup_logging()
cfg = get_config()
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
MODELS_DIR = ROOT / cfg["paths"]["models"]
TABLES_DIR = ROOT / cfg["paths"]["results"] / "tables"
CARGAS = [0.15, 0.20, 0.25, 0.30]


def main():
    val = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    y_va = val["target_sacro"].to_numpy().astype(int)
    y_te = test["target_sacro"].to_numpy().astype(int)
    filas = []
    for nombre, archivo in (("LR", "lr_baseline.pkl"), ("RF", "rf_baseline.pkl"), ("XGB", "xgb_baseline.pkl")):
        obj = pickle.load(open(MODELS_DIR / archivo, "rb"))
        m, cols = obj["model"], obj["feature_cols"]
        p_va = m.predict_proba(as_matrix(val, cols))[:, 1]
        p_te = m.predict_proba(as_matrix(test, cols))[:, 1]
        for carga in CARGAS:
            umbral = float(np.quantile(p_va, 1 - carga))       # elegido en validación
            alerta = p_te >= umbral
            vp = int((alerta & (y_te == 1)).sum())
            filas.append({
                "modelo": nombre, "carga_objetivo": carga, "umbral_validacion": umbral,
                "alertados_prueba": round(float(alerta.mean()), 4),
                "sensibilidad_prueba": round(vp / int(y_te.sum()), 4),
                "vpp_prueba": round(vp / max(int(alerta.sum()), 1), 4),
                "nne_prueba": round(int(alerta.sum()) / max(vp, 1), 2),
                "detectados": vp, "positivos": int(y_te.sum()),
            })
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(filas)
    df.to_csv(TABLES_DIR / "punto_operativo_carga_fija.csv", index=False, encoding="utf-8")
    log.info("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
