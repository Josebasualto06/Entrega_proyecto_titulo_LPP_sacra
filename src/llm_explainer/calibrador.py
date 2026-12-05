"""
calibrador.py — Persiste el calibrador de Platt de cada modelo, ajustado SOLO en
validación, para que la capa LLM comunique una probabilidad y no un puntaje.

Por qué: los modelos se entrenan con reponderación de clases, así que su salida
ordena pacientes pero no es una probabilidad.  XGBoost sin calibrar predice en
promedio casi el doble de lo observado (results/<versión>/calibracion_utilidad.json).
Hasta ahora el reporte mostraba ese puntaje como "[Riesgo: X%]".

Qué hace:
  1. Ajusta Platt en validación, exactamente como calibracion_utilidad.py
     (regresión logística sin penalización sobre el puntaje recortado).
  2. Lo guarda en models/<versión>/platt_<modelo>.pkl, con el umbral de alerta
     (el de Youden en validación) pasado por el mismo calibrador y la prevalencia
     basal de la cohorte.
  3. Prueba de regresión: aplicado a prueba debe reproducir las cifras de Platt de
     calibracion_utilidad.json.  Si no las reproduce, falla.

Nunca se ajusta sobre prueba.

Salida: models/<versión>/platt_{xgb,rf,lr}.pkl y results/<versión>/llm/calibradores.json

Ejecutar:
    LPP_VERSION=v2_1 python -m src.llm_explainer.calibrador
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging
from calibracion_utilidad import calibracion_slope_intercept

log = setup_logging()
cfg = get_config()
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
MODELS_DIR = ROOT / cfg["paths"]["models"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
MODELOS = {"xgb": ("XGB", "xgb_baseline.pkl"), "rf": ("RF", "rf_baseline.pkl"), "lr": ("LR", "lr_baseline.pkl")}
TOL = 1e-3


def _clip(p):
    return np.clip(p, 1e-6, 1 - 1e-6).reshape(-1, 1)


def main():
    val = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    y_val, y_test = val["target_sacro"].values, test["target_sacro"].values
    metricas = json.loads((RESULTS_DIR / "metrics_baseline.json").read_text(encoding="utf-8"))
    publicado = json.loads((RESULTS_DIR / "calibracion_utilidad.json").read_text(encoding="utf-8"))["modelos"]
    flujo = pd.read_csv(ROOT / "results" / "tables" / "flujo_cohorte.csv", dtype={"paso": str}).set_index("paso")
    prevalencia = float(flujo.loc["5", "admisiones"] / flujo.loc["4", "admisiones"])

    resumen = {"version": cfg["version"], "prevalencia_basal_cohorte": prevalencia, "modelos": {}}
    for clave, (nombre, archivo) in MODELOS.items():
        obj = pickle.load(open(MODELS_DIR / archivo, "rb"))
        modelo, feats = obj["model"], obj["feature_cols"]
        p_val = modelo.predict_proba(val[feats])[:, 1]
        p_test = modelo.predict_proba(test[feats])[:, 1]

        platt = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        platt.fit(_clip(p_val), y_val)
        p_cal = platt.predict_proba(_clip(p_test))[:, 1]

        # Prueba de regresión contra calibracion_utilidad.json
        pub = publicado[nombre]["calibracion"]["platt"]
        pend, inter = calibracion_slope_intercept(y_test, p_cal)
        obtenido = {"prob_media_predicha": float(p_cal.mean()), "pendiente_calibracion": float(pend),
                    "brier": float(brier_score_loss(y_test, p_cal))}
        for k, v in obtenido.items():
            if abs(v - pub[k]) > TOL:
                raise SystemExit(f"{nombre}: el calibrador no reproduce {k} ({v:.5f} vs {pub[k]})")

        umbral = float(metricas[nombre]["test"]["youden_thr"])
        if metricas[nombre]["test"].get("youden_origen") != "validacion":
            raise SystemExit(f"{nombre}: el umbral no viene de validación")
        umbral_cal = float(platt.predict_proba(_clip(np.array([umbral])))[:, 1][0])

        paquete = {"calibrador": platt, "metodo": "platt_validacion", "modelo": archivo,
                   "umbral_crudo": umbral, "umbral_calibrado": umbral_cal,
                   "prevalencia_basal_cohorte": prevalencia, "n_validacion": int(len(y_val)),
                   "version": cfg["version"]}
        with open(MODELS_DIR / f"platt_{clave}.pkl", "wb") as f:
            pickle.dump(paquete, f)
        resumen["modelos"][nombre] = {"archivo": f"platt_{clave}.pkl", "umbral_crudo": umbral,
                                      "umbral_calibrado": umbral_cal, "reproduce_publicado": True,
                                      **{k: round(v, 5) for k, v in obtenido.items()}}
        log.info(f"{nombre}: umbral {umbral:.4f} -> {umbral_cal:.4f} calibrado | media calibrada "
                 f"{obtenido['prob_media_predicha']:.4f} | pendiente {pend:.3f} | reproduce lo publicado")

    out = RESULTS_DIR / "llm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibradores.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
