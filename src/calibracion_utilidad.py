"""
calibracion_utilidad.py — Calibración de los puntajes y utilidad clínica.

Por qué existe este script
──────────────────────────
Los tres modelos se entrenan con reponderación de clases (scale_pos_weight en
XGBoost, class_weight balanceado en los otros).  Eso hace que la salida sea un
PUNTAJE DE ORDENAMIENTO, no una probabilidad: el modelo ajusta un problema en el
que la clase positiva pesa como si fuera la mitad de la muestra, así que sus
valores están desplazados hacia arriba respecto de la prevalencia real.

Esto importa por dos razones concretas del proyecto:

  1. La capa de explicación con el modelo de lenguaje comunica el valor como
     porcentaje ("[Riesgo: 93.85%]").  Si el puntaje no está calibrado, ese
     porcentaje no es una probabilidad de desarrollar la lesión y no debería
     comunicarse así a enfermería.
  2. Sin probabilidades calibradas no se puede calcular utilidad clínica: la
     curva de decisión necesita que el umbral de probabilidad tenga significado.

Qué hace
────────
  · Ajusta calibración isotónica y de Platt SOBRE VALIDACIÓN (nunca sobre test).
  · Reporta Brier, pendiente e intercepto de calibración en test, antes y después.
  · Calcula la curva de decisión (net benefit) comparando: modelo calibrado,
    la regla clínica de Braden, tratar a todos y no tratar a nadie.

Net benefit (Vickers y Elkin): NB = TP/n - (FP/n) * (pt / (1 - pt)), donde pt es
el umbral de probabilidad a partir del cual el equipo decidiría intervenir.  El
cociente pt/(1-pt) es el costo relativo que se asigna a un falso positivo
respecto de un falso negativo.

Ejecutar:
    python src/calibracion_utilidad.py
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from sklearn.calibration import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()

DB_PATH     = ROOT / cfg["paths"]["db"]
SPLITS_DIR  = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
MODELS_DIR  = ROOT / cfg["paths"]["models"]

MODELOS = {"XGB": "xgb_baseline.pkl", "RF": "rf_baseline.pkl", "LR": "lr_baseline.pkl"}
UMBRALES_PT = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]


def calibracion_slope_intercept(y, p):
    """Regresión logística de y sobre logit(p).  Ideal: pendiente 1, intercepto 0."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    lr = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
    lr.fit(logit, y)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def net_benefit(y, p, pt):
    """Net benefit de un modelo que interviene cuando p >= pt."""
    n = len(y)
    alerta = (p >= pt).astype(int)
    tp = int(((alerta == 1) & (y == 1)).sum())
    fp = int(((alerta == 1) & (y == 0)).sum())
    return tp / n - (fp / n) * (pt / (1 - pt))


def net_benefit_regla(y, alerta, pt):
    """Net benefit de una regla binaria fija (por ejemplo Braden <= 14)."""
    n = len(y)
    tp = int(((alerta == 1) & (y == 1)).sum())
    fp = int(((alerta == 1) & (y == 0)).sum())
    return tp / n - (fp / n) * (pt / (1 - pt))


def main():
    feats = json.load(open(SPLITS_DIR / "feature_list.json"))
    val   = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test  = pd.read_parquet(SPLITS_DIR / "test.parquet")
    y_val, y_test = val["target_sacro"].values, test["target_sacro"].values

    con = duckdb.connect(str(DB_PATH), read_only=True)
    braden = con.sql("SELECT hadm_id, braden_total FROM ml_features").df()
    con.close()
    braden_test = test[["hadm_id"]].merge(braden, on="hadm_id", how="left")["braden_total"]

    salida = {"n_val": len(y_val), "n_test": len(y_test),
              "prevalencia_test": round(float(y_test.mean()), 4), "modelos": {}}

    for nombre, archivo in MODELOS.items():
        ruta = MODELS_DIR / archivo
        if not ruta.exists():
            log.warning(f"  No existe {archivo}, se omite {nombre}")
            continue
        modelo = pickle.load(open(ruta, "rb"))["model"]

        p_val  = modelo.predict_proba(val[feats])[:, 1]
        p_test = modelo.predict_proba(test[feats])[:, 1]

        # Calibradores ajustados SOLO en validación
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
        platt = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000)
        platt.fit(np.clip(p_val, 1e-6, 1 - 1e-6).reshape(-1, 1), y_val)

        p_iso   = iso.predict(p_test)
        p_platt = platt.predict_proba(np.clip(p_test, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]

        res = {}
        for etiqueta, p in [("sin_calibrar", p_test), ("isotonica", p_iso), ("platt", p_platt)]:
            slope, intercept = calibracion_slope_intercept(y_test, p)
            res[etiqueta] = {
                "brier":              round(float(brier_score_loss(y_test, p)), 5),
                "prob_media_predicha": round(float(p.mean()), 4),
                "fraccion_observada":  round(float(y_test.mean()), 4),
                "pendiente_calibracion": round(slope, 3),
                "intercepto_calibracion": round(intercept, 3),
            }
        log.info(f"\n=== {nombre} — calibración en el conjunto de prueba ===")
        log.info(f"  {'variante':14s} {'Brier':>9s} {'prob media':>11s} "
                 f"{'pendiente':>10s} {'intercepto':>11s}")
        for k, v in res.items():
            log.info(f"  {k:14s} {v['brier']:>9.5f} {v['prob_media_predicha']:>11.4f} "
                     f"{v['pendiente_calibracion']:>10.3f} {v['intercepto_calibracion']:>11.3f}")
        log.info(f"  (fracción realmente observada: {y_test.mean():.4f}; "
                 f"calibración perfecta = pendiente 1, intercepto 0)")

        # Curva de decisión con las probabilidades calibradas por isotónica
        curva = []
        for pt in UMBRALES_PT:
            fila = {
                "umbral_pt":       pt,
                "nb_modelo":       round(net_benefit(y_test, p_iso, pt), 5),
                "nb_tratar_todos": round(float(y_test.mean()) -
                                         (1 - float(y_test.mean())) * (pt / (1 - pt)), 5),
                "nb_no_tratar":    0.0,
            }
            for corte in (18, 14):
                alerta = (braden_test.fillna(99) <= corte).astype(int).values
                fila[f"nb_braden_{corte}"] = round(net_benefit_regla(y_test, alerta, pt), 5)
            curva.append(fila)

        log.info(f"\n  Curva de decisión ({nombre}, probabilidades isotónicas)")
        log.info("  " + pd.DataFrame(curva).to_string(index=False).replace("\n", "\n  "))

        salida["modelos"][nombre] = {"calibracion": res, "curva_decision": curva}

    out = RESULTS_DIR / "calibracion_utilidad.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    log.info(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
