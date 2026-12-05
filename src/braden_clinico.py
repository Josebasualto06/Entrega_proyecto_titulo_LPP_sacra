"""
braden_clinico.py — Línea base clínica real: la escala de Braden tal como se usa.

Por qué existe este script
──────────────────────────
La configuración M1 "Braden-solo" del estudio de ablación NO es la escala de
Braden: es un modelo de machine learning entrenado con 20 variables derivadas de
Braden (las seis subescalas con su último valor y su conteo de mediciones, el
puntaje total y las banderas de ausencia).  Ese modelo puede aprender, por
ejemplo, que "a este paciente le midieron Braden muchas veces" es informativo,
cosa que la escala no hace.

La comparación que le interesa a un clínico es contra el instrumento tal como se
aplica en la unidad: el puntaje total, con un punto de corte.  Este script
calcula esa línea base:

  · Como ordenador de riesgo: AUROC y AUPRC usando -braden_total (menor Braden
    implica mayor riesgo, de ahí el signo negativo).
  · Como regla de decisión: sensibilidad, especificidad, VPP, número necesario a
    evaluar y carga de alertas en los puntos de corte habituales (<=18 riesgo
    leve, <=16, <=14 moderado, <=12 alto).

Se reporta sobre el conjunto de prueba, con los valores CRUDOS de la base (no
los estandarizados de los parquet), y se declara cuántas admisiones no tienen
Braden registrado en la ventana de 48 h, porque esa ausencia también es un
resultado: una escala que no está registrada no puede usarse para decidir.

Ejecutar:
    python src/braden_clinico.py
"""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()

DB_PATH     = ROOT / cfg["paths"]["db"]
SPLITS_DIR  = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]

CORTES = [18, 16, 14, 12]


def punto_de_corte(y, braden, corte):
    """Regla clínica: alerta si braden_total <= corte."""
    alerta = (braden <= corte).astype(int)
    tp = int(((alerta == 1) & (y == 1)).sum())
    fp = int(((alerta == 1) & (y == 0)).sum())
    fn = int(((alerta == 0) & (y == 1)).sum())
    tn = int(((alerta == 0) & (y == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    ppv  = tp / (tp + fp) if (tp + fp) else 0.0
    return {
        "corte": f"<= {corte}",
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "sensibilidad":   round(sens, 4),
        "especificidad":  round(spec, 4),
        "vpp":            round(ppv, 4),
        "nne":            round(1 / ppv, 1) if ppv else None,
        "pct_alertados":  round(100 * (tp + fp) / len(y), 1),
    }


def main():
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")[["hadm_id", "target_sacro"]]

    con = duckdb.connect(str(DB_PATH), read_only=True)
    crudo = con.sql("SELECT hadm_id, braden_total FROM ml_features").df()
    con.close()

    df = test.merge(crudo, on="hadm_id", how="left")
    n_total    = len(df)
    n_sin      = int(df["braden_total"].isna().sum())
    prevalencia = float(df["target_sacro"].mean())

    log.info(f"Conjunto de prueba: {n_total:,} admisiones, "
             f"{int(df['target_sacro'].sum())} positivos (prevalencia {prevalencia*100:.2f} %)")
    log.info(f"Sin Braden registrado en la ventana de 48 h: {n_sin} "
             f"({100*n_sin/n_total:.1f} %)")

    # ── Braden como ordenador de riesgo (solo casos con Braden) ──
    comp = df.dropna(subset=["braden_total"])
    y    = comp["target_sacro"].values
    score = -comp["braden_total"].values          # menor Braden => mayor riesgo
    auroc = float(roc_auc_score(y, score))
    auprc = float(average_precision_score(y, score))
    prev_comp = float(y.mean())

    log.info("\n=== Braden crudo como ordenador de riesgo (casos con Braden) ===")
    log.info(f"  n={len(y):,}  positivos={int(y.sum())}  prevalencia={prev_comp*100:.2f} %")
    log.info(f"  AUROC = {auroc:.4f}")
    log.info(f"  AUPRC = {auprc:.4f}  (azar = {prev_comp:.4f}, lift x{auprc/prev_comp:.2f})")

    # ── Braden como regla de decisión ────────────────────────────
    # Las admisiones sin Braden se cuentan como NO alertadas: es lo que
    # ocurriría en la práctica si la escala no está registrada.
    y_all   = df["target_sacro"].values
    braden  = df["braden_total"].fillna(99).values     # 99 => nunca alerta
    filas = [punto_de_corte(y_all, braden, c) for c in CORTES]
    tabla = pd.DataFrame(filas)

    log.info("\n=== Braden como regla de decisión (toda la cohorte de prueba) ===")
    log.info("\n" + tabla.to_string(index=False))

    salida = {
        "n_test": n_total,
        "n_positivos": int(df["target_sacro"].sum()),
        "prevalencia": round(prevalencia, 4),
        "n_sin_braden": n_sin,
        "pct_sin_braden": round(100 * n_sin / n_total, 2),
        "ordenador_de_riesgo": {
            "n": int(len(y)),
            "n_positivos": int(y.sum()),
            "prevalencia": round(prev_comp, 4),
            "auroc": round(auroc, 4),
            "auprc": round(auprc, 4),
            "auprc_lift": round(auprc / prev_comp, 2),
        },
        "puntos_de_corte": filas,
    }
    out = RESULTS_DIR / "braden_clinico_test.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False)
    tabla.to_csv(RESULTS_DIR / "braden_clinico_cortes.csv", index=False, encoding="utf-8-sig")
    log.info(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
