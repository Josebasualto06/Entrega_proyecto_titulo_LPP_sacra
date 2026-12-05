"""
sensibilidad_temporal.py — ¿Cuánto del rendimiento depende de información que
no estaría disponible al momento de la alerta?

El problema
───────────
El modelo se plantea como alerta temprana: decide con lo observado en las
primeras 48 h de UCI.  Pero dos bloques de variables no cumplen esa promesa:

  B1. DURACIÓN DE ESTANCIA (`los_hosp_hours`, `los_icu_hours`)
      Es la duración TOTAL de la hospitalización y de la estancia en UCI.  Solo
      se conoce al alta.  Además la relación es bidireccional: una LPP prolonga
      la estadía, así que en parte la variable es consecuencia del desenlace y
      no su predictor.  Tras la corrección de la cohorte, `los_hosp_hours` pasó
      a ser la segunda variable más influyente del modelo, lo que vuelve esta
      crítica ineludible.

  B2. DIAGNÓSTICOS DE ALTA POTENCIALMENTE CONCURRENTES O POSTERIORES
      Todas las comorbilidades salen de `diagnoses_icd`, que es codificación de
      alta y no tiene marca de tiempo intra-admisión.  Para las condiciones
      crónicas (diabetes, insuficiencia cardíaca, EPOC, demencia) es razonable
      suponer que precedían al ingreso.  Para estas cinco no lo es:
        · sepsis        — evento agudo que puede ocurrir después de la ventana
        · malnutrition  — con frecuencia se codifica tras la interconsulta de
                          nutrición, que muchas veces la gatilla la propia LPP
        · incontinence  — suele registrarse cuando ya hay lesión perineal/sacra
        · coagulopathy  — evento agudo
        · anemia        — puede ser previa o desarrollarse durante el episodio
      Son las candidatas a "consecuencia del desenlace" más que a factor previo.

Qué hace este script
────────────────────
Entrena la misma configuración de XGBoost sobre las mismas particiones, quitando
cada bloque, y compara contra el modelo completo con las mismas pruebas del
estudio de ablación (DeLong para AUROC, bootstrap pareado para AUPRC).

Cómo se lee el resultado
────────────────────────
  · Si al quitar un bloque el rendimiento NO cae de forma relevante, el modelo
    no dependía de él y la crítica de fuga queda acotada.
  · Si cae mucho, el rendimiento reportado estaba sostenido por información que
    no existe al momento de decidir, y la cifra honesta para una alerta temprana
    es la del modelo estricto.

En ambos casos el resultado es informativo: no se trata de elegir el número más
alto, sino de saber cuál corresponde a la pregunta clínica.

Ejecutar:
    python src/sensibilidad_temporal.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from ablation_study import bootstrap_auprc_diff, delong_test
from train_baseline import compute_metrics
from modelos import as_matrix, make_xgb

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

log = setup_logging()
cfg = get_config()

SPLITS_DIR  = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
SEED = cfg["splits"]["random_seed"]

BLOQUE_ESTANCIA = ["los_hosp_hours", "los_icu_hours"]
BLOQUE_DX_ALTA  = ["sepsis", "malnutrition", "incontinence", "coagulopathy", "anemia"]


def xgb(y_train):
    """El mismo XGBoost del modelo principal (src/modelos.py).  Hasta v2 este
    script construía el suyo, con otro scale_pos_weight y otro n_jobs, y su
    "modelo completo" no coincidía con el publicado."""
    return make_xgb(y_train)


def main():
    feats = json.load(open(SPLITS_DIR / "feature_list.json"))
    tr  = pd.read_parquet(SPLITS_DIR / "train.parquet")
    va  = pd.read_parquet(SPLITS_DIR / "val.parquet")
    te  = pd.read_parquet(SPLITS_DIR / "test.parquet")
    y_tr, y_va, y_te = (d["target_sacro"].values for d in (tr, va, te))

    n_pos, n_neg = int(y_tr.sum()), int((y_tr == 0).sum())
    log.info(f"train={len(y_tr):,} (pos={n_pos})  val={len(y_va):,} (pos={int(y_va.sum())})  "
             f"test={len(y_te):,} (pos={int(y_te.sum())})")

    configs = {
        "completo":        feats,
        "sin_estancia":    [f for f in feats if f not in BLOQUE_ESTANCIA],
        "sin_dx_alta":     [f for f in feats if f not in BLOQUE_DX_ALTA],
        "estricto":        [f for f in feats if f not in BLOQUE_ESTANCIA + BLOQUE_DX_ALTA],
    }

    resultados, probas = {}, {}
    for nombre, cols in configs.items():
        modelo = xgb(y_tr)
        modelo.fit(as_matrix(tr, cols), y_tr)
        p_va = modelo.predict_proba(as_matrix(va, cols))[:, 1]
        p_te = modelo.predict_proba(as_matrix(te, cols))[:, 1]

        m_va = compute_metrics(y_va, p_va)
        # El punto operativo se hereda de validación, igual que en el pipeline principal
        m_te = compute_metrics(y_te, p_te,
                               ext_youden=m_va["youden_thr"],
                               ext_spec80=m_va["thr_spec80"])
        resultados[nombre] = {"n_features": len(cols), "val": m_va, "test": m_te}
        probas[nombre] = p_te

        log.info(f"\n  {nombre:14s} ({len(cols)} features)")
        log.info(f"    Test  AUROC={m_te['auroc']:.4f}  AUPRC={m_te['auprc']:.4f} "
                 f"(lift x{m_te['auprc_lift']})  sens={m_te['sens_at_youden']:.3f} "
                 f"VPP={m_te['ppv_at_youden']:.3f}  alertados={m_te['alert_rate']*100:.1f}%")

    # ── Contrastes contra el modelo completo ──────────────────
    log.info("\n" + "=" * 60)
    log.info("  CONTRASTES CONTRA EL MODELO COMPLETO (test)")
    log.info("=" * 60)

    contrastes = {}
    for nombre in ("sin_estancia", "sin_dx_alta", "estricto"):
        d_auc, z, p_delong = delong_test(y_te, probas["completo"], probas[nombre])
        d_ap, lo, hi, p_boot = bootstrap_auprc_diff(
            y_te, probas["completo"], probas[nombre], n_boot=2000, seed=SEED
        )
        contrastes[nombre] = {
            "delta_auroc": round(float(d_auc), 4), "delong_z": round(float(z), 3),
            "delong_p": round(float(p_delong), 4),
            "delta_auprc": round(float(d_ap), 4),
            "ci_lower": round(float(lo), 4), "ci_upper": round(float(hi), 4),
            "p_boot": round(float(p_boot), 4),
            "perdida_significativa": not (lo <= 0 <= hi),
        }
        log.info(f"\n  completo vs {nombre}")
        log.info(f"    AUROC: {d_auc:+.4f}  z={z:.3f}  p={p_delong:.4f}")
        log.info(f"    AUPRC: {d_ap:+.4f}  IC95%=[{lo:.4f}, {hi:.4f}]  p={p_boot:.4f}")
        log.info("    -> " + ("la pérdida al quitar el bloque es significativa: el modelo "
                              "SÍ dependía de esa información"
                              if not (lo <= 0 <= hi) else
                              "la pérdida no es significativa: el modelo NO dependía "
                              "de forma crítica de ese bloque"))

    salida = {"configuraciones": resultados, "contrastes": contrastes,
              "bloques": {"estancia": BLOQUE_ESTANCIA, "dx_alta": BLOQUE_DX_ALTA}}
    out = RESULTS_DIR / "sensibilidad_temporal.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(salida, f, indent=2, ensure_ascii=False, default=str)

    tabla = pd.DataFrame([
        {"configuracion": k, "n_features": v["n_features"],
         "test_auroc": v["test"]["auroc"], "test_auprc": v["test"]["auprc"],
         "lift": v["test"]["auprc_lift"], "sens": v["test"]["sens_at_youden"],
         "vpp": v["test"]["ppv_at_youden"], "pct_alertados": round(v["test"]["alert_rate"]*100, 1)}
        for k, v in resultados.items()
    ])
    tabla.to_csv(RESULTS_DIR / "sensibilidad_temporal.csv", index=False, encoding="utf-8-sig")
    log.info("\n" + tabla.to_string(index=False))
    log.info(f"\nGuardado: {out}")


if __name__ == "__main__":
    main()
