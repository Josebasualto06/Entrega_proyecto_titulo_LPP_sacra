"""
charlson_ablacion.py — Etapa 1 del lote v2.1: ¿qué índice de Charlson usa el modelo?

Por qué: la correlación de Spearman entre los pesos de Charlson 1987 y de Quan
2011 es 0,8838 (results/tables/charlson_pesos_comparacion.csv), bajo el 0,98 que
el autor fijó como umbral.  La elección importa, así que la ablación se corre
con las dos versiones (decisión D4).  Esta etapa decide el índice; la etapa 2
(M1-M8, semillas, SHAP, calibración) se corre después sobre el modelo elegido.

Variantes, todas con XGBoost y las 239 variables de v2.1, salvo el índice:
  M3_indice_actual   charlson_score tal como lo calcula db_build.py (pesos mezclados)
  M3_charlson_1987   índice recalculado con pesos de 1987 y jerarquía de severidad
  M3_quan_2011       índice recalculado con pesos de Quan 2011 y jerarquía
  M5_sin_indice      sin charlson_score

Los índices se recalculan desde las 17 binarias, que en los parquet v2.1 están
sin escalar (0/1).  Luego se estandarizan con la media y la desviación de
entrenamiento, como el resto de las numéricas.

Protocolo:
  - CV repetida 5 x 5: GroupKFold(5) por subject_id, barajado con 5 semillas.
    Los mismos folds para las cuatro variantes, para poder parearlas.
  - Ajuste final en entrenamiento completo y evaluación en prueba.
  - t pareado sin corregir y corregido (Nadeau y Bengio; con CV repetida el
    término 1/k pasa a 1/(r*k), Bouckaert y Frank 2004), gl = 24.
  - n_jobs y semillas desde configs/config.yaml (src/modelos.py).

Ejecutar (siempre con la versión v2.1):
    LPP_VERSION=v2_1 python src/charlson_ablacion.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from modelos import N_JOBS, as_matrix, make_xgb, registrar_entorno
from stats.corrected_ttest import corrected_paired_ttest

log = setup_logging()
cfg = get_config()
if cfg["version"] != "v2_1":
    raise SystemExit("Correr con LPP_VERSION=v2_1: esta etapa pertenece al lote v2.1")

SPLITS_DIR = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
TABLES_DIR = RESULTS_DIR / "tables"
K = int(cfg["entrenamiento"]["cv_folds"])
R = int(cfg["entrenamiento"]["cv_repeticiones"])
SEMILLA = int(cfg["splits"]["random_seed"])

# Pesos verificados el 2026-11-09 (results/tables/charlson_pesos_tabla.csv)
CONDICIONES = [
    "myocardial_infarction", "heart_failure", "peripheral_vascular", "cerebrovascular",
    "dementia", "copd", "connective_tissue", "peptic_ulcer", "liver_mild",
    "diabetes_uncomplicated", "diabetes_complicated", "hemiplegia", "renal_disease",
    "malignancy", "liver_severe", "metastatic_cancer", "aids_hiv",
]
PESOS = {
    "charlson_1987": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 6, 6],
    "quan_2011":     [0, 2, 0, 0, 2, 1, 1, 0, 2, 0, 1, 2, 1, 2, 4, 6, 4],
}
JERARQUIAS = [("liver_mild", "liver_severe"),
              ("diabetes_uncomplicated", "diabetes_complicated"),
              ("malignancy", "metastatic_cancer")]


def indice(df: pd.DataFrame, pesos: list) -> pd.Series:
    x = df[CONDICIONES].astype(int).copy()
    for leve, grave in JERARQUIAS:
        x.loc[x[grave] == 1, leve] = 0
    return x.mul(pesos, axis=1).sum(axis=1).astype(float)


def preparar(train, val, test, feats):
    """Devuelve {variante: (X_train, X_val, X_test, columnas)}."""
    variantes = {"M3_indice_actual": (train, val, test, feats)}
    for nombre, pesos in PESOS.items():
        bruto = [indice(d, pesos) for d in (train, val, test)]
        mu, sd = bruto[0].mean(), bruto[0].std(ddof=0)
        copias = []
        for d, b in zip((train, val, test), bruto):
            c = d.copy()
            c["charlson_score"] = (b - mu) / sd
            copias.append(c)
        variantes[f"M3_{nombre}"] = (*copias, feats)
    sin = [f for f in feats if f != "charlson_score"]
    variantes["M5_sin_indice"] = (train, val, test, sin)
    return variantes


def main():
    t0 = time.time()
    feats = json.load(open(SPLITS_DIR / "feature_list.json", encoding="utf-8"))
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    y_tr = train["target_sacro"].values.astype(int)
    y_te = test["target_sacro"].values.astype(int)
    grupos = train["subject_id"].values
    for c in CONDICIONES:
        if not set(np.unique(train[c])) <= {0, 1}:
            raise SystemExit(f"{c} no es binaria en el parquet: no se puede recalcular el índice")

    variantes = preparar(train, val, test, feats)

    # Folds: 5 repeticiones de GroupKFold(5) barajado.  Iguales para todas las variantes.
    folds = []
    for r in range(R):
        gkf = GroupKFold(n_splits=K, shuffle=True, random_state=SEMILLA + r)
        folds += [(r, tr, va) for tr, va in gkf.split(np.zeros((len(train), 1)), y_tr, grupos)]
    n1 = [len(tr) for _, tr, _ in folds]
    n2 = [len(va) for _, _, va in folds]

    por_fold = {v: {"auprc": [], "auroc": []} for v in variantes}
    test_res = {}
    for nombre, (tr_df, va_df, te_df, cols) in variantes.items():
        X = as_matrix(tr_df, cols)
        for i, (r, tr, va) in enumerate(folds):
            t1 = time.time()
            m = make_xgb(y_tr[tr])
            m.fit(X[tr], y_tr[tr])
            p = m.predict_proba(X[va])[:, 1]
            por_fold[nombre]["auprc"].append(float(average_precision_score(y_tr[va], p)))
            por_fold[nombre]["auroc"].append(float(roc_auc_score(y_tr[va], p)))
            if i == 0:
                log.info(f"  {nombre}: un ajuste tarda {time.time() - t1:.1f} s")
        m = make_xgb(y_tr)
        m.fit(X, y_tr)
        p_te = m.predict_proba(as_matrix(te_df, cols))[:, 1]
        test_res[nombre] = {
            "n_variables": len(cols),
            "test_auprc": float(average_precision_score(y_te, p_te)),
            "test_auroc": float(roc_auc_score(y_te, p_te)),
        }
        log.info(f"  {nombre}: CV AUPRC {np.mean(por_fold[nombre]['auprc']):.4f} | "
                 f"prueba AUPRC {test_res[nombre]['test_auprc']:.4f}")

    prevalencia = float(y_te.mean())
    resumen = []
    for nombre in variantes:
        a, b = np.array(por_fold[nombre]["auprc"]), np.array(por_fold[nombre]["auroc"])
        resumen.append({
            "variante": nombre, "n_variables": test_res[nombre]["n_variables"],
            "cv_auprc_media": round(a.mean(), 4), "cv_auprc_sd": round(a.std(ddof=1), 4),
            "cv_auroc_media": round(b.mean(), 4), "cv_auroc_sd": round(b.std(ddof=1), 4),
            "test_auprc": round(test_res[nombre]["test_auprc"], 4),
            "test_auroc": round(test_res[nombre]["test_auroc"], 4),
            "test_lift": round(test_res[nombre]["test_auprc"] / prevalencia, 2),
        })

    pares = [("M5_sin_indice", "M3_indice_actual"), ("M5_sin_indice", "M3_charlson_1987"),
             ("M5_sin_indice", "M3_quan_2011"), ("M3_charlson_1987", "M3_quan_2011"),
             ("M3_charlson_1987", "M3_indice_actual"), ("M3_quan_2011", "M3_indice_actual")]
    contrastes = []
    for a, b in pares:
        for met in ("auprc", "auroc"):
            r_ = corrected_paired_ttest(por_fold[a][met], por_fold[b][met], n1, n2)
            contrastes.append({
                "comparacion": f"{a} vs {b}", "metrica": met.upper(),
                "diferencia_media": round(r_["diferencia_media"], 4),
                "sd_diferencias": round(r_["sd_diferencias"], 4),
                "t_sin_corregir": round(r_["t_sin_corregir"], 3), "p_sin_corregir": round(r_["p_sin_corregir"], 4),
                "t_corregido": round(r_["t_corregido"], 3), "p_corregido": round(r_["p_corregido"], 4),
                "ic95_cor_inf": round(r_["ic95_cor_inf"], 4), "ic95_cor_sup": round(r_["ic95_cor_sup"], 4),
                "gl": r_["gl"], "k_total": r_["k"], "razon_n2_n1": round(r_["razon_n2_n1"], 4),
            })

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(resumen).to_csv(TABLES_DIR / "charlson_ablacion.csv", index=False, encoding="utf-8")
    pd.DataFrame(contrastes).to_csv(TABLES_DIR / "charlson_ablacion_contrastes.csv", index=False, encoding="utf-8")
    entorno = registrar_entorno(RESULTS_DIR / "entorno.json")
    detalle = {
        "protocolo": {
            "cv": f"GroupKFold({K}) por subject_id, barajado, {R} repeticiones "
                  f"(random_state {SEMILLA}..{SEMILLA + R - 1})",
            "modelo": "XGBoost de src/modelos.py (scale_pos_weight exacto, n_jobs fijo)",
            "n_jobs": N_JOBS, "semilla_modelo": SEMILLA,
            "indices": "1987 y Quan 2011 con jerarquía de severidad, sin edad",
        },
        "n1": n1, "n2": n2, "prevalencia_prueba": prevalencia,
        "por_fold": por_fold, "prueba": test_res, "entorno": entorno,
        "segundos": round(time.time() - t0, 1),
    }
    (RESULTS_DIR / "charlson_ablacion_folds.json").write_text(
        json.dumps(detalle, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(f"Listo en {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
