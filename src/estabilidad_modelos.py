"""
estabilidad_modelos.py — Cuánto ruido tiene reentrenar, y contrastes con más
potencia (lote v2.1).

Reemplaza las cifras del §8 de CORRECCION_ETIQUETA_Y_PROTOCOLO.md, que no tenían
código ni archivo detrás.  Tres análisis:

1. CV repetida 5 x 5 (GroupKFold por subject_id, barajado con 5 semillas), con
   los mismos folds para todo: XGBoost con M3, M1 y M8; regresión logística y
   random forest con M3; y Braden crudo, que no se entrena.  t pareado sin
   corregir y corregido (Nadeau y Bengio; gl = 24).
     -> tables/contraste_cv_repetida.csv, cv_repetida_folds.json
2. Cinco semillas de modelo para los tres algoritmos, entrenando en todo el
   conjunto de entrenamiento: métricas en prueba con el umbral de validación.
     -> tables/estabilidad_modelos_semillas.csv (crudo)
        tables/estabilidad_modelos_resumen.csv (media y desviación)
3. Barrido de n_jobs de XGBoost (M3, semilla fija, todo lo demás congelado),
   con el valor 4 repetido para comprobar el determinismo.
     -> tables/barrido_n_jobs.csv

Ejecutar:
    LPP_VERSION=v2_1 python src/estabilidad_modelos.py
"""

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from modelos import N_JOBS, as_matrix, make_lr, make_rf, make_xgb
from stats.corrected_ttest import corrected_paired_ttest
from train_baseline import compute_metrics

log = setup_logging()
cfg = get_config()
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
K = int(cfg["entrenamiento"]["cv_folds"])
R = int(cfg["entrenamiento"]["cv_repeticiones"])
SEMILLA = int(cfg["splits"]["random_seed"])
SEMILLAS = [int(s) for s in cfg["entrenamiento"]["semillas_estabilidad"]]
DX_ALTA = ["sepsis", "malnutrition", "anemia", "incontinence", "coagulopathy"]
N_JOBS_BARRIDO = [1, 2, 4, 8, 16, 4]


def _hash_arboles(modelo) -> str:
    dump = "".join(modelo.get_booster().get_dump(dump_format="json", with_stats=True))
    return hashlib.sha256(dump.encode()).hexdigest()[:16]


def braden_crudo(train: pd.DataFrame) -> np.ndarray:
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    b = con.sql("SELECT hadm_id, braden_total FROM ml_features").df()
    con.close()
    b = train[["hadm_id"]].merge(b, on="hadm_id", how="left")["braden_total"]
    return -b.fillna(99).to_numpy()          # faltante = riesgo mínimo, como braden_clinico.py


def cv_repetida(train, feats, braden_cols, tablas: Path, repeticiones: int):
    y = train["target_sacro"].to_numpy().astype(int)
    grupos = train["subject_id"].to_numpy()
    folds = []
    for r in range(repeticiones):
        gkf = GroupKFold(n_splits=K, shuffle=True, random_state=SEMILLA + r)
        folds += list(gkf.split(np.zeros((len(train), 1)), y, grupos))
    n1 = [len(tr) for tr, _ in folds]
    n2 = [len(va) for _, va in folds]

    m8 = [f for f in feats if f not in DX_ALTA]
    specs = {
        "XGB_M3": (feats, lambda yt: make_xgb(yt)),
        "XGB_M1_Braden": (braden_cols, lambda yt: make_xgb(yt)),
        "XGB_M8_sinDxAlta": (m8, lambda yt: make_xgb(yt)),
        "LR_M3": (feats, lambda yt: make_lr()),
        "RF_M3": (feats, lambda yt: make_rf()),
    }
    por_fold = {k: {"auprc": [], "auroc": []} for k in list(specs) + ["Braden_crudo"]}
    b = braden_crudo(train)
    for tr, va in folds:
        por_fold["Braden_crudo"]["auprc"].append(float(average_precision_score(y[va], b[va])))
        por_fold["Braden_crudo"]["auroc"].append(float(roc_auc_score(y[va], b[va])))
    for nombre, (cols, constructor) in specs.items():
        X = as_matrix(train, cols)
        t0 = time.time()
        for tr, va in folds:
            m = constructor(y[tr])
            m.fit(X[tr], y[tr])
            p = m.predict_proba(X[va])[:, 1]
            por_fold[nombre]["auprc"].append(float(average_precision_score(y[va], p)))
            por_fold[nombre]["auroc"].append(float(roc_auc_score(y[va], p)))
        log.info(f"  CV repetida {nombre}: AUPRC {np.mean(por_fold[nombre]['auprc']):.4f} "
                 f"({time.time() - t0:.0f} s)")

    pares = [("XGB_M3", "XGB_M1_Braden", "hipótesis central"),
             ("XGB_M3", "Braden_crudo", "frente a la práctica clínica"),
             ("XGB_M1_Braden", "Braden_crudo", "cuánto aporta modelar la escala"),
             ("XGB_M3", "XGB_M8_sinDxAlta", "costo de quitar los diagnósticos de alta"),
             ("XGB_M3", "LR_M3", "selección de algoritmo"),
             ("XGB_M3", "RF_M3", "selección de algoritmo"),
             ("RF_M3", "LR_M3", "selección de algoritmo")]
    filas = []
    for a, b_, pregunta in pares:
        for met in ("auprc", "auroc"):
            r_ = corrected_paired_ttest(por_fold[a][met], por_fold[b_][met], n1, n2)
            filas.append({
                "comparacion": f"{a} vs {b_}", "pregunta": pregunta, "metrica": met.upper(),
                "media_a": round(float(np.mean(por_fold[a][met])), 4),
                "media_b": round(float(np.mean(por_fold[b_][met])), 4),
                "diferencia_media": round(r_["diferencia_media"], 4),
                "t_sin_corregir": round(r_["t_sin_corregir"], 3), "p_sin_corregir": round(r_["p_sin_corregir"], 4),
                "t_corregido": round(r_["t_corregido"], 3), "p_corregido": round(r_["p_corregido"], 4),
                "ic95_cor_inf": round(r_["ic95_cor_inf"], 4), "ic95_cor_sup": round(r_["ic95_cor_sup"], 4),
                "gl": r_["gl"], "k_total": r_["k"], "razon_n2_n1": round(r_["razon_n2_n1"], 4),
            })
    pd.DataFrame(filas).to_csv(tablas / "contraste_cv_repetida.csv", index=False, encoding="utf-8")
    detalle = {"protocolo": f"GroupKFold({K}) barajado x {repeticiones} (random_state {SEMILLA}..)",
               "n_jobs": N_JOBS, "n1": n1, "n2": n2, "por_fold": por_fold}
    (tablas.parent / "cv_repetida_folds.json").write_text(
        json.dumps(detalle, ensure_ascii=False, indent=2), encoding="utf-8")


def semillas(train, val, test, feats, tablas: Path, lista):
    y_tr = train["target_sacro"].to_numpy().astype(int)
    y_va = val["target_sacro"].to_numpy().astype(int)
    y_te = test["target_sacro"].to_numpy().astype(int)
    X_tr, X_va, X_te = (as_matrix(d, feats) for d in (train, val, test))
    constructores = {"XGB": lambda s: make_xgb(y_tr, semilla=s),
                     "RF": lambda s: make_rf(semilla=s),
                     "LR": lambda s: make_lr(semilla=s)}
    filas = []
    for s in lista:
        for nombre, cons in constructores.items():
            m = cons(s)
            m.fit(X_tr, y_tr)
            mv = compute_metrics(y_va, m.predict_proba(X_va)[:, 1])
            mt = compute_metrics(y_te, m.predict_proba(X_te)[:, 1],
                                 ext_youden=mv["youden_thr"], ext_spec80=mv["thr_spec80"])
            filas.append({"modelo": nombre, "semilla": s,
                          "test_auprc": mt["auprc"], "test_auroc": mt["auroc"],
                          "test_lift": mt["auprc_lift"], "umbral_validacion": mv["youden_thr"],
                          "alertados_validacion": mv["alert_rate"], "alertados_prueba": mt["alert_rate"],
                          "sensibilidad_prueba": mt["sens_at_youden"],
                          "especificidad_prueba": mt["spec_at_youden"],
                          "vpp_prueba": mt["ppv_at_youden"], "nne_prueba": mt["nne_at_youden"]})
        log.info(f"  semilla {s} lista")
    crudo = pd.DataFrame(filas)
    crudo.to_csv(tablas / "estabilidad_modelos_semillas.csv", index=False, encoding="utf-8")
    metricas = [c for c in crudo.columns if c not in ("modelo", "semilla")]
    resumen = crudo.groupby("modelo")[metricas].agg(["mean", "std"]).round(4)
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen["n_semillas"] = crudo.groupby("modelo").size()
    resumen.reset_index().to_csv(tablas / "estabilidad_modelos_resumen.csv", index=False, encoding="utf-8")


def barrido_n_jobs(train, test, feats, tablas: Path, lista):
    y_tr = train["target_sacro"].to_numpy().astype(int)
    y_te = test["target_sacro"].to_numpy().astype(int)
    X_tr, X_te = as_matrix(train, feats), as_matrix(test, feats)
    filas, ref = [], None
    for i, nj in enumerate(lista):
        t0 = time.time()
        m = make_xgb(y_tr, semilla=SEMILLA, n_jobs=nj)
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        if ref is None:
            ref = p
        filas.append({"orden": i + 1, "n_jobs": nj, "semilla": SEMILLA,
                      "test_auprc": round(float(average_precision_score(y_te, p)), 4),
                      "test_auroc": round(float(roc_auc_score(y_te, p)), 4),
                      "hash_arboles": _hash_arboles(m),
                      "max_dif_prob_vs_primero": float(np.max(np.abs(p - ref))),
                      "segundos": round(time.time() - t0, 1)})
    pd.DataFrame(filas).to_csv(tablas / "barrido_n_jobs.csv", index=False, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true",
                    help="prueba de humo: 1 repetición, 1 semilla, n_jobs 4 dos veces, en una carpeta aparte")
    args = ap.parse_args()

    tablas = RESULTS_DIR / ("_prueba_rapida" if args.rapido else "") / "tables"
    tablas.mkdir(parents=True, exist_ok=True)
    feats = json.load(open(SPLITS_DIR / "feature_list.json", encoding="utf-8"))
    braden_cols = pickle.load(open(SPLITS_DIR / "preprocessing.pkl", "rb"))["braden_cols"]
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")

    t0 = time.time()
    cv_repetida(train, feats, braden_cols, tablas, 1 if args.rapido else R)
    semillas(train, val, test, feats, tablas, SEMILLAS[:1] if args.rapido else SEMILLAS)
    barrido_n_jobs(train, test, feats, tablas, [4, 4] if args.rapido else N_JOBS_BARRIDO)
    log.info(f"Listo en {time.time() - t0:.0f} s -> {tablas}")


if __name__ == "__main__":
    main()
