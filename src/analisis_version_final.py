"""
analisis_version_final.py — Análisis nuevos de la versión final del informe.

Tres análisis sobre el modelo principal (XGBoost, 231 variables), todos con el
mismo protocolo que el resto del lote (src/modelos.py, n_jobs fijo, semillas de
configs/config.yaml):

  1.1  Pacientes con más de una admisión.
       a) Modelo principal ya entrenado y M1 evaluados sobre la primera admisión
          de cada paciente en prueba (sin reentrenar el modelo principal).
       b) Bootstrap por conglomerados de subject_id para la diferencia de AUPRC
          entre el modelo principal y M1 en prueba, junto al bootstrap por
          admisión que ya reportaba ablation_study.py.
       -> tables/sensibilidad_pacientes_unicos.csv
          tables/bootstrap_conglomerados.csv

  1.2  Ablación del índice de comorbilidad sobre el modelo principal: el modelo
       sin índice frente al mismo modelo más una de tres variantes del índice
       (la del código, Charlson 1987 y Quan 2011).  CV repetida 5 x 5 con los
       mismos pliegues que el resto y t corregido (Nadeau y Bengio).
       -> tables/charlson_ablacion_principal.csv
          tables/charlson_ablacion_principal_contrastes.csv

  1.3  Un solo protocolo de validación: la ablación (M1, M2, M3, M6) en la misma
       CV repetida 5 x 5, con los contrastes M2 vs M1 y M6 vs M3.
       -> tables/ablacion_cv_repetida.csv
          tables/ablacion_cv_repetida_contrastes.csv

Los AUPRC por pliegue de M3 y M1 no se recalculan: se leen de
cv_repetida_folds.json (estabilidad_modelos.py) y se comprueba que el primer
pliegue se reproduce exactamente.

Ejecutar:
    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto python src/analisis_version_final.py
    (opcional: --parte 1.1 | 1.2 | 1.3)
"""

import argparse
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
from modelos import N_JOBS, as_matrix, make_xgb
from stats.corrected_ttest import corrected_paired_ttest
import charlson

log = setup_logging()
cfg = get_config()
if cfg["version"] != "v2_1_estricto":
    raise SystemExit("Correr con LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto")

SPLITS_DIR = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
MODELS_DIR = ROOT / cfg["paths"]["models"]
TABLES_DIR = RESULTS_DIR / "tables"
K = int(cfg["entrenamiento"]["cv_folds"])
R = int(cfg["entrenamiento"]["cv_repeticiones"])
SEMILLA = int(cfg["splits"]["random_seed"])
N_BOOT = 2000


def cargar():
    feats = json.load(open(SPLITS_DIR / "feature_list.json", encoding="utf-8"))
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")
    with open(SPLITS_DIR / "preprocessing.pkl", "rb") as f:
        arts = pickle.load(f)
    return feats, train, test, arts["braden_cols"]


def pliegues(train):
    """Los mismos pliegues que estabilidad_modelos.py (Tabla de contrastes del informe)."""
    y = train["target_sacro"].to_numpy().astype(int)
    grupos = train["subject_id"].to_numpy()
    folds = []
    for r in range(R):
        gkf = GroupKFold(n_splits=K, shuffle=True, random_state=SEMILLA + r)
        folds += list(gkf.split(np.zeros((len(train), 1)), y, grupos))
    n1 = [len(tr) for tr, _ in folds]
    n2 = [len(va) for _, va in folds]
    guardado = json.loads((RESULTS_DIR / "cv_repetida_folds.json").read_text(encoding="utf-8"))
    if n1 != guardado["n1"] or n2 != guardado["n2"]:
        raise SystemExit("Los pliegues no coinciden con los de estabilidad_modelos.py")
    return y, folds, n1, n2, guardado["por_fold"]


def cv(X, y, folds, nombre):
    res = {"auprc": [], "auroc": []}
    t0 = time.time()
    for tr, va in folds:
        m = make_xgb(y[tr])
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        res["auprc"].append(float(average_precision_score(y[va], p)))
        res["auroc"].append(float(roc_auc_score(y[va], p)))
    log.info(f"  {nombre} ({X.shape[1]} variables): AUPRC {np.mean(res['auprc']):.4f} "
             f"({time.time() - t0:.0f} s)")
    return res


def control_m3(train, feats, y, folds, ref):
    X = as_matrix(train, feats)
    tr, va = folds[0]
    m = make_xgb(y[tr])
    m.fit(X[tr], y[tr])
    c = float(average_precision_score(y[va], m.predict_proba(X[va])[:, 1]))
    if abs(c - ref["XGB_M3"]["auprc"][0]) > 1e-9:
        raise SystemExit(f"No se reproduce el pliegue 1 del modelo principal: {c} vs {ref['XGB_M3']['auprc'][0]}")
    log.info("  Control: el pliegue 1 del modelo principal se reproduce exactamente")


def fila_contraste(nombre, met, a, b, n1, n2):
    r_ = corrected_paired_ttest(a, b, n1, n2)
    return {
        "comparacion": nombre, "metrica": met.upper(),
        "media_a": round(float(np.mean(a)), 4), "media_b": round(float(np.mean(b)), 4),
        "diferencia_media": round(r_["diferencia_media"], 4),
        "t_sin_corregir": round(r_["t_sin_corregir"], 3), "p_sin_corregir": round(r_["p_sin_corregir"], 4),
        "t_corregido": round(r_["t_corregido"], 3), "p_corregido": round(r_["p_corregido"], 4),
        "ic95_cor_inf": round(r_["ic95_cor_inf"], 4), "ic95_cor_sup": round(r_["ic95_cor_sup"], 4),
        "gl": r_["gl"], "k_total": r_["k"], "razon_n2_n1": round(r_["razon_n2_n1"], 4),
    }


# ── 1.1 Pacientes con más de una admisión ──────────────────────────────────
def boot_admision(y, p1, p2, seed=42):
    """Idéntico a ablation_study.bootstrap_auprc_diff: remuestrea admisiones."""
    rng = np.random.default_rng(seed)
    n = len(y)
    d = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yt = y[idx]
        if yt.sum() == 0:
            continue
        d.append(average_precision_score(yt, p1[idx]) - average_precision_score(yt, p2[idx]))
    return np.array(d)


def boot_paciente(y, p1, p2, sujetos, seed=42):
    """Remuestrea pacientes con reemplazo; cada paciente entra con todas sus admisiones."""
    rng = np.random.default_rng(seed)
    unicos, inv = np.unique(sujetos, return_inverse=True)
    filas = [np.where(inv == i)[0] for i in range(len(unicos))]
    d = []
    for _ in range(N_BOOT):
        elegidos = rng.integers(0, len(unicos), size=len(unicos))
        idx = np.concatenate([filas[i] for i in elegidos])
        yt = y[idx]
        if yt.sum() == 0:
            continue
        d.append(average_precision_score(yt, p1[idx]) - average_precision_score(yt, p2[idx]))
    return np.array(d)


def resumen_boot(d, observado, unidad, conjunto, n, n_grupos):
    return {
        "conjunto": conjunto, "unidad_remuestreo": unidad, "n_admisiones": n, "n_unidades": n_grupos,
        "remuestreos": len(d), "delta_auprc_observado": round(float(observado), 4),
        "delta_auprc_media_boot": round(float(d.mean()), 4),
        "ic95_inf": round(float(np.percentile(d, 2.5)), 4),
        "ic95_sup": round(float(np.percentile(d, 97.5)), 4),
        "ee_boot": round(float(d.std(ddof=1)), 4),
        "p_bilateral": round(float(2 * min((d <= 0).mean(), (d >= 0).mean())), 4),
    }


def parte_1_1(feats, train, test, braden_cols):
    log.info("1.1 Pacientes con más de una admisión")
    y_tr = train["target_sacro"].to_numpy().astype(int)
    y = test["target_sacro"].to_numpy().astype(int)
    with open(MODELS_DIR / "xgb_baseline.pkl", "rb") as f:
        guardado = pickle.load(f)
    if list(guardado["feature_cols"]) != list(feats):
        raise SystemExit("El modelo guardado no usa la lista de variables vigente")
    p3 = guardado["model"].predict_proba(as_matrix(test, feats))[:, 1]

    # M1 no se guarda en disco: se reentrena con la misma definición (determinista)
    m1 = make_xgb(y_tr)
    m1.fit(as_matrix(train, braden_cols), y_tr)
    p1 = m1.predict_proba(as_matrix(test, braden_cols))[:, 1]

    abl = json.loads((RESULTS_DIR / "ablation_braden.json").read_text(encoding="utf-8"))["results"]
    for nombre, p, clave in (("M3", p3, "M3_Completo_XGB"), ("M1", p1, "M1_Braden_XGB")):
        ap = round(float(average_precision_score(y, p)), 4)
        if abs(ap - abl[clave]["test"]["auprc"]) > 5e-5:
            raise SystemExit(f"{nombre} no reproduce el AUPRC de prueba publicado: {ap}")
    log.info("  Control: M3 y M1 reproducen el AUPRC de prueba de ablation_braden.json")

    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    adm = con.sql("SELECT hadm_id, admittime FROM cohort_lpp").df()
    con.close()
    t = test[["subject_id", "hadm_id"]].merge(adm, on="hadm_id", how="left")
    if t["admittime"].isna().any():
        raise SystemExit("Hay admisiones de prueba sin fecha de ingreso")
    orden = t.sort_values(["subject_id", "admittime", "hadm_id"])
    primera = np.zeros(len(t), dtype=bool)
    primera[orden.groupby("subject_id").head(1).index.to_numpy()] = True

    filas = []
    for conjunto, mask in (("todas las admisiones", np.ones(len(t), dtype=bool)),
                           ("primera admisión de cada paciente", primera)):
        prev = float(y[mask].mean())
        for nombre, p in (("M3 (modelo principal)", p3), ("M1 (solo Braden)", p1)):
            ap = float(average_precision_score(y[mask], p[mask]))
            filas.append({
                "conjunto": conjunto, "modelo": nombre, "n_admisiones": int(mask.sum()),
                "n_pacientes": int(t.loc[mask, "subject_id"].nunique()),
                "positivos": int(y[mask].sum()), "prevalencia": round(prev, 4),
                "auroc": round(float(roc_auc_score(y[mask], p[mask])), 4),
                "auprc": round(ap, 4), "razon_auprc_prevalencia": round(ap / prev, 2),
            })
    pd.DataFrame(filas).to_csv(TABLES_DIR / "sensibilidad_pacientes_unicos.csv", index=False, encoding="utf-8")
    log.info("\n" + pd.DataFrame(filas).to_string(index=False))

    sujetos = t["subject_id"].to_numpy()
    obs = average_precision_score(y, p3) - average_precision_score(y, p1)
    obs1 = average_precision_score(y[primera], p3[primera]) - average_precision_score(y[primera], p1[primera])
    boots = [
        resumen_boot(boot_admision(y, p3, p1), obs, "admisión", "todas las admisiones",
                     len(y), len(y)),
        resumen_boot(boot_paciente(y, p3, p1, sujetos), obs, "paciente (conglomerado)",
                     "todas las admisiones", len(y), len(np.unique(sujetos))),
        resumen_boot(boot_admision(y[primera], p3[primera], p1[primera]), obs1, "admisión = paciente",
                     "primera admisión de cada paciente", int(primera.sum()), int(primera.sum())),
    ]
    ref = json.loads((RESULTS_DIR / "ablation_braden.json").read_text(encoding="utf-8"))[
        "statistical_tests"]["M3_Completo_XGB_vs_M1_Braden_XGB"]
    if abs(boots[0]["ic95_inf"] - ref["boot_ci_lower"]) > 5e-5 or abs(boots[0]["ic95_sup"] - ref["boot_ci_upper"]) > 5e-5:
        raise SystemExit(f"El bootstrap por admisión no reproduce el publicado: {boots[0]} vs {ref}")
    log.info("  Control: el bootstrap por admisión reproduce el IC publicado")
    pd.DataFrame(boots).to_csv(TABLES_DIR / "bootstrap_conglomerados.csv", index=False, encoding="utf-8")
    log.info("\n" + pd.DataFrame(boots).to_string(index=False))


# ── 1.2 Índice de comorbilidad sobre el modelo principal ───────────────────
def parte_1_2(feats, train, test, y, folds, n1, n2, ref):
    log.info("1.2 Ablación del índice de comorbilidad sobre el modelo principal")
    if "charlson_score" in feats:
        raise SystemExit("La lista de variables del modelo principal no debería tener el índice")
    y_te = test["target_sacro"].to_numpy().astype(int)
    prev = float(y_te.mean())

    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    base = con.sql("SELECT hadm_id, charlson_score FROM ml_features").df()
    con.close()

    def indices(df):
        cod = df[["hadm_id"]].merge(base, on="hadm_id", how="left")["charlson_score"].astype(float)
        if cod.isna().any():
            raise SystemExit("Hay admisiones sin charlson_score en la base")
        # Control: el índice de la base es la suma con los pesos "actual", sin jerarquía
        if not np.allclose(cod.to_numpy(), charlson.indice(df, "actual", jerarquia=False).to_numpy()):
            raise SystemExit("El índice de la base no coincide con los pesos 'actual'")
        return {"indice_codigo": cod.to_numpy(),
                "charlson_1987": charlson.indice(df, "charlson_1987").to_numpy(),
                "quan_2011": charlson.indice(df, "quan_2011").to_numpy()}

    i_tr, i_te = indices(train), indices(test)
    X_tr, X_te = as_matrix(train, feats), as_matrix(test, feats)

    por_fold = {"sin_indice": ref["XGB_M3"]}
    prueba = {}
    m = make_xgb(y)
    m.fit(X_tr, y)
    p = m.predict_proba(X_te)[:, 1]
    prueba["sin_indice"] = (len(feats), float(average_precision_score(y_te, p)), float(roc_auc_score(y_te, p)))

    for nombre in ("indice_codigo", "charlson_1987", "quan_2011"):
        mu, sd = i_tr[nombre].mean(), i_tr[nombre].std(ddof=0)
        Xa = np.column_stack([X_tr, ((i_tr[nombre] - mu) / sd).astype(np.float32)])
        Xb = np.column_stack([X_te, ((i_te[nombre] - mu) / sd).astype(np.float32)])
        por_fold[nombre] = cv(Xa, y, folds, nombre)
        m = make_xgb(y)
        m.fit(Xa, y)
        p = m.predict_proba(Xb)[:, 1]
        prueba[nombre] = (Xa.shape[1], float(average_precision_score(y_te, p)), float(roc_auc_score(y_te, p)))

    resumen = []
    for nombre, (nv, ap, au) in prueba.items():
        a, b = np.array(por_fold[nombre]["auprc"]), np.array(por_fold[nombre]["auroc"])
        resumen.append({
            "variante": nombre, "n_variables": nv,
            "cv_auprc_media": round(a.mean(), 4), "cv_auprc_sd": round(a.std(ddof=1), 4),
            "cv_auroc_media": round(b.mean(), 4), "cv_auroc_sd": round(b.std(ddof=1), 4),
            "test_auprc": round(ap, 4), "test_auroc": round(au, 4),
            "test_razon_auprc_prevalencia": round(ap / prev, 2),
        })
    contrastes = []
    for nombre in ("indice_codigo", "charlson_1987", "quan_2011"):
        for met in ("auprc", "auroc"):
            contrastes.append(fila_contraste(f"sin_indice vs {nombre}", met,
                                             por_fold["sin_indice"][met], por_fold[nombre][met], n1, n2))
    pd.DataFrame(resumen).to_csv(TABLES_DIR / "charlson_ablacion_principal.csv", index=False, encoding="utf-8")
    pd.DataFrame(contrastes).to_csv(TABLES_DIR / "charlson_ablacion_principal_contrastes.csv",
                                    index=False, encoding="utf-8")
    (RESULTS_DIR / "charlson_ablacion_principal_folds.json").write_text(json.dumps(
        {"n_jobs": N_JOBS, "n1": n1, "n2": n2, "por_fold": por_fold}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    log.info("\n" + pd.DataFrame(resumen).to_string(index=False))
    log.info("\n" + pd.DataFrame(contrastes).to_string(index=False))
    sig = [c for c in contrastes if c["p_corregido"] < 0.05]
    if sig:
        log.warning("ATENCIÓN: hay variantes del índice con diferencia significativa: "
                    + "; ".join(f"{c['comparacion']} ({c['metrica']}, p = {c['p_corregido']})" for c in sig))
    else:
        log.info("  Ninguna variante del índice difiere significativamente del modelo sin índice")


# ── 1.3 Ablación en la CV repetida ─────────────────────────────────────────
def parte_1_3(feats, train, test, braden_cols, y, folds, n1, n2, ref):
    log.info("1.3 Ablación en la CV repetida 5 x 5")
    comorb = [c for c in charlson.CONDICIONES if c in feats]
    conjuntos = {
        "M1": braden_cols,
        "M2": [c for c in feats if c not in braden_cols],
        "M3": feats,
        "M6": [c for c in feats if c not in comorb],
    }
    por_fold = {"M1": ref["XGB_M1_Braden"], "M3": ref["XGB_M3"]}
    for nombre in ("M2", "M6"):
        por_fold[nombre] = cv(as_matrix(train, conjuntos[nombre]), y, folds, nombre)

    abl = json.loads((RESULTS_DIR / "ablation_braden.json").read_text(encoding="utf-8"))["results"]
    claves = {"M1": "M1_Braden_XGB", "M2": "M2_noBraden_XGB", "M3": "M3_Completo_XGB", "M6": "M6_sinBinarias_XGB"}
    descripcion = {"M1": "Solo Braden", "M2": "Sin Braden", "M3": "Modelo principal", "M6": "Sin comorbilidades"}
    filas = []
    for nombre, cols in conjuntos.items():
        a, b = np.array(por_fold[nombre]["auprc"]), np.array(por_fold[nombre]["auroc"])
        te = abl[claves[nombre]]["test"]
        if abl[claves[nombre]]["n_feats"] != len(cols):
            raise SystemExit(f"{nombre}: el número de variables no coincide con ablation_braden.json")
        filas.append({
            "configuracion": nombre, "descripcion": descripcion[nombre], "n_variables": len(cols),
            "cv_auprc_media": round(a.mean(), 4), "cv_auprc_sd": round(a.std(ddof=1), 4),
            "cv_auroc_media": round(b.mean(), 4), "cv_auroc_sd": round(b.std(ddof=1), 4),
            "test_auroc": te["auroc"], "test_auprc": te["auprc"], "test_razon_auprc_prevalencia": te["auprc_lift"],
        })
    contrastes = []
    for a, b in (("M2", "M1"), ("M3", "M6"), ("M3", "M2")):
        for met in ("auprc", "auroc"):
            contrastes.append(fila_contraste(f"{a} vs {b}", met, por_fold[a][met], por_fold[b][met], n1, n2))
    pd.DataFrame(filas).to_csv(TABLES_DIR / "ablacion_cv_repetida.csv", index=False, encoding="utf-8")
    pd.DataFrame(contrastes).to_csv(TABLES_DIR / "ablacion_cv_repetida_contrastes.csv", index=False, encoding="utf-8")
    (RESULTS_DIR / "ablacion_cv_repetida_folds.json").write_text(json.dumps(
        {"n_jobs": N_JOBS, "n1": n1, "n2": n2, "por_fold": por_fold,
         "variables": {k: len(v) for k, v in conjuntos.items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("\n" + pd.DataFrame(filas).to_string(index=False))
    log.info("\n" + pd.DataFrame(contrastes).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parte", choices=["1.1", "1.2", "1.3", "todo"], default="todo")
    args = ap.parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    feats, train, test, braden_cols = cargar()
    if args.parte in ("1.1", "todo"):
        parte_1_1(feats, train, test, braden_cols)
    if args.parte in ("1.2", "1.3", "todo"):
        y, folds, n1, n2, ref = pliegues(train)
        control_m3(train, feats, y, folds, ref)
        if args.parte in ("1.2", "todo"):
            parte_1_2(feats, train, test, y, folds, n1, n2, ref)
        if args.parte in ("1.3", "todo"):
            parte_1_3(feats, train, test, braden_cols, y, folds, n1, n2, ref)


if __name__ == "__main__":
    main()
