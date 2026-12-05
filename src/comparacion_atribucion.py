"""
comparacion_atribucion.py — ¿Los tres modelos explican sus predicciones con las mismas variables?

Reemplaza los análisis de la sección "Comparación de atribución entre modelos" del
informe del seminario, que se hicieron sobre la cohorte v0 sin script versionado
(results/tables/colinealidad_lr_49_pares.csv, discrepancia_3_modelos_lpp_real.md).
Aquí se recalculan sobre la versión indicada por LPP_VERSION, desde archivos.

Qué calcula (conjunto de prueba; umbral de cada modelo elegido en validación):
  1. Importancia global (|SHAP| medio) de cada modelo y solapamiento de sus 10
     variables principales entre pares de modelos.
  2. Solapamiento por caso: para cada positivo real, cuántas de las 5 variables
     principales comparten dos modelos, y en cuántos positivos los tres modelos no
     comparten ninguna.
  3. Colinealidad en la regresión logística: pares de agregaciones de una misma
     medición base (p. ej., albumin_min y albumin_max) con |correlación| > 0,9 en
     entrenamiento y coeficientes de signo opuesto.
  4. Discrepancia de clasificación entre los tres modelos y falsos negativos de
     XGBoost que otro modelo sí detecta.

Salidas en results/<v>/tables/:
  atribucion_top_global.csv, atribucion_solapamiento.csv,
  colinealidad_lr_pares.csv, discrepancia_modelos.csv
y el resumen results/<v>/atribucion_resumen.json.

Ejecutar:
    LPP_VERSION=v2_1_estricto python src/comparacion_atribucion.py
"""

import itertools
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()
SPL = ROOT / cfg["paths"]["splits"]
MOD = ROOT / cfg["paths"]["models"]
RES = ROOT / cfg["paths"]["results"]
TAB = RES / "tables"
TAB.mkdir(parents=True, exist_ok=True)

MODELOS = {"XGB": ("xgb", "xgb_baseline.pkl"), "RF": ("rf", "rf_baseline.pkl"), "LR": ("lr", "lr_baseline.pkl")}
NOMBRE = {"XGB": "XGBoost", "RF": "Bosque aleatorio", "LR": "Regresión logística"}
SUFIJOS = ("_mean", "_std", "_min", "_max", "_median", "_count", "_last", "_slope")
TOP_GLOBAL, TOP_CASO, CORR_MIN = 10, 5, 0.9


def base(var: str) -> str:
    for s in SUFIJOS:
        if var.endswith(s):
            return var[: -len(s)]
    return var


def cargar_modelo(pkl):
    with open(MOD / pkl, "rb") as f:
        obj = pickle.load(f)
    return obj["model"], obj["feature_cols"]


def main():
    metr = json.loads((RES / "metrics_baseline.json").read_text(encoding="utf-8"))
    test = pd.read_parquet(SPL / "test.parquet")
    shap, feats, score, thr = {}, None, {}, {}
    for m, (suf, pkl) in MODELOS.items():
        s = pd.read_parquet(RES / f"shap_values_sacro_{suf}.parquet").set_index("hadm_id")
        cols = [c for c in s.columns if c != "target_sacro"]
        feats = feats or cols
        assert cols == feats, f"Las columnas SHAP de {m} no coinciden con las de los otros modelos"
        shap[m] = s
        modelo, fc = cargar_modelo(pkl)
        assert list(fc) == feats, f"Variables del modelo {m} distintas de las del SHAP"
        X = test[fc].to_numpy(dtype=np.float32)
        score[m] = pd.Series(modelo.predict_proba(X)[:, 1], index=test["hadm_id"].values)
        thr[m] = float(metr[m]["test"]["youden_thr"])
        assert metr[m]["test"]["youden_origen"] == "validacion"
    y = test.set_index("hadm_id")["target_sacro"].astype(int)

    # 1. Importancia global y solapamiento del top-10
    filas, top = [], {}
    for m in MODELOS:
        imp = shap[m][feats].abs().mean().sort_values(ascending=False)
        top[m] = list(imp.index[:TOP_GLOBAL])
        for r, (v, val) in enumerate(imp.head(15).items(), 1):
            filas.append({"modelo": m, "rango": r, "variable": v, "shap_abs_medio": round(float(val), 4),
                          "es_conteo": v.endswith("_count")})
    pd.DataFrame(filas).to_csv(TAB / "atribucion_top_global.csv", index=False)

    # 2. Solapamiento por caso en los positivos reales
    pos = y[y == 1].index
    top_caso = {m: {h: set(shap[m].loc[h, feats].abs().nlargest(TOP_CASO).index) for h in pos} for m in MODELOS}
    sol = []
    for a, b in itertools.combinations(MODELOS, 2):
        comp = [len(top_caso[a][h] & top_caso[b][h]) for h in pos]
        sol.append({"par": f"{a}-{b}", "top10_global_compartidas": len(set(top[a]) & set(top[b])),
                    "top5_por_caso_media": round(float(np.mean(comp)), 2),
                    "top5_por_caso_pct": round(100 * float(np.mean(comp)) / TOP_CASO, 1),
                    "positivos": len(pos)})
    pd.DataFrame(sol).to_csv(TAB / "atribucion_solapamiento.csv", index=False)
    ninguna_comun = sum(1 for h in pos if not (top_caso["XGB"][h] & top_caso["RF"][h] & top_caso["LR"][h]))

    # 3. Colinealidad en la regresión logística
    lr, fc = cargar_modelo(MODELOS["LR"][1])
    coef = pd.Series(lr.coef_.ravel(), index=fc)
    train = pd.read_parquet(SPL / "train.parquet")
    grupos = {}
    for v in fc:
        if v.endswith(SUFIJOS):
            grupos.setdefault(base(v), []).append(v)
    pares = []
    for b, vs in grupos.items():
        if len(vs) < 2:
            continue
        corr = train[vs].astype(float).corr()
        for va, vb in itertools.combinations(vs, 2):
            r = corr.loc[va, vb]
            if abs(r) > CORR_MIN and np.sign(coef[va]) != np.sign(coef[vb]) and coef[va] != 0 and coef[vb] != 0:
                pares.append({"variable_base": b, "variable_A": va, "coef_A": round(float(coef[va]), 4),
                              "variable_B": vb, "coef_B": round(float(coef[vb]), 4), "correlacion": round(float(r), 4)})
    pares = pd.DataFrame(pares).sort_values("correlacion", ascending=False) if pares else pd.DataFrame(
        columns=["variable_base", "variable_A", "coef_A", "variable_B", "coef_B", "correlacion"])
    pares.to_csv(TAB / "colinealidad_lr_pares.csv", index=False)

    # 4. Discrepancia de clasificación
    pred = pd.DataFrame({m: (score[m] >= thr[m]).astype(int) for m in MODELOS})
    unanime = pred.nunique(axis=1) == 1
    disc = pred[~unanime]
    fn_xgb = pred.index[(y == 1) & (pred["XGB"] == 0)]
    fn_xgb_otro = [h for h in fn_xgb if pred.loc[h, ["RF", "LR"]].max() == 1]
    filas = []
    for m in MODELOS:
        fn = pred.index[(y == 1) & (pred[m] == 0)]
        conf = int(sum(score[m][h] < thr[m] / 4 for h in fn))
        filas.append({"modelo": m, "umbral_validacion": round(thr[m], 4), "alertados": int(pred[m].sum()),
                      "falsos_negativos": len(fn), "fn_alta_confianza_bajo_un_cuarto_del_umbral": conf})
    pd.DataFrame(filas).to_csv(TAB / "discrepancia_modelos.csv", index=False)

    resumen = {
        "version": cfg.get("version"),
        "n_test": int(len(y)), "positivos_test": int(y.sum()),
        "top10_global": top,
        "conteos_en_top10": {m: sum(v.endswith("_count") for v in top[m]) for m in MODELOS},
        "solapamiento": sol,
        "positivos_sin_variable_comun_a_los_tres_top5": ninguna_comun,
        "lr_pares_colineales_signo_opuesto": int(len(pares)),
        "lr_umbral_correlacion": CORR_MIN,
        "clasificacion_unanime_pct": round(100 * float(unanime.mean()), 1),
        "admisiones_discrepantes": int((~unanime).sum()),
        "positivos_discrepantes": int(y.loc[disc.index].sum()),
        "fn_xgb": len(fn_xgb), "fn_xgb_detectados_por_otro_modelo": len(fn_xgb_otro),
    }
    (RES / "atribucion_resumen.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    log.info(json.dumps({k: v for k, v in resumen.items() if k not in ("top10_global", "solapamiento")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
