"""
contraste_estricto.py — ¿Cuesta algo usar solo la información disponible a las 48 h?

El modelo "estricto" quita las dos variables de duración total de la estancia y
los cinco diagnósticos de alta: lo que no se conoce a las 48 h de UCI.  En la
etapa 2 solo se comparó en el conjunto de prueba.  Aquí se compara con la misma
CV repetida 5 x 5 que el resto (mismos folds que estabilidad_modelos.py), contra
los valores por fold ya guardados del modelo completo, y con el t corregido.

También se agrega la variante "sin estancia" (solo quita la duración total).

Salidas:
  tables/contraste_estricto_cv_repetida.csv
  estricto_cv_repetida_folds.json

Ejecutar:
    LPP_VERSION=v2_1 python src/contraste_estricto.py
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
from modelos import N_JOBS, as_matrix, make_xgb
from stats.corrected_ttest import corrected_paired_ttest

log = setup_logging()
cfg = get_config()
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
K = int(cfg["entrenamiento"]["cv_folds"])
R = int(cfg["entrenamiento"]["cv_repeticiones"])
SEMILLA = int(cfg["splits"]["random_seed"])
ESTANCIA = ["los_hosp_hours", "los_icu_hours"]
DX_ALTA = ["sepsis", "malnutrition", "anemia", "incontinence", "coagulopathy"]


def main():
    feats = json.load(open(SPLITS_DIR / "feature_list.json", encoding="utf-8"))
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    y = train["target_sacro"].to_numpy().astype(int)
    grupos = train["subject_id"].to_numpy()

    guardado = json.loads((RESULTS_DIR / "cv_repetida_folds.json").read_text(encoding="utf-8"))
    folds = []
    for r in range(R):
        gkf = GroupKFold(n_splits=K, shuffle=True, random_state=SEMILLA + r)
        folds += list(gkf.split(np.zeros((len(train), 1)), y, grupos))
    n1 = [len(tr) for tr, _ in folds]
    n2 = [len(va) for _, va in folds]
    if n1 != guardado["n1"] or n2 != guardado["n2"]:
        raise SystemExit("Los folds no coinciden con los de estabilidad_modelos.py")

    variantes = {
        "XGB_sin_estancia": [f for f in feats if f not in ESTANCIA],
        "XGB_estricto": [f for f in feats if f not in ESTANCIA + DX_ALTA],
    }
    por_fold = {}
    for nombre, cols in variantes.items():
        X = as_matrix(train, cols)
        res = {"auprc": [], "auroc": []}
        t0 = time.time()
        for tr, va in folds:
            m = make_xgb(y[tr])
            m.fit(X[tr], y[tr])
            p = m.predict_proba(X[va])[:, 1]
            res["auprc"].append(float(average_precision_score(y[va], p)))
            res["auroc"].append(float(roc_auc_score(y[va], p)))
        por_fold[nombre] = res
        log.info(f"  {nombre} ({len(cols)} variables): AUPRC {np.mean(res['auprc']):.4f} ({time.time() - t0:.0f} s)")

    ref = guardado["por_fold"]["XGB_M3"]
    # Control: reproducir el modelo completo en el primer fold
    X = as_matrix(train, feats)
    tr, va = folds[0]
    m = make_xgb(y[tr]); m.fit(X[tr], y[tr])
    control = float(average_precision_score(y[va], m.predict_proba(X[va])[:, 1]))
    if abs(control - ref["auprc"][0]) > 1e-9:
        raise SystemExit(f"No se reproduce el fold 1 del modelo completo: {control} vs {ref['auprc'][0]}")

    filas = []
    for nombre in variantes:
        for met in ("auprc", "auroc"):
            r_ = corrected_paired_ttest(ref[met], por_fold[nombre][met], n1, n2)
            filas.append({
                "comparacion": f"XGB_M3 (completo) vs {nombre}", "metrica": met.upper(),
                "media_completo": round(float(np.mean(ref[met])), 4),
                "media_variante": round(float(np.mean(por_fold[nombre][met])), 4),
                "diferencia_media": round(r_["diferencia_media"], 4),
                "p_sin_corregir": round(r_["p_sin_corregir"], 4), "p_corregido": round(r_["p_corregido"], 4),
                "ic95_cor_inf": round(r_["ic95_cor_inf"], 4), "ic95_cor_sup": round(r_["ic95_cor_sup"], 4),
                "gl": r_["gl"],
            })
    (RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(RESULTS_DIR / "tables" / "contraste_estricto_cv_repetida.csv",
                               index=False, encoding="utf-8")
    (RESULTS_DIR / "estricto_cv_repetida_folds.json").write_text(json.dumps(
        {"n_jobs": N_JOBS, "control_fold1_completo": control, "por_fold": por_fold,
         "variables": {k: len(v) for k, v in variantes.items()}}, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("\n" + pd.DataFrame(filas).to_string(index=False))


if __name__ == "__main__":
    main()
