"""
posthoc_friedman.py — Comparación post hoc exploratoria de los tres algoritmos (Bloque 7).

Friedman sobre los AUPRC de regresión logística, bosque aleatorio y XGBoost en los
25 pliegues de la validación cruzada repetida 5 x 5 (results/<v>/cv_repetida_folds.json,
escrito por src/estabilidad_modelos.py).  Si Friedman rechaza, comparaciones pareadas
de Wilcoxon con corrección de Holm (Demšar, 2006).  Además, Holm sobre los p corregidos
de Nadeau-Bengio de las comparaciones de results/<v>/tables/contraste_cv_repetida.csv.

Límites, que se declaran junto al resultado: Demšar plantea estas pruebas para muchos
conjuntos de datos independientes.  Aquí los 25 bloques son pliegues de un solo
conjunto, que comparten datos de entrenamiento: no son independientes y la prueba es
exploratoria.  No reemplaza al t corregido.

Salida: results/<v>/tables/posthoc_friedman.csv

Ejecutar:
    LPP_VERSION=v2_1_estricto python src/posthoc_friedman.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()
RES = ROOT / cfg["paths"]["results"]
MODELOS = ["LR_M3", "RF_M3", "XGB_M3"]


def holm(pvals: dict) -> dict:
    orden = sorted(pvals, key=pvals.get)
    m, acum, out = len(orden), 0.0, {}
    for i, k in enumerate(orden):
        acum = max(acum, min(1.0, (m - i) * pvals[k]))
        out[k] = acum
    return out


def main():
    j = json.loads((RES / "cv_repetida_folds.json").read_text(encoding="utf-8"))["por_fold"]
    X = np.column_stack([j[m]["auprc"] for m in MODELOS])
    chi2, p_f = stats.friedmanchisquare(*X.T)
    rangos = pd.DataFrame(X).rank(axis=1, ascending=False).mean().values
    filas = [{"prueba": "Friedman (3 algoritmos, 25 pliegues)", "comparacion": "LR, RF, XGB",
              "estadistico": round(float(chi2), 4), "p": round(float(p_f), 4), "p_holm": None,
              "rango_medio": "; ".join(f"{m}={r:.2f}" for m, r in zip(MODELOS, rangos))}]
    pares = {}
    for a, b in itertools.combinations(range(3), 2):
        w = stats.wilcoxon(X[:, a], X[:, b])
        pares[f"{MODELOS[a]} vs {MODELOS[b]}"] = (float(w.statistic), float(w.pvalue))
    ph = holm({k: v[1] for k, v in pares.items()})
    for k, (s, p) in pares.items():
        filas.append({"prueba": "Wilcoxon pareado + Holm", "comparacion": k, "estadistico": round(s, 4),
                      "p": round(p, 4), "p_holm": round(ph[k], 4), "rango_medio": None})
    c = pd.read_csv(RES / "tables" / "contraste_cv_repetida.csv")
    c = c[c.metrica == "AUPRC"].dropna(subset=["p_corregido"])
    c = c[np.isfinite(c.t_corregido)]      # sin t finito: configuraciones idénticas (M8 = modelo en el estricto)
    ph2 = holm(dict(zip(c.comparacion, c.p_corregido)))
    for _, r in c.iterrows():
        filas.append({"prueba": "t corregido (Nadeau-Bengio) + Holm", "comparacion": r.comparacion,
                      "estadistico": r.t_corregido, "p": r.p_corregido, "p_holm": round(ph2[r.comparacion], 4),
                      "rango_medio": None})
    out = RES / "tables" / "posthoc_friedman.csv"
    pd.DataFrame(filas).to_csv(out, index=False, encoding="utf-8")
    log.info(f"Friedman chi2={chi2:.3f} p={p_f:.4f}; escrito {out}")


if __name__ == "__main__":
    main()
