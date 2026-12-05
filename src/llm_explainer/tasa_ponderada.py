"""tasa_ponderada.py — Tasa de reportes con inversión ponderada por la prevalencia del conjunto de prueba
(ronda 4, Fase 6.3; no usa el modelo de lenguaje ni entrena nada).

La muestra ampliada es balanceada: 100 admisiones con LPP sacra y 100 sin ella, elegidas al azar del conjunto de
prueba (src/llm_explainer/muestra_ampliada.py), con tres reportes cada una. Su tasa global de reportes con al menos
un factor invertido (41,0 % según la regla de detección) pesa por igual ambas clases, mientras que en el conjunto de
prueba las admisiones con LPP sacra son una minoría.  Este script pondera la tasa de cada clase por su proporción en
el conjunto de prueba del que salió la muestra:

    tasa ponderada = p * tasa(con LPP sacra) + (1 - p) * tasa(sin LPP sacra),   p = n_sacro / n_total (prueba)

Lee:
  results/v2_1_estricto/tables/llm_ampliada_resumen.csv   (reportes con inversión por clase, evaluacion_ampliada.py)
  data/splits_v2_1_estricto/splits_summary.csv            (admisiones y casos del conjunto de prueba)
Escribe:
  results/v2_1_estricto/tables/llm_tasa_ponderada.csv

Uso:
    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto .venv/Scripts/python.exe src/llm_explainer/tasa_ponderada.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import ROOT, get_config

cfg = get_config()
RES = ROOT / cfg["paths"]["results"]
SPL = ROOT / cfg["paths"]["splits"]


def main():
    r = pd.read_csv(RES / "tables" / "llm_ampliada_resumen.csv").set_index("grupo")
    s = pd.read_csv(SPL / "splits_summary.csv").set_index("split")
    n_total, n_pos = int(s.loc["test", "n_total"]), int(s.loc["test", "n_sacro"])
    p = n_pos / n_total
    filas = []
    for grupo in ("Con LPP sacra", "Sin LPP sacra"):
        k, n = int(r.loc[grupo, "reportes_con_inversion_k"]), int(r.loc[grupo, "reportes_con_inversion_n"])
        filas.append({"grupo": grupo, "reportes_con_inversion": k, "reportes": n, "tasa": k / n,
                      "peso": p if grupo == "Con LPP sacra" else 1 - p})
    d = pd.DataFrame(filas)
    ponderada = float((d.tasa * d.peso).sum())
    k_todos, n_todos = int(r.loc["Todos", "reportes_con_inversion_k"]), int(r.loc["Todos", "reportes_con_inversion_n"])
    d = pd.concat([d, pd.DataFrame([
        {"grupo": "Muestra (sin ponderar)", "reportes_con_inversion": k_todos, "reportes": n_todos,
         "tasa": k_todos / n_todos, "peso": None},
        {"grupo": "Ponderada por la prevalencia de prueba", "reportes_con_inversion": None, "reportes": None,
         "tasa": ponderada, "peso": None}])], ignore_index=True)
    d["prevalencia_prueba"] = p
    d["n_prueba"] = n_total
    d["casos_prueba"] = n_pos
    out = RES / "tables" / "llm_tasa_ponderada.csv"
    d.to_csv(out, index=False, encoding="utf-8")
    print(d.to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
