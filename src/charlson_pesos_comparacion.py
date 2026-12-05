"""
charlson_pesos_comparacion.py — ¿Importa con qué pesos se calcula charlson_score?

Contexto: db_build.py calcula charlson_score con una mezcla de pesos de Charlson
(1987) y de Quan (2011), como suma simple de las binarias, sin jerarquías de
severidad ni ajuste por edad.  Antes de decidir los pesos (decisión del autor,
D4), se mide si la elección cambia el orden de los pacientes.  Si la correlación
de Spearman entre las versiones 1987 y Quan 2011 supera 0,98, la elección es
inmaterial y la ablación M5 decide si el índice se queda.

No entrena nada.  Lee la tabla comorbidities (solo lectura) para las admisiones
de ml_features (la cohorte v2).

Fuentes de los pesos (verificadas el 2026-11-09):
  - Charlson 1987: mimic-code, mimic-iv/concepts/comorbidity/charlson.sql
    (https://github.com/MIT-LCP/mimic-code).  Ese script además suma un puntaje
    de edad y aplica jerarquías con GREATEST.
  - Quan 2011: HDR UK Phenotype Library, PH1657
    (https://phenotypes.healthdatagateway.org/phenotypes/PH1657/detail/), que
    los toma del paquete R comorbidity.  Fuente secundaria: falta contrastarla
    con la tabla del artículo (Am J Epidemiol 2011;173(6):676-682).

Salidas:
  results/tables/charlson_pesos_tabla.csv        pesos por condición y fuente
  results/tables/charlson_pesos_comparacion.csv  Spearman y cambios entre versiones

Ejecutar:
    python src/charlson_pesos_comparacion.py
"""

import sys
from itertools import combinations
from pathlib import Path

import duckdb
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()
TABLES_DIR = ROOT / cfg["paths"]["results"] / "tables"

CONDICIONES = [
    "myocardial_infarction", "heart_failure", "peripheral_vascular", "cerebrovascular",
    "dementia", "copd", "connective_tissue", "peptic_ulcer", "liver_mild",
    "diabetes_uncomplicated", "diabetes_complicated", "hemiplegia", "renal_disease",
    "malignancy", "liver_severe", "metastatic_cancer", "aids_hiv",
]

PESOS = {
    # Lo que usa hoy db_build.py (función build_comorbidities_sql)
    "codigo_actual": [0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 2, 2, 1, 2, 3, 6, 6],
    # mimic-code charlson.sql (Charlson et al., 1987)
    "charlson_1987": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 6, 6],
    # HDR UK PH1657, desde el paquete R comorbidity (Quan et al., 2011)
    "quan_2011":     [0, 2, 0, 0, 2, 1, 1, 0, 2, 0, 1, 2, 1, 2, 4, 6, 4],
}

# Pares de severidad: si está la forma grave, la leve no suma (mimic-code y HDR UK)
JERARQUIAS = [("liver_mild", "liver_severe"),
              ("diabetes_uncomplicated", "diabetes_complicated"),
              ("malignancy", "metastatic_cancer")]


def puntaje(df: pd.DataFrame, pesos: list, jerarquia: bool) -> pd.Series:
    x = df[CONDICIONES].astype(int).copy()
    if jerarquia:
        for leve, grave in JERARQUIAS:
            x.loc[x[grave] == 1, leve] = 0
    return x.mul(pesos, axis=1).sum(axis=1)


def main():
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    df = con.sql(f"""
        SELECT c.hadm_id, {', '.join('c.' + k for k in CONDICIONES)}, c.charlson_score
        FROM comorbidities c
        JOIN (SELECT hadm_id FROM ml_features) m USING (hadm_id)
    """).df()
    con.close()
    n = len(df)
    log.info(f"Admisiones de la cohorte v2: {n:,}")

    # Control: los pesos "codigo_actual", sumados sin jerarquía, reproducen charlson_score
    reproduce = bool((puntaje(df, PESOS["codigo_actual"], False) == df["charlson_score"]).all())
    if not reproduce:
        raise SystemExit("Los pesos 'codigo_actual' no reproducen charlson_score: revisar db_build.py")

    versiones = {}
    for nombre, pesos in PESOS.items():
        versiones[f"{nombre}|aditivo"] = puntaje(df, pesos, False)
        versiones[f"{nombre}|jerarquia"] = puntaje(df, pesos, True)

    filas = []
    for a, b in combinations(versiones, 2):
        rho = spearmanr(versiones[a], versiones[b]).correlation
        cambian = int((versiones[a] != versiones[b]).sum())
        filas.append({
            "version_a": a, "version_b": b,
            "spearman_rho": round(float(rho), 4),
            "admisiones_que_cambian": cambian,
            "pct_que_cambian": round(100 * cambian / n, 2),
            "media_a": round(float(versiones[a].mean()), 3),
            "media_b": round(float(versiones[b].mean()), 3),
            "n_admisiones": n,
        })
    comp = pd.DataFrame(filas)

    pares_con_ambos = {f"{l}+{g}": int(((df[l] == 1) & (df[g] == 1)).sum()) for l, g in JERARQUIAS}
    tabla = pd.DataFrame({"condicion": CONDICIONES, **PESOS})
    tabla["fuente_1987"] = "mimic-code charlson.sql"
    tabla["fuente_quan_2011"] = "HDR UK PH1657 (paquete R comorbidity)"

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(TABLES_DIR / "charlson_pesos_tabla.csv", index=False, encoding="utf-8")
    comp.to_csv(TABLES_DIR / "charlson_pesos_comparacion.csv", index=False, encoding="utf-8")

    log.info(f"Control: codigo_actual reproduce charlson_score en las {n:,} admisiones: {reproduce}")
    log.info(f"Admisiones con los dos miembros de un par de severidad: {pares_con_ambos}")
    clave = comp[(comp.version_a == "charlson_1987|aditivo") & (comp.version_b == "quan_2011|aditivo")]
    log.info(f"Decisión D4 (1987 vs Quan 2011, como lo calcula el pipeline): {clave.to_dict('records')}")


if __name__ == "__main__":
    main()
