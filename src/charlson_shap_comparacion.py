"""
charlson_shap_comparacion.py — ¿Qué hace el índice de Charlson con la explicación?

Contexto (D4, decisión del autor del 2026-11-09): el modelo principal no lleva
charlson_score, pero sí las 17 condiciones que lo forman.  La ablación
(results/v2_1/tables/charlson_ablacion*.csv) muestra que el índice no cambia el
rendimiento.  Este script mide lo que sí cambia: cómo se reparte la atribución
SHAP entre el índice y sus componentes.

No entrena nada.  Lee los SHAP de XGBoost en el conjunto de prueba de:
  - v0 (informe del seminario, cohorte con el artefacto CIE-9; 16 condiciones,
    sin myocardial_infarction)
  - v2_1 (modelo completo sin índice)
  - v2_1_charlson1987 (el mismo modelo, con el índice de Charlson 1987)

Por cada versión: |SHAP| medio y lugar del índice, suma del |SHAP| medio de las
condiciones presentes y |SHAP| medio y lugar de braden_total.

Salida:
  results/v2_1/tables/charlson_shap_comparacion.csv

Ejecutar:
    python src/charlson_shap_comparacion.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from charlson import CONDICIONES
from utils import ROOT, setup_logging

log = setup_logging()

VERSIONES = {
    "v0": ROOT / "versiones/v0_informe_entregado/results/shap_values_sacro.parquet",
    "v2_1": ROOT / "results/v2_1/shap_values_sacro.parquet",
    "v2_1_charlson1987": ROOT / "results/v2_1_charlson1987/shap_values_sacro.parquet",
}
SALIDA = ROOT / "results/v2_1/tables/charlson_shap_comparacion.csv"
META = ("hadm_id", "subject_id", "target_sacro")


def resumen(nombre: str, ruta: Path) -> dict:
    shap = pd.read_parquet(ruta)
    variables = [c for c in shap.columns if c not in META]
    imp = shap[variables].abs().mean().sort_values(ascending=False)
    lugar = {v: i + 1 for i, v in enumerate(imp.index)}
    presentes = [c for c in CONDICIONES if c in imp.index]
    tiene_indice = "charlson_score" in imp.index
    return {
        "version": nombre,
        "archivo": ruta.relative_to(ROOT).as_posix(),
        "n_admisiones_prueba": len(shap),
        "n_variables": len(variables),
        "tiene_indice": tiene_indice,
        "indice_shap_medio": round(float(imp["charlson_score"]), 4) if tiene_indice else None,
        "indice_lugar": lugar["charlson_score"] if tiene_indice else None,
        "n_condiciones": len(presentes),
        "condiciones_shap_suma": round(float(imp[presentes].sum()), 4),
        "braden_total_shap_medio": round(float(imp["braden_total"]), 4),
        "braden_total_lugar": lugar["braden_total"],
    }


def main():
    tabla = pd.DataFrame([resumen(n, r) for n, r in VERSIONES.items()])
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(SALIDA, index=False, encoding="utf-8")
    log.info(f"Guardado: {SALIDA.relative_to(ROOT).as_posix()}")
    log.info("\n" + tabla.drop(columns="archivo").to_string(index=False))


if __name__ == "__main__":
    main()
