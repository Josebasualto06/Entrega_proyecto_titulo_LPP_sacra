"""
charlson.py — Pesos del índice de Charlson y su cálculo, en un solo lugar.

Fuentes (verificadas el 2026-11-09; results/tables/charlson_pesos_tabla.csv):
  - Charlson 1987: mimic-code, mimic-iv/concepts/comorbidity/charlson.sql.
  - Quan 2011: HDR UK Phenotype Library PH1657, desde el paquete R comorbidity
    (fuente secundaria: falta contrastarla con la tabla del artículo).
  - "actual": la mezcla que usa db_build.py desde v0.

La elección se fija en configs/config.yaml (entrenamiento.indice_charlson) y la
aplica export_splits.py.  Es decisión del autor (D4).
"""

import pandas as pd

CONDICIONES = [
    "myocardial_infarction", "heart_failure", "peripheral_vascular", "cerebrovascular",
    "dementia", "copd", "connective_tissue", "peptic_ulcer", "liver_mild",
    "diabetes_uncomplicated", "diabetes_complicated", "hemiplegia", "renal_disease",
    "malignancy", "liver_severe", "metastatic_cancer", "aids_hiv",
]

PESOS = {
    "actual":        [0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 2, 2, 1, 2, 3, 6, 6],
    "charlson_1987": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 6, 6],
    "quan_2011":     [0, 2, 0, 0, 2, 1, 1, 0, 2, 0, 1, 2, 1, 2, 4, 6, 4],
}

# Si está la forma grave, la leve no suma (mimic-code y HDR UK)
JERARQUIAS = [("liver_mild", "liver_severe"),
              ("diabetes_uncomplicated", "diabetes_complicated"),
              ("malignancy", "metastatic_cancer")]

OPCIONES = ("actual", "charlson_1987", "quan_2011", "ninguno")


def indice(df: pd.DataFrame, pesos: str, jerarquia: bool = True) -> pd.Series:
    """Índice desde las 17 binarias (0/1, sin escalar)."""
    x = df[CONDICIONES].astype(int).copy()
    if jerarquia:
        for leve, grave in JERARQUIAS:
            x.loc[x[grave] == 1, leve] = 0
    return x.mul(PESOS[pesos], axis=1).sum(axis=1).astype(float)
