"""
variables_entrada.py — Tabla auditada de las variables de entrada (Bloque 2).

Responde a la observación del profesor "ojo con las variables de entrada".
Genera, para la versión indicada por LPP_VERSION:

  tables/variables_entrada.csv          una fila por columna, con su origen y si
                                        estaría disponible a las 48 h
  tables/variables_entrada_resumen.csv  conteo por bloque y disponibilidad
  tables/auditoria_fuga_columnas.csv    AUROC univariado e información mutua de
                                        las columnas sospechosas, en entrenamiento
  tables/admission_type_frecuencias.csv las 9 categorías, con su frecuencia

Criterio de disponibilidad a las 48 h (explícito, no estadístico):
  sí                    tiene charttime dentro de [icu_intime, icu_intime + 48 h],
                        o se conoce al ingreso (edad, sexo, tipo de admisión)
  sí, con calificación  condición crónica: existía antes del ingreso, pero su
                        código CIE-10 se asigna al alta
  no verificable        condición que puede originarse durante la estadía;
                        MIMIC-IV no registra cuándo se codifica
  no                    se conoce recién al alta (duración total de la estancia)

Los itemid salen del código (feature_engineering.py), no de la documentación.

Ejecutar:
    LPP_VERSION=v2_1 python src/variables_entrada.py
"""

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from feature_engineering import BRADEN_ITEMS, LAB_ITEMS, TEMP_F_ITEMID, VITAL_ITEMS

log = setup_logging()
cfg = get_config()
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
TABLES_DIR = ROOT / cfg["paths"]["results"] / "tables"
SEMILLA = int(cfg["splits"]["random_seed"])

VITAL = {v: k for k, v in VITAL_ITEMS.items()}
LAB = {v: k for k, v in LAB_ITEMS.items()}
BRADEN = {v: k for k, v in BRADEN_ITEMS.items()}
SUFIJOS = ["flag_missing", "median", "slope", "count", "mean", "last", "std", "min", "max"]
CHARLSON = [
    "myocardial_infarction", "heart_failure", "peripheral_vascular", "cerebrovascular",
    "dementia", "copd", "connective_tissue", "peptic_ulcer", "liver_mild",
    "diabetes_uncomplicated", "diabetes_complicated", "hemiplegia", "renal_disease",
    "malignancy", "liver_severe", "metastatic_cancer", "aids_hiv",
]
DX_ALTA = ["sepsis", "malnutrition", "anemia", "incontinence", "coagulopathy"]
VENTANA = "[icu_intime, icu_intime + 48 h]"
FUENTE_DX = "hosp.diagnoses_icd de la misma admisión (códigos CIE-10)"


def _base_sufijo(nombre: str):
    for s in SUFIJOS:
        if nombre.endswith("_" + s):
            return nombre[: -(len(s) + 1)], s
    return nombre, None


def clasificar(v: str) -> dict:
    base, suf = _base_sufijo(v)
    medida = "ausencia de mediciones en la ventana" if suf == "flag_missing" else f"estadístico '{suf}'"
    if base in VITAL:
        fuente = f"icu.chartevents, itemid {VITAL[base]}"
        if base == "temp_c":
            fuente += f" (y {TEMP_F_ITEMID} en °F, convertido)"
        return dict(bloque="Signos vitales", fuente=fuente, momento_de_registro="charttime",
                    ventana=VENTANA, disponible_a_48h="sí",
                    justificacion=f"Medición con hora, filtrada a la ventana; {medida}")
    if base in LAB:
        return dict(bloque="Laboratorio", fuente=f"hosp.labevents, itemid {LAB[base]}",
                    momento_de_registro="charttime", ventana=VENTANA, disponible_a_48h="sí",
                    justificacion=f"Examen con hora, filtrado a la ventana; {medida}")
    if base in BRADEN:
        return dict(bloque="Escala de Braden", fuente=f"icu.chartevents, itemid {BRADEN[base]}",
                    momento_de_registro="charttime", ventana=VENTANA, disponible_a_48h="sí",
                    justificacion=f"Registro de enfermería con hora, dentro de la ventana; {medida}")
    if v == "braden_total":
        return dict(bloque="Escala de Braden",
                    fuente="suma de los últimos valores de las 6 subescalas (itemid 224054-224059)",
                    momento_de_registro="charttime", ventana=VENTANA, disponible_a_48h="sí",
                    justificacion="Derivada de registros dentro de la ventana")
    if v == "braden_any_flag_missing":
        return dict(bloque="Escala de Braden", fuente="icu.chartevents (itemid 224054-224059)",
                    momento_de_registro="charttime", ventana=VENTANA, disponible_a_48h="sí",
                    justificacion="Ausencia de cualquier registro de Braden en la ventana")
    if v in ("age_at_adm", "age_joven", "age_viejo", "age_longevo"):
        return dict(bloque="Demografía", fuente="hosp.patients.anchor_age y anchor_year, hosp.admissions.admittime",
                    momento_de_registro="asignado al ingreso", ventana="estático", disponible_a_48h="sí",
                    justificacion="Edad reconstruida al ingreso" + ("" if v == "age_at_adm" else "; grupo etario"))
    if v == "is_female":
        return dict(bloque="Demografía", fuente="hosp.patients.gender",
                    momento_de_registro="asignado al ingreso", ventana="estático", disponible_a_48h="sí",
                    justificacion="Dato del paciente, conocido al ingreso")
    if v.startswith("adm_type_"):
        return dict(bloque="Administrativa", fuente="hosp.admissions.admission_type (one-hot)",
                    momento_de_registro="asignado al ingreso", ventana="estático", disponible_a_48h="sí",
                    justificacion="Tipo de admisión, asignado al ingresar al hospital")
    if v == "los_hosp_hours":
        return dict(bloque="Estancia", fuente="hosp.admissions (dischtime - admittime)",
                    momento_de_registro="alta", ventana="estancia total", disponible_a_48h="no",
                    justificacion="Duración total: se conoce recién al alta")
    if v == "los_icu_hours":
        return dict(bloque="Estancia", fuente="icu.icustays.los (suma de estancias)",
                    momento_de_registro="alta de UCI", ventana="estancia total", disponible_a_48h="no",
                    justificacion="Duración total en UCI: se conoce recién al alta")
    if v in CHARLSON:
        return dict(bloque="Comorbilidades CIE-10 (Charlson)", fuente=FUENTE_DX,
                    momento_de_registro="código de alta", ventana="admisión completa",
                    disponible_a_48h="sí, con calificación",
                    justificacion="Condición crónica, previa al ingreso; el código se asigna al alta")
    if v in DX_ALTA:
        return dict(bloque="Comorbilidades CIE-10 (riesgo de LPP)", fuente=FUENTE_DX,
                    momento_de_registro="código de alta", ventana="admisión completa",
                    disponible_a_48h="no verificable",
                    justificacion="Puede originarse durante la estadía; MIMIC-IV no registra cuándo se codifica")
    if v == "charlson_score":
        return dict(bloque="Comorbilidades CIE-10 (índice)",
                    fuente="suma ponderada de las binarias de Charlson (db_build.py)",
                    momento_de_registro="código de alta", ventana="admisión completa",
                    disponible_a_48h="sí, con calificación",
                    justificacion="Función determinista de las binarias de Charlson; hereda su calificación")
    raise ValueError(f"Variable sin clasificar: {v}")


NO_MODELO = {
    "hospital_expire_flag": dict(bloque="Desenlace o posterior", fuente="hosp.admissions.hospital_expire_flag",
                                 momento_de_registro="alta", ventana="admisión completa", disponible_a_48h="no",
                                 justificacion="Fallecimiento en la hospitalización: posterior; viaja como metadato"),
    "zona_anatomica": dict(bloque="Desenlace o posterior", fuente="hosp.diagnoses_icd (código L89 elegido)",
                           momento_de_registro="código de alta", ventana="admisión completa", disponible_a_48h="no",
                           justificacion="Se deriva del mismo código que la etiqueta; viaja como metadato"),
    "target_sacro": dict(bloque="Desenlace o posterior", fuente="hosp.diagnoses_icd (L89.15x)",
                         momento_de_registro="código de alta", ventana="admisión completa", disponible_a_48h="no",
                         justificacion="Es la etiqueta"),
    "subject_id": dict(bloque="Identificador", fuente="hosp.patients", momento_de_registro="-",
                       ventana="-", disponible_a_48h="-", justificacion="Llave; se usa para partir por paciente"),
    "hadm_id": dict(bloque="Identificador", fuente="hosp.admissions", momento_de_registro="-",
                    ventana="-", disponible_a_48h="-", justificacion="Llave de la admisión"),
}


def auditoria_fuga(train: pd.DataFrame, feats: list) -> pd.DataFrame:
    y = train["target_sacro"].values.astype(int)
    sospechosas = (CHARLSON + DX_ALTA + ["charlson_score", "los_hosp_hours", "los_icu_hours"]
                   + [f for f in feats if f.startswith("adm_type_")])
    columnas = {c: (train[c].values.astype(float), c in feats) for c in sospechosas if c in train}
    columnas["hospital_expire_flag (control: posterior)"] = (train["hospital_expire_flag"].values.astype(float), False)
    columnas["zona_anatomica == sacro (control positivo: es la etiqueta)"] = (
        (train["zona_anatomica"] == "sacro").values.astype(float), False)

    filas = []
    for nombre, (x, en_modelo) in columnas.items():
        binaria = set(np.unique(x)) <= {0.0, 1.0}
        auroc = float(roc_auc_score(y, x))
        im = float(mutual_info_classif(x.reshape(-1, 1), y, discrete_features=binaria,
                                       random_state=SEMILLA)[0])
        fila = {"columna": nombre, "entra_al_modelo": "sí" if en_modelo else "no",
                "tipo": "binaria" if binaria else "continua",
                "auroc_univariado": round(auroc, 4), "auroc_orientado": round(max(auroc, 1 - auroc), 4),
                "informacion_mutua": round(im, 5)}
        if binaria:
            fila.update({"n_con_valor_1": int(x.sum()),
                         "prevalencia_si_1": round(float(y[x == 1].mean()), 4) if x.sum() else None,
                         "prevalencia_si_0": round(float(y[x == 0].mean()), 4)})
        o = fila["auroc_orientado"]
        fila["lectura"] = ("fuga probable" if o >= 0.90 else "revisar" if o >= 0.75
                           else "sin señal de fuga directa")
        filas.append(fila)
    return pd.DataFrame(filas).sort_values("auroc_orientado", ascending=False)


def main():
    feats = json.load(open(SPLITS_DIR / "feature_list.json", encoding="utf-8"))
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    columnas_parquet = list(train.columns)
    metadatos = [c for c in columnas_parquet if c not in feats]
    if "hospital_expire_flag" in feats or "zona_anatomica" in feats or "target_sacro" in feats:
        raise SystemExit("Una columna posterior al desenlace está en feature_list.json")

    v2 = set(json.load(open(ROOT / "data/splits/feature_list.json", encoding="utf-8")))
    filas = []
    for v in feats:
        f = {"variable": v, **clasificar(v), "entra_al_modelo": "sí",
             "nueva_en_esta_version": "sí" if v not in v2 else "no"}
        filas.append(f)
    for v in metadatos:
        filas.append({"variable": v, **NO_MODELO[v], "entra_al_modelo": "no", "nueva_en_esta_version": "no"})
    tabla = pd.DataFrame(filas)[["variable", "bloque", "fuente", "momento_de_registro", "ventana",
                                 "disponible_a_48h", "entra_al_modelo", "nueva_en_esta_version",
                                 "justificacion"]]

    modelo = tabla[tabla.entra_al_modelo == "sí"]
    resumen = (modelo.groupby(["bloque", "disponible_a_48h"]).size().rename("variables").reset_index())
    resumen.loc[len(resumen)] = {"bloque": "TOTAL", "disponible_a_48h": "", "variables": len(modelo)}

    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    adm = con.sql("""
        SELECT admission_type, COUNT(*) AS admisiones,
               ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_cohorte,
               SUM(target_sacro) AS positivos,
               ROUND(100.0 * SUM(target_sacro) / COUNT(*), 2) AS pct_positivos
        FROM ml_features GROUP BY admission_type ORDER BY admisiones DESC
    """).df()
    n_cols_bd = len(con.execute("DESCRIBE ml_features").fetchall())
    con.close()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(TABLES_DIR / "variables_entrada.csv", index=False, encoding="utf-8")
    resumen.to_csv(TABLES_DIR / "variables_entrada_resumen.csv", index=False, encoding="utf-8")
    auditoria_fuga(train, feats).to_csv(TABLES_DIR / "auditoria_fuga_columnas.csv", index=False, encoding="utf-8")
    adm.to_csv(TABLES_DIR / "admission_type_frecuencias.csv", index=False, encoding="utf-8")

    log.info(f"Versión {cfg['version']}: {len(feats)} variables en el modelo | "
             f"parquet {len(columnas_parquet)} columnas ({len(metadatos)} metadatos: {metadatos}) | "
             f"ml_features {n_cols_bd} columnas | categorías de admission_type: {len(adm)}")


if __name__ == "__main__":
    main()
