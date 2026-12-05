"""
feature_engineering.py — Construye la tabla ml_features en DuckDB.

Ancla temporal: icu_intime (pct_uci = 100% verificado en auditoría).
Ventana: [icu_intime, icu_intime + 48h] — modelo de alerta temprana.

PROHIBICIÓN de leakage: nunca se usan datos posteriores al evento ni los
"últimos N valores antes del diagnóstico"; diagnoses_icd no tiene timestamp
del diagnóstico, por lo que existe riesgo residual de que algún L89.* se haya
documentado dentro de la ventana de 48h (limitación documentada en la tesis).

Estrategia de escaneo único:
  chartevents (muy grande) se lee UNA sola vez en tmp_chart_48h.
  labevents se lee UNA sola vez en tmp_labs_48h.
  Las agregaciones posteriores trabajan sobre esas tablas materializadas.

Ejecutar:
    python src/feature_engineering.py [--rebuild]
"""

import argparse
import sys
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
DB_PATH = ROOT / get_config()["paths"]["db"]
ICD_VERSION = get_config()["labels"]["icd_version"]

# ─────────────────────────────────────────────────────────────
# Definición de features
# ─────────────────────────────────────────────────────────────

VITAL_ITEMS: Dict[int, str] = {
    220045: "heart_rate",
    220179: "sbp",
    220180: "dbp",
    220277: "spo2",
    220210: "rr",
    223762: "temp_c",
    220739: "gcs_eye",
    223900: "gcs_verbal",
    223901: "gcs_motor",
}

# itemid 223761 = temperatura en Fahrenheit.
# MIMIC-IV registra la gran mayoría de temperaturas en °F (itemid 223761),
# no en °C (itemid 223762). Se captura en el escaneo y se convierte F→C
# inline con (v-32)*5/9, luego se remapea a itemid 223762 para que el
# pipeline de agregación vea un único feature "temp_c".
TEMP_F_ITEMID = 223761

# Rangos biológicos plausibles para clipping.
# Fuente: límites clínicos estándar + P1-P99 de MIMIC-IV reportados en literatura.
# Valores fuera de rango se enmascaran como NULL (no se imputan aquí).
VITAL_RANGES: Dict[int, Tuple[float, float]] = {
    220045: (10,  300),   # heart_rate bpm
    220179: (40,  280),   # sbp mmHg
    220180: (10,  200),   # dbp mmHg
    220277: (50,  100),   # spo2 %
    220210: (2,   80),    # rr resp/min
    223762: (25,  45),    # temp_c grados
    220739: (1,   4),     # gcs_eye 1-4
    223900: (1,   5),     # gcs_verbal 1-5
    223901: (1,   6),     # gcs_motor 1-6
}

LAB_ITEMS: Dict[int, str] = {
    50862:  "albumin",
    51222:  "hemoglobin",
    50912:  "creatinine",
    50931:  "glucose",
    51006:  "bun",
    50983:  "sodium",
    51265:  "platelet",
    51221:  "hematocrit",
    50889:  "crp",
    51237:  "inr",
    50813:  "lactate",
}

LAB_RANGES: Dict[int, Tuple[float, float]] = {
    50862:  (0.5,  6.0),    # albumin g/dL
    51222:  (2.0,  22.0),   # hemoglobin g/dL
    50912:  (0.05, 30.0),   # creatinine mg/dL
    50931:  (10,   2000),   # glucose mg/dL
    51006:  (1,    300),    # bun mg/dL
    50983:  (95,   175),    # sodium mEq/L
    51265:  (5,    2000),   # platelet K/uL
    51221:  (5,    70),     # hematocrit %
    50889:  (0,    500),    # crp mg/L
    51237:  (0.4,  20),     # inr
    50813:  (0.2,  30),     # lactate mmol/L
}

BRADEN_ITEMS: Dict[int, str] = {
    224054: "braden_sensory",
    224055: "braden_moisture",
    224056: "braden_activity",
    224057: "braden_mobility",
    224058: "braden_nutrition",
    224059: "braden_friction",
}

# Agregaciones temporales para vitales y labs
TEMPORAL_AGGS = ["mean", "std", "min", "max", "median", "count", "last", "slope"]

# ─────────────────────────────────────────────────────────────
# Clasificación de comorbilidades por temporalidad (PASO 2)
# ─────────────────────────────────────────────────────────────
# CRÓNICAS: condiciones estructurales pre-existentes codificadas al alta.
#   Razonablemente válidas como predictores basales aunque carezcamos de
#   fecha de inicio — la condición era previa a la admisión en la mayoría
#   de los casos.
# AGUDAS: codificadas en diagnoses_icd (alta) SIN timestamp intra-admisión.
#   Pueden reflejar eventos posteriores a la ventana de 48h → sesgo potencial
#   de leakage temporal documentado como limitación en la tesis.
CHRONIC_COMORBS: List[str] = [
    "myocardial_infarction",
    "heart_failure", "peripheral_vascular", "cerebrovascular", "dementia", "copd",
    "connective_tissue", "peptic_ulcer", "liver_mild", "diabetes_uncomplicated",
    "diabetes_complicated", "hemiplegia", "renal_disease", "malignancy",
    "liver_severe", "metastatic_cancer", "aids_hiv",
    "malnutrition", "anemia", "incontinence", "coagulopathy",
]

# sepsis (A41/R65) es la única comorbilidad claramente "aguda" en el set actual.
# Shock y falla orgánica aguda no tienen columna propia en comorbidities.
ACUTE_COMORBS: List[str] = ["sepsis"]


# ─────────────────────────────────────────────────────────────
# Generadores de SQL dinámico
# ─────────────────────────────────────────────────────────────

def _ids_str(d: dict) -> str:
    return ", ".join(map(str, d.keys()))


def _clip_case(items: Dict[int, str], ranges: Dict[int, Tuple]) -> str:
    """
    Genera CASE WHEN para clipping de valores fuera de rango biológico.
    Los valores out-of-range se convierten en NULL (no imputados aquí).
    """
    lines = []
    for iid in items:
        if iid in ranges:
            lo, hi = ranges[iid]
            lines.append(
                f"WHEN itemid = {iid} AND (valuenum < {lo} OR valuenum > {hi}) THEN NULL"
            )
    lines.append("ELSE valuenum")
    return "CASE\n            " + "\n            ".join(lines) + "\n        END"


def _pivot_select(items: Dict[int, str], aggs: List[str], agg_table: str) -> str:
    """
    Genera columnas de pivot usando CASE WHEN condicional.
    flag_missing = 1 si no hubo ninguna medición en la ventana (LEFT JOIN → todo NULL).
    """
    parts = []
    for iid, name in items.items():
        for agg in aggs:
            parts.append(
                f"    MAX(CASE WHEN {agg_table}.itemid = {iid} "
                f"THEN {agg_table}.{agg}_v END) AS {name}_{agg}"
            )
        # COALESCE(MAX(...), 1): si no hay filas para ese itemid → 1
        parts.append(
            f"    COALESCE(MAX(CASE WHEN {agg_table}.itemid = {iid} THEN 0 END), 1)"
            f" AS {name}_flag_missing"
        )
    return ",\n".join(parts)


# ─────────────────────────────────────────────────────────────
# 1. Tabla ancla
# ─────────────────────────────────────────────────────────────

SQL_ANCHOR = """
CREATE OR REPLACE TABLE anchor_icu AS

-- stay_id = primera estancia UCI para la admisión (MIN por intime).
-- La icu_intime en cohort_lpp ya fue calculada como MIN(intime) de icustays,
-- por lo que es consistente con el stay_id que aquí seleccionamos.
WITH first_stay AS (
    SELECT hadm_id, stay_id,
           ROW_NUMBER() OVER (PARTITION BY hadm_id ORDER BY CAST(intime AS TIMESTAMP)) AS rn
    FROM icustays
)
SELECT
    c.subject_id,
    c.hadm_id,
    fs.stay_id,
    c.icu_intime                              AS t0,
    c.icu_intime + INTERVAL 48 HOUR           AS t48,
    c.age_at_adm,
    c.gender,
    c.los_hosp_hours,
    c.los_icu_days * 24                       AS los_icu_hours,
    c.admission_type,
    c.hospital_expire_flag
FROM cohort_lpp c
JOIN first_stay fs ON c.hadm_id = fs.hadm_id AND fs.rn = 1;
"""


# ─────────────────────────────────────────────────────────────
# 2. Escaneo único de chartevents → tmp_chart_48h
# ─────────────────────────────────────────────────────────────

def build_chart_sql() -> str:
    all_chart_ids = {**VITAL_ITEMS, **BRADEN_ITEMS}

    # Include Fahrenheit itemid in the scan (not in VITAL_ITEMS to avoid
    # double-counting in aggregations — it gets remapped to 223762 in SELECT).
    scan_ids = list(all_chart_ids.keys()) + [TEMP_F_ITEMID]
    ids_str_scan = ", ".join(map(str, scan_ids))

    # Clipping solo para vitales (Braden son scores ordinales 1-4/1-5)
    vital_clip = _clip_case(VITAL_ITEMS, VITAL_RANGES)

    # Rango Celsius para el itemid remapeado (25–45 °C)
    lo_c, hi_c = VITAL_RANGES[223762]

    return f"""
CREATE OR REPLACE TABLE tmp_chart_48h AS

-- UN SOLO SCAN de chartevents para vitales + Braden.
-- Filtrado por ITEMID en SQL (nunca se carga chartevents completo en pandas).
-- Clipping aplicado en SQL: valores fuera de rango fisiológico → NULL.
-- itemid 223761 (°F) se convierte a °C inline y se remapea a 223762
-- para que el pipeline de agregación vea un único feature temp_c.
SELECT
    a.hadm_id,
    CASE WHEN ce.itemid = {TEMP_F_ITEMID} THEN 223762
         ELSE ce.itemid
    END AS itemid,
    CAST(ce.charttime AS TIMESTAMP) AS t,
    CASE
        WHEN ce.itemid = {TEMP_F_ITEMID} THEN
            -- F → C: (F-32)*5/9; clip al mismo rango biológico que 223762
            CASE WHEN ((ce.valuenum - 32.0) * 5.0/9.0) BETWEEN {lo_c} AND {hi_c}
                 THEN ROUND((ce.valuenum - 32.0) * 5.0/9.0, 2) ELSE NULL END
        WHEN ce.itemid IN ({_ids_str(VITAL_ITEMS)}) THEN
            {vital_clip}
        ELSE ce.valuenum        -- Braden: sin clipping, son scores 1-6
    END AS v
FROM anchor_icu a
JOIN chartevents ce
  ON  ce.stay_id = a.stay_id
  AND ce.itemid  IN ({ids_str_scan})
  AND CAST(ce.charttime AS TIMESTAMP) >= a.t0
  AND CAST(ce.charttime AS TIMESTAMP) <= a.t48
  AND ce.valuenum IS NOT NULL
  AND ce.valuenum > 0;
"""


# ─────────────────────────────────────────────────────────────
# 3. Escaneo único de labevents → tmp_labs_48h
# ─────────────────────────────────────────────────────────────

def build_labs_sql() -> str:
    ids_str = _ids_str(LAB_ITEMS)
    lab_clip = _clip_case(LAB_ITEMS, LAB_RANGES)

    return f"""
CREATE OR REPLACE TABLE tmp_labs_48h AS

-- UN SOLO SCAN de labevents.
-- Labs se unen por hadm_id (no por stay_id) porque los análisis
-- pueden pedirse desde fuera de la UCI y reportarse con hadm_id.
SELECT
    a.hadm_id,
    le.itemid,
    CAST(le.charttime AS TIMESTAMP) AS t,
    {lab_clip} AS v
FROM anchor_icu a
JOIN labevents le
  ON  le.hadm_id = a.hadm_id
  AND le.itemid  IN ({ids_str})
  AND CAST(le.charttime AS TIMESTAMP) >= a.t0
  AND CAST(le.charttime AS TIMESTAMP) <= a.t48
  AND le.valuenum IS NOT NULL
  AND le.valuenum > 0;
"""


# ─────────────────────────────────────────────────────────────
# 4. Agregaciones long-format (vitales y labs)
# ─────────────────────────────────────────────────────────────

def build_vitals_agg_sql() -> str:
    vital_ids = _ids_str(VITAL_ITEMS)
    return f"""
CREATE OR REPLACE TABLE tmp_vitals_agg AS

-- Agregaciones temporales sobre tmp_chart_48h (ya filtrado + clipped).
-- slope_v = (último - primero) / horas transcurridas.
-- Si todas las mediciones son en el mismo instante → hours_elapsed=0 → slope=NULL.
SELECT
    hadm_id, itemid,
    ROUND(AVG(v),       4) AS mean_v,
    ROUND(STDDEV(v),    4) AS std_v,
    ROUND(MIN(v),       4) AS min_v,
    ROUND(MAX(v),       4) AS max_v,
    ROUND(MEDIAN(v),    4) AS median_v,
    COUNT(*)::INTEGER       AS count_v,
    ROUND(LAST(v  ORDER BY t), 4) AS last_v,
    ROUND(
        (LAST(v ORDER BY t) - FIRST(v ORDER BY t)) /
        NULLIF(CAST(DATE_DIFF('minute', MIN(t), MAX(t)) AS DOUBLE) / 60.0, 0)
    , 4) AS slope_v
FROM tmp_chart_48h
WHERE itemid IN ({vital_ids})
  AND v IS NOT NULL
GROUP BY hadm_id, itemid;
"""


def build_labs_agg_sql() -> str:
    return """
CREATE OR REPLACE TABLE tmp_labs_agg AS

SELECT
    hadm_id, itemid,
    ROUND(AVG(v),       4) AS mean_v,
    ROUND(STDDEV(v),    4) AS std_v,
    ROUND(MIN(v),       4) AS min_v,
    ROUND(MAX(v),       4) AS max_v,
    ROUND(MEDIAN(v),    4) AS median_v,
    COUNT(*)::INTEGER       AS count_v,
    ROUND(LAST(v  ORDER BY t), 4) AS last_v,
    ROUND(
        (LAST(v ORDER BY t) - FIRST(v ORDER BY t)) /
        NULLIF(CAST(DATE_DIFF('minute', MIN(t), MAX(t)) AS DOUBLE) / 60.0, 0)
    , 4) AS slope_v
FROM tmp_labs_48h
WHERE v IS NOT NULL
GROUP BY hadm_id, itemid;
"""


# ─────────────────────────────────────────────────────────────
# 5. Agregaciones Braden
# ─────────────────────────────────────────────────────────────

def build_braden_agg_sql() -> str:
    braden_ids = _ids_str(BRADEN_ITEMS)
    return f"""
CREATE OR REPLACE TABLE tmp_braden_agg AS

-- Para Braden usamos: último valor en la ventana, count de evaluaciones.
-- braden_total = suma de subescalas del ÚLTIMO registro por subescala.
-- Si alguna subescala falta → braden_total es NULL (no se imputa aquí).
SELECT
    hadm_id, itemid,
    ROUND(LAST(v ORDER BY t), 1) AS last_v,
    COUNT(*)::INTEGER              AS count_v,
    COALESCE(0, 1)                 AS dummy    -- placeholder para flag_missing
FROM tmp_chart_48h
WHERE itemid IN ({braden_ids})
  AND v IS NOT NULL
GROUP BY hadm_id, itemid;
"""


# ─────────────────────────────────────────────────────────────
# 6. Tabla labels + zona anatómica
# ─────────────────────────────────────────────────────────────

# Etiqueta POR ADMISIÓN (corrección 2026-09-15).
#
# Antes esta tabla se derivaba de `lpp_labels`, que conserva UNA fila por
# PACIENTE (su primer evento LPP) y UN código por admisión (el de menor
# seq_num).  Esa doble reducción dejaba 219 admisiones con código L89.15x
# etiquetadas como negativas:
#   - 158 por no ser el primer evento LPP del paciente (quedaban sin etiqueta
#     y el COALESCE de ml_features las convertía en negativas);
#   - 61 porque la admisión tenía varios códigos L89 y el de menor seq_num
#     correspondía a otra zona (talón, glúteo, cadera...).
#
# La definición declarada en el informe es "la admisión presenta un
# diagnóstico CIE-10 L89.15x", así que la etiqueta se calcula directamente
# sobre diagnoses_icd, admisión por admisión.  `lpp_labels` se conserva para
# el análisis de recurrencia y para `master_cohort`, pero ya no define el
# desenlace.
SQL_LABELS = f"""
CREATE OR REPLACE TABLE tmp_labels AS

WITH l89 AS (
    SELECT d.hadm_id, d.icd_code, d.seq_num
    FROM diagnoses_icd d
    JOIN cohort_lpp c USING (hadm_id)
    WHERE d.icd_version = {ICD_VERSION}
      AND d.icd_code LIKE 'L89%'
),

por_admision AS (
    SELECT
        hadm_id,
        -- Positiva si la admisión tiene CUALQUIER código de región sacra
        MAX(CASE WHEN icd_code LIKE 'L8915%' THEN 1 ELSE 0 END) AS target_sacro,
        -- Código representativo cuando no hay lesión sacra: el de menor seq_num
        ARG_MIN(icd_code, seq_num)                              AS icd_principal
    FROM l89
    GROUP BY hadm_id
)

-- NOTA: la clase negativa de target_sacro sigue siendo HETEROGÉNEA:
--   incluye admisiones sin LPP y admisiones con LPP en otra zona anatómica.
--   Esto se documenta y reporta en el informe.
SELECT
    hadm_id,
    CASE
        WHEN target_sacro = 1           THEN 'sacro'
        WHEN icd_principal LIKE 'L891%' THEN 'espalda'
        WHEN icd_principal LIKE 'L890%' THEN 'codo'
        WHEN icd_principal LIKE 'L892%' THEN 'cadera'
        WHEN icd_principal LIKE 'L893%' THEN 'gluteo'
        WHEN icd_principal LIKE 'L894%' THEN 'contigua'
        WHEN icd_principal LIKE 'L895%' THEN 'tobillo'
        WHEN icd_principal LIKE 'L896%' THEN 'talon'
        ELSE 'otro'
    END AS zona_anatomica,
    target_sacro
FROM por_admision;
"""


# ─────────────────────────────────────────────────────────────
# 7. Tabla final ml_features (PIVOT + JOIN)
# ─────────────────────────────────────────────────────────────

def build_ml_features_sql() -> str:
    vital_pivot = _pivot_select(VITAL_ITEMS, TEMPORAL_AGGS, "vit")
    lab_pivot   = _pivot_select(LAB_ITEMS,   TEMPORAL_AGGS, "lab")

    # Braden pivot: last, count, flag_missing por subescala
    braden_parts = []
    for iid, name in BRADEN_ITEMS.items():
        braden_parts.append(
            f"    MAX(CASE WHEN br.itemid={iid} THEN br.last_v  END) AS {name}_last"
        )
        braden_parts.append(
            f"    MAX(CASE WHEN br.itemid={iid} THEN br.count_v END) AS {name}_count"
        )
        braden_parts.append(
            f"    COALESCE(MAX(CASE WHEN br.itemid={iid} THEN 0 END), 1) AS {name}_flag_missing"
        )
    braden_cols = ",\n".join(braden_parts)

    # braden_total = suma de los 6 últimos valores (NULL si alguna falta)
    braden_total_parts = " + ".join(
        [f"MAX(CASE WHEN br.itemid={iid} THEN br.last_v END)" for iid in BRADEN_ITEMS]
    )

    # Grupos de edad según Ley 19.828 (SENAMA): joven 60-74, viejo 75-84, longevo >=85
    age_groups = """
        CASE
            WHEN age_at_adm BETWEEN 60 AND 74 THEN 'joven_60_74'
            WHEN age_at_adm BETWEEN 75 AND 84 THEN 'viejo_75_84'
            ELSE 'longevo_85plus'
        END AS age_group,
        (age_at_adm BETWEEN 60 AND 74)::INT AS age_joven,
        (age_at_adm BETWEEN 75 AND 84)::INT AS age_viejo,
        (age_at_adm >= 85)::INT             AS age_longevo"""

    # myocardial_infarction faltaba desde el commit inicial por omisión: la tabla
    # comorbidities la calcula, pero nunca llegaba al modelo.  Se incorpora en v2.1
    # (decisión D3 del autor, results/registro_decisiones.md).
    comorbid_cols = [
        "myocardial_infarction",
        "heart_failure", "peripheral_vascular", "cerebrovascular", "dementia", "copd",
        "connective_tissue", "peptic_ulcer", "liver_mild", "diabetes_uncomplicated",
        "diabetes_complicated", "hemiplegia", "renal_disease", "malignancy",
        "liver_severe", "metastatic_cancer", "aids_hiv",
        "malnutrition", "anemia", "sepsis", "incontinence", "coagulopathy",
        "charlson_score",
    ]
    comorbid_select = ",\n    ".join([f"COALESCE(cm.{c}, 0) AS {c}" for c in comorbid_cols])

    return f"""
CREATE OR REPLACE TABLE ml_features AS

SELECT
    -- Identifiers
    a.subject_id,
    a.hadm_id,
    a.stay_id,

    -- Demographics
    a.age_at_adm,
    CASE WHEN a.gender = 'F' THEN 1 ELSE 0 END AS is_female,
    {age_groups},

    -- Admission
    a.los_hosp_hours,
    a.los_icu_hours,
    a.hospital_expire_flag,
    a.admission_type,

    -- Comorbilidades (Charlson + factores LPP)
    {comorbid_select},

    -- Vitales (48h desde icu_intime) — 9 items × 9 aggs + 9 flag_missing
{vital_pivot},

    -- Laboratorios (48h desde icu_intime) — 11 items × 9 aggs + 11 flag_missing
{lab_pivot},

    -- Braden (224054-224059) — 6 subescalas × (last + count + flag_missing) + total
{braden_cols},
    ({braden_total_parts}) AS braden_total,
    COALESCE(MAX(CASE WHEN br.itemid = 224054 THEN 0 END), 1) AS braden_any_flag_missing,

    -- Labels (multiclase conservada para extensión futura)
    COALESCE(lbl.zona_anatomica, 'sin_lpp') AS zona_anatomica,
    COALESCE(lbl.target_sacro, 0)            AS target_sacro

FROM anchor_icu a

-- Vitales: LEFT JOIN para conservar filas sin mediciones (flag_missing=1)
LEFT JOIN tmp_vitals_agg vit USING (hadm_id)

-- Labs: LEFT JOIN
LEFT JOIN tmp_labs_agg lab USING (hadm_id)

-- Braden: LEFT JOIN
LEFT JOIN tmp_braden_agg br USING (hadm_id)

-- Comorbilidades: LEFT JOIN (no todas las admisiones tienen diagnósticos codificados)
LEFT JOIN comorbidities cm USING (hadm_id)

-- Labels: LEFT JOIN (admisiones sin LPP tendrán NULL → COALESCE a 'sin_lpp' / 0)
LEFT JOIN tmp_labels lbl USING (hadm_id)

GROUP BY
    a.subject_id, a.hadm_id, a.stay_id, a.age_at_adm, a.gender,
    a.los_hosp_hours, a.los_icu_hours, a.hospital_expire_flag, a.admission_type,
    {", ".join([f"cm.{c}" for c in comorbid_cols])},
    lbl.zona_anatomica, lbl.target_sacro;
"""


# ─────────────────────────────────────────────────────────────
# 8. Pruning de features con > 50 % de faltantes
# ─────────────────────────────────────────────────────────────

def prune_high_missing(con: duckdb.DuckDBPyConnection) -> List[str]:
    """
    Imprime la cobertura de cada columna y devuelve lista de columnas con >50% faltantes.
    La tabla ml_features NO se modifica aquí; se genera la lista para informar.
    """
    cols = [c[0] for c in con.execute("DESCRIBE ml_features").fetchall()]
    n_total = con.execute("SELECT COUNT(*) FROM ml_features").fetchone()[0]

    pruned = []
    coverage_rows = []
    for col in cols:
        # Solo aplica a features numéricas/categóricas, no a IDs ni target
        if col in ("subject_id", "hadm_id", "stay_id", "zona_anatomica",
                   "target_sacro", "admission_type", "age_group"):
            continue
        n_null = con.execute(
            f"SELECT COUNT(*) FROM ml_features WHERE {col} IS NULL"
        ).fetchone()[0]
        pct_missing = round(100 * n_null / n_total, 1)
        coverage_rows.append((col, pct_missing))
        if pct_missing > 50:
            pruned.append(col)

    log.info("\n  Cobertura de features (% faltante):")
    for col, pct in sorted(coverage_rows, key=lambda x: -x[1]):
        flag = " *** PODA >50%" if col in pruned else ""
        log.info(f"    {col:50s}  {pct:5.1f}%{flag}")

    if pruned:
        log.warning(f"\n  PODA: {len(pruned)} features con >50% faltantes:\n    {pruned}")
    else:
        log.info("  Sin features podadas (ninguna supera 50% de faltantes).")

    # Persistencia del reporte de missingness (incluye albumin_*, crp_* y el resto
    # de columnas auditadas arriba) para trazabilidad, sin alterar el cálculo previo.
    out_path = ROOT / get_config()["paths"]["results"] / "tables" / "lab_missingness.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    missing_df = pd.DataFrame(coverage_rows, columns=["feature", "pct_missing"])
    missing_df["poda_50pct"] = missing_df["feature"].isin(pruned)
    missing_df = missing_df.sort_values("pct_missing", ascending=False)
    missing_df.to_csv(out_path, index=False)
    log.info(f"  Reporte de missingness guardado en: {out_path}")

    return pruned


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def build(rebuild: bool = False):
    log.info(f"BD: {DB_PATH}")
    con = duckdb.connect(str(DB_PATH))

    steps = [
        ("anchor_icu",       SQL_ANCHOR,            "Tabla ancla (subject/hadm/stay_id + ventana)"),
        ("tmp_chart_48h",    build_chart_sql(),      "Escaneo UNICO chartevents (vitales + Braden)"),
        ("tmp_labs_48h",     build_labs_sql(),       "Escaneo UNICO labevents"),
        ("tmp_vitals_agg",   build_vitals_agg_sql(), "Agregaciones vitales (mean/std/min/max/median/count/last/slope)"),
        ("tmp_labs_agg",     build_labs_agg_sql(),   "Agregaciones laboratorios"),
        ("tmp_braden_agg",   build_braden_agg_sql(), "Agregaciones Braden (last + count)"),
        ("tmp_labels",       SQL_LABELS,             "Labels + zona_anatomica desde ICD-10"),
        ("ml_features",      build_ml_features_sql(),"Tabla final ml_features (PIVOT + JOIN)"),
    ]

    for tname, sql, desc in steps:
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            f"WHERE table_name = '{tname}'"
        ).fetchone()[0]
        if exists and not rebuild:
            n = con.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
            log.info(f"  SKIP  {tname:25s} ({n:,} filas)")
            continue

        log.info(f"\n  --> {desc}")
        con.execute(sql)
        n = con.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
        log.info(f"      {tname:25s}: {n:,} filas")

    # Auditoría de cobertura + poda
    log.info("\n" + "=" * 60)
    log.info("  AUDITORIA DE COBERTURA")
    log.info("=" * 60)
    pruned = prune_high_missing(con)

    # Resumen del dataset final
    summary = con.execute("""
        SELECT
            COUNT(*)                             AS n_total,
            SUM(target_sacro)                    AS n_sacro,
            ROUND(100.0*SUM(target_sacro)/COUNT(*),2) AS pct_sacro,
            COUNT(DISTINCT subject_id)           AS n_pacientes,
            ROUND(AVG(age_at_adm),1)             AS edad_media,
            (SELECT COUNT(*) FROM information_schema.columns
             WHERE table_name='ml_features') AS n_features
        FROM ml_features
    """).df()
    log.info("\n=== DATASET FINAL ===")
    for c in summary.columns:
        log.info(f"  {c:30s}: {summary[c].iloc[0]}")

    if pruned:
        log.warning(f"\nFEATURES A EXCLUIR EN MODELADO (>50% faltantes): {pruned}")
        log.warning("Estas columnas NO se incluirán en export_splits.py.")

    con.close()
    log.info(f"\nml_features construida en {DB_PATH}")
    return pruned


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    build(rebuild=args.rebuild)
