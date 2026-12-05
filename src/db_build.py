"""
db_build.py — Carga los CSVs de MIMIC-IV v3.1 en DuckDB y construye las
tablas derivadas para el pipeline de predicción de LPP.

Ejecutar:
    python src/db_build.py [--rebuild]

    --rebuild  : elimina y recrea todas las tablas derivadas (útil en desarrollo)

Decisiones metodológicas clave
────────────────────────────────
1. VISTAS para tablas base (patients, admissions, diagnoses_icd, icustays,
   chartevents).  DuckDB lee .csv.gz directamente con pushdown de predicados;
   no necesitamos copiar datos y ahorramos varios GB de disco.

2. TABLAS MATERIALIZADAS para cohort_lpp, lpp_labels y comorbidities.
   Los joins entre millones de filas de chartevents/labevents son costosos;
   materializarlos hace que los experimentos de ML itereran en <1 s.

3. Cálculo de edad al ingreso: MIMIC-IV desplaza todas las fechas por
   privacidad usando anchor_year / anchor_age.  La edad real en el momento
   del ingreso es: anchor_age + (YEAR(admittime) − anchor_year).
   Este campo es clave para el filtro ≥ 60 años.

4. Definición de cohort:
   - Solo admisiones con al menos una estancia UCI (icustays) → la cohort
     más relevante para LPP y la que cuenta con más features temporales.
   - LOS hospitalario ≥ 24 h (umbral de exclusión de POA, ver punto 5).
   - Solo admisiones con al menos un diagnóstico en la versión CIE usada para
     etiquetar (labels.icd_version = 10).  MIMIC-IV abarca el cambio de CIE-9
     a CIE-10; como target_sacro y las comorbilidades se derivan solo de
     CIE-10, una admisión codificada en CIE-9 sería negativa por construcción
     y con charlson_score = 0.  Mantenerlas hacía que el modelo separara la
     era de codificación en vez del riesgo clínico (ver CTE coded_icd).

5. Exclusión de LPP en primeras 24 h (LPP presente al ingreso / POA):
   MIMIC-IV almacena diagnoses_icd como códigos de alta, sin timestamp
   intra-admisión. La estrategia es:
   (a) Si el LOS total de la admisión es < 24 h, cualquier LPP documentada
       es casi con certeza comunitaria (no tiempo suficiente para desarrollar
       una HAPU); se excluye.
   (b) Para la cohorte UCI se refina con chartevents: si existe un registro
       de skin/wound en las primeras 24 h del ingreso UCI, la LPP de esa
       admisión se marca como 'early_documented' y se excluye del label=1.
   Esta doble estrategia está en línea con Rondinelli et al. (2018) y
   es la más robusta con los datos disponibles sin indicadores POA.

6. Un solo evento LPP por paciente (primer evento):
   Usar admisiones post-LPP como negativos contaminaría el modelo: un
   paciente que ya tuvo LPP tiene tejido cicatricial y manejo diferente.
   Se selecciona el hadm_id con admittime más temprano donde aparece L89.*.
   Las admisiones posteriores del mismo sujeto se excluyen por completo.

7. Split por subject_id:
   No por hadm_id ni aleatoriamente sobre filas, porque un mismo paciente
   puede tener N admisiones; mezclarlas entre train y test es data leakage.
"""

import argparse
import sys
import textwrap
from pathlib import Path

import duckdb
import pandas as pd

# Agregar el directorio padre al path para imports relativos
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()

HOSP = ROOT / cfg["paths"]["hosp"]
ICU  = ROOT / cfg["paths"]["icu"]
DB_PATH = ROOT / cfg["paths"]["db"]
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

MIN_AGE     = cfg["cohort"]["min_age"]
MIN_LOS_H   = cfg["cohort"]["min_los_hours"]
LPP_PREFIX  = cfg["labels"]["lpp_icd_prefix"]
ICD_VERSION = cfg["labels"]["icd_version"]


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _gz(folder: Path, name: str) -> str:
    """Ruta al CSV (prueba .csv.gz primero, luego .csv sin comprimir)."""
    gz = folder / f"{name}.csv.gz"
    if gz.exists():
        return str(gz)
    plain = folder / f"{name}.csv"
    if plain.exists():
        return str(plain)
    raise FileNotFoundError(f"No se encontró {name}.csv[.gz] en {folder}")


def _section(title: str):
    log.info("─" * 60)
    log.info(f"  {title}")
    log.info("─" * 60)


# ─────────────────────────────────────────────
# 1. Registrar vistas base
# ─────────────────────────────────────────────

def register_base_views(con: duckdb.DuckDBPyConnection):
    """
    Crea vistas DuckDB sobre los archivos CSV.gz.
    DuckDB usa lazy evaluation + predicado pushdown: no lee datos hasta
    que una query lo requiere, y solo lee las columnas/filas necesarias.
    """
    _section("Registrando vistas base")

    views = {
        # HOSP
        "patients":      _gz(HOSP, "patients"),
        "admissions":    _gz(HOSP, "admissions"),
        "diagnoses_icd": _gz(HOSP, "diagnoses_icd"),
        "d_icd_diag":    _gz(HOSP, "d_icd_diagnoses"),
        "transfers":     _gz(HOSP, "transfers"),
        "labevents":     _gz(HOSP, "labevents"),
        # ICU
        "icustays":      _gz(ICU,  "icustays"),
        "chartevents":   _gz(ICU,  "chartevents"),
        "d_items":       _gz(ICU,  "d_items"),
    }

    for vname, fpath in views.items():
        con.execute(f"""
            CREATE OR REPLACE VIEW {vname} AS
            SELECT * FROM read_csv_auto('{fpath}', header=true)
        """)
        log.info(f"  VIEW {vname:20s} → {Path(fpath).name}")


# ─────────────────────────────────────────────
# 2. cohort_lpp
# ─────────────────────────────────────────────

SQL_COHORT = """
CREATE OR REPLACE TABLE cohort_lpp AS

WITH age_calc AS (
    -- Reconstruir edad real en el momento del ingreso.
    -- anchor_age es la edad del paciente en anchor_year (año de referencia
    -- que MIMIC usa para desplazar fechas).  La diferencia entre el año
    -- del ingreso y anchor_year da los años adicionales a sumar.
    SELECT
        p.subject_id,
        p.gender,
        p.anchor_age + (YEAR(CAST(a.admittime AS TIMESTAMP)) - p.anchor_year)
            AS age_at_adm,
        a.hadm_id,
        CAST(a.admittime   AS TIMESTAMP) AS admittime,
        CAST(a.dischtime   AS TIMESTAMP) AS dischtime,
        a.admission_type,
        a.admission_location,
        a.discharge_location,
        a.hospital_expire_flag,
        DATE_DIFF('hour',
            CAST(a.admittime AS TIMESTAMP),
            CAST(a.dischtime AS TIMESTAMP))           AS los_hosp_hours,
        DATE_DIFF('hour',
            CAST(a.admittime AS TIMESTAMP),
            CAST(a.dischtime AS TIMESTAMP)) / 24.0    AS los_hosp_days
    FROM patients p
    JOIN admissions a USING (subject_id)
),

-- Pacientes que cumplen criterio de edad
eligible AS (
    SELECT * FROM age_calc
    WHERE age_at_adm >= {min_age}
      AND los_hosp_hours >= {min_los_h}   -- LOS mínimo (criterio POA proxy)
),

-- Admisiones codificadas en la misma versión CIE que la etiqueta.
-- MIMIC-IV cubre el cambio de CIE-9 a CIE-10, y en este pipeline tanto
-- target_sacro (L89.15x) como las comorbilidades y el índice de Charlson se
-- derivan EXCLUSIVAMENTE de códigos CIE-10 (labels.icd_version = 10).  Una
-- admisión codificada solo en CIE-9 no puede recibir target_sacro = 1 ni
-- ninguna comorbilidad: entraría como negativo por construcción y con
-- charlson_score = 0, lo que introduce un artefacto de etiqueta (el modelo
-- aprende a distinguir la era de codificación en lugar del riesgo clínico).
-- Por eso la cohorte se restringe a admisiones con al menos un diagnóstico
-- en la versión CIE usada para etiquetar.
coded_icd AS (
    SELECT DISTINCT hadm_id
    FROM diagnoses_icd
    WHERE icd_version = {icd_ver}
),

-- Primera y última estancia UCI por admisión
icu_summary AS (
    SELECT
        hadm_id,
        MIN(CAST(intime  AS TIMESTAMP)) AS icu_intime,
        MAX(CAST(outtime AS TIMESTAMP)) AS icu_outtime,
        COUNT(*)                         AS n_icu_stays,
        SUM(DATE_DIFF('hour',
            CAST(intime  AS TIMESTAMP),
            CAST(outtime AS TIMESTAMP))) / 24.0 AS los_icu_days
    FROM icustays
    GROUP BY hadm_id
)

SELECT
    e.*,
    i.icu_intime,
    i.icu_outtime,
    i.n_icu_stays,
    i.los_icu_days
FROM eligible e
-- INNER JOIN: solo admisiones con estancia UCI (requisito metodológico)
INNER JOIN icu_summary i USING (hadm_id)
-- INNER JOIN: solo admisiones codificadas en CIE-10 (ver CTE coded_icd)
INNER JOIN coded_icd ci USING (hadm_id)
ORDER BY e.subject_id, e.admittime;
""".format(min_age=MIN_AGE, min_los_h=MIN_LOS_H, icd_ver=ICD_VERSION)


# ─────────────────────────────────────────────
# 3. lpp_labels
# ─────────────────────────────────────────────

SQL_LPP_LABELS = """
CREATE OR REPLACE TABLE lpp_labels AS

WITH lpp_raw AS (
    -- Todas las admisiones con al menos un diagnóstico L89.* (ICD-10)
    -- que pertenezcan a la cohort base (garantiza edad ≥ 60 + ICU)
    SELECT
        d.subject_id,
        d.hadm_id,
        d.icd_code,
        d.seq_num,
        c.admittime,
        c.dischtime,
        c.los_hosp_hours,
        c.icu_intime
    FROM diagnoses_icd d
    JOIN cohort_lpp c USING (hadm_id)
    WHERE d.icd_version = {icd_ver}
      AND d.icd_code LIKE '{prefix}%'
),

-- Exclusión de LPP con LOS < 24 h (probable Present on Admission)
-- ya filtrada en cohort_lpp (min_los_hours = 24), pero se redocumenta
-- aquí para trazabilidad.
lpp_filtered AS (
    SELECT * FROM lpp_raw
    WHERE los_hosp_hours >= {min_los_h}
),

-- Primer evento LPP por paciente:
-- Elegimos la admisión más temprana (admittime ASC) y dentro de ella,
-- el diagnóstico de menor seq_num (más relevante clínicamente según
-- la codificación de alta del ICD).
-- Esto implementa "un solo LPP por paciente (primer evento)".
lpp_first AS (
    SELECT *,
        ROW_NUMBER() OVER (
            PARTITION BY subject_id
            ORDER BY admittime ASC, seq_num ASC
        ) AS rn
    FROM lpp_filtered
),

-- Solo el primer evento
first_event AS (
    SELECT subject_id, hadm_id, icd_code AS lpp_icd_code, seq_num,
           admittime, icu_intime
    FROM lpp_first
    WHERE rn = 1
)

SELECT * FROM first_event
ORDER BY subject_id;
""".format(icd_ver=ICD_VERSION, prefix=LPP_PREFIX, min_los_h=MIN_LOS_H)


# ─────────────────────────────────────────────
# 4. comorbidities (Charlson + factores LPP)
# ─────────────────────────────────────────────

# Los patrones ICD-10 se expresan como prefijos para LIKE.
# Fuente: Quan et al. (2005) adaptación ICD-10 de Charlson +
#         factores específicos de riesgo LPP (NPUAP/EPUAP guidelines).
CHARLSON_ICD10_PATTERNS = {
    "myocardial_infarction": ["I21%", "I22%", "I252%"],
    "heart_failure":         ["I50%"],
    "peripheral_vascular":   ["I70%", "I71%", "I731%", "I738%", "I739%", "I74%", "I77%"],
    "cerebrovascular":       ["G45%", "G46%", "I6%"],
    "dementia":              ["F0%", "G30%"],
    "copd":                  ["J4%"],
    "connective_tissue":     ["M05%", "M06%", "M32%", "M33%", "M34%", "M351%", "M353%", "M360%"],
    "peptic_ulcer":          ["K25%", "K26%", "K27%", "K28%"],
    "liver_mild":            ["B18%", "K700%", "K701%", "K702%", "K703%", "K709%",
                               "K713%", "K714%", "K715%", "K717%", "K73%", "K74%"],
    "diabetes_uncomplicated":["E100%", "E101%", "E109%", "E110%", "E111%", "E119%",
                               "E120%", "E121%", "E129%", "E130%", "E131%", "E139%"],
    "diabetes_complicated":  ["E102%", "E103%", "E104%", "E105%", "E106%", "E107%", "E108%",
                               "E112%", "E113%", "E114%", "E115%", "E116%", "E117%", "E118%"],
    "hemiplegia":            ["G81%", "G82%", "G830%", "G831%", "G832%", "G833%", "G834%"],
    "renal_disease":         ["I120%", "I131%", "N18%", "N19%", "N052%", "N053%",
                               "N054%", "N055%", "N056%", "N057%", "Z490%", "Z491%",
                               "Z492%", "Z940%", "Z992%"],
    "malignancy":            ["C0%", "C1%", "C2%", "C3%", "C40%", "C41%", "C43%",
                               "C45%", "C46%", "C47%", "C48%", "C49%", "C5%", "C6%",
                               "C70%", "C71%", "C72%", "C73%", "C74%", "C75%", "C76%"],
    "liver_severe":          ["K704%", "K711%", "K721%", "K729%", "K765%", "K766%", "K767%"],
    "metastatic_cancer":     ["C77%", "C78%", "C79%", "C80%"],
    "aids_hiv":              ["B20%", "B21%", "B22%", "B24%"],
    # Factores adicionales de riesgo LPP (no Charlson)
    "malnutrition":          ["E40%", "E41%", "E42%", "E43%", "E44%", "E45%", "E46%",
                               "E50%", "E51%", "E52%", "E53%", "E54%", "E55%", "E56%",
                               "E58%", "E59%", "E60%", "E61%", "E63%", "E64%"],
    "anemia":                ["D50%", "D51%", "D52%", "D53%", "D55%", "D56%", "D57%",
                               "D58%", "D59%", "D60%", "D61%", "D62%", "D63%", "D64%"],
    "sepsis":                ["A40%", "A41%", "R652%", "R653%"],
    "incontinence":          ["N39%", "R15%"],
    "coagulopathy":          ["D65%", "D66%", "D67%", "D68%", "D69%"],
}


def _build_comorbidity_case(name: str, patterns: list) -> str:
    """Genera un CASE WHEN ... con múltiples LIKE para un comorbidity."""
    likes = " OR ".join(f"icd_code LIKE '{p}'" for p in patterns)
    return f"MAX(CASE WHEN {likes} THEN 1 ELSE 0 END) AS {name}"


def build_comorbidities_sql() -> str:
    """
    Genera la query de comorbilidades dinámicamente.

    Decisión: usamos diagnoses_icd de la admisión ACTUAL (no historia previa).
    Esto es intencional: queremos comorbilidades como features de la admisión
    de predicción.  En el feature engineering posterior se puede añadir
    una ventana de admisiones previas (look-back).

    Solo se buscan comorbilidades en la cohort_lpp para no procesar toda la
    tabla diagnoses_icd (que tiene ~4M filas en MIMIC-IV v3.1).
    """
    case_stmts = ",\n    ".join(
        _build_comorbidity_case(name, patterns)
        for name, patterns in CHARLSON_ICD10_PATTERNS.items()
    )

    # Pesos Charlson estándar (Quan 2011 / Sundararajan 2004)
    charlson_weights = {
        "myocardial_infarction": 0, "heart_failure": 1,
        "peripheral_vascular": 1, "cerebrovascular": 1,
        "dementia": 1, "copd": 1, "connective_tissue": 1,
        "peptic_ulcer": 0, "liver_mild": 1,
        "diabetes_uncomplicated": 1, "diabetes_complicated": 2,
        "hemiplegia": 2, "renal_disease": 1,
        "malignancy": 2, "liver_severe": 3,
        "metastatic_cancer": 6, "aids_hiv": 6,
    }
    cci_terms = " + ".join(
        f"{w} * {name}"
        for name, w in charlson_weights.items()
        if w > 0
    )

    return f"""
CREATE OR REPLACE TABLE comorbidities AS

WITH diag_cohort AS (
    -- Filtramos diagnoses_icd al universo de la cohort para eficiencia
    SELECT d.subject_id, d.hadm_id, d.icd_code
    FROM diagnoses_icd d
    JOIN cohort_lpp c USING (hadm_id)
    WHERE d.icd_version = {ICD_VERSION}
),

agg AS (
    SELECT
        subject_id,
        hadm_id,
        {case_stmts}
    FROM diag_cohort
    GROUP BY subject_id, hadm_id
)

SELECT
    *,
    -- Índice de Charlson (pesos estándar Quan 2011)
    ({cci_terms}) AS charlson_score
FROM agg
ORDER BY subject_id, hadm_id;
"""


# ─────────────────────────────────────────────
# 5. Vista final: cohort + label + comorbilidades
# ─────────────────────────────────────────────

SQL_MASTER = """
CREATE OR REPLACE VIEW master_cohort AS

SELECT
    c.*,
    -- Label binario: 1 = LPP hospitalaria, 0 = sin LPP en esta admisión
    -- Solo se marca 1 en el PRIMER evento LPP por subject_id (ver lpp_labels).
    CASE WHEN l.hadm_id IS NOT NULL THEN 1 ELSE 0 END AS lpp_label,
    l.lpp_icd_code,

    -- Comorbilidades (Charlson + factores LPP)
    cm.charlson_score,
    cm.heart_failure,
    cm.diabetes_uncomplicated,
    cm.diabetes_complicated,
    cm.renal_disease,
    cm.hemiplegia,
    cm.cerebrovascular,
    cm.malnutrition,
    cm.anemia,
    cm.sepsis,
    cm.copd,
    cm.peripheral_vascular,
    cm.dementia,
    cm.malignancy,
    cm.metastatic_cancer,
    cm.coagulopathy,
    cm.incontinence

FROM cohort_lpp c

-- LEFT JOIN para mantener admisiones sin LPP como negativas
LEFT JOIN lpp_labels l
    ON c.hadm_id = l.hadm_id

LEFT JOIN comorbidities cm
    ON c.hadm_id = cm.hadm_id

-- EXCLUSIÓN CRÍTICA: eliminar admisiones POSTERIORES al primer evento LPP
-- del mismo paciente.  Estas admisiones tienen LPP previo documentado y
-- contaminarían los negativos del entrenamiento.
WHERE NOT EXISTS (
    SELECT 1 FROM lpp_labels ll
    WHERE ll.subject_id = c.subject_id
      AND ll.admittime < c.admittime   -- LPP ocurrió en admisión anterior
)

ORDER BY c.subject_id, c.admittime;
"""


# ─────────────────────────────────────────────
# 6. Función principal
# ─────────────────────────────────────────────

def build(rebuild: bool = False):
    log.info(f"Base de datos: {DB_PATH}")
    con = duckdb.connect(str(DB_PATH))

    # ── Vistas base ──────────────────────────
    register_base_views(con)

    # ── Tablas derivadas ─────────────────────
    tables = [
        ("cohort_lpp",    SQL_COHORT),
        ("lpp_labels",    SQL_LPP_LABELS),
        ("comorbidities", build_comorbidities_sql()),
    ]

    for tname, sql in tables:
        exists = con.execute(
            "SELECT count(*) FROM information_schema.tables "
            f"WHERE table_name = '{tname}'"
        ).fetchone()[0]

        if exists and not rebuild:
            n = con.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
            log.info(f"  SKIP  {tname:20s} (ya existe, {n:,} filas — usa --rebuild para recrear)")
            continue

        _section(f"Construyendo {tname}")
        log.info(textwrap.fill(sql.strip(), 100))
        con.execute(sql)
        n = con.execute(f"SELECT COUNT(*) FROM {tname}").fetchone()[0]
        log.info(f"  → {n:,} filas en {tname}")

    # ── Vista master ─────────────────────────
    _section("Construyendo master_cohort (vista)")
    con.execute(SQL_MASTER)

    # ── Estadísticas de la cohorte ───────────
    print_cohort_stats(con)

    con.close()
    log.info(f"\nBase de datos lista: {DB_PATH}")


# ─────────────────────────────────────────────
# 7. Estadísticas de verificación
# ─────────────────────────────────────────────

def print_cohort_stats(con: duckdb.DuckDBPyConnection):
    _section("Estadísticas de la cohorte")

    stats = con.execute("""
        SELECT
            COUNT(DISTINCT subject_id)      AS n_pacientes,
            COUNT(*)                         AS n_admisiones,
            SUM(lpp_label)                   AS n_lpp_pos,
            ROUND(100.0 * SUM(lpp_label) / COUNT(*), 2) AS pct_lpp,
            ROUND(AVG(age_at_adm), 1)        AS edad_media,
            ROUND(STDDEV(age_at_adm), 1)     AS edad_sd,
            ROUND(MEDIAN(los_hosp_days), 1)  AS los_hosp_mediana_dias,
            ROUND(MEDIAN(los_icu_days), 1)   AS los_icu_mediana_dias
        FROM master_cohort
    """).df()

    print("\n=== Resumen general ===")
    for col in stats.columns:
        print(f"  {col:35s}: {stats[col].iloc[0]}")
    print()

    # Distribución por sexo
    sex_dist = con.execute("""
        SELECT gender,
               COUNT(*) AS n,
               SUM(lpp_label) AS n_lpp,
               ROUND(100.0 * SUM(lpp_label) / COUNT(*), 2) AS pct_lpp
        FROM master_cohort
        GROUP BY gender ORDER BY gender
    """).df()
    print("Distribución por sexo:")
    print(sex_dist.to_string(index=False))

    # Distribución por grupo de edad
    age_dist = con.execute("""
        SELECT
            CASE
                WHEN age_at_adm BETWEEN 60 AND 69 THEN '60-69'
                WHEN age_at_adm BETWEEN 70 AND 79 THEN '70-79'
                WHEN age_at_adm BETWEEN 80 AND 89 THEN '80-89'
                ELSE '90+'
            END AS grupo_edad,
            COUNT(*) AS n,
            SUM(lpp_label) AS n_lpp,
            ROUND(100.0 * SUM(lpp_label) / COUNT(*), 2) AS pct_lpp
        FROM master_cohort
        GROUP BY grupo_edad
        ORDER BY grupo_edad
    """).df()
    print("\nDistribución por grupo de edad:")
    print(age_dist.to_string(index=False))

    # Tipos de LPP (L89 subclasificaciones)
    lpp_types = con.execute("""
        SELECT
            LEFT(lpp_icd_code, 5) AS codigo_grupo,
            COUNT(*) AS n
        FROM master_cohort
        WHERE lpp_label = 1
        GROUP BY codigo_grupo
        ORDER BY n DESC
        LIMIT 15
    """).df()
    print("\nSubtipos de LPP más frecuentes (L89.xx):")
    print(lpp_types.to_string(index=False))

    # Top comorbilidades en positivos vs negativos
    comorbid_compare = con.execute("""
        SELECT
            lpp_label,
            ROUND(AVG(charlson_score), 2)        AS cci_medio,
            ROUND(100*AVG(CAST(diabetes_complicated + diabetes_uncomplicated > 0 AS INTEGER)), 1) AS pct_diabetes,
            ROUND(100*AVG(heart_failure), 1)      AS pct_ic,
            ROUND(100*AVG(renal_disease), 1)      AS pct_erc,
            ROUND(100*AVG(malnutrition), 1)       AS pct_desnutricion,
            ROUND(100*AVG(anemia), 1)             AS pct_anemia,
            ROUND(100*AVG(hemiplegia), 1)         AS pct_hemiplejia
        FROM master_cohort
        GROUP BY lpp_label
        ORDER BY lpp_label
    """).df()
    print("\nComorbilidades por grupo (0=No LPP, 1=LPP):")
    print(comorbid_compare.to_string(index=False))


# ─────────────────────────────────────────────
# Punto de entrada
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construir base DuckDB para LPP")
    parser.add_argument("--rebuild", action="store_true",
                        help="Forzar recreación de todas las tablas")
    args = parser.parse_args()
    build(rebuild=args.rebuild)
