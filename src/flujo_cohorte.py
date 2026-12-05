"""
flujo_cohorte.py — Conteo de admisiones en cada filtro de la cohorte.

Replica paso a paso los criterios de SQL_COHORT (db_build.py), con las mismas
expresiones y los parámetros de configs/config.yaml, para que el diagrama de la
cohorte (figura 3.1) y el texto del informe tengan un archivo de respaldo.
Además cuenta, entre las admisiones excluidas por no tener CIE-10, las que tienen
el código CIE-9 707.03 (úlcera por presión de la espalda baja), que sustentan la
limitación sobre la era CIE-9.

Solo lectura sobre db/mimic4_lpp.duckdb.

Salidas: results/tables/flujo_cohorte.csv y results/tables/correccion_etiqueta.csv

Ejecutar:
    python src/flujo_cohorte.py
"""

import sys
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()
MIN_AGE = cfg["cohort"]["min_age"]
MIN_LOS = cfg["cohort"]["min_los_hours"]
ICD_VER = cfg["labels"]["icd_version"]


def main():
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    con.execute(f"""
        CREATE TEMP TABLE base AS
        SELECT a.hadm_id, p.subject_id,
               p.anchor_age + (YEAR(CAST(a.admittime AS TIMESTAMP)) - p.anchor_year) AS age_at_adm,
               DATE_DIFF('hour', CAST(a.admittime AS TIMESTAMP), CAST(a.dischtime AS TIMESTAMP)) AS los_hosp_hours,
               a.hadm_id IN (SELECT hadm_id FROM icustays) AS con_uci,
               a.hadm_id IN (SELECT DISTINCT hadm_id FROM diagnoses_icd WHERE icd_version = {ICD_VER}) AS con_cie10
        FROM patients p JOIN admissions a USING (subject_id)
    """)
    pasos = [
        ("0", "Todas las admisiones de MIMIC-IV v3.1", "TRUE"),
        ("1", f"Edad al ingreso >= {MIN_AGE} años", f"age_at_adm >= {MIN_AGE}"),
        ("2", f"Hospitalización >= {MIN_LOS} h", f"age_at_adm >= {MIN_AGE} AND los_hosp_hours >= {MIN_LOS}"),
        ("3", "Al menos una estancia en UCI",
         f"age_at_adm >= {MIN_AGE} AND los_hosp_hours >= {MIN_LOS} AND con_uci"),
        ("4", f"Codificada en CIE-{ICD_VER}",
         f"age_at_adm >= {MIN_AGE} AND los_hosp_hours >= {MIN_LOS} AND con_uci AND con_cie10"),
    ]
    filas, previo = [], None
    for paso, criterio, cond in pasos:
        n, pac = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT subject_id) FROM base WHERE {cond}").fetchone()
        filas.append({"paso": paso, "criterio": criterio, "admisiones": int(n), "pacientes": int(pac),
                      "excluidas_en_este_paso": None if previo is None else int(previo - n)})
        previo = n

    # Control: el último paso debe coincidir con la cohorte de la base
    n_cohorte = con.execute("SELECT COUNT(*) FROM cohort_lpp").fetchone()[0]
    if n_cohorte != filas[-1]["admisiones"]:
        raise SystemExit(f"El flujo no reproduce cohort_lpp: {filas[-1]['admisiones']} vs {n_cohorte}")

    pos = con.execute("SELECT COUNT(*), SUM(target_sacro) FROM ml_features").fetchone()
    filas.append({"paso": "5", "criterio": "Etiqueta por admisión: con código L89.15x",
                  "admisiones": int(pos[1]), "pacientes": None, "excluidas_en_este_paso": None})

    excl = con.execute(f"""
        SELECT COUNT(DISTINCT b.hadm_id)
        FROM base b JOIN diagnoses_icd d USING (hadm_id)
        WHERE b.age_at_adm >= {MIN_AGE} AND b.los_hosp_hours >= {MIN_LOS} AND b.con_uci
          AND NOT b.con_cie10 AND d.icd_version = 9 AND REPLACE(d.icd_code, '.', '') = '70703'
    """).fetchone()[0]
    filas.append({"paso": "4b", "criterio": "Excluidas en el paso 4 con código CIE-9 707.03",
                  "admisiones": int(excl), "pacientes": None, "excluidas_en_este_paso": None})

    # Desglose del paso 4: solo CIE-9 frente a sin ningún diagnóstico
    solo9, sin_cod = con.execute(f"""
        SELECT COUNT(*) FILTER (WHERE con_cie9), COUNT(*) FILTER (WHERE NOT con_cie9)
        FROM (SELECT b.hadm_id,
                     b.hadm_id IN (SELECT hadm_id FROM diagnoses_icd WHERE icd_version = 9) AS con_cie9
              FROM base b
              WHERE b.age_at_adm >= {MIN_AGE} AND b.los_hosp_hours >= {MIN_LOS} AND b.con_uci AND NOT b.con_cie10)
    """).fetchone()
    filas.append({"paso": "4c", "criterio": "Excluidas en el paso 4: con códigos CIE-9 y sin CIE-10",
                  "admisiones": int(solo9), "pacientes": None, "excluidas_en_este_paso": None})
    filas.append({"paso": "4d", "criterio": "Excluidas en el paso 4: sin ningún diagnóstico registrado",
                  "admisiones": int(sin_cod), "pacientes": None, "excluidas_en_este_paso": None})

    # Corrección de la etiqueta (v0 -> v2): la etiqueta antigua tomaba un solo código
    # por paciente (tabla lpp_labels: primera admisión con L89, código de menor seq_num).
    et = con.execute("""
        SELECT COUNT(*) FILTER (WHERE m.target_sacro = 1)                                       AS sacras,
               COUNT(*) FILTER (WHERE l.lpp_icd_code LIKE 'L8915%')                              AS positivas_v0,
               COUNT(*) FILTER (WHERE m.target_sacro = 1 AND l.hadm_id IS NULL)                  AS no_primer_evento,
               COUNT(*) FILTER (WHERE m.target_sacro = 1 AND l.hadm_id IS NOT NULL
                                      AND l.lpp_icd_code NOT LIKE 'L8915%')                     AS codigo_de_otra_zona
        FROM ml_features m LEFT JOIN lpp_labels l USING (hadm_id)
    """).fetchone()
    et = dict(zip(["sacras", "positivas_v0", "no_primer_evento", "codigo_de_otra_zona"], map(int, et)))
    et["sacras_etiquetadas_negativas_v0"] = et["sacras"] - et["positivas_v0"]
    if et["sacras_etiquetadas_negativas_v0"] != et["no_primer_evento"] + et["codigo_de_otra_zona"]:
        raise SystemExit(f"El desglose de la etiqueta no cuadra: {et}")
    n_coh = con.execute("SELECT COUNT(*) FROM ml_features").fetchone()[0]
    et["prevalencia_v0_pct"] = round(100 * et["positivas_v0"] / n_coh, 2)
    et["prevalencia_corregida_pct"] = round(100 * et["sacras"] / n_coh, 2)
    out_et = ROOT / cfg["paths"]["results"] / "tables" / "correccion_etiqueta.csv"
    out_et.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"medida": k, "valor": v} for k, v in et.items()]).to_csv(out_et, index=False, encoding="utf-8")
    log.info(f"Escrito {out_et}: {et}")
    con.close()

    df = pd.DataFrame(filas)
    out = ROOT / cfg["paths"]["results"] / "tables" / "flujo_cohorte.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, encoding="utf-8")
    log.info(f"Escrito {out}\n{df.to_string(index=False)}")


if __name__ == "__main__":
    main()
