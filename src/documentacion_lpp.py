"""documentacion_lpp.py — ¿Cuándo se documentó por primera vez la LPP sacra de cada caso positivo?
(ronda 3, Fase 3B, decisión D5; no entrena modelos)

El código L89.15x de la etiqueta no tiene fecha. Enfermería, en cambio, registra en chartevents la
localización de cada lesión por presión ("Pressure Ulcer #N- Location", itemid 228506-228515, y
"Pressure Injury Location", 229864). Este script busca, para cada admisión positiva de la cohorte, el
primer registro de una lesión en la región sacra o coxígea (también en los negativos) y lo compara con la ventana de predicción
[icu_intime, icu_intime + 48 h] de la tabla anchor_icu.

Salidas, en results/v2_1_estricto/sensibilidad_temporal_etiqueta/:
  - valores_localizacion.csv: cada texto de localización que aparece en las admisiones positivas, con su
    frecuencia y si se clasificó como sacro/coxis (para revisar la regla de clasificación);
  - documentacion_positivos.csv: una fila por admisión positiva, con la primera documentación sacra, las
    horas desde el ingreso a UCI y si queda dentro de la ventana;
  - resumen_documentacion.json: conteos.

Uso:
    .venv/Scripts/python.exe src/documentacion_lpp.py
"""
import json
import time
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "db" / "mimic4_lpp.duckdb"
OUT = ROOT / "results" / "v2_1_estricto" / "sensibilidad_temporal_etiqueta"
ITEMS = list(range(228506, 228516)) + [229864]
SACRO = r"(sacr|coccy|coxis|sacrum|sacral)"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    con = duckdb.connect(str(DB), read_only=True)
    pos = con.sql("""
        select a.hadm_id, a.stay_id, a.t0, a.t48, m.target_sacro
        from anchor_icu a join ml_features m using (hadm_id)
    """).df()
    con.register("pos", pos)
    items = ", ".join(str(i) for i in ITEMS)
    reg = con.sql(f"""
        select c.hadm_id, c.stay_id, c.itemid, c.charttime, c.value
        from chartevents c
        where c.itemid in ({items}) and c.hadm_id in (select hadm_id from pos)
    """).df()
    con.close()
    reg["value"] = reg["value"].astype(str)
    reg["sacro"] = reg["value"].str.lower().str.contains(SACRO, regex=True)
    vals = (reg.groupby(["value", "sacro"]).size().rename("n").reset_index().sort_values("n", ascending=False))
    vals.to_csv(OUT / "valores_localizacion.csv", index=False, encoding="utf-8")

    primero = (reg[reg.sacro].groupby("hadm_id")["charttime"].min().rename("primera_doc_sacra").reset_index())
    cualquiera = (reg.groupby("hadm_id")["charttime"].min().rename("primera_doc_cualquier_lpp").reset_index())
    d = pos.merge(primero, on="hadm_id", how="left").merge(cualquiera, on="hadm_id", how="left")
    for c in ("t0", "t48", "primera_doc_sacra", "primera_doc_cualquier_lpp"):
        d[c] = pd.to_datetime(d[c])
    d["horas_desde_ingreso_uci"] = (d["primera_doc_sacra"] - d["t0"]).dt.total_seconds() / 3600
    d["documentada_en_ventana"] = d["primera_doc_sacra"].notna() & (d["primera_doc_sacra"] <= d["t48"])
    d["documentada_antes_ingreso_uci"] = d["primera_doc_sacra"].notna() & (d["primera_doc_sacra"] < d["t0"])
    d["tramo"] = pd.cut(d["horas_desde_ingreso_uci"], [-1e9, 0, 6, 24, 48, 1e9],
                        labels=["antes del ingreso a UCI", "0-6 h", "6-24 h", "24-48 h", "después de 48 h"])
    d.to_csv(OUT / "documentacion_cohorte.csv", index=False, encoding="utf-8")
    tramos = (d[d.primera_doc_sacra.notna()].groupby(["target_sacro", "tramo"], observed=False).size()
              .rename("admisiones").reset_index())
    tramos.to_csv(OUT / "documentacion_tramos.csv", index=False, encoding="utf-8")
    neg = d[d.target_sacro == 0]
    d = d[d.target_sacro == 1]
    d.to_csv(OUT / "documentacion_positivos.csv", index=False, encoding="utf-8")

    res = {
        "positivos": int(len(d)),
        "con_documentacion_de_lpp": int(d["primera_doc_cualquier_lpp"].notna().sum()),
        "con_documentacion_sacra": int(d["primera_doc_sacra"].notna().sum()),
        "sacra_en_ventana_48h": int(d["documentada_en_ventana"].sum()),
        "sacra_antes_ingreso_uci": int(d["documentada_antes_ingreso_uci"].sum()),
        "mediana_horas_desde_ingreso_uci": float(d["horas_desde_ingreso_uci"].median()),
        "negativos": int(len(neg)),
        "negativos_con_documentacion_sacra": int(neg["primera_doc_sacra"].notna().sum()),
        "negativos_sacra_en_ventana_48h": int(neg["documentada_en_ventana"].sum()),
        "items": ITEMS, "regla_sacro": SACRO, "segundos": round(time.time() - t0, 1),
    }
    (OUT / "resumen_documentacion.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
