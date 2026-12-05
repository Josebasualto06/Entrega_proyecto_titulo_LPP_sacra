"""
validez_detector.py — Validez de la regla de dirección frente a una referencia etiquetada.

Compara la etiqueta de referencia (ETIQUETADO_MANUAL.csv, columna "hay_inversion (si/no)", que
acepta "si", "no" y "ambiguo") con el veredicto de la regla
(results/<versión>/llm/muestra_ampliada/etiquetado_clave.csv).

La muestra no es aleatoria simple: tiene 30 reportes que la regla marcó y 30 que no marcó, de un
total de 600 reportes con 246 marcados.  Por eso se informan:
  - el valor predictivo positivo (VPP) y el negativo (VPN), estimados directamente en cada estrato,
    con intervalo de Wilson;
  - la sensibilidad, la especificidad y la tasa de inversión corregida (prev_real), ponderando cada
    estrato por su peso en los 600 reportes:
        prev_real = (246/600) × VPP + (354/600) × (1 − VPN)
    con intervalo por bootstrap estratificado (2.000 remuestreos, semilla 42) y con el rango que
    resulta de combinar los límites de Wilson de los dos estratos;
  - dos escenarios para la etiqueta "ambiguo": contada como "si" y contada como "no";
  - el mismo cálculo con la lectura alternativa de "junto con" (análisis de sensibilidad registrado
    antes de abrir el veredicto; ver ETIQUETADO_DESACUERDOS.md);
  - el acuerdo entre las pasadas A y B del etiquetado asistido, y el del autor cuando exista;
  - la inversión de la referencia según la posición del factor, solo como descripción;
  - la concordancia entre la regla y la referencia factor por factor;
  - el intervalo de la tasa de inversión de los 600 reportes con bootstrap por admisión (los 600
    reportes son 3 ejecuciones de cada una de 200 admisiones).

Salidas (results/<versión>/tables/):
  llm_validez_detector.csv, llm_validez_acuerdo.csv, llm_validez_posicion.csv,
  llm_validez_factores.csv, llm_validez_ic_por_admision.csv

Ejecutar:
    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto python src/llm_explainer/validez_detector.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging
from llm_explainer.evaluacion_ampliada import wilson
from llm_explainer.acuerdo_etiquetado import CARPETA, comparar, leer_csv_flexible, normalizar

log = setup_logging()
cfg = get_config()
RES = ROOT / cfg["paths"]["results"]
MUESTRA = RES / "llm" / "muestra_ampliada"
TAB = RES / "tables"
COL = "hay_inversion (si/no)"
B = 2000
SEMILLA = 42


def leer_etiqueta(v) -> str:
    e = normalizar(v)
    if e not in ("si", "no", "ambiguo"):
        raise SystemExit(f"Etiqueta no reconocida: {v!r} (se acepta si, no o ambiguo)")
    return e


def a_binaria(etiquetas: pd.Series, ambiguo_como: str) -> np.ndarray:
    return etiquetas.map(lambda e: 1.0 if e == "si" or (e == "ambiguo" and ambiguo_como == "si") else 0.0).to_numpy()


def ponderadas(inv_m: np.ndarray, inv_nm: np.ndarray, w_m: float, w_nm: float):
    """Tasa corregida, sensibilidad y especificidad a partir de las etiquetas de cada estrato."""
    p_m, p_nm = inv_m.mean(), inv_nm.mean()
    prev = w_m * p_m + w_nm * p_nm
    sens = w_m * p_m / prev if prev > 0 else np.nan
    esp = w_nm * (1 - p_nm) / (1 - prev) if prev < 1 else np.nan
    return prev, sens, esp


def estimar(etiquetas: pd.Series, marca: pd.Series, ambiguo_como: str, w_m: float, w_nm: float,
            escenario: str) -> list[dict]:
    y = a_binaria(etiquetas, ambiguo_como)
    m = marca.to_numpy() == 1
    inv_m, inv_nm = y[m], y[~m]
    vpp = wilson(inv_m.sum(), len(inv_m))
    vpn = wilson((1 - inv_nm).sum(), len(inv_nm))
    prev, sens, esp = ponderadas(inv_m, inv_nm, w_m, w_nm)

    # Bootstrap estratificado: se remuestrea dentro de cada estrato y se conservan sus pesos.
    rng = np.random.default_rng(SEMILLA)
    boot = np.array([ponderadas(rng.choice(inv_m, len(inv_m)), rng.choice(inv_nm, len(inv_nm)), w_m, w_nm)
                     for _ in range(B)])
    lo, hi = np.nanpercentile(boot, 2.5, axis=0), np.nanpercentile(boot, 97.5, axis=0)

    # Rango que resulta de combinar los límites de Wilson de VPP y VPN (las tres medidas son
    # monótonas en VPP y VPN).
    def con(vpp_, vpn_):
        return ponderadas(np.array([vpp_]), np.array([1 - vpn_]), w_m, w_nm)
    peor, mejor = con(vpp[1], vpn[1]), con(vpp[2], vpn[2])
    prev_rango = (w_m * vpp[1] + w_nm * (1 - vpn[2]), w_m * vpp[2] + w_nm * (1 - vpn[1]))

    base = {"escenario": escenario, "ambiguo_contado_como": ambiguo_como,
            "n_ambiguos": int((etiquetas == "ambiguo").sum())}
    r = lambda x: round(100 * float(x), 1)
    return [
        {**base, "medida": "VPP (marcados por la regla con inversión en la referencia)", "k": int(inv_m.sum()),
         "n": len(inv_m), "pct": r(vpp[0]), "ic_inf": r(vpp[1]), "ic_sup": r(vpp[2]), "metodo_ic": "Wilson"},
        {**base, "medida": "VPN (no marcados sin inversión en la referencia)", "k": int((1 - inv_nm).sum()),
         "n": len(inv_nm), "pct": r(vpn[0]), "ic_inf": r(vpn[1]), "ic_sup": r(vpn[2]), "metodo_ic": "Wilson"},
        {**base, "medida": "Sensibilidad (ponderada por estrato)", "pct": r(sens), "ic_inf": r(lo[1]),
         "ic_sup": r(hi[1]), "metodo_ic": f"bootstrap estratificado ({B}, semilla {SEMILLA})",
         "rango_wilson_inf": r(peor[1]), "rango_wilson_sup": r(mejor[1])},
        {**base, "medida": "Especificidad (ponderada por estrato)", "pct": r(esp), "ic_inf": r(lo[2]),
         "ic_sup": r(hi[2]), "metodo_ic": f"bootstrap estratificado ({B}, semilla {SEMILLA})",
         "rango_wilson_inf": r(peor[2]), "rango_wilson_sup": r(mejor[2])},
        {**base, "medida": "prev_real: tasa de inversión corregida", "pct": r(prev), "ic_inf": r(lo[0]),
         "ic_sup": r(hi[0]), "metodo_ic": f"bootstrap estratificado ({B}, semilla {SEMILLA})",
         "rango_wilson_inf": r(prev_rango[0]), "rango_wilson_sup": r(prev_rango[1])},
    ]


def acuerdo() -> pd.DataFrame:
    a = leer_csv_flexible(CARPETA / "pasada_A.csv")
    b = leer_csv_flexible(CARPETA / "pasada_B.csv")
    ab = a.merge(b, on="id", suffixes=("_A", "_B"))
    filas = comparar([normalizar(e) for e in ab.etiqueta_A], [normalizar(e) for e in ab.etiqueta_B],
                     "pasada A frente a pasada B")
    rev = leer_csv_flexible(ROOT / "REVISION_AUTOR_ETIQUETADO.csv")
    col = next(c for c in rev.columns if c.startswith("mi_etiqueta"))
    rev["mi_etiqueta"] = rev[col].map(normalizar)
    hechas = rev[rev.mi_etiqueta.isin(["si", "no", "ambiguo"])]
    if len(hechas):
        mapa = pd.read_csv(CARPETA / "revision_autor_correspondencia.csv", dtype=str)
        final = leer_csv_flexible(ROOT / "ETIQUETADO_MANUAL.csv")[["id", COL]]
        m = hechas.merge(mapa, on="numero").merge(final, on="id")
        filas += comparar([normalizar(e) for e in m[COL]], list(m.mi_etiqueta),
                          f"etiqueta final frente al autor ({len(m)} de 20)")
        # Revisión conjunta: después de etiquetar a ciegas, el autor revisó los desacuerdos con la
        # referencia y las listas SHAP a la vista. Sus etiquetas a ciegas no se modifican; las de
        # después de la revisión van en otra columna y se informan aparte.
        if "etiqueta_tras_revision" in rev.columns:
            rev["tras"] = rev["etiqueta_tras_revision"].map(normalizar)
            tr = rev[rev.tras.isin(["si", "no", "ambiguo"])].merge(mapa, on="numero").merge(final, on="id")
            if len(tr):
                filas += comparar([normalizar(e) for e in tr[COL]], list(tr.tras),
                                  f"etiqueta final frente al autor tras la revisión conjunta ({len(tr)} de 20)")
    else:
        filas.append({"comparacion": "etiqueta final frente al autor", "categorias": "pendiente", "n": 0})
    return pd.DataFrame(filas)


def factores_referencia(et: pd.DataFrame, clave: pd.DataFrame) -> pd.DataFrame:
    """Una fila por factor (5 por reporte) con el veredicto de la regla y el de la referencia."""
    fac = pd.read_csv(MUESTRA / "factores.csv")
    filas = []
    for _, r in et.merge(clave, on="id").iterrows():
        sub = fac[(fac.hadm_id == r.hadm_id) & (fac.ejecucion == r.ejecucion)]
        inv = set(str(r["factores_invertidos (opcional)"]).split())
        amb = set(str(r.get("factores_ambiguos", "")).split())
        omi = set(str(r.get("factores_omitidos", "")).split())
        for lista, letra in (("aumenta_riesgo", "A"), ("disminuye_riesgo", "D")):
            for pos, (_, f) in enumerate(sub[sub.lista == lista].iterrows(), 1):
                codigo = f"{letra}{pos}"
                ref = ("invertido" if codigo in inv else "ambiguo" if codigo in amb
                       else "omitido" if codigo in omi else "correcto")
                filas.append({"id": r.id, "hadm_id": r.hadm_id, "marcado": r.detector_marca_inversion,
                              "codigo": codigo, "lista": lista, "variable": f.variable,
                              "regla": f.veredicto, "referencia": ref})
    return pd.DataFrame(filas)


def posicion(fr: pd.DataFrame, w_m: float, w_nm: float) -> pd.DataFrame:
    """Inversión por posición del factor: referencia (sin ponderar y ponderada) y regla, en los 60."""
    fr = fr.copy()
    n_m = fr[fr.marcado == 1].id.nunique()
    n_nm = fr[fr.marcado == 0].id.nunique()
    fr["w"] = np.where(fr.marcado == 1, w_m / n_m, w_nm / n_nm)
    fr["ref_menc"] = fr.referencia != "omitido"
    fr["ref_inv"] = fr.referencia == "invertido"
    fr["regla_menc"] = fr.regla != "no_mencionado"
    fr["regla_inv"] = fr.regla == "INVERTIDO"
    previo = pd.read_csv(TAB / "llm_inversiones_desglose.csv")
    previo = previo[previo.dimension == "Posición en la entrada"].reset_index(drop=True)
    filas = []
    for i, (cod, g) in enumerate(fr.groupby("codigo", sort=True)):
        lista = "Aumenta el riesgo" if cod.startswith("A") else "Disminuye el riesgo"
        pos600 = previo[previo.categoria.str.startswith(lista) & previo.categoria.str.endswith(
            f"posición {int(cod[1]) + (0 if cod.startswith('A') else 3)}")].iloc[0]
        filas.append({
            "codigo": cod, "lista": lista, "posicion": int(cod[1]),
            "factores": len(g), "referencia_mencionados": int(g.ref_menc.sum()),
            "referencia_invertidos": int(g.ref_inv.sum()),
            "referencia_tasa_pct": round(100 * g.ref_inv.sum() / g.ref_menc.sum(), 1),
            "referencia_tasa_ponderada_pct": round(100 * (g.w * g.ref_inv).sum() / (g.w * g.ref_menc).sum(), 1),
            "regla_en_los_60_mencionados": int(g.regla_menc.sum()), "regla_en_los_60_invertidos": int(g.regla_inv.sum()),
            "regla_en_los_60_tasa_pct": round(100 * g.regla_inv.sum() / g.regla_menc.sum(), 1),
            "regla_en_los_600_tasa_pct": pos600.tasa_pct,
        })
    return pd.DataFrame(filas)


def ic_por_admision() -> pd.DataFrame:
    """Intervalo de la proporción de reportes con inversión (600) remuestreando admisiones."""
    rep = pd.read_csv(MUESTRA / "reportes.csv", usecols=["hadm_id", "target_sacro", "ejecucion", "dir_invertidos"])
    rep["marca"] = (rep.dir_invertidos > 0).astype(float)
    k, n = int(rep.marca.sum()), len(rep)
    w = wilson(k, n)
    por_adm = rep.groupby(["hadm_id", "target_sacro"]).marca.agg(["sum", "count"]).reset_index()
    rng = np.random.default_rng(SEMILLA)
    estr = [g for _, g in por_adm.groupby("target_sacro")]   # el diseño fija 100 por clase
    boot = []
    for _ in range(B):
        s = [g.iloc[rng.integers(0, len(g), len(g))] for g in estr]
        s = pd.concat(s)
        boot.append(s["sum"].sum() / s["count"].sum())
    boot = np.array(boot)
    # Correlación intraclase aproximada y efecto de diseño
    var_wilson = (w[2] - w[1]) / (2 * 1.959964)
    var_boot = boot.std(ddof=1)
    r = lambda x: round(100 * float(x), 1)
    return pd.DataFrame([
        {"metodo": "Wilson, reportes independientes (el del informe)", "k": k, "n": n, "pct": r(k / n),
         "ic_inf": r(w[1]), "ic_sup": r(w[2]), "error_estandar_pct": round(100 * var_wilson, 2)},
        {"metodo": f"bootstrap por admisión, estratificado por clase ({B}, semilla {SEMILLA})", "k": k, "n": n,
         "pct": r(k / n), "ic_inf": r(np.percentile(boot, 2.5)), "ic_sup": r(np.percentile(boot, 97.5)),
         "error_estandar_pct": round(100 * var_boot, 2), "admisiones": len(por_adm),
         "efecto_de_diseno": round((var_boot / var_wilson) ** 2, 2)},
    ])


def main():
    et = pd.read_csv(ROOT / "ETIQUETADO_MANUAL.csv", encoding="utf-8-sig", dtype={"id": int}, keep_default_na=False)
    clave = pd.read_csv(MUESTRA / "etiquetado_clave.csv")
    d = et.merge(clave, on="id")
    d["ref"] = d[COL].map(leer_etiqueta)
    tiempos = json.loads((TAB / "llm_ampliada_tiempos.json").read_text(encoding="utf-8"))
    total, marcados_total = tiempos["reportes"], tiempos["reportes_marcados_por_el_detector"]
    w_m, w_nm = marcados_total / total, (total - marcados_total) / total

    sens_jc = pd.read_csv(CARPETA / "sensibilidad_junto_con.csv")
    d = d.merge(sens_jc[["id", "etiqueta_lectura_alternativa_junto_con"]], on="id")
    filas = []
    for amb in ("si", "no"):
        filas += estimar(d.ref, d.detector_marca_inversion, amb, w_m, w_nm, "etiqueta final")
    for amb in ("si", "no"):
        filas += estimar(d.etiqueta_lectura_alternativa_junto_con.map(leer_etiqueta), d.detector_marca_inversion,
                         amb, w_m, w_nm, "sensibilidad: lectura alternativa de 'junto con'")
    val = pd.DataFrame(filas)
    val.insert(0, "reportes_etiquetados", len(d))
    val.insert(1, "admisiones_distintas", d.hadm_id.nunique())
    val.to_csv(TAB / "llm_validez_detector.csv", index=False, encoding="utf-8")

    ac = acuerdo()
    ac.to_csv(TAB / "llm_validez_acuerdo.csv", index=False, encoding="utf-8")

    fr = factores_referencia(et, clave)
    pos = posicion(fr, w_m, w_nm)
    pos.to_csv(TAB / "llm_validez_posicion.csv", index=False, encoding="utf-8")
    conf = pd.crosstab(fr.regla, fr.referencia).reset_index()
    conf.to_csv(TAB / "llm_validez_factores.csv", index=False, encoding="utf-8")

    ic = ic_por_admision()
    ic.to_csv(TAB / "llm_validez_ic_por_admision.csv", index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    for nombre, t in (("Validez", val), ("Acuerdo", ac), ("Posición", pos), ("Factores (regla x referencia)", conf),
                      ("IC por admisión", ic)):
        log.info(f"\n== {nombre}\n" + t.to_string(index=False))
    discord = fr[(fr.regla == "INVERTIDO") != (fr.referencia == "invertido")]
    log.info("\n== Factores en que la regla y la referencia difieren\n" +
             discord[["id", "codigo", "variable", "regla", "referencia"]].to_string(index=False))


if __name__ == "__main__":
    main()
