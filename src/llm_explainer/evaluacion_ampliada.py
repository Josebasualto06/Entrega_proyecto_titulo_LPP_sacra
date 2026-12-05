"""
evaluacion_ampliada.py — Métricas de la muestra ampliada de la capa de lenguaje.

Lee lo que generó muestra_ampliada.py (no vuelve a llamar al modelo de lenguaje) y escribe en
results/<versión>/tables/:

  llm_ampliada_resumen.csv      reportes con inversión, tasa de inversión por factor mencionado,
                                cifras ajenas, cobertura y validez de formato, con IC 95 % de Wilson,
                                en total y por clase del caso
  llm_inversiones_desglose.csv  dónde ocurren las inversiones: tipo de variable, tipo de agregación,
                                lista de origen, clase del caso y si el caso tiene alerta
  llm_segunda_llamada.csv       selección de acciones: claves fuera del vocabulario, repetidas,
                                número de acciones según alerta y concordancia entre ejecuciones
  llm_plantilla_vs_modelo.csv   frase por plantilla frente a frase del modelo de lenguaje
  llm_verificador.csv           reportes bloqueados, recuperados al regenerar, resueltos con plantilla
                                y tasa de error que llega al usuario
  llm_temperatura_ic.csv        barrido de temperatura con IC de Wilson (para la figura)

y las figuras en results/<versión>/figs_informe/: llm_temperatura.pdf y llm_verificador.pdf.

Además prepara la validación manual del detector:
  ETIQUETADO_MANUAL.csv (raíz del repositorio): 60 reportes, sin el veredicto del detector
  results/<versión>/llm/muestra_ampliada/etiquetado_clave.csv: el veredicto, para comparar después
  (src/llm_explainer/validez_detector.py)

Los intervalos de Wilson tratan los reportes como independientes.  Hay tres ejecuciones por caso,
así que se informa también el número de casos con al menos una inversión.

Ejecutar:
    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto python src/llm_explainer/evaluacion_ampliada.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging
import charlson

log = setup_logging()
cfg = get_config()
RES = ROOT / cfg["paths"]["results"]
ENT = RES / "llm" / "muestra_ampliada"
TAB = RES / "tables"
FIG = RES / "figs_informe"
SEMILLA = int(cfg["splits"]["random_seed"])
N_ETIQUETADO = 60

VITALES = ["heart_rate", "sbp", "dbp", "spo2", "rr", "temp_c", "gcs_eye", "gcs_verbal", "gcs_motor"]
LABS = ["albumin", "hemoglobin", "creatinine", "glucose", "bun", "sodium", "platelet", "hematocrit", "crp", "inr",
        "lactate"]
AGREGACION = {"mean": "Media o mediana", "median": "Media o mediana", "std": "Variabilidad", "slope": "Tendencia",
              "count": "Conteo de mediciones", "last": "Último valor", "min": "Mínimo o máximo",
              "max": "Mínimo o máximo", "flag_missing": "Indicador de ausencia"}


def wilson(k, n, z=1.959964):
    """Intervalo de Wilson para una proporción."""
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centro = (p + z ** 2 / (2 * n)) / den
    semi = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (p, max(0.0, centro - semi), min(1.0, centro + semi))


def tipo_variable(v: str) -> str:
    if v.startswith("braden"):
        return "Braden"
    if any(v == b or v.startswith(b + "_") for b in VITALES):
        return "Signos vitales"
    if any(v == b or v.startswith(b + "_") for b in LABS):
        return "Laboratorio"
    if v in charlson.CONDICIONES:
        return "Comorbilidad"
    return "Demografía y admisión"


def agregacion(v: str) -> str:
    for suf, nombre in AGREGACION.items():
        if v.endswith("_" + suf):
            return nombre
    return "Sin agregación"


def fila_prop(nombre, k, n):
    p, lo, hi = wilson(k, n)
    return {f"{nombre}_k": int(k), f"{nombre}_n": int(n), f"{nombre}_pct": round(100 * p, 1),
            f"{nombre}_ic_inf": round(100 * lo, 1), f"{nombre}_ic_sup": round(100 * hi, 1)}


def resumen(r: pd.DataFrame) -> pd.DataFrame:
    grupos = {"Todos": r, "Con LPP sacra": r[r.target_sacro == 1], "Sin LPP sacra": r[r.target_sacro == 0],
              "Con alerta": r[r.alerta], "Sin alerta": r[~r.alerta]}
    filas = []
    for nombre, g in grupos.items():
        por_caso = g.groupby("hadm_id").dir_invertidos.max()
        f = {"grupo": nombre, "casos": g.hadm_id.nunique(), "reportes": len(g),
             "casos_con_inversion": int((por_caso > 0).sum())}
        f.update(fila_prop("reportes_con_inversion", (g.dir_invertidos > 0).sum(), len(g)))
        f.update(fila_prop("inversion_por_factor", g.dir_invertidos.sum(), g.dir_mencionados.sum()))
        f.update(fila_prop("reportes_con_cifras_ajenas", (g.num_alucinados > 0).sum(), len(g)))
        f.update(fila_prop("cifras_ajenas", g.num_alucinados.sum(), g.num_numeros.sum()))
        f.update(fila_prop("cobertura", g.dir_mencionados.sum(), g.dir_factores.sum()))
        f.update(fila_prop("formato_valido", g.formato_valido.sum(), len(g)))
        f.update(fila_prop("sin_verbo", g.dir_sin_verbo.sum(), g.dir_mencionados.sum()))
        f["palabras_media"] = round(g.palabras.mean(), 1)
        filas.append(f)
    return pd.DataFrame(filas)


def desglose(r: pd.DataFrame, fac: pd.DataFrame) -> pd.DataFrame:
    fac = fac.merge(r[["hadm_id", "ejecucion", "target_sacro", "alerta"]], on=["hadm_id", "ejecucion"])
    fac["mencionado"] = fac.veredicto.isin(["correcto", "INVERTIDO", "sin_verbo"])
    fac["invertido"] = fac.veredicto == "INVERTIDO"
    fac["Tipo de variable"] = fac.variable.map(tipo_variable)
    fac["Tipo de agregación"] = fac.variable.map(agregacion)
    fac["Lista de origen"] = fac.lista.map({"aumenta_riesgo": "Aumenta el riesgo", "disminuye_riesgo": "Disminuye el riesgo"})
    fac["Clase del caso"] = fac.target_sacro.map({1: "Con LPP sacra", 0: "Sin LPP sacra"})
    fac["Alerta del caso"] = fac.alerta.map({True: "Con alerta", False: "Sin alerta"})
    # Posición del factor en la entrada: 1 a 3 en la lista que aumenta el riesgo (de mayor a menor
    # contribución) y 4 y 5 en la que lo disminuye.  factores.csv conserva el orden de top_features.
    pos = fac.groupby(["hadm_id", "ejecucion"]).cumcount() + 1
    fac["Posición en la entrada"] = [f"{'Aumenta' if l == 'aumenta_riesgo' else 'Disminuye'} el riesgo, posición {p}"
                                     for l, p in zip(fac.lista, pos)]
    # Factor ambiguo para el detector: otra variable del mismo caso, de la misma medición (mismas
    # palabras clave), está en la lista opuesta.  El detector no puede distinguirlas en el texto.
    from llm_explainer.barrido_temperatura import claves_de
    fac["clave"] = fac.variable.map(lambda v: "|".join(claves_de(v) or [v]))
    opuestos = fac[fac.ejecucion == fac.ejecucion.min()].groupby(["hadm_id", "clave"]).lista.nunique()
    amb = set(opuestos[opuestos > 1].index)
    fac["Ambigüedad para el detector"] = [
        "Misma medición en ambas listas" if (h, c) in amb else "Sin ambigüedad" for h, c in zip(fac.hadm_id, fac.clave)]
    filas = []
    for dim in ("Tipo de variable", "Tipo de agregación", "Lista de origen", "Posición en la entrada", "Clase del caso",
                "Alerta del caso", "Ambigüedad para el detector"):
        for cat, g in fac.groupby(dim):
            f = {"dimension": dim, "categoria": cat, "factores": len(g), "mencionados": int(g.mencionado.sum()),
                 "invertidos": int(g.invertido.sum())}
            p, lo, hi = wilson(g.invertido.sum(), g.mencionado.sum())
            f.update({"tasa_pct": round(100 * p, 1), "ic_inf": round(100 * lo, 1), "ic_sup": round(100 * hi, 1)})
            filas.append(f)
    d = pd.DataFrame(filas)
    orden = d.dimension != "Posición en la entrada"
    return pd.concat([d[orden].sort_values(["dimension", "tasa_pct"], ascending=[True, False], kind="stable"),
                      d[~orden].sort_values("categoria")])


def segunda_llamada(r: pd.DataFrame) -> pd.DataFrame:
    r = r.copy()
    r["lista"] = r.acciones.map(lambda s: [a for a in str(s).split("|") if a])
    r["permitidas"] = r.acciones_permitidas.map(lambda s: set(str(s).split("|")))
    r["fuera"] = [sum(a not in p for a in l) for l, p in zip(r.lista, r.permitidas)]
    r["repetidas"] = r.lista.map(lambda l: len(l) - len(set(l)))
    r["n_acciones"] = r.lista.map(lambda l: len(set(l)))
    filas = []
    for nombre, g in (("Todos", r), ("Con alerta", r[r.alerta]), ("Sin alerta", r[~r.alerta])):
        identicos, jaccard = [], []
        for _, c in g.groupby("hadm_id"):
            conj = [frozenset(l) for l in c.lista]
            if len(conj) < 2:
                continue
            identicos.append(len(set(conj)) == 1)
            jaccard += [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in itertools.combinations(conj, 2)]
        p, lo, hi = wilson(sum(identicos), len(identicos))
        filas.append({
            "grupo": nombre, "casos": g.hadm_id.nunique(), "reportes": len(g),
            "acciones_fuera_del_vocabulario": int(g.fuera.sum()),
            "reportes_con_claves_repetidas": int((g.repetidas > 0).sum()),
            "reportes_con_claves_repetidas_pct": round(100 * (g.repetidas > 0).mean(), 1),
            "acciones_media": round(g.n_acciones.mean(), 2),
            "reportes_con_1": int((g.n_acciones == 1).sum()), "reportes_con_2": int((g.n_acciones == 2).sum()),
            "reportes_con_3": int((g.n_acciones == 3).sum()),
            "permitidas_media": round(g.permitidas.map(len).mean(), 2),
            "casos_con_mismas_acciones": int(sum(identicos)), "casos_comparados": len(identicos),
            "casos_con_mismas_acciones_pct": round(100 * p, 1), "ic_inf": round(100 * lo, 1), "ic_sup": round(100 * hi, 1),
            "jaccard_medio": round(float(np.mean(jaccard)), 3),
        })
    return pd.DataFrame(filas)


def plantilla_vs_modelo(r: pd.DataFrame, pla: pd.DataFrame) -> pd.DataFrame:
    pla = pla[pla.hadm_id.isin(r.hadm_id)]
    filas = []
    for nombre, men, fac, inv, aluc, nums, pal, n, marcadas in (
            ("Modelo de lenguaje", r.dir_mencionados.sum(), r.dir_factores.sum(), r.dir_invertidos.sum(),
             r.num_alucinados.sum(), r.num_numeros.sum(), r.palabras, len(r), (r.dir_invertidos > 0).sum()),
            ("Plantilla", pla.mencionados.sum(), pla.factores.sum(), pla.invertidos.sum(), pla.alucinados.sum(),
             pla.numeros.sum(), pla.palabras, len(pla), (pla.invertidos > 0).sum())):
        p, lo, hi = wilson(men, fac)
        filas.append({"redaccion": nombre, "frases": int(n), "factores": int(fac), "mencionados": int(men),
                      "cobertura_pct": round(100 * p, 1),
                      "cobertura_ic_inf": round(100 * lo, 1), "cobertura_ic_sup": round(100 * hi, 1),
                      "factores_invertidos": int(inv), "frases_marcadas": int(marcadas),
                      "cifras_ajenas": int(aluc), "cifras": int(nums),
                      "palabras_media": round(float(pal.mean()), 1), "palabras_mediana": round(float(pal.median()), 1),
                      "palabras_p90": round(float(pal.quantile(0.9)), 1)})
    return pd.DataFrame(filas)


def verificador(r: pd.DataFrame) -> pd.DataFrame:
    n = len(r)
    bloq = r[~r.verificador_pasa]
    error_sin = ((r.dir_invertidos > 0) | (r.num_alucinados > 0) | (~r.formato_valido)).sum()
    # Con verificador, un texto del modelo de lenguaje solo se muestra si el detector no marca nada.
    # Las frases de plantilla que el detector marca son falsos positivos del detector: la plantilla no
    # puede invertir un factor.  Se informan aparte.
    marcado_final = (r.final_invertidos > 0) | (r.final_alucinados > 0)
    error_con = (marcado_final & (r.origen_final != "plantilla")).sum()
    falsos_plantilla = (marcado_final & (r.origen_final == "plantilla")).sum()
    filas = []
    for nombre, k, den in (
            ("Reportes generados", n, n),
            ("Bloqueados por el verificador", len(bloq), n),
            ("  por dirección de un factor", bloq.verificador_motivos.str.contains("direccion").sum(), n),
            ("  por cifras ajenas", bloq.verificador_motivos.str.contains("cifras").sum(), n),
            ("  por formato", bloq.verificador_motivos.str.contains("formato").sum(), n),
            ("Recuperados al regenerar una vez", (r.origen_final == "regenerado").sum(), len(bloq)),
            ("Resueltos con la frase de plantilla", (r.origen_final == "plantilla").sum(), len(bloq)),
            ("Reportes finales redactados por el modelo de lenguaje", (r.origen_final != "plantilla").sum(), n),
            ("Error detectado sin verificador", error_sin, n),
            ("Error detectado con verificador", error_con, n),
            ("Frases de plantilla marcadas por el detector (falsos positivos)", falsos_plantilla,
             (r.origen_final == "plantilla").sum())):
        p, lo, hi = wilson(k, den)
        filas.append({"medida": nombre, "k": int(k), "n": int(den), "pct": round(100 * p, 1),
                      "ic_inf": round(100 * lo, 1), "ic_sup": round(100 * hi, 1)})
    return pd.DataFrame(filas)


def temperatura_ic() -> pd.DataFrame:
    raw = pd.read_csv(RES / "llm" / "barrido_temperatura.csv", keep_default_na=False)
    det = pd.read_csv(RES / "llm" / "determinismo_por_caso.csv")
    filas = []
    for t, g in raw.groupby("temperatura"):
        p, lo, hi = wilson((g.dir_invertidos > 0).sum(), len(g))
        d = det[det.temperatura == t].det_factores
        filas.append({"temperatura": t, "reportes": len(g), "con_inversion": int((g.dir_invertidos > 0).sum()),
                      "con_inversion_pct": round(100 * p, 1), "ic_inf": round(100 * lo, 1), "ic_sup": round(100 * hi, 1),
                      "identicos_pct": round(100 * d.mean(), 1), "identicos_min_caso": round(100 * d.min(), 1),
                      "identicos_max_caso": round(100 * d.max(), 1)})
    return pd.DataFrame(filas)


def figuras(temp: pd.DataFrame, ver: pd.DataFrame, salida: Path = None, solo_pdf: bool = False):
    """Figuras de la evaluación de la capa, con el estilo común del informe (src/estilo_figuras.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import estilo_figuras as E
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    E.aplicar_estilo()
    salida = Path(salida) if salida else FIG
    coma = lambda x, _p=None: f"{x:g}".replace(".", ",")
    from matplotlib.ticker import FuncFormatter
    salida.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(layout="constrained")
    x = np.arange(len(temp))
    ax.errorbar(x - 0.05, temp.con_inversion_pct, yerr=[temp.con_inversion_pct - temp.ic_inf, temp.ic_sup - temp.con_inversion_pct],
                marker="o", color=E.ERROR_DIRECCION, capsize=3, label="Reportes con al menos una inversión (IC 95 % de Wilson)")
    ax.errorbar(x + 0.05, temp.identicos_pct, yerr=[temp.identicos_pct - temp.identicos_min_caso,
                                                     temp.identicos_max_caso - temp.identicos_pct],
                marker="s", color=E.GRIS_OSCURO, ls="--", capsize=3,
                label="Pares de ejecuciones idénticas (mínimo y máximo entre casos)")
    ax.set_xticks(x, [coma(t) for t in temp.temperatura])
    ax.set_xlabel("Temperatura")
    ax.set_ylabel("Porcentaje (%)")
    ax.set_ylim(-3, 103)
    fig.legend(loc="outside upper center", ncol=1)
    E.registrar_datos(fig, "llm_temperatura")
    E.guardar_exacto(fig, salida / "llm_temperatura", E.ANCHO_NORMAL, 3.4, png=not solo_pdf)
    plt.close(fig)

    # Qué hace el verificador con los mismos 600 reportes: sin él, una parte llega al usuario con un
    # error que la regla detecta; con él, esos reportes se regeneran o se reemplazan por la plantilla.
    # El error que queda con verificador no se grafica como "cero": la regla que lo mide es la misma
    # que bloquea, así que su valor depende de la sensibilidad de la regla (validación manual pendiente).
    v = ver.set_index("medida")
    n = int(v.loc["Reportes generados", "n"])
    bloq = int(v.loc["Bloqueados por el verificador", "k"])
    regen = int(v.loc["Recuperados al regenerar una vez", "k"])
    plant = int(v.loc["Resueltos con la frase de plantilla", "k"])
    # Colores: frase del modelo sin error, gris oscuro; con error de dirección, el color del error
    # (el mismo de la figura por temperatura) y con trama; plantilla, gris claro.
    barras = {
        "Sin verificador": [("Frase del modelo de lenguaje, sin error detectado", n - bloq, E.GRIS_OSCURO, None),
                            ("Frase del modelo de lenguaje, con error detectado", bloq, E.ERROR_DIRECCION, "///")],
        "Con verificador": [("Frase del modelo de lenguaje, sin error detectado", n - bloq + regen, E.GRIS_OSCURO, None),
                            ("Frase de plantilla", plant, E.GRIS_CLARO, None)],
    }
    fig, ax = plt.subplots(layout="constrained")
    vistos = set()
    for i, (nombre, partes) in enumerate(barras.items()):
        izq = 0
        for etiqueta, k, color, trama in partes:
            ax.barh(i, 100 * k / n, left=izq, color=color, height=0.55, hatch=trama, edgecolor="white",
                    label=etiqueta if etiqueta not in vistos else None)
            vistos.add(etiqueta)
            ax.text(izq + 50 * k / n, i, f"{k}", ha="center", va="center", fontsize=E.LETRA_CHICA,
                    color="white" if color != E.GRIS_CLARO else E.TINTA,
                    bbox=dict(boxstyle="round,pad=0.15", fc=color, ec="none") if trama else None)
            izq += 100 * k / n
    ax.set_yticks([0, 1], list(barras))
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Porcentaje de los {n} reportes (%)")
    ax.xaxis.set_major_formatter(FuncFormatter(coma))
    fig.legend(loc="outside upper center", ncol=2)
    E.registrar_datos(fig, "llm_verificador")
    E.guardar_exacto(fig, salida / "llm_verificador", E.ANCHO_NORMAL, 2.6, png=not solo_pdf)
    plt.close(fig)


def etiquetado(r: pd.DataFrame):
    """Muestra para la validación manual del detector: todos los reportes que marcó con inversión,
    más reportes sin marca hasta completar la muestra.  El archivo que etiqueta el autor no lleva el
    veredicto del detector, para que la etiqueta sea independiente."""
    rng = np.random.default_rng(SEMILLA)
    marcados = r[r.dir_invertidos > 0]
    resto = r[r.dir_invertidos == 0]
    if len(marcados) > N_ETIQUETADO // 2:
        # Hay más reportes marcados que la mitad de la muestra: se toma una muestra al azar de ellos,
        # para que la mitad de la muestra sirva para medir la sensibilidad del detector
        marcados = marcados.iloc[np.sort(rng.choice(len(marcados), N_ETIQUETADO // 2, replace=False))]
    n_resto = N_ETIQUETADO - len(marcados)
    resto = resto.iloc[np.sort(rng.choice(len(resto), min(n_resto, len(resto)), replace=False))]
    m = pd.concat([marcados, resto])
    m = m.iloc[rng.permutation(len(m))].reset_index(drop=True)
    filas, clave = [], []
    for i, x in enumerate(m.itertuples(), 1):
        p = json.loads((ENT / "payloads" / f"{x.hadm_id}.json").read_text(encoding="utf-8"))
        sube = "; ".join(f"{f['descripcion_clinica'].split(' -- ')[0]} = {f['value']}" for f in p["aumentan_riesgo"])
        baja = "; ".join(f"{f['descripcion_clinica'].split(' -- ')[0]} = {f['value']}" for f in p["disminuyen_riesgo"])
        filas.append({"id": i, "frase_del_modelo_de_lenguaje": x.frase_modelo,
                      "factores_que_AUMENTAN_el_riesgo_segun_SHAP": sube,
                      "factores_que_DISMINUYEN_el_riesgo_segun_SHAP": baja,
                      "hay_inversion (si/no)": "", "factores_invertidos (opcional)": "", "comentario (opcional)": ""})
        clave.append({"id": i, "hadm_id": x.hadm_id, "ejecucion": x.ejecucion,
                      "detector_marca_inversion": int(x.dir_invertidos > 0), "detector_invertidos": x.dir_invertidos})
    pd.DataFrame(filas).to_csv(ROOT / "ETIQUETADO_MANUAL.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(clave).to_csv(ENT / "etiquetado_clave.csv", index=False, encoding="utf-8")
    log.info(f"ETIQUETADO_MANUAL.csv: {len(filas)} reportes ({int(sum(c['detector_marca_inversion'] for c in clave))} "
             "marcados por el detector; la marca no está en el archivo)")
    return len(filas), int(sum(c["detector_marca_inversion"] for c in clave)), int((r.dir_invertidos > 0).sum())


def main():
    r = pd.read_csv(ENT / "reportes.csv", keep_default_na=False)
    for c in ("alerta", "formato_valido", "verificador_pasa"):
        r[c] = r[c].astype(str).str.lower().eq("true")
    # Solo casos completos (las tres ejecuciones) y balanceados entre clases
    completos = r.groupby("hadm_id").ejecucion.nunique()
    r = r[r.hadm_id.isin(completos[completos == 3].index)]
    por_clase = r.groupby("target_sacro").hadm_id.nunique()
    k = int(por_clase.min())
    orden = pd.read_csv(ENT / "muestra.csv")
    orden = orden[orden.hadm_id.isin(r.hadm_id)]
    usar = pd.concat([g.head(k) for _, g in orden.groupby("target_sacro")]).hadm_id
    r = r[r.hadm_id.isin(usar)].reset_index(drop=True)
    fac = pd.read_csv(ENT / "factores.csv", keep_default_na=False)
    fac = fac[fac.hadm_id.isin(r.hadm_id)]
    pla = pd.read_csv(ENT / "plantilla.csv", keep_default_na=False)
    log.info(f"Muestra evaluada: {r.hadm_id.nunique()} casos ({k} por clase), {len(r)} reportes")

    TAB.mkdir(parents=True, exist_ok=True)
    res = resumen(r)
    res.to_csv(TAB / "llm_ampliada_resumen.csv", index=False, encoding="utf-8")
    des = desglose(r, fac)
    des.to_csv(TAB / "llm_inversiones_desglose.csv", index=False, encoding="utf-8")
    seg = segunda_llamada(r)
    seg.to_csv(TAB / "llm_segunda_llamada.csv", index=False, encoding="utf-8")
    pvm = plantilla_vs_modelo(r, pla)
    pvm.to_csv(TAB / "llm_plantilla_vs_modelo.csv", index=False, encoding="utf-8")
    ver = verificador(r)
    ver.to_csv(TAB / "llm_verificador.csv", index=False, encoding="utf-8")
    temp = temperatura_ic()
    temp.to_csv(TAB / "llm_temperatura_ic.csv", index=False, encoding="utf-8")
    figuras(temp, ver)
    n_et, n_marc, n_marc_total = etiquetado(r)

    normales = r.segundos_reloj[r.segundos_reloj < 600]          # excluye pausas del equipo (suspensión)
    tiempos = {"casos": int(r.hadm_id.nunique()), "casos_por_clase": k, "reportes": len(r),
               "ejecuciones_por_caso": 3, "semillas": sorted(int(s) for s in r.semilla.unique()),
               "segundos_por_reporte_mediana": round(float(normales.median()), 1),
               "segundos_por_reporte_media": round(float(normales.mean()), 1),
               "segundos_por_reporte_p90": round(float(normales.quantile(0.9)), 1),
               "segundos_modelo_sin_regenerar_mediana": round(float(r.segundos_reloj[r.verificador_pasa].median()), 1),
               "horas_de_generacion": round(float(normales.sum()) / 3600, 2),
               "reportes_con_pausa_del_equipo_excluidos_del_tiempo": int((r.segundos_reloj >= 600).sum()),
               "etiquetado_reportes": n_et, "etiquetado_marcados_en_muestra": n_marc,
               "reportes_marcados_por_el_detector": n_marc_total}
    (TAB / "llm_ampliada_tiempos.json").write_text(json.dumps(tiempos, ensure_ascii=False, indent=2), encoding="utf-8")
    for nombre, d in (("Resumen", res), ("Desglose", des), ("Segunda llamada", seg), ("Plantilla", pvm), ("Verificador", ver)):
        log.info(f"\n{nombre}\n" + d.to_string(index=False))
    log.info(json.dumps(tiempos, ensure_ascii=False))


def solo_figuras(salida: str, solo_pdf: bool):
    """Redibuja las dos figuras desde las tablas ya calculadas, sin recalcular nada ni escribir en
    results/ (ronda 2, Fase 4). main(), en cambio, recalcula las tablas y el archivo de etiquetado."""
    temp = pd.read_csv(TAB / "llm_temperatura_ic.csv")
    ver = pd.read_csv(TAB / "llm_verificador.csv")
    destino = Path(salida) if Path(salida).is_absolute() else ROOT / salida
    figuras(temp, ver, destino, solo_pdf)
    log.info(f"Figuras de la capa en {destino}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-figuras", action="store_true", help="solo redibujar las figuras desde las tablas existentes")
    ap.add_argument("--salida", default=str(FIG), help="carpeta de las figuras (con --solo-figuras)")
    ap.add_argument("--solo-pdf", action="store_true")
    a = ap.parse_args()
    if a.solo_figuras:
        solo_figuras(a.salida, a.solo_pdf)
    else:
        main()
