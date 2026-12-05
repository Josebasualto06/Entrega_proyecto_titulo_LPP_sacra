"""
barrido_temperatura.py — Evaluación medible de la capa LLM (Bloque 3).

Responde a "¿cómo evaluarías al LLM?" midiendo, sin jueces humanos, la fidelidad
del texto respecto del payload.  Diseño: 5 casos x 5 temperaturas x 5 corridas =
125 reportes, más un experimento de semilla fija.

Métricas, calculadas SOLO sobre lo que genera el LLM (la frase de atribución y la
selección de acciones); el bloque [Riesgo] lo escribe Python y es determinista por
construcción:
  - determinismo: proporción de pares de corridas idénticas, por bloque;
  - fidelidad numérica: cifras del texto que existen en el payload, y cifras que
    aparecen en el texto sin estar en el payload (alucinación numérica);
  - fidelidad de dirección: factores mencionados con la dirección contraria a la del
    payload (inversiones); los casos sin verbo de dirección se cuentan aparte;
  - cobertura: factores del payload que el texto menciona;
  - validez de formato, y variabilidad léxica entre corridas (distancia de edición).
No se mide similitud de embeddings: gemma3 no es un modelo de embeddings y no hay
otro instalado; se declara en vez de sustituirlo.

El detector de dirección es una regla explícita (verbos y conectores en español) y
se prueba contra un ejemplo real antes de correr (--probar).

Salidas en results/<versión>/llm/:
  barrido/payloads/<hadm_id>.json, barrido_temperatura.csv (una fila por reporte),
  experimento_semilla.csv, figs/llm_<métrica>.{png,pdf}
y results/<versión>/tables/llm_evaluacion.csv (agregado por temperatura).

Ejecutar:
    LPP_VERSION=v2_1 python -m src.llm_explainer.barrido_temperatura --probar
    LPP_VERSION=v2_1 python -m src.llm_explainer.barrido_temperatura
"""

import argparse
import copy
import difflib
import itertools
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, get_llm_config, setup_logging
from llm_explainer.build_payload import build_payload
from llm_explainer.ollama_client import call_ollama_dos_etapas, check_ollama_available, validar_formato

log = setup_logging()
cfg = get_config()
OUT = ROOT / cfg["paths"]["results"] / "llm"
TABLAS = ROOT / cfg["paths"]["results"] / "tables"
MODELO = "xgb_m3"
TEMPERATURAS = [0.0, 0.1, 0.3, 0.7, 1.0]
CORRIDAS = 5
SEMILLA = int(cfg["splits"]["random_seed"])

# Términos que identifican cada variable en el texto (sin tildes; se exige que todos aparezcan)
CLAVES = {
    "braden_total": ["braden", "total"], "braden_friction": ["friccion"], "braden_mobility": ["movilidad"],
    "braden_activity": ["actividad"], "braden_moisture": ["humedad"], "braden_nutrition": ["nutricion"],
    "braden_sensory": ["sensorial"], "braden_any": ["braden"],
    "los_hosp_hours": ["estancia", "hospital"], "los_icu_hours": ["estancia", "uci"],
    "age_at_adm": ["edad"], "age_joven": ["60"], "age_viejo": ["75"], "age_longevo": ["85"],
    "is_female": ["sexo"], "adm_type": ["admision"],
    "heart_rate": ["frecuencia cardiaca"], "sbp": ["sistolica"], "dbp": ["diastolica"],
    "spo2": ["saturacion"], "rr": ["frecuencia respiratoria"], "temp_c": ["temperatura"],
    "gcs_eye": ["ocular"], "gcs_verbal": ["verbal"], "gcs_motor": ["motora"],
    "albumin": ["albumina"], "hemoglobin": ["hemoglobina"], "creatinine": ["creatinina"],
    "glucose": ["glucosa"], "bun": ["nitrogeno ureico"], "sodium": ["sodio"], "platelet": ["plaquetas"],
    "hematocrit": ["hematocrito"], "crp": ["proteina c reactiva"], "inr": ["inr"], "lactate": ["lactato"],
    "sepsis": ["sepsis"], "malnutrition": ["desnutricion"], "anemia": ["anemia"],
    "incontinence": ["incontinencia"], "coagulopathy": ["coagulopatia"],
    "heart_failure": ["insuficiencia cardiaca"], "renal_disease": ["renal"], "dementia": ["demencia"],
    "copd": ["epoc"], "hemiplegia": ["hemiplejia"], "malignancy": ["neoplasia"],
    "metastatic_cancer": ["metastasico"], "cerebrovascular": ["cerebrovascular"],
    "liver_mild": ["hepatopatia leve"], "liver_severe": ["hepatopatia severa"],
    "peptic_ulcer": ["ulcera peptica"], "peripheral_vascular": ["vascular periferica"],
    "diabetes_uncomplicated": ["diabetes sin"], "diabetes_complicated": ["diabetes con"],
    "connective_tissue": ["tejido conectivo"], "aids_hiv": ["vih"], "myocardial_infarction": ["infarto"],
}
SUFIJOS = ["flag_missing", "median", "slope", "count", "mean", "last", "std", "min", "max"]
SUBE = ["eleva", "elevan", "aumenta", "aumentan", "incrementa", "incrementan", "favorece", "favorecen",
        "sube", "suben", "predispone", "predisponen", "agrava", "agravan"]
# Sin "baja" ni "elevada": suelen ser adjetivos ("hemoglobina baja"), no verbos de dirección
BAJA = ["disminuye", "disminuyen", "reduce", "reducen", "atenua", "atenuan", "protege", "protegen",
        "mitiga", "mitigan", "en sentido contrario", "compensa", "compensan"]


def _norm(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _contiene(texto: str, termino: str) -> bool:
    return re.search(r"(?<![a-z0-9])" + re.escape(termino), texto) is not None


def claves_de(nombre: str):
    if nombre in CLAVES:
        return CLAVES[nombre]
    if nombre.startswith("adm_type_"):
        return CLAVES["adm_type"]
    for s in SUFIJOS:
        if nombre.endswith("_" + s):
            base = nombre[: -(len(s) + 1)]
            return CLAVES.get(base)
    return None


def clausulas(frase: str) -> list:
    t = _norm(frase)
    t = re.sub(r"(\d),(\d)", r"\1.\2", t)
    partes = re.split(r";|\bmientras que\b|\bpor otro lado\b|\ben cambio\b|(?<!\d)\.(?!\d)", t)
    return [p.strip() for p in partes if p.strip()]


def _palabra(texto: str, w: str) -> bool:
    """Palabra completa: "reduce" no calza con "reducida", ni "eleva" con "elevada"."""
    return re.search(r"(?<![a-z0-9])" + re.escape(w) + r"(?![a-z0-9])", texto) is not None


def direccion_de(clausula: str):
    if clausula.startswith("en sentido contrario"):
        return "disminuye_riesgo"
    baja = any(_palabra(clausula, w) for w in BAJA)
    sube = any(_palabra(clausula, w) for w in SUBE)
    if baja and sube:
        return None            # verbos en ambas direcciones: ambigua, se cuenta aparte
    if baja:
        return "disminuye_riesgo"
    if sube:
        return "aumenta_riesgo"
    return None


def evaluar_direccion(frase: str, top_features: list) -> dict:
    cls = clausulas(frase)
    res = {"factores": len(top_features), "mencionados": 0, "correctos": 0, "invertidos": 0,
           "sin_verbo": 0, "detalle": []}
    for f in top_features:
        claves = claves_de(f["name"])
        if not claves:
            res["detalle"].append((f["name"], "sin_clave"))
            continue
        hallada = next((c for c in cls if all(_contiene(c, k) for k in claves)), None)
        if hallada is None:
            res["detalle"].append((f["name"], "no_mencionado"))
            continue
        res["mencionados"] += 1
        d = direccion_de(hallada)
        if d is None:
            res["sin_verbo"] += 1
            res["detalle"].append((f["name"], "sin_verbo"))
        elif d == f["direction"]:
            res["correctos"] += 1
            res["detalle"].append((f["name"], "correcto"))
        else:
            res["invertidos"] += 1
            res["detalle"].append((f["name"], "INVERTIDO"))
    return res


def numeros_permitidos(payload: dict) -> list:
    vals = []
    for lista in ("aumentan_riesgo", "disminuyen_riesgo"):
        for f in payload.get(lista, []):
            v = f.get("value")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                vals.append(float(v))
            vals += [float(x) for x in re.findall(r"\d+(?:\.\d+)?", f.get("descripcion_clinica", ""))]
    return vals


def evaluar_numeros(frase: str, payload: dict) -> dict:
    t = re.sub(r"(\d),(\d)", r"\1.\2", frase)
    numeros = re.findall(r"(?<![\w.])\d+(?:\.\d+)?", t)
    permitidos = numeros_permitidos(payload)
    fieles, alucinados = 0, []
    for s in numeros:
        dec = len(s.split(".")[1]) if "." in s else 0
        x = float(s)
        if any(abs(round(v, dec) - x) < 1e-9 or abs(v - x) < 1e-9 for v in permitidos):
            fieles += 1
        else:
            alucinados.append(s)
    return {"numeros": len(numeros), "fieles": fieles, "alucinados": len(alucinados),
            "lista_alucinados": " ".join(alucinados)}


def probar():
    payload = {"aumentan_riesgo": [{"descripcion_clinica": "puntaje total de la escala de Braden (rango 6-23)", "value": 10.0},
                                   {"descripcion_clinica": "desnutricion documentada", "value": 1}],
               "disminuyen_riesgo": [{"descripcion_clinica": "horas totales de estancia hospitalaria", "value": 203}]}
    tops = [{"name": "braden_friction_last", "direction": "aumenta_riesgo"},
            {"name": "braden_total", "direction": "aumenta_riesgo"},
            {"name": "malnutrition", "direction": "aumenta_riesgo"},
            {"name": "los_hosp_hours", "direction": "disminuye_riesgo"},
            {"name": "heart_rate_slope", "direction": "disminuye_riesgo"}]
    frase = ("un puntaje total de Braden de 10.0 eleva el riesgo; en sentido contrario, la tendencia "
             "estable de frecuencia cardiaca y las 203 horas totales de estancia hospitalaria junto con "
             "la desnutricion documentada (1) lo disminuyen")
    r = evaluar_direccion(frase, tops)
    esperado = {"braden_friction_last": "no_mencionado", "braden_total": "correcto",
                "malnutrition": "INVERTIDO", "los_hosp_hours": "correcto", "heart_rate_slope": "correcto"}
    obtenido = dict(r["detalle"])
    if obtenido != esperado:
        raise SystemExit(f"El detector de dirección falla en el ejemplo real:\n{obtenido}")
    n = evaluar_numeros(frase, payload)
    if n["alucinados"] != 0 or n["numeros"] != 3:
        raise SystemExit(f"El verificador numérico falla en el ejemplo real: {n}")
    n2 = evaluar_numeros("hemoglobina de 7.3 y riesgo de 45%", payload)
    if n2["alucinados"] != 2:
        raise SystemExit(f"El verificador numérico no detecta cifras inventadas: {n2}")
    log.info("Verificadores OK: detectan la inversión de 'desnutrición' y las cifras inventadas")


def _generar(payload, temperatura, semilla=None):
    lcfg = copy.deepcopy(get_llm_config())
    lcfg["ollama"]["temperature"] = temperatura
    if semilla is not None:
        lcfg["ollama"]["seed"] = semilla
    t0 = time.time()
    r = call_ollama_dos_etapas(payload, config=lcfg)
    d = r.get("json") or {}
    return {"frase": d.get("factores_principales", ""), "acciones": "|".join(d.get("acciones_sugeridas", [])),
            "texto_final": r["texto_final"], "fallo": bool(r["fallo"]),
            "formato_valido": validar_formato(r["texto_final"])["cumple"],
            "intentos": len(r["intentos"]) if isinstance(r["intentos"], list) else r["intentos"],
            "segundos": round(time.time() - t0, 1)}


def _bloques(texto: str) -> dict:
    m = re.match(r"\[Riesgo:([^\]]*)\]\s*\[Factores principales:([^\]]*)\]\s*\[Sugerencia:([^\]]*)\]", texto.strip())
    return dict(zip(("riesgo", "factores", "sugerencia"), m.groups())) if m else {}


def correr():
    if not check_ollama_available():
        raise SystemExit("Ollama no está disponible en localhost:11434")
    sel = pd.read_csv(OUT / "seleccion_casos_v2.csv")
    (OUT / "barrido" / "payloads").mkdir(parents=True, exist_ok=True)
    filas = []
    for caso in sel.itertuples():
        payload = build_payload(int(caso.hadm_id), model_name=MODELO)
        (OUT / "barrido" / "payloads" / f"{caso.hadm_id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        for temp in TEMPERATURAS:
            for k in range(1, CORRIDAS + 1):
                g = _generar(payload, temp)
                dirc = evaluar_direccion(g["frase"], payload["top_features"])
                num = evaluar_numeros(g["frase"], payload)
                filas.append({"caso": caso.caso, "hadm_id": caso.hadm_id, "temperatura": temp, "corrida": k,
                              "semilla": "no fijada", **g,
                              "palabras": len(g["frase"].split()),
                              **{f"dir_{x}": dirc[x] for x in ("factores", "mencionados", "correctos", "invertidos", "sin_verbo")},
                              "dir_detalle": "; ".join(f"{a}:{b}" for a, b in dirc["detalle"]),
                              **{f"num_{x}": num[x] for x in ("numeros", "fieles", "alucinados", "lista_alucinados")}})
                log.info(f"  {caso.caso} T={temp} #{k}: inv={dirc['invertidos']} cob={dirc['mencionados']}/"
                         f"{dirc['factores']} aluc={num['alucinados']} ({g['segundos']} s)")
            pd.DataFrame(filas).to_csv(OUT / "barrido_temperatura.csv", index=False, encoding="utf-8")

    # Experimento de semilla: ¿fijar seed da salidas idénticas con temperatura > 0?
    semilla = []
    for caso in sel.itertuples():
        if caso.caso not in ("A", "E"):
            continue
        payload = build_payload(int(caso.hadm_id), model_name=MODELO)
        textos = [_generar(payload, 0.7, semilla=SEMILLA)["texto_final"] for _ in range(CORRIDAS)]
        pares = list(itertools.combinations(textos, 2))
        semilla.append({"caso": caso.caso, "hadm_id": caso.hadm_id, "temperatura": 0.7, "seed": SEMILLA,
                        "corridas": CORRIDAS, "pares_identicos": sum(a == b for a, b in pares),
                        "pares_totales": len(pares), "textos_distintos": len(set(textos))})
    pd.DataFrame(semilla).to_csv(OUT / "experimento_semilla.csv", index=False, encoding="utf-8")


def agregar():
    raw = pd.read_csv(OUT / "barrido_temperatura.csv", keep_default_na=False)
    det = []
    for (caso, temp), g in raw.groupby(["caso", "temperatura"]):
        bl = [_bloques(t) for t in g["texto_final"]]
        fila = {"caso": caso, "temperatura": temp}
        for b in ("riesgo", "factores", "sugerencia"):
            vals = [x.get(b) for x in bl]
            pares = list(itertools.combinations(vals, 2))
            fila[f"det_{b}"] = np.mean([a == c for a, c in pares]) if pares else np.nan
        frases = list(g["frase"])
        fila["dist_edicion"] = np.mean([1 - difflib.SequenceMatcher(None, a, c).ratio()
                                        for a, c in itertools.combinations(frases, 2)])
        det.append(fila)
    det = pd.DataFrame(det)

    agg = raw.groupby("temperatura").agg(
        reportes=("corrida", "size"),
        formato_valido=("formato_valido", "mean"),
        menciones=("dir_mencionados", "sum"), factores=("dir_factores", "sum"),
        invertidos=("dir_invertidos", "sum"), sin_verbo=("dir_sin_verbo", "sum"),
        numeros=("num_numeros", "sum"), fieles=("num_fieles", "sum"), alucinados=("num_alucinados", "sum"),
        reportes_con_inversion=("dir_invertidos", lambda s: int((s > 0).sum())),
        palabras=("palabras", "mean"), segundos=("segundos", "mean"))
    agg["cobertura"] = agg.menciones / agg.factores
    agg["tasa_inversion"] = agg.invertidos / agg.menciones
    agg["fidelidad_numerica"] = agg.fieles / agg.numeros
    agg["tasa_alucinacion_numerica"] = agg.alucinados / agg.numeros
    d2 = det.groupby("temperatura")[["det_riesgo", "det_factores", "det_sugerencia", "dist_edicion"]].mean()
    agg = agg.join(d2).reset_index()
    TABLAS.mkdir(parents=True, exist_ok=True)
    agg.round(4).to_csv(TABLAS / "llm_evaluacion.csv", index=False, encoding="utf-8")
    det.round(4).to_csv(OUT / "determinismo_por_caso.csv", index=False, encoding="utf-8")
    graficar(agg)
    log.info("\n" + agg.round(3).to_string(index=False))


def graficar(agg: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = OUT / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    metricas = {
        "determinismo": (["det_riesgo", "det_factores", "det_sugerencia"],
                         ["[Riesgo] (Python)", "[Factores] (LLM)", "[Sugerencia] (LLM)"],
                         "Pares de corridas idénticas"),
        "inversion": (["tasa_inversion"], ["Factores con la dirección invertida"], "Proporción de menciones"),
        "fidelidad_numerica": (["fidelidad_numerica", "tasa_alucinacion_numerica"],
                               ["Cifras presentes en el payload", "Cifras inventadas"], "Proporción de cifras"),
        "cobertura": (["cobertura"], ["Factores del payload mencionados"], "Proporción de factores"),
    }
    for nombre, (cols, etiquetas, ylab) in metricas.items():
        fig, ax = plt.subplots(figsize=(5.2, 3.4))
        for c, e in zip(cols, etiquetas):
            ax.plot(agg["temperatura"], agg[c], marker="o", label=e)
        ax.set_xlabel("Temperatura")
        ax.set_ylabel(ylab)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xticks(TEMPERATURAS)
        ax.grid(alpha=0.3)
        if len(cols) > 1:
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(figs / f"llm_{nombre}.{ext}", dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probar", action="store_true", help="solo prueba los verificadores")
    ap.add_argument("--solo-agregar", action="store_true", help="recalcula métricas sin generar")
    args = ap.parse_args()
    probar()
    if args.probar:
        return
    if not args.solo_agregar:
        correr()
    agregar()


if __name__ == "__main__":
    main()
