"""
verificador.py — Frase de atribución por plantilla y verificador automático.

Dos piezas que no dependen del modelo de lenguaje:

1. frase_plantilla(payload): redacta la atribución solo con código, a partir de
   las mismas dos listas que recibe el modelo de lenguaje.  Por construcción no
   puede invertir la dirección de un factor ni introducir cifras ajenas.

2. verificar(frase, payload): antes de mostrar un reporte, comprueba
     - la dirección de cada factor contra el signo de su contribución SHAP
       (la misma regla que el detector de barrido_temperatura.py),
     - que no haya cifras ajenas a la entrada,
     - el formato del reporte compuesto.

generar_verificado(payload) aplica la política completa: genera con el modelo de
lenguaje; si el verificador rechaza, regenera una vez la frase; si vuelve a
rechazar, usa la frase de plantilla.

El verificador hereda los límites del detector: una inversión redactada con una
paráfrasis que la regla no reconoce pasa sin ser detectada.  La validez del
detector se mide aparte (src/llm_explainer/validez_detector.py).
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_llm_config
from llm_explainer.barrido_temperatura import evaluar_direccion, evaluar_numeros
from llm_explainer.ollama_client import (_payload_frase, _pedir_json, call_ollama_dos_etapas,
                                         compose_from_structured, validar_formato)

SCHEMA_FRASE = {"type": "object", "properties": {"frase": {"type": "string"}}, "required": ["frase"]}


def _item(f: dict) -> str:
    """Descripción clínica (sin la advertencia que sigue a ' -- ') y su valor."""
    desc = str(f.get("descripcion_clinica", "")).split(" -- ")[0].strip()
    v = f.get("value")
    if isinstance(v, float) and v == int(v):
        v = int(v)
    return f"{desc} ({v})"


def _lista(items: list) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " y " + items[-1]


def frase_plantilla(payload: dict) -> str:
    """Frase de atribución generada solo con código, con la misma estructura que se le pide al modelo."""
    sube = [_item(f) for f in payload.get("aumentan_riesgo", [])]
    baja = [_item(f) for f in payload.get("disminuyen_riesgo", [])]
    partes = []
    if sube:
        partes.append(f"{_lista(sube)} {'eleva' if len(sube) == 1 else 'elevan'} el riesgo")
    if baja:
        verbo = "lo disminuye" if len(baja) == 1 else "lo disminuyen"
        if sube:
            partes.append(f"en sentido contrario, {_lista(baja)} {verbo}")
        else:
            partes.append(f"{_lista(baja)} {'disminuye' if len(baja) == 1 else 'disminuyen'} el riesgo")
    return "; ".join(partes)


def verificar(frase: str, payload: dict, texto_final: str = None) -> dict:
    """Devuelve si la frase pasa y por qué no, con el mismo detector que la evaluación."""
    d = evaluar_direccion(frase, payload["top_features"])
    n = evaluar_numeros(frase, payload)
    formato = True if texto_final is None else bool(validar_formato(texto_final)["cumple"])
    motivos = []
    if d["invertidos"] > 0:
        motivos.append("direccion")
    if n["alucinados"] > 0:
        motivos.append("cifras")
    if not formato or not frase.strip():
        motivos.append("formato")
    return {"pasa": not motivos, "motivos": "+".join(motivos), "direccion": d, "numeros": n, "formato": formato}


def regenerar_frase(payload: dict, cfg: dict) -> tuple:
    """Solo la primera llamada (la frase).  Devuelve (frase, segundos)."""
    sp = (ROOT / cfg["system_prompt_frase_path"]).read_text(encoding="utf-8")
    max_intentos = int((cfg.get("structured_output") or {}).get("max_intentos", 3))
    d, _, r = _pedir_json(_payload_frase(payload), SCHEMA_FRASE, sp, cfg, "frase", max_intentos)
    return (d or {}).get("frase", ""), (r["elapsed_seconds"] if r else 0.0)


def generar_verificado(payload: dict, config: dict = None, semilla: int = None) -> dict:
    """Política completa: modelo de lenguaje -> verificador -> una regeneración -> plantilla."""
    cfg = copy.deepcopy(config or get_llm_config())
    if semilla is not None:
        cfg["ollama"]["seed"] = semilla
    r = call_ollama_dos_etapas(payload, config=cfg)
    datos = r.get("json") or {}
    frase = datos.get("factores_principales", "")
    acciones = datos.get("acciones_sugeridas", [])
    v1 = verificar(frase, payload, r["texto_final"])
    salida = {"frase_modelo": frase, "acciones": acciones, "texto_modelo": r["texto_final"],
              "verificacion_1": v1, "segundos": r["elapsed_seconds"], "origen_final": "modelo",
              "frase_regenerada": "", "verificacion_2": None}
    if v1["pasa"]:
        salida["frase_final"] = frase
    else:
        if semilla is not None:
            cfg["ollama"]["seed"] = semilla + 1000
        frase2, seg = regenerar_frase(payload, cfg)
        salida["segundos"] += seg
        salida["frase_regenerada"] = frase2
        texto2 = compose_from_structured(payload, {"factores_principales": frase2, "acciones_sugeridas": acciones})
        v2 = verificar(frase2, payload, texto2)
        salida["verificacion_2"] = v2
        if v2["pasa"]:
            salida["frase_final"], salida["origen_final"] = frase2, "regenerado"
        else:
            salida["frase_final"], salida["origen_final"] = frase_plantilla(payload), "plantilla"
    salida["texto_final"] = compose_from_structured(
        payload, {"factores_principales": salida["frase_final"], "acciones_sugeridas": acciones})
    return salida
