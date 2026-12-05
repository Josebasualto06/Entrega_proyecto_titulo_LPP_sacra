"""
ollama_client.py — Cliente HTTP para Ollama local (Fase 2, Proyecto de Título).

Llama a la API local de Ollama (http://localhost:11434/api/chat) con el payload de
build_payload.py (Fase 1) + el system prompt de Fase 3 (src/llm_explainer/system_prompt.txt),
controlando explícitamente temperature/repeat_penalty/num_ctx/num_predict vía
configs/llm_config.yaml — nada hardcodeado, porque la Fase 5 (test de reproducibilidad)
necesita variar estos valores sin tocar código.

No requiere que Ollama esté corriendo para importarse; check_ollama_available() permite
verificar antes de llamar, y call_ollama() falla explícito (nunca en silencio) si Ollama
no responde — importante porque Fase 5 corre 3 veces por caso y un fallo a mitad de
camino no debe pasar inadvertido.

Ejecutar como smoke test (requiere 'ollama serve' corriendo y el modelo descargado):
    python -m src.llm_explainer.ollama_client
"""

import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_llm_config, setup_logging

log = setup_logging()


def _load_system_prompt(cfg: dict) -> str:
    path = ROOT / cfg["system_prompt_path"]
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el system prompt en {path}. "
            "Revisa configs/llm_config.yaml -> system_prompt_path."
        )
    return path.read_text(encoding="utf-8")


def _strip_private(obj):
    """Elimina recursivamente las claves con prefijo '_' (metadatos de auditoría)."""
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(x) for x in obj]
    return obj


def _build_messages(payload: dict, system_prompt: str) -> list:
    # Las claves con prefijo "_" son metadatos de auditoría: "_meta" (criterio de
    # selección y fallback) y "_valor_numerico_original" dentro de cada feature
    # *_slope. Se conservan en el JSON guardado, pero NO se le mandan al LLM —
    # en el caso del slope es justamente el número que interpretó mal.
    payload_llm = _strip_private(payload)
    return [
        {"role": "system", "content": system_prompt},
        # El payload va como JSON serializado en el mensaje del usuario: es la
        # única forma en que el LLM ve datos del caso — nunca texto clínico libre.
        {"role": "user", "content": json.dumps(payload_llm, ensure_ascii=False)},
    ]


FORMATO_RE = re.compile(
    r"^\[\s*Riesgo:[^\]]*\]\s*\[\s*Factores principales:[^\]]*\]\s*\[\s*Sugerencia:[^\]]*\]\s*$",
    re.IGNORECASE | re.DOTALL,
)


def validar_formato(texto: str) -> dict:
    """
    Valida que la salida final tenga los 3 bloques bien abiertos y cerrados.

    Red de seguridad: con salida estructurada los corchetes los arma Python
    (compose_from_structured), así que esto no debería fallar nunca. Se conserva
    porque el modo texto libre sigue disponible y porque un fallo aquí es señal
    de que algo cambió en el pipeline.
    """
    ok = bool(FORMATO_RE.match(texto.strip()))
    return {
        "cumple": ok,
        "bloques_detectados": {
            "riesgo": "[Riesgo:" in texto,
            "factores": "[Factores principales:" in texto,
            "sugerencia": "[Sugerencia:" in texto,
        },
        "corchetes_balanceados": texto.count("[") == texto.count("]"),
    }


def build_schema(payload: dict, max_acciones: int = 3) -> dict:
    """
    JSON schema para el parámetro `format` de Ollama.

    Verificado en Ollama 0.33.3: soporta schema con `enum`, y la restricción se
    aplica durante el sampling (el modelo no puede emitir un valor fuera del enum),
    no como instrucción que pueda ignorar. Por eso el vocabulario cerrado va acá y
    no solo en el system prompt.
    """
    permitidas = payload.get("acciones_permitidas") or ["validacion_enfermeria"]
    return {
        "type": "object",
        "properties": {
            "factores_principales": {"type": "string"},
            "acciones_sugeridas": {
                "type": "array",
                "items": {"type": "string", "enum": permitidas},
                "minItems": 1,
                "maxItems": max_acciones,
            },
        },
        "required": ["factores_principales", "acciones_sugeridas"],
    }


def compose_from_structured(payload: dict, data: dict) -> str:
    """
    Arma la salida final desde el JSON estructurado del LLM.

    Reparto de responsabilidades: Python pone el número de riesgo, los corchetes y
    el texto de cada acción (desde el vocabulario cerrado); el LLM solo aporta la
    redacción de `factores_principales`. La frase de no-garantía para score < 0.1
    también la agrega Python, porque el modelo la omitía de forma intermitente.
    """
    from llm_explainer.build_payload import texto_de_accion

    score = payload.get("risk_score", 0.0)
    riesgo = payload.get("riesgo")
    factores = (data.get("factores_principales") or "").strip().rstrip(".")

    vistas, acciones = set(), []
    for clave in data.get("acciones_sugeridas") or []:
        if clave not in vistas:  # el modelo a veces repite la misma acción
            vistas.add(clave)
            acciones.append(texto_de_accion(clave))
    sugerencia = "; ".join(acciones) if acciones else "validacion clinica por enfermeria"

    if riesgo is None:
        # Sin calibrador (versiones anteriores): el puntaje crudo, como hasta v2
        if score < 0.1:
            sugerencia = (f"riesgo estimado actualmente bajo, lo que no garantiza ausencia "
                          f"de riesgo futuro; {sugerencia}")
        bloque = f"{score * 100:.2f}%"
    else:
        # v2.1: probabilidad calibrada, en contexto de la prevalencia basal y del umbral.
        # Todo lo escribe Python; el LLM no toca estos números.
        p = riesgo["probabilidad_calibrada"] * 100
        base = riesgo["prevalencia_basal_cohorte"] * 100
        if not riesgo["alerta"]:
            sugerencia = (f"bajo el umbral de alerta, lo que no garantiza ausencia de riesgo "
                          f"futuro; {sugerencia}")
        bloque = (f"{p:.1f}% (basal de la cohorte {base:.1f}%; "
                  f"{riesgo['clasificacion']})").replace(".", ",")

    return (f"[Riesgo: {bloque}] "
            f"[Factores principales: {factores}] "
            f"[Sugerencia: {sugerencia}]")


def compose_final_output(payload: dict, llm_text: str) -> str:
    """
    Compone la salida final: el bloque [Riesgo: X%] lo genera PYTHON de forma
    determinística a partir de payload["risk_score"], y solo el resto del texto
    viene del LLM.

    Motivo (tests del 2026-09-07): en 3 de 15 corridas gemma3:4b alteró el número.
    Dos modos de falla observados: inventarlo (risk_score=0.0 reportado como 3.8%)
    y errar la conversión decimal por un factor 10 (0.0015 reportado como 1.5%).
    Sacar el número del alcance del LLM elimina la clase de error por diseño, en
    vez de confiar en que el prompt lo controle.

    Si el LLM igual emite un bloque [Riesgo: ...], se descarta antes de componer.
    """
    score = payload.get("risk_score")
    if score is None:  # modo multi_model: no hay un único score
        return llm_text.strip()

    limpio = re.sub(r"\[\s*Riesgo:[^\]]*\]\s*", "", llm_text, flags=re.IGNORECASE).strip()
    return f"[Riesgo: {score * 100:.2f}%] {limpio}"


def check_ollama_available(config: dict = None) -> bool:
    """Chequeo rápido sin lanzar excepción — úsalo antes de correr Fase 5/6 en bloque."""
    cfg = config or get_llm_config()
    url = f"{cfg['ollama']['host'].rstrip('/')}/api/version"
    try:
        r = requests.get(url, timeout=3)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def _payload_frase(payload: dict) -> dict:
    """
    Contexto de la llamada 1: SOLO las dos listas ya agrupadas por Python.

    Deliberadamente NO incluye `acciones_permitidas`. Motivo (5ª corrida): teniendo
    ambos vocabularios a la vista, el modelo tomó una acción ("evaluacion cutanea
    frecuente") y la presentó como si fuera una variable observada que reduce el
    riesgo. Separar los contextos hace ese error imposible: en esta llamada las
    acciones no existen.
    """
    return {
        "case_id": payload.get("case_id"),
        "aumentan_riesgo": payload.get("aumentan_riesgo", []),
        "disminuyen_riesgo": payload.get("disminuyen_riesgo", []),
    }


def _payload_acciones(payload: dict) -> dict:
    """Contexto de la llamada 2: riesgo + vocabulario permitido, sin variables clínicas.

    Desde v2.1 recibe la probabilidad calibrada y si está sobre el umbral de alerta.
    Hasta v2 recibía el puntaje crudo, que el prompt describía como "probabilidad"
    sin serlo.
    """
    riesgo = payload.get("riesgo")
    if riesgo is None:
        return {"case_id": payload.get("case_id"), "risk_score": payload.get("risk_score"),
                "acciones_permitidas": payload.get("acciones_permitidas", [])}
    return {
        "case_id": payload.get("case_id"),
        "probabilidad_calibrada": riesgo["probabilidad_calibrada"],
        "sobre_umbral_de_alerta": riesgo["alerta"],
        "acciones_permitidas": payload.get("acciones_permitidas", []),
    }


def _pedir_json(sub_payload: dict, schema: dict, system_prompt: str,
                 cfg: dict, etiqueta: str, max_intentos: int) -> tuple:
    """Llama a Ollama con schema y reintenta si el JSON no parsea. Devuelve (data, intentos, raw)."""
    intentos = []
    data, r = None, None
    for i in range(max_intentos):
        r = call_ollama(sub_payload, cfg, system_prompt, formato=schema)
        try:
            data = json.loads(r["text"])
            intentos.append({"intento": i + 1, "etapa": etiqueta, "problema": None})
            return data, intentos, r
        except json.JSONDecodeError as e:
            intentos.append({"intento": i + 1, "etapa": etiqueta, "problema": f"JSON invalido: {e}"})
            log.warning(f"  [{etiqueta}] intento {i + 1}/{max_intentos} rechazado: {e}")
    return None, intentos, r


def call_ollama_dos_etapas(payload: dict, config: dict = None) -> dict:
    """
    Genera la explicación en DOS llamadas con contextos aislados:

      1. `factores_principales`: recibe solo las listas pre-agrupadas por dirección.
         Devuelve `{"frase": "..."}` — un único string, no una decisión de agrupación.
      2. `acciones_sugeridas`: recibe solo el score y el vocabulario permitido.
         Devuelve `{"acciones_sugeridas": [enum]}`.

    Ninguna de las dos llamadas ve el vocabulario de la otra. Python compone el
    resultado final.
    """
    cfg = config or get_llm_config()
    scfg = cfg.get("structured_output", {}) or {}
    max_intentos = int(scfg.get("max_intentos", 3))
    max_acciones = int(scfg.get("max_acciones", 3))

    # ── Etapa 1: la frase ────────────────────────────────────────────────
    sp_frase = (ROOT / cfg["system_prompt_frase_path"]).read_text(encoding="utf-8")
    schema_frase = {
        "type": "object",
        "properties": {"frase": {"type": "string"}},
        "required": ["frase"],
    }
    d1, int1, r1 = _pedir_json(_payload_frase(payload), schema_frase, sp_frase,
                                cfg, "frase", max_intentos)

    # ── Etapa 2: las acciones ────────────────────────────────────────────
    sp_acc = (ROOT / cfg["system_prompt_acciones_path"]).read_text(encoding="utf-8")
    permitidas = payload.get("acciones_permitidas") or ["validacion_enfermeria"]
    schema_acc = {
        "type": "object",
        "properties": {
            "acciones_sugeridas": {
                "type": "array",
                "items": {"type": "string", "enum": permitidas},
                "minItems": 1, "maxItems": max_acciones,
            }
        },
        "required": ["acciones_sugeridas"],
    }
    d2, int2, r2 = _pedir_json(_payload_acciones(payload), schema_acc, sp_acc,
                                cfg, "acciones", max_intentos)

    data = {
        "factores_principales": (d1 or {}).get("frase", ""),
        "acciones_sugeridas": (d2 or {}).get("acciones_sugeridas", []),
    }
    texto_final = compose_from_structured(payload, data)
    fallo = d1 is None or d2 is None or not validar_formato(texto_final)["cumple"]

    return {
        "case_id": payload.get("case_id"),
        "text": json.dumps(data, ensure_ascii=False),
        "texto_final": texto_final,
        "json": data,
        "intentos": int1 + int2,
        "fallo": fallo,
        "params": r1["params"] if r1 else {},
        "elapsed_seconds": round((r1["elapsed_seconds"] if r1 else 0)
                                  + (r2["elapsed_seconds"] if r2 else 0), 2),
        "raw_bytes": (r1["raw_bytes"] if r1 else b"") + (r2["raw_bytes"] if r2 else b""),
    }


def call_ollama_structured(payload: dict, config: dict = None,
                            system_prompt: str = None) -> dict:
    """
    Llama a Ollama con salida estructurada (JSON schema) y reintenta si la respuesta
    no es JSON válido, trae acciones fuera del enum, o el texto compuesto no pasa el
    validador de formato.

    max_intentos viene de configs/llm_config.yaml (por defecto 3 = 1 + 2 reintentos).
    Si se agotan, devuelve el último intento con `fallo=True` en vez de lanzar: la
    Fase 5 necesita registrar el fallo, no interrumpir la serie de corridas.
    """
    cfg = config or get_llm_config()
    scfg = cfg.get("structured_output", {}) or {}
    max_intentos = int(scfg.get("max_intentos", 3))
    max_acciones = int(scfg.get("max_acciones", 3))
    schema = build_schema(payload, max_acciones)
    permitidas = set(payload.get("acciones_permitidas") or [])

    intentos = []
    for i in range(max_intentos):
        r = call_ollama(payload, cfg, system_prompt, formato=schema)
        problema = None
        data = None
        try:
            data = json.loads(r["text"])
        except json.JSONDecodeError as e:
            problema = f"JSON invalido: {e}"

        if data is not None:
            fuera = [a for a in (data.get("acciones_sugeridas") or [])
                     if a not in permitidas]
            if fuera:
                problema = f"acciones fuera del vocabulario permitido: {fuera}"

        texto_final = compose_from_structured(payload, data) if data is not None else ""
        if data is not None and not problema:
            v = validar_formato(texto_final)
            if not v["cumple"]:
                problema = f"formato invalido: {v}"

        intentos.append({"intento": i + 1, "problema": problema})
        if not problema:
            r.update({"json": data, "texto_final": texto_final,
                       "intentos": intentos, "fallo": False})
            return r
        log.warning(f"  Intento {i + 1}/{max_intentos} rechazado -> {problema}")

    log.error(f"  Agotados {max_intentos} intentos para {payload.get('case_id')}.")
    r.update({"json": data, "texto_final": texto_final,
               "intentos": intentos, "fallo": True})
    return r


def call_ollama(payload: dict, config: dict = None, system_prompt: str = None,
                 formato: dict = None) -> dict:
    """
    Llama a Ollama local con el payload de la Fase 1.

    Devuelve dict con: texto generado, modelo, parámetros usados (para trazabilidad
    en la Fase 5/6), tiempo de respuesta, y la respuesta cruda de Ollama.

    Lanza RuntimeError explícito (nunca falla en silencio) si Ollama no está
    corriendo o no responde a tiempo.
    """
    cfg = config or get_llm_config()
    ocfg = cfg["ollama"]
    if system_prompt is None:
        system_prompt = _load_system_prompt(cfg)

    url = f"{ocfg['host'].rstrip('/')}/api/chat"
    options = {
        "temperature": ocfg["temperature"],
        "repeat_penalty": ocfg["repeat_penalty"],
        "num_ctx": ocfg["num_ctx"],
        "num_predict": ocfg["num_predict"],
    }
    # Opcionales (v2.1): si la configuración los fija, se envían; si no, rige el
    # Modelfile o el valor interno de Ollama (results/llm/configuracion_llm.md).
    for clave in ("seed", "top_p", "top_k"):
        if ocfg.get(clave) is not None:
            options[clave] = ocfg[clave]
    body = {
        "model": ocfg["model"],
        "messages": _build_messages(payload, system_prompt),
        "stream": False,
        "options": options,
    }
    if formato is not None:
        # Salida estructurada: Ollama restringe el sampling al schema (verificado
        # en 0.33.3), incluidos los `enum`. Es la diferencia entre pedirle al
        # modelo que respete un vocabulario y que no pueda salirse de él.
        body["format"] = formato

    # UTF-8 forzado explícitamente, sin depender del serializador interno de
    # requests (que por defecto usa ensure_ascii=True y escapa a \uXXXX en vez
    # de mandar bytes UTF-8 literales). Se controla el encoding punta a punta:
    # dict -> str (ensure_ascii=False) -> bytes UTF-8 -> header charset explícito.
    body_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json; charset=utf-8"}

    log.info(f"  -> Ollama {ocfg['model']} (temp={options['temperature']}) "
             f"caso={payload.get('case_id', '?')}")

    t0 = time.time()
    try:
        resp = requests.post(url, data=body_bytes, headers=headers,
                             timeout=ocfg.get("timeout_seconds", 60))
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"No se pudo conectar a Ollama en {url}. "
            f"Verifica que 'ollama serve' esté corriendo y que el modelo "
            f"'{ocfg['model']}' esté descargado (ollama pull {ocfg['model']}). "
            f"Detalle: {e}"
        ) from e
    except requests.exceptions.Timeout as e:
        raise RuntimeError(
            f"Ollama no respondió en {ocfg.get('timeout_seconds', 60)}s "
            f"(model={ocfg['model']}). ¿Está el modelo cargándose por primera vez? "
            f"Detalle: {e}"
        ) from e
    except requests.exceptions.HTTPError as e:
        raise RuntimeError(f"Ollama devolvió error HTTP: {e}. Respuesta: {resp.text[:500]}") from e

    elapsed = time.time() - t0
    # Igual de explícito al leer: bytes crudos de la respuesta -> decode UTF-8
    # manual -> json.loads, en vez de confiar en la detección automática de
    # resp.json() (que es correcta en la práctica, pero aquí queda auditable).
    data = json.loads(resp.content.decode("utf-8"))
    text = data.get("message", {}).get("content", "")

    if not text:
        log.warning(f"  Ollama respondió vacío para {payload.get('case_id', '?')}. "
                    f"Respuesta cruda: {data}")

    return {
        "case_id": payload.get("case_id"),
        "text": text.strip(),
        "model": ocfg["model"],
        "params": options,
        "elapsed_seconds": round(elapsed, 2),
        "raw_response": data,
        # Bytes crudos de la respuesta HTTP, sin decodificar -- para poder auditar
        # UTF-8 con el mismo estándar de evidencia que en el request (Fase 5).
        "raw_bytes": resp.content,
    }


if __name__ == "__main__":
    if not check_ollama_available():
        log.error(
            "Ollama no responde en localhost:11434. Instálalo, corre 'ollama serve' "
            "y 'ollama pull gemma3:4b', y vuelve a intentar."
        )
        sys.exit(1)

    from llm_explainer.build_payload import build_payload

    # Caso de riesgo (score=0.0015) elegido a propósito: el modelo base se
    # equivocó feo, es la prueba más exigente de si el LLM respeta la regla
    # "riesgo bajo, no garantiza ausencia futura" y no inventa "todo normal"
    # cuando el JSON sí trae factores con direction="aumenta_riesgo".
    HADM_CASO_RIESGO = 26329173

    log.info("Ollama detectado. Probando con el caso de riesgo "
              f"(hadm_id={HADM_CASO_RIESGO}, risk_score=0.0015)...")
    payload = build_payload(HADM_CASO_RIESGO, model_name="xgb_m3", top_n=5)
    log.info(f"Payload:\n{json.dumps(payload, indent=2, ensure_ascii=False)}")

    result = call_ollama(payload)
    log.info(f"\nRespuesta del LLM ({result['elapsed_seconds']}s, "
              f"params={result['params']}):\n{result['text']}")
