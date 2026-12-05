"""
documentar_configuracion.py — Configuración completa de la capa LLM, leída en vivo.

Responde a la observación del profesor "documentar su configuración".  Consulta la
API de Ollama (versión, digest del modelo, Modelfile y plantilla), lee
configs/llm_config.yaml y los prompts de sistema, y arma la estructura del
payload desde build_payload.py.  Distingue, para cada parámetro, quién lo fija: el
proyecto, el Modelfile del modelo o nadie.  Un parámetro que nadie fija es una
fuente de variabilidad y se declara como tal.

Requiere Ollama corriendo (http://localhost:11434).

Salidas:
  results/llm/configuracion_llm.json
  results/llm/configuracion_llm.md

Ejecutar:
    python -m src.llm_explainer.documentar_configuracion
"""

import hashlib
import json
import re
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, get_llm_config, setup_logging

log = setup_logging()
cfg = get_config()
OUT = ROOT / cfg["paths"]["results"] / "llm"


def _api(ruta: str, cuerpo: dict = None) -> dict:
    host = get_llm_config()["ollama"]["host"]
    datos = json.dumps(cuerpo).encode() if cuerpo is not None else None
    req = urllib.request.Request(f"{host}{ruta}", data=datos,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def _parametros_modelfile(texto: str) -> dict:
    out = {}
    for linea in (texto or "").splitlines():
        partes = linea.split(None, 1)
        if len(partes) == 2:
            out.setdefault(partes[0], []).append(partes[1].strip().strip('"'))
    return {k: v[0] if len(v) == 1 else v for k, v in out.items()}


def main():
    lcfg = get_llm_config()
    o = lcfg["ollama"]
    modelo = o["model"]
    version = _api("/api/version")["version"]
    show = _api("/api/show", {"model": modelo})
    tags = {m["name"]: m for m in _api("/api/tags")["models"]}
    tag = tags.get(modelo, {})
    mf = _parametros_modelfile(show.get("parameters", ""))
    info = show.get("model_info", {})
    plantilla = show.get("template", "") or ""
    sistema_como_usuario = bool(re.search(r'eq \.Role "system"\)\s*}}<start_of_turn>user', plantilla)) or \
        ('(eq .Role "user") (eq .Role "system")' in plantilla)

    # Parámetros: valor efectivo y quién lo fija
    proyecto = {k: o[k] for k in ("temperature", "repeat_penalty", "num_ctx", "num_predict") if k in o}
    filas = []
    for p in ["temperature", "top_k", "top_p", "repeat_penalty", "num_ctx", "num_predict", "seed", "stop"]:
        if p in proyecto:
            fila = {"parametro": p, "valor_efectivo": proyecto[p], "fijado_por": "proyecto (configs/llm_config.yaml)",
                    "valor_en_modelfile": mf.get(p, "—")}
        elif p in mf:
            fila = {"parametro": p, "valor_efectivo": mf[p], "fijado_por": "Modelfile del modelo (no lo eligió el proyecto)",
                    "valor_en_modelfile": mf[p]}
        else:
            fila = {"parametro": p, "valor_efectivo": "no fijado", "fijado_por": "nadie: rige el valor interno de Ollama",
                    "valor_en_modelfile": "—"}
        filas.append(fila)

    prompts = {}
    for clave in ("system_prompt_frase_path", "system_prompt_acciones_path", "system_prompt_path"):
        p = ROOT / lcfg[clave]
        txt = p.read_text(encoding="utf-8")
        prompts[clave] = {"archivo": lcfg[clave], "lineas": len(txt.splitlines()), "caracteres": len(txt),
                          "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]}

    from llm_explainer.build_payload import build_payload
    ejemplo = build_payload(26580032, model_name="xgb_m3")
    estructura = {k: (sorted(v[0].keys()) if isinstance(v, list) and v and isinstance(v[0], dict)
                      else type(v).__name__) for k, v in ejemplo.items()}

    doc = {
        "generado": datetime.now().isoformat(timespec="seconds"),
        "ollama_version": version,
        "modelo": modelo,
        "digest": tag.get("digest"),
        "bytes": tag.get("size"),
        "descargado": tag.get("modified_at"),
        "familia": show.get("details", {}).get("family"),
        "parametros_modelo": info.get("general.parameter_count"),
        "cuantizacion": show.get("details", {}).get("quantization_level"),
        "contexto_maximo_modelo": info.get("gemma3.context_length"),
        "capacidades": show.get("capabilities"),
        "sistema_como_turno_de_usuario": sistema_como_usuario,
        "parametros": filas,
        "cliente": {"timeout_seconds": o.get("timeout_seconds"),
                    "salida_estructurada": lcfg.get("structured_output", {}),
                    "llamadas": "dos por reporte: la frase de atribución (esquema {frase: string}) y la "
                                "selección de acciones (enum cerrado); Python compone el reporte"},
        "prompts_de_sistema": prompts,
        "payload_estructura": estructura,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "configuracion_llm.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    L = ["# Configuración de la capa LLM\n",
         f"Leída en vivo de la API de Ollama el {doc['generado']} por "
         "`src/llm_explainer/documentar_configuracion.py`.\n",
         "## Modelo y entorno\n", "| Campo | Valor |", "|---|---|",
         f"| Backend | Ollama {version} (local) |",
         f"| Modelo | `{modelo}` |",
         f"| Digest | `{doc['digest']}` |",
         f"| Tamaño | {doc['bytes']} bytes |",
         f"| Parámetros | {doc['parametros_modelo']} |",
         f"| Cuantización | {doc['cuantizacion']} |",
         f"| Contexto máximo del modelo | {doc['contexto_maximo_modelo']} tokens |",
         f"| Descargado | {doc['descargado']} |", "",
         "## Parámetros de generación\n",
         "| Parámetro | Valor efectivo | Quién lo fija | Valor en el Modelfile |", "|---|---|---|---|"]
    for f in filas:
        L.append(f"| `{f['parametro']}` | {f['valor_efectivo']} | {f['fijado_por']} | {f['valor_en_modelfile']} |")
    L += ["",
          "**Parámetros que el proyecto no eligió:** `top_k` y `top_p` vienen del Modelfile del modelo, "
          "y `seed` no lo fija nadie. Son fuentes de variabilidad y se declaran como tales; el barrido "
          "de temperatura mide su efecto.\n"]
    if sistema_como_usuario:
        L.append("**Gemma 3 no tiene rol de sistema.** La plantilla de Ollama envía el prompt de sistema "
                 "como un turno de usuario. Las instrucciones no tienen una prioridad distinta del resto "
                 "del mensaje, lo que ayuda a explicar por qué el modelo a veces no las respeta.\n")
    L += ["## Prompts de sistema\n", "| Uso | Archivo | Líneas | SHA-256 (16) |", "|---|---|---:|---|"]
    usos = {"system_prompt_frase_path": "llamada 1: frase de atribución",
            "system_prompt_acciones_path": "llamada 2: selección de acciones",
            "system_prompt_path": "flujo de una sola llamada (versiones anteriores)"}
    for k, v in prompts.items():
        L.append(f"| {usos[k]} | `{v['archivo']}` | {v['lineas']} | `{v['sha256']}` |")
    L += ["", "## Estructura del payload\n",
          "Lo que construye `build_payload.py`. Las claves con prefijo `_` se eliminan antes de enviarlo.\n",
          "| Campo | Contenido |", "|---|---|"]
    for k, v in estructura.items():
        L.append(f"| `{k}` | {', '.join('`' + x + '`' for x in v) if isinstance(v, list) else v} |")
    (OUT / "configuracion_llm.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info(f"Escrito {OUT / 'configuracion_llm.md'}")


if __name__ == "__main__":
    main()
