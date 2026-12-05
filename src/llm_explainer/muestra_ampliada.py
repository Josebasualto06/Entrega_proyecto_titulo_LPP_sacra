"""
muestra_ampliada.py — Evaluación de la capa de lenguaje sobre una muestra ampliada.

Genera reportes con la configuración vigente (temperatura de configs/llm_config.yaml)
para una muestra del conjunto de prueba: N positivos y N negativos elegidos al azar
con semilla fija, con 3 ejecuciones por caso, cada una con su semilla registrada.

Cada reporte pasa además por el verificador (src/llm_explainer/verificador.py):
si la frase falla, se regenera una vez; si vuelve a fallar, se usa la plantilla.
Se guarda todo lo necesario para evaluar después sin volver a generar
(src/llm_explainer/evaluacion_ampliada.py).

Salidas en results/<versión>/llm/muestra_ampliada/:
  muestra.csv        casos elegidos (hadm_id, clase, alerta, probabilidad calibrada)
  payloads/<hadm>.json
  reportes.csv       una fila por reporte (caso x ejecución)
  factores.csv       una fila por factor de entrada de cada reporte, con su veredicto
  plantilla.csv      la frase de plantilla de cada caso, evaluada con el mismo detector
  entorno.json       equipo, versión de Ollama, parámetros y tiempos

El script se puede interrumpir y relanzar: retoma desde el último reporte guardado.

Ejecutar:
    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto python src/llm_explainer/muestra_ampliada.py
"""

import argparse
import copy
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, get_llm_config, setup_logging
from llm_explainer.build_payload import build_payload
from llm_explainer.barrido_temperatura import evaluar_direccion, evaluar_numeros, probar
from llm_explainer.ollama_client import check_ollama_available
from llm_explainer.verificador import frase_plantilla, generar_verificado

log = setup_logging()
cfg = get_config()
OUT = ROOT / cfg["paths"]["results"] / "llm" / "muestra_ampliada"
MODELO = "xgb_m3"
SEMILLA = int(cfg["splits"]["random_seed"])
EJECUCIONES = 3


def elegir_muestra(n_pos: int, n_neg: int) -> pd.DataFrame:
    """N positivos y N negativos del conjunto de prueba, al azar con semilla fija."""
    test = pd.read_parquet(ROOT / cfg["paths"]["splits"] / "test.parquet")
    m = pickle.load(open(ROOT / cfg["paths"]["models"] / "xgb_baseline.pkl", "rb"))
    cal = pickle.load(open(ROOT / cfg["paths"]["models"] / "platt_xgb.pkl", "rb"))
    p = m["model"].predict_proba(test[m["feature_cols"]].to_numpy(dtype=np.float32))[:, 1]
    q = cal["calibrador"].predict_proba(np.clip(p, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
    d = pd.DataFrame({"hadm_id": test["hadm_id"].to_numpy(), "target_sacro": test["target_sacro"].to_numpy().astype(int),
                      "score_crudo": p, "probabilidad_calibrada": q, "alerta": p >= cal["umbral_crudo"]})
    d = d.sort_values("hadm_id").reset_index(drop=True)
    rng = np.random.default_rng(SEMILLA)
    pos = d[d.target_sacro == 1]
    neg = d[d.target_sacro == 0]
    n_pos = min(n_pos, len(pos))
    elegidos = pd.concat([pos.iloc[np.sort(rng.choice(len(pos), n_pos, replace=False))],
                          neg.iloc[np.sort(rng.choice(len(neg), n_neg, replace=False))]])
    return elegidos.reset_index(drop=True)


def entorno(n_pos, n_neg) -> dict:
    lcfg = get_llm_config()["ollama"]
    try:
        version = subprocess.run(["ollama", "--version"], capture_output=True, text=True, timeout=20).stdout.strip()
        ps = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:                                   # noqa: BLE001
        version, ps = f"no disponible ({e})", ""
    return {"fecha": time.strftime("%Y-%m-%dT%H:%M:%S"), "cpu": platform.processor(),
            "nucleos_logicos": os.cpu_count(), "sistema_operativo": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "ollama": version, "ollama_ps": ps,
            "modelo": lcfg["model"], "temperatura": lcfg["temperature"], "repeat_penalty": lcfg["repeat_penalty"],
            "num_ctx": lcfg["num_ctx"], "num_predict": lcfg["num_predict"],
            "top_k": lcfg.get("top_k", "valor del modelo"), "top_p": lcfg.get("top_p", "valor del modelo"),
            "semillas": [SEMILLA + k for k in range(EJECUCIONES)], "semilla_regeneracion": "semilla + 1000",
            "semilla_muestra": SEMILLA, "n_positivos": n_pos, "n_negativos": n_neg, "ejecuciones_por_caso": EJECUCIONES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pos", type=int, default=100)
    ap.add_argument("--n-neg", type=int, default=100)
    ap.add_argument("--limite", type=int, default=None, help="solo los primeros N casos (prueba de tiempos)")
    args = ap.parse_args()
    probar()
    if not check_ollama_available():
        raise SystemExit("Ollama no está disponible en localhost:11434")
    (OUT / "payloads").mkdir(parents=True, exist_ok=True)

    muestra = elegir_muestra(args.n_pos, args.n_neg)
    muestra.to_csv(OUT / "muestra.csv", index=False, encoding="utf-8")
    # Orden intercalado: si el proceso se corta, lo hecho queda balanceado entre clases
    orden = muestra.assign(k=muestra.groupby("target_sacro").cumcount()).sort_values(["k", "target_sacro"])
    if args.limite:
        orden = orden.head(args.limite)

    p_rep, p_fac, p_pla = OUT / "reportes.csv", OUT / "factores.csv", OUT / "plantilla.csv"
    reportes = pd.read_csv(p_rep, keep_default_na=False).to_dict("records") if p_rep.exists() else []
    factores = pd.read_csv(p_fac, keep_default_na=False).to_dict("records") if p_fac.exists() else []
    plantillas = pd.read_csv(p_pla, keep_default_na=False).to_dict("records") if p_pla.exists() else []
    hechos = {(int(r["hadm_id"]), int(r["ejecucion"])) for r in reportes}
    con_plantilla = {int(r["hadm_id"]) for r in plantillas}
    base_cfg = get_llm_config()
    t_inicio = time.time()

    for n, caso in enumerate(orden.itertuples(), 1):
        h = int(caso.hadm_id)
        if all((h, k) in hechos for k in range(1, EJECUCIONES + 1)) and h in con_plantilla:
            continue
        payload = build_payload(h, model_name=MODELO)
        (OUT / "payloads" / f"{h}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if h not in con_plantilla:
            fp = frase_plantilla(payload)
            dp, np_ = evaluar_direccion(fp, payload["top_features"]), evaluar_numeros(fp, payload)
            plantillas.append({"hadm_id": h, "frase_plantilla": fp, "palabras": len(fp.split()),
                               "factores": dp["factores"], "mencionados": dp["mencionados"],
                               "invertidos": dp["invertidos"], "sin_verbo": dp["sin_verbo"],
                               "numeros": np_["numeros"], "alucinados": np_["alucinados"],
                               "detalle": "; ".join(f"{a}:{b}" for a, b in dp["detalle"])})
            pd.DataFrame(plantillas).to_csv(p_pla, index=False, encoding="utf-8")
        for k in range(1, EJECUCIONES + 1):
            if (h, k) in hechos:
                continue
            semilla = SEMILLA + k - 1
            t0 = time.time()
            g = None
            for intento in range(3):
                try:
                    g = generar_verificado(payload, config=copy.deepcopy(base_cfg), semilla=semilla)
                    break
                except RuntimeError as e:
                    log.warning(f"  {h} #{k}: fallo de Ollama (intento {intento + 1}): {str(e)[:120]}")
                    time.sleep(5)
            if g is None:
                raise SystemExit(f"Ollama falló tres veces seguidas en {h}; relanzar para retomar")
            v1 = g["verificacion_1"]
            d1, n1 = v1["direccion"], v1["numeros"]
            v2 = g["verificacion_2"]
            fin_d = evaluar_direccion(g["frase_final"], payload["top_features"])
            fin_n = evaluar_numeros(g["frase_final"], payload)
            reportes.append({
                "hadm_id": h, "target_sacro": int(caso.target_sacro), "alerta": bool(caso.alerta),
                "probabilidad_calibrada": round(float(caso.probabilidad_calibrada), 4),
                "ejecucion": k, "semilla": semilla,
                "frase_modelo": g["frase_modelo"], "palabras": len(g["frase_modelo"].split()),
                "acciones": "|".join(g["acciones"]), "acciones_permitidas": "|".join(payload["acciones_permitidas"]),
                "texto_modelo": g["texto_modelo"], "formato_valido": bool(v1["formato"]),
                "dir_factores": d1["factores"], "dir_mencionados": d1["mencionados"], "dir_correctos": d1["correctos"],
                "dir_invertidos": d1["invertidos"], "dir_sin_verbo": d1["sin_verbo"],
                "num_numeros": n1["numeros"], "num_fieles": n1["fieles"], "num_alucinados": n1["alucinados"],
                "num_lista_alucinados": n1["lista_alucinados"],
                "verificador_pasa": bool(v1["pasa"]), "verificador_motivos": v1["motivos"],
                "frase_regenerada": g["frase_regenerada"],
                "regeneracion_pasa": "" if v2 is None else bool(v2["pasa"]),
                "regeneracion_motivos": "" if v2 is None else v2["motivos"],
                "origen_final": g["origen_final"], "frase_final": g["frase_final"], "texto_final": g["texto_final"],
                "final_mencionados": fin_d["mencionados"], "final_invertidos": fin_d["invertidos"],
                "final_alucinados": fin_n["alucinados"],
                "segundos_modelo": round(float(g["segundos"]), 2), "segundos_reloj": round(time.time() - t0, 2),
            })
            sv = {f["name"]: f for f in payload["top_features"]}
            for nombre, veredicto in d1["detalle"]:
                factores.append({"hadm_id": h, "ejecucion": k, "variable": nombre,
                                 "lista": sv[nombre]["direction"], "shap": sv[nombre].get("shap_value"),
                                 "veredicto": veredicto})
            hechos.add((h, k))
            pd.DataFrame(reportes).to_csv(p_rep, index=False, encoding="utf-8")
            pd.DataFrame(factores).to_csv(p_fac, index=False, encoding="utf-8")
        hechos_ahora = len(reportes)
        log.info(f"[{n}/{len(orden)}] {h}: {hechos_ahora} reportes, "
                 f"{(time.time() - t_inicio) / 60:.1f} min en esta sesión")

    e = entorno(args.n_pos, args.n_neg)
    r = pd.DataFrame(reportes)
    e.update({"reportes": len(r), "segundos_por_reporte_media": round(float(r.segundos_reloj.mean()), 2),
              "segundos_por_reporte_mediana": round(float(r.segundos_reloj.median()), 2),
              "segundos_por_reporte_p95": round(float(r.segundos_reloj.quantile(0.95)), 2),
              "horas_totales_generacion": round(float(r.segundos_reloj.sum()) / 3600, 2)})
    (OUT / "entorno.json").write_text(json.dumps(e, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info(f"Listo: {len(r)} reportes en {OUT}")


if __name__ == "__main__":
    main()
