"""
casos_error.py — Reportes de la capa de lenguaje para dos errores del modelo predictivo.

  - Falso negativo más confiado: la admisión con LPP sacra y la probabilidad más baja del conjunto de
    prueba (el caso E de la evaluación por temperatura).
  - Falso positivo típico: entre las admisiones sin LPP sacra que reciben alerta, la de probabilidad
    calibrada más cercana a la mediana de ese grupo.

Cada reporte se genera con la configuración vigente (temperatura del proyecto, semilla 42) y la
política completa del verificador.  Sirven para analizar qué le comunicaría el reporte a enfermería
cuando el modelo predictivo se equivoca.

Salidas en results/<versión>/llm/casos_error/: casos.csv, <tipo>_payload.json, <tipo>_reporte.txt.

Ejecutar:
    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto python src/llm_explainer/casos_error.py
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging
from llm_explainer.build_payload import build_payload
from llm_explainer.verificador import generar_verificado

log = setup_logging()
cfg = get_config()
OUT = ROOT / cfg["paths"]["results"] / "llm" / "casos_error"
SEMILLA = int(cfg["splits"]["random_seed"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(ROOT / cfg["paths"]["splits"] / "test.parquet")
    m = pickle.load(open(ROOT / cfg["paths"]["models"] / "xgb_baseline.pkl", "rb"))
    cal = pickle.load(open(ROOT / cfg["paths"]["models"] / "platt_xgb.pkl", "rb"))
    p = m["model"].predict_proba(test[m["feature_cols"]].to_numpy(dtype=np.float32))[:, 1]
    q = cal["calibrador"].predict_proba(np.clip(p, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
    d = pd.DataFrame({"hadm_id": test.hadm_id.to_numpy(), "y": test.target_sacro.to_numpy().astype(int),
                      "score": p, "prob": q, "alerta": p >= cal["umbral_crudo"]})
    fn = d[(d.y == 1) & ~d.alerta].sort_values("prob").iloc[0]
    fp_grupo = d[(d.y == 0) & d.alerta]
    med = fp_grupo.prob.median()
    fp = fp_grupo.iloc[(fp_grupo.prob - med).abs().argsort()].iloc[0]
    filas = []
    for tipo, caso, criterio in (("falso_negativo", fn, "falso negativo con la probabilidad más baja"),
                                 ("falso_positivo", fp, f"falso positivo más cercano a la mediana de los falsos positivos ({med:.4f})")):
        h = int(caso.hadm_id)
        payload = build_payload(h, model_name="xgb_m3")
        (OUT / f"{tipo}_payload.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                                                 encoding="utf-8")
        g = generar_verificado(payload, semilla=SEMILLA)
        (OUT / f"{tipo}_reporte.txt").write_text(g["texto_final"] + "\n", encoding="utf-8")
        filas.append({"tipo": tipo, "criterio": criterio, "hadm_id": h, "target_sacro": int(caso.y),
                      "probabilidad_calibrada": round(float(caso.prob), 4), "alerta": bool(caso.alerta),
                      "n_falsos_positivos": len(fp_grupo), "frase_modelo": g["frase_modelo"],
                      "verificador_pasa": g["verificacion_1"]["pasa"], "motivos": g["verificacion_1"]["motivos"],
                      "origen_final": g["origen_final"], "acciones": "|".join(g["acciones"]),
                      "aumentan": " | ".join(f"{x['name']}={x['value']}" for x in payload["top_features"]
                                             if x["direction"] == "aumenta_riesgo"),
                      "disminuyen": " | ".join(f"{x['name']}={x['value']}" for x in payload["top_features"]
                                               if x["direction"] == "disminuye_riesgo"),
                      "texto_final": g["texto_final"]})
        log.info(f"{tipo} {h}: {g['texto_final']}")
    pd.DataFrame(filas).to_csv(OUT / "casos.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
