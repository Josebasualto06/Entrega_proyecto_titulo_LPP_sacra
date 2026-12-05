"""
seleccion_casos_v2.py — Los cinco casos de la capa LLM en v2.1, con criterio
deliberado y reproducible (no al azar).

Los casos de v0 ya no sirven: sus puntajes cambiaron y dos de ellos (29328151 y
28389508) eran admisiones CIE-9 que ya no pertenecen a la cohorte
(results/llm/casos_v0_artefacto.md).

Criterio, sobre el conjunto de prueba y el modelo principal, con la probabilidad
calibrada y el umbral de alerta de validación (src/llm_explainer/calibrador.py):
  A. positivo con la probabilidad más alta          (sobre el umbral)
  B. positivo sobre el umbral más cercano a la mediana de los positivos alertados
  C. el caso más cercano al umbral de alerta         (limítrofe)
  D. negativo en el percentil 25 de los negativos    (bajo el umbral)
  E. falso negativo con la probabilidad más baja     (bajo el umbral: el error más
     confiado del modelo, el caso de riesgo)

Salidas: results/<versión>/llm/seleccion_casos_v2.csv y .md

Ejecutar:
    LPP_VERSION=v2_1 python -m src.llm_explainer.seleccion_casos_v2
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging
from llm_explainer.build_payload import _load_calibrador, _load_model, _load_test_df

log = setup_logging()
cfg = get_config()
MODELO = "xgb_m3"
OUT = ROOT / cfg["paths"]["results"] / "llm"


def main():
    model, feats = _load_model(MODELO)
    cal = _load_calibrador(MODELO)
    if cal is None:
        raise SystemExit("Falta el calibrador: correr src/llm_explainer/calibrador.py")
    test = _load_test_df()
    score = model.predict_proba(test[feats].values.astype(np.float32))[:, 1]
    prob = cal["calibrador"].predict_proba(np.clip(score, 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
    df = pd.DataFrame({"hadm_id": test.index.astype(int), "target_sacro": test["target_sacro"].values,
                       "score_crudo": score, "probabilidad_calibrada": prob})
    df["alerta"] = df["score_crudo"] >= cal["umbral_crudo"]
    u = cal["umbral_calibrado"]

    pos, neg = df[df.target_sacro == 1], df[df.target_sacro == 0]
    elegidos = []

    a = pos.loc[pos.probabilidad_calibrada.idxmax()]
    elegidos.append((a, "A", "positivo con la probabilidad más alta"))

    tp = pos[pos.alerta & (pos.hadm_id != a.hadm_id)]
    med = tp.probabilidad_calibrada.median()
    b = tp.loc[(tp.probabilidad_calibrada - med).abs().idxmin()]
    elegidos.append((b, "B", f"positivo alertado más cercano a la mediana de los positivos alertados "
                             f"({med:.4f})"))

    resto = df[~df.hadm_id.isin([a.hadm_id, b.hadm_id])]
    c = resto.loc[(resto.probabilidad_calibrada - u).abs().idxmin()]
    elegidos.append((c, "C", f"el más cercano al umbral de alerta calibrado ({u:.4f})"))

    p25 = neg.probabilidad_calibrada.quantile(0.25)
    negr = neg[neg.hadm_id != c.hadm_id]
    d = negr.loc[(negr.probabilidad_calibrada - p25).abs().idxmin()]
    elegidos.append((d, "D", f"negativo en el percentil 25 de los negativos ({p25:.4f})"))

    fn = pos[~pos.alerta]
    e = fn.loc[fn.probabilidad_calibrada.idxmin()]
    elegidos.append((e, "E", f"falso negativo con la probabilidad más baja (de {len(fn)} falsos negativos)"))

    filas = [{"caso": k, "hadm_id": int(r.hadm_id), "target_sacro": int(r.target_sacro),
              "score_crudo": round(float(r.score_crudo), 4),
              "probabilidad_calibrada": round(float(r.probabilidad_calibrada), 4),
              "sobre_umbral": bool(r.alerta), "criterio": txt} for r, k, txt in elegidos]
    sel = pd.DataFrame(filas)
    if sel.hadm_id.duplicated().any():
        raise SystemExit("Un caso quedó elegido dos veces")

    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(OUT / "seleccion_casos_v2.csv", index=False, encoding="utf-8")
    L = ["# Casos de la capa LLM (v2.1)\n",
         f"Generado por `src/llm_explainer/seleccion_casos_v2.py`. Modelo `{MODELO}` de la versión "
         f"`{cfg['version']}`, conjunto de prueba ({len(df)} admisiones), probabilidad calibrada con Platt "
         f"(validación). Umbral de alerta calibrado: {u:.4f}. Prevalencia basal de la cohorte: "
         f"{cal['prevalencia_basal_cohorte']:.4f}.\n",
         "| Caso | `hadm_id` | Etiqueta real | Probabilidad calibrada | ¿Sobre el umbral? | Criterio |",
         "|---|---|---:|---:|---|---|"]
    for f in filas:
        L.append(f"| {f['caso']} | `{f['hadm_id']}` | {f['target_sacro']} | {f['probabilidad_calibrada']:.4f} | "
                 f"{'sí' if f['sobre_umbral'] else 'no'} | {f['criterio']} |")
    L.append("\nLos casos v0 (incluidos los dos CIE-9) quedan documentados en "
             "`results/llm/casos_v0_artefacto.md`.")
    (OUT / "seleccion_casos_v2.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("\n" + sel.to_string(index=False))


if __name__ == "__main__":
    main()
