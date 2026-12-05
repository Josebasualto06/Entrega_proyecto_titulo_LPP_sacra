"""
contraste_pareado_corregido.py — t pareado por fold, con y sin la corrección de
Nadeau y Bengio (2003).  Ver src/stats/corrected_ttest.py.

No entrena nada.  Usa:
  - results/ablation_braden.json : AUPRC y AUROC por fold de M1-M4 (XGB y LR),
    ya guardados por ablation_study.py.
  - data/splits/train.parquet : para reconstruir los folds de GroupKFold(5) (sin
    barajar, igual que ablation_study.cv_eval) y obtener n1 y n2 por fold.
  - db/mimic4_lpp.duckdb (solo lectura), tabla ml_features : braden_total sin
    escalar ni imputar, para evaluar la escala de Braden "cruda" en cada fold.

Braden crudo: puntaje = -braden_total (menor Braden => mayor riesgo).  Los
faltantes se tratan como riesgo mínimo, igual que fillna(99) en braden_clinico.py,
para que el par con el modelo use exactamente las mismas filas.  La variante que
los descarta se reporta aparte (sus filas no coinciden con las del modelo).

Random forest no tiene métricas por fold en ningún archivo: queda fuera hasta el
reentrenamiento.

Salidas:
  results/tables/contraste_pareado_corregido.csv
  results/tables/contraste_pareado_corregido_folds.json

Ejecutar:
    python src/contraste_pareado_corregido.py
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from stats.corrected_ttest import corrected_paired_ttest

log = setup_logging()
cfg = get_config()

SPLITS_DIR = ROOT / cfg["paths"]["splits"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
TABLES_DIR = RESULTS_DIR / "tables"
DB_PATH = ROOT / cfg["paths"]["db"]
N_SPLITS = 5          # el mismo de ablation_study.cv_eval
BRADEN_FALTANTE = 99  # el mismo de braden_clinico.py: faltante => nunca alerta


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def folds_de_entrenamiento(train: pd.DataFrame) -> list:
    """Los mismos folds que ablation_study.cv_eval: GroupKFold(5) por subject_id."""
    gkf = GroupKFold(n_splits=N_SPLITS)
    y = train["target_sacro"].values
    grupos = train["subject_id"].values
    return list(gkf.split(np.zeros((len(train), 1)), y, grupos))


def braden_crudo_por_fold(train: pd.DataFrame, folds: list) -> list:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    crudo = con.sql("SELECT hadm_id, braden_total FROM ml_features").df()
    con.close()
    if crudo["hadm_id"].duplicated().any():
        raise ValueError("ml_features tiene hadm_id duplicados")
    b = train[["hadm_id"]].merge(crudo, on="hadm_id", how="left")["braden_total"]
    y = train["target_sacro"].values

    out = []
    for i, (_, va) in enumerate(folds):
        yv, bv = y[va], b.iloc[va]
        score = -bv.fillna(BRADEN_FALTANTE).values
        presente = bv.notna().values
        out.append({
            "fold": i + 1,
            "n_validacion": int(len(va)),
            "positivos": int(yv.sum()),
            "braden_faltante": int((~presente).sum()),
            "auprc": round(float(average_precision_score(yv, score)), 4),
            "auroc": round(float(roc_auc_score(yv, score)), 4),
            "auprc_sin_faltantes": round(float(average_precision_score(yv[presente], score[presente])), 4),
            "auroc_sin_faltantes": round(float(roc_auc_score(yv[presente], score[presente])), 4),
        })
    return out


def main():
    train = pd.read_parquet(SPLITS_DIR / "train.parquet", columns=["hadm_id", "subject_id", "target_sacro"])
    folds = folds_de_entrenamiento(train)
    n1 = [len(tr) for tr, _ in folds]
    n2 = [len(va) for _, va in folds]
    log.info(f"Folds: n1={n1}  n2={n2}")

    abl = json.load(open(RESULTS_DIR / "ablation_braden.json", encoding="utf-8"))
    res = abl["results"]

    def folds_de(clave, metrica):
        return res[clave]["cv"][f"cv_{metrica}_folds"]

    brd = braden_crudo_por_fold(train, folds)
    braden = {
        "auprc": [f["auprc"] for f in brd],
        "auroc": [f["auroc"] for f in brd],
    }
    braden_sf = {
        "auprc": [f["auprc_sin_faltantes"] for f in brd],
        "auroc": [f["auroc_sin_faltantes"] for f in brd],
    }

    # (etiqueta, pregunta, fuente A, fuente B, origen)
    comparaciones = [
        ("M3 completo vs M1 solo Braden (XGB)", "hipótesis central",
         lambda m: folds_de("M3_Completo_XGB", m), lambda m: folds_de("M1_Braden_XGB", m),
         "ablation_braden.json"),
        ("M3 completo (XGB) vs Braden crudo", "frente a la práctica clínica",
         lambda m: folds_de("M3_Completo_XGB", m), lambda m: braden[m],
         "ablation_braden.json + ml_features (faltante = riesgo mínimo)"),
        ("M1 solo Braden (XGB) vs Braden crudo", "cuánto aporta modelar la escala",
         lambda m: folds_de("M1_Braden_XGB", m), lambda m: braden[m],
         "ablation_braden.json + ml_features (faltante = riesgo mínimo)"),
        ("M2 sin Braden vs M1 solo Braden (XGB)", "¿el resto reemplaza a Braden?",
         lambda m: folds_de("M2_noBraden_XGB", m), lambda m: folds_de("M1_Braden_XGB", m),
         "ablation_braden.json"),
        ("M3 completo vs M4 sin sepsis (XGB)", "¿depende de sepsis?",
         lambda m: folds_de("M3_Completo_XGB", m), lambda m: folds_de("M4_noAcute_XGB", m),
         "ablation_braden.json"),
        ("XGBoost vs regresión logística (M3)", "selección de algoritmo",
         lambda m: folds_de("M3_Completo_XGB", m), lambda m: folds_de("M3_Completo_LR", m),
         "ablation_braden.json (LR de la ablación: max_iter=2000; la publicada usa 1000)"),
        ("M3 completo (XGB) vs Braden crudo, sin faltantes", "sensibilidad",
         lambda m: folds_de("M3_Completo_XGB", m), lambda m: braden_sf[m],
         "ablation_braden.json + ml_features (faltantes descartados: filas no idénticas)"),
    ]

    filas = []
    for etiqueta, pregunta, fa, fb, origen in comparaciones:
        for metrica in ("auprc", "auroc"):
            r = corrected_paired_ttest(fa(metrica), fb(metrica), n1, n2)
            filas.append({
                "comparacion": etiqueta, "pregunta": pregunta, "metrica": metrica.upper(),
                "diferencia_media": round(r["diferencia_media"], 4),
                "sd_diferencias": round(r["sd_diferencias"], 4),
                "t_sin_corregir": round(r["t_sin_corregir"], 3),
                "t_corregido": round(r["t_corregido"], 3),
                "gl": r["gl"],
                "p_sin_corregir": round(r["p_sin_corregir"], 4),
                "p_corregido": round(r["p_corregido"], 4),
                "ic95_sin_inf": round(r["ic95_sin_inf"], 4), "ic95_sin_sup": round(r["ic95_sin_sup"], 4),
                "ic95_cor_inf": round(r["ic95_cor_inf"], 4), "ic95_cor_sup": round(r["ic95_cor_sup"], 4),
                "n1_medio": round(r["n1_medio"], 1), "n2_medio": round(r["n2_medio"], 1),
                "razon_n2_n1": round(r["razon_n2_n1"], 4),
                "factor_varianza": round(r["factor_varianza"], 4),
                "k": r["k"], "origen_folds": origen,
            })
    tabla = pd.DataFrame(filas)

    # Control: el t sin corregir de M3 vs M1 (AUPRC) debe reproducir el que guardó la ablación.
    guardado = abl["cv_paired_tests"]["M3_Completo_XGB_vs_M1_Braden_XGB"]
    fila = tabla[(tabla.comparacion.str.startswith("M3 completo vs M1")) & (tabla.metrica == "AUPRC")].iloc[0]
    control = {
        "t_guardado": guardado["t_stat"], "t_recalculado": float(fila["t_sin_corregir"]),
        "p_guardado": guardado["p_valor"], "p_recalculado": float(fila["p_sin_corregir"]),
        "ic_guardado": [guardado["ci_lower"], guardado["ci_upper"]],
        "ic_recalculado": [float(fila["ic95_sin_inf"]), float(fila["ic95_sin_sup"])],
    }
    control["reproduce"] = (abs(control["t_guardado"] - control["t_recalculado"]) < 1e-2
                            and abs(control["p_guardado"] - control["p_recalculado"]) < 1e-3)
    if not control["reproduce"]:
        raise SystemExit(f"El control no reproduce lo guardado por la ablación: {control}")

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(TABLES_DIR / "contraste_pareado_corregido.csv", index=False, encoding="utf-8")

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True, cwd=ROOT).stdout.strip()
    detalle = {
        "descripcion": "Métricas por fold usadas en contraste_pareado_corregido.csv",
        "protocolo": {
            "cv": f"GroupKFold({N_SPLITS}) por subject_id, sin barajar (igual que ablation_study.cv_eval)",
            "entrenamiento": "ninguno: valores por fold leídos de ablation_braden.json",
            "aleatoriedad": "ninguna (GroupKFold sin barajar; no hay remuestreo)",
            "braden_crudo": f"-braden_total; faltante = {BRADEN_FALTANTE} (riesgo mínimo)",
            "precision": "métricas por fold redondeadas a 4 decimales, como las guarda la ablación",
        },
        "procedencia": {
            "commit": commit,
            "sha256_train_parquet": _sha(SPLITS_DIR / "train.parquet"),
            "sha256_ablation_braden_json": _sha(RESULTS_DIR / "ablation_braden.json"),
            "sklearn": sklearn.__version__,
        },
        "folds": {"n1_entrenamiento": n1, "n2_validacion": n2},
        "braden_crudo_por_fold": brd,
        "metricas_por_fold": {
            clave: {"auprc": folds_de(clave, "auprc"), "auroc": folds_de(clave, "auroc")}
            for clave in ("M1_Braden_XGB", "M2_noBraden_XGB", "M3_Completo_XGB",
                          "M4_noAcute_XGB", "M3_Completo_LR")
        },
        "sin_folds_disponibles": ["Random forest: metrics_baseline.json no guarda métricas por fold"],
        "control_reproduccion": control,
    }
    with open(TABLES_DIR / "contraste_pareado_corregido_folds.json", "w", encoding="utf-8") as f:
        json.dump(detalle, f, ensure_ascii=False, indent=2)

    log.info(f"Control contra la ablación: {control}")
    log.info(f"Escrito: {TABLES_DIR / 'contraste_pareado_corregido.csv'}")


if __name__ == "__main__":
    main()
