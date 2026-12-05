"""
shap_analysis.py — Interpretabilidad SHAP (TreeSHAP) del modelo principal.

PASO 5 del pipeline:
  Modelo: XGBoost M3 (completo, todas las features) desde models/xgb_m3.pkl.
  Datos: test set.

  a) SHAP global: beeswarm (summary_plot) + barra de |SHAP| medio (top 20).
  b) SHAP local: waterfall para 3–4 casos sacro=1 correctamente predichos.
  c) Dependence plots: braden_total, albumin_last, sepsis, top feature.
  d) Exporta valores SHAP a results/shap_values_sacro.parquet.
  e) Imprime interpretación clínica.

Requiere: pip install shap

Ejecutar:
    python src/shap_analysis.py
"""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()

SPLITS_DIR  = ROOT / cfg["paths"]["splits"]
MODELS_DIR  = ROOT / cfg["paths"]["models"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
FIGS_DIR    = RESULTS_DIR / "figs"
FIGS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size":  11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def load_data():
    """Carga test set y modelo M3."""
    test = pd.read_parquet(SPLITS_DIR / "test.parquet")

    model_path = MODELS_DIR / "xgb_m3.pkl"
    if not model_path.exists():
        # Fallback: usar baseline XGB si M3 no está listo
        model_path = MODELS_DIR / "xgb_baseline.pkl"
        log.warning(f"xgb_m3.pkl no encontrado, usando {model_path.name}")

    with open(model_path, "rb") as f:
        obj = pickle.load(f)

    model        = obj["model"]
    feature_cols = obj["feature_cols"]

    X_test = test[feature_cols].values.astype(np.float32)
    y_test = test["target_sacro"].values.astype(int)

    log.info(f"  Test: {len(y_test):,} muestras  "
             f"positivos={y_test.sum()} ({100*y_test.mean():.2f}%)")
    log.info(f"  Modelo: {model_path.name}  features={len(feature_cols)}")

    return model, feature_cols, X_test, y_test, test


def run():
    try:
        import shap
    except ImportError:
        log.error("SHAP no instalado. Ejecuta: pip install shap")
        return

    log.info("Cargando modelo y datos de test...")
    model, feature_cols, X_test, y_test, test_df = load_data()

    # ── Calcular SHAP values ──────────────────────────────────
    log.info("Calculando SHAP values (TreeSHAP)...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)  # (n_test, n_features)

    # Para clasificación binaria XGBoost devuelve un array 2D directamente
    if isinstance(shap_values, list):
        # older shap: lista [neg_class, pos_class]
        sv = shap_values[1]
    else:
        sv = shap_values

    log.info(f"  SHAP values shape: {sv.shape}")

    # Exportar a parquet
    shap_df = pd.DataFrame(sv, columns=feature_cols)
    shap_df.insert(0, "hadm_id",     test_df["hadm_id"].values)
    shap_df.insert(1, "target_sacro", y_test)
    shap_out = RESULTS_DIR / "shap_values_sacro.parquet"
    shap_df.to_parquet(shap_out, index=False)
    log.info(f"  Guardado: {shap_out}")

    # ── a) SHAP global: beeswarm ──────────────────────────────
    log.info("Generando beeswarm (top 20)...")
    fig, ax = plt.subplots(figsize=(9, 7))
    shap.summary_plot(sv, X_test, feature_names=feature_cols,
                      max_display=20, show=False, plot_type="dot")
    plt.title("SHAP — Impacto de features (beeswarm, top 20)\nTest set, LPP Sacra",
              fontsize=12)
    plt.tight_layout()
    p = FIGS_DIR / "shap_beeswarm.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close()
    log.info(f"  Guardado: {p}")

    # ── a) SHAP global: barra ─────────────────────────────────
    log.info("Generando bar plot (|SHAP| medio, top 20)...")
    fig, ax = plt.subplots(figsize=(8, 6))
    shap.summary_plot(sv, X_test, feature_names=feature_cols,
                      max_display=20, show=False, plot_type="bar")
    plt.title("SHAP — Importancia media |SHAP| (top 20)", fontsize=12)
    plt.tight_layout()
    p = FIGS_DIR / "shap_bar.png"
    plt.savefig(p, bbox_inches="tight")
    plt.close()
    log.info(f"  Guardado: {p}")

    # ── b) Waterfall: casos sacro=1 correctamente predichos ──
    log.info("Generando waterfall para casos sacro=1 correctamente predichos...")
    prob_test  = model.predict_proba(X_test)[:, 1]
    threshold  = np.percentile(prob_test, 95)   # umbral conservador

    # Índices: sacro=1 y prob >= threshold
    tp_idx = np.where((y_test == 1) & (prob_test >= threshold))[0]
    log.info(f"  Verdaderos positivos con prob >= {threshold:.3f}: {len(tp_idx)}")

    n_cases = min(4, len(tp_idx))
    if n_cases == 0:
        # Fallback: top-4 predicted probabilities for sacro=1
        tp_idx  = np.where(y_test == 1)[0]
        tp_probs = prob_test[tp_idx]
        tp_idx   = tp_idx[np.argsort(tp_probs)[-4:]]
        n_cases  = len(tp_idx)
        log.warning(f"  No hay TP con umbral estricto; usando top-{n_cases} por prob.")

    try:
        exp = shap.Explanation(
            values=sv[tp_idx[:n_cases]],
            base_values=np.full(n_cases, explainer.expected_value
                                if not isinstance(explainer.expected_value, list)
                                else explainer.expected_value[1]),
            data=X_test[tp_idx[:n_cases]],
            feature_names=feature_cols,
        )
        for i in range(n_cases):
            fig = plt.figure(figsize=(10, 5))
            shap.plots.waterfall(exp[i], show=False, max_display=15)
            plt.title(f"SHAP Waterfall — caso sacro=1 #{i+1}"
                      f"  prob={prob_test[tp_idx[i]]:.3f}", fontsize=11)
            plt.tight_layout()
            p = FIGS_DIR / f"shap_waterfall_tp{i+1}.png"
            plt.savefig(p, bbox_inches="tight")
            plt.close()
            log.info(f"  Guardado: {p}")
    except Exception as e:
        log.warning(f"  waterfall falló ({e}); saltando.")

    # ── c) Dependence plots ───────────────────────────────────
    dep_features = []
    # Siempre incluir braden_total si existe
    for cand in ["braden_total", "albumin_last", "sepsis", "charlson_score"]:
        if cand in feature_cols:
            dep_features.append(cand)

    # Añadir el top feature por |SHAP| medio
    mean_abs = np.abs(sv).mean(axis=0)
    top_feat  = feature_cols[int(np.argmax(mean_abs))]
    if top_feat not in dep_features:
        dep_features.insert(0, top_feat)

    log.info(f"  Dependence plots para: {dep_features}")
    for feat in dep_features:
        idx_f = feature_cols.index(feat)
        fig, ax = plt.subplots(figsize=(7, 5))
        shap.dependence_plot(feat, sv, X_test, feature_names=feature_cols,
                             ax=ax, show=False, alpha=0.4)
        ax.set_title(f"SHAP dependence — {feat}", fontsize=11)
        plt.tight_layout()
        p = FIGS_DIR / f"shap_dep_{feat}.png"
        plt.savefig(p, bbox_inches="tight")
        plt.close()
        log.info(f"  Guardado: {p}")

    # ── Interpretación clínica ────────────────────────────────
    mean_abs_sorted = sorted(zip(feature_cols, mean_abs.tolist()),
                             key=lambda x: -x[1])
    log.info("\n" + "=" * 60)
    log.info("  INTERPRETACION CLINICA (top 15 por |SHAP| medio)")
    log.info("=" * 60)
    for rank, (feat, imp) in enumerate(mean_abs_sorted[:15], 1):
        # Dirección: signo del SHAP medio (valores altos del feature → ¿más riesgo?)
        col_idx  = feature_cols.index(feat)
        corr_dir = "↑ riesgo" if np.corrcoef(X_test[:, col_idx], sv[:, col_idx])[0, 1] >= 0 \
                   else "↓ riesgo"
        log.info(f"  {rank:2d}. {feat:45s} |SHAP|={imp:.4f}  {corr_dir}")

    # Notas clínicas específicas
    braden_in_top = [f for f, _ in mean_abs_sorted[:10] if "braden" in f]
    albumin_in_top = [f for f, _ in mean_abs_sorted[:15] if "albumin" in f]
    log.info("\n  Notas:")
    if braden_in_top:
        log.info(f"  - Features Braden en top 10: {braden_in_top} → escala clinica es informativa.")
    if albumin_in_top:
        log.info(f"  - Albumina en top 15: {albumin_in_top} → cobertura baja (67%) pero informativa.")
    if "sepsis" in [f for f, _ in mean_abs_sorted[:15]]:
        log.info("  - Sepsis en top 15 → verificar temporalidad (comorb. aguda, PASO 2).")


if __name__ == "__main__":
    run()
