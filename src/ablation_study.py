"""
ablation_study.py — Ablaciones contra Braden y prueba de hipótesis principal.

PASO 3 del pipeline:
  M1) Braden-solo  (estándar de cuidado clínico)
  M2) Sin Braden   (features clínicas + labs + demographics + comorbilidades)
  M3) Completo     (todas las features)
  M4) Completo sin comorb. agudas (excluye sepsis)

  Comparaciones estadísticas en test (XGBoost):
    - AUROC: test de DeLong pareado (M3 vs M1, M2 vs M1, M3 vs M4)
    - AUPRC: bootstrap IC 95% de la diferencia (2000 remuestreos)

  Salidas:
    results/ablation_braden.json
    results/ablation_table.csv
    models/xgb_m3.pkl  ← modelo completo para SHAP (PASO 5)

Ejecutar:
    python src/ablation_study.py
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, roc_curve,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
import modelos as _modelos
from stats.corrected_ttest import corrected_paired_ttest

log = setup_logging()
cfg = get_config()

SPLITS_DIR  = ROOT / cfg["paths"]["splits"]
MODELS_DIR  = ROOT / cfg["paths"]["models"]
RESULTS_DIR = ROOT / cfg["paths"]["results"]
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(RESULTS_DIR / "figs").mkdir(parents=True, exist_ok=True)

SEED = cfg["splits"]["random_seed"]

# Ablaciones agregadas en v2.1 (redundancia de Charlson y diagnósticos de alta)
CHARLSON_BINARIAS = [
    "myocardial_infarction", "heart_failure", "peripheral_vascular", "cerebrovascular",
    "dementia", "copd", "connective_tissue", "peptic_ulcer", "liver_mild",
    "diabetes_uncomplicated", "diabetes_complicated", "hemiplegia", "renal_disease",
    "malignancy", "liver_severe", "metastatic_cancer", "aids_hiv",
]
DX_ALTA = ["sepsis", "malnutrition", "anemia", "incontinence", "coagulopathy"]


# ─────────────────────────────────────────────────────────────
# Test de DeLong pareado (compara AUROC de dos clasificadores
# entrenados en el mismo test set)
# ─────────────────────────────────────────────────────────────

def _placements(y_true, pred):
    """
    Calcula los placement-values (V-statistics) de DeLong.
    V10[i] = Pr(score pos_i > score neg) estimado sobre todos los negativos.
    V01[j] = Pr(score pos > score neg_j) estimado sobre todos los positivos.
    """
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    p = pred[pos]   # (m,)
    q = pred[neg]   # (n,)
    # Manejo de empates: Wilcoxon con conteo de empates como 0.5
    V10 = (np.sum(p[:, None] > q[None, :], axis=1)
           + 0.5 * np.sum(p[:, None] == q[None, :], axis=1)) / len(q)
    V01 = (np.sum(p[None, :] > q[:, None], axis=1)
           + 0.5 * np.sum(p[None, :] == q[:, None], axis=1)) / len(p)
    return V10, V01


def delong_test(y_true, pred1, pred2):
    """
    Test DeLong (1988) para comparar AUROCs correlacionados.
    Retorna (delta_auc, z, p_value).
    Positivo = pred1 tiene AUROC mayor.
    """
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    m, n = len(pos), len(neg)
    if m == 0 or n == 0:
        return 0.0, 0.0, 1.0

    V10_1, V01_1 = _placements(y_true, pred1)
    V10_2, V01_2 = _placements(y_true, pred2)

    auc1 = float(V10_1.mean())
    auc2 = float(V10_2.mean())

    # Matrices de covarianza de los placement-values
    S10 = np.cov(np.vstack([V10_1, V10_2])) / m   # 2×2
    S01 = np.cov(np.vstack([V01_1, V01_2])) / n   # 2×2
    S   = S10 + S01

    # Var(AUC1 - AUC2) = S[0,0] + S[1,1] - 2·S[0,1]
    var_diff = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var_diff <= 1e-12:
        return round(auc1 - auc2, 4), 0.0, 1.0

    z   = (auc1 - auc2) / np.sqrt(var_diff)
    p   = 2 * (1 - stats.norm.cdf(abs(z)))

    return round(auc1 - auc2, 4), round(float(z), 4), round(float(p), 4)


# ─────────────────────────────────────────────────────────────
# Bootstrap IC para diferencia de AUPRC
# ─────────────────────────────────────────────────────────────

def bootstrap_auprc_diff(y_true, prob1, prob2, n_boot=2000, seed=42):
    """
    IC 95% de la diferencia AUPRC(prob1) - AUPRC(prob2) por bootstrap.
    Retorna (media_diff, ci_lower, ci_upper, p_approx_two_sided).
    p_approx: proporción de bootstraps donde la diferencia cruza 0.
    """
    rng = np.random.default_rng(seed)
    n   = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt  = y_true[idx]
        if yt.sum() == 0:
            continue
        d = (average_precision_score(yt, prob1[idx])
             - average_precision_score(yt, prob2[idx]))
        diffs.append(d)
    diffs = np.array(diffs)
    ci_lo  = float(np.percentile(diffs, 2.5))
    ci_hi  = float(np.percentile(diffs, 97.5))
    # p aproximado: 2 × min(Pr(diff≤0), Pr(diff≥0))
    p_approx = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    return (round(float(diffs.mean()), 4),
            round(ci_lo, 4), round(ci_hi, 4),
            round(p_approx, 4))


# ─────────────────────────────────────────────────────────────
# Métricas
# ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_prob, ext_youden=None, ext_spec80=None):
    """
    ext_youden / ext_spec80 (corrección 2026-09-15): umbrales elegidos en
    validación.  Cuando se entregan no se re-optimizan sobre y_prob, para no
    reportar el punto operativo en el mismo conjunto donde se eligió.
    """
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    j_scores   = tpr - fpr
    youden_thr = float(thr[np.argmax(j_scores)]) if ext_youden is None else float(ext_youden)
    y_pred_you = (y_prob >= youden_thr).astype(int)

    spec  = 1 - fpr
    idx80 = np.where(spec >= 0.80)[0]
    if ext_spec80 is None:
        sens80     = float(tpr[idx80[np.argmax(tpr[idx80])]]) if len(idx80) else 0.0
        thr_spec80 = float(thr[idx80[np.argmax(tpr[idx80])]]) if len(idx80) else 0.0
    else:
        thr_spec80 = float(ext_spec80)
        y_pred_s80 = (y_prob >= thr_spec80).astype(int)
        sens80     = float(((y_pred_s80 == 1) & (y_true == 1)).sum() / max(y_true.sum(), 1))

    prevalencia = float(y_true.mean())
    auprc       = float(average_precision_score(y_true, y_prob))

    return {
        "auroc":          round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc":          round(auprc, 4),
        "prevalencia":    round(prevalencia, 4),
        "auprc_lift":     round(auprc / prevalencia, 2) if prevalencia else 0.0,
        "f1_at_youden":   round(float(f1_score(y_true, y_pred_you, zero_division=0)), 4),
        "youden_thr":     round(youden_thr, 4),
        "thr_spec80":     round(thr_spec80, 4),
        "sens_at_spec80": round(sens80, 4),
        "n_pos":          int(y_true.sum()),
        "n_total":        int(len(y_true)),
    }


def cv_eval(model, X, y, groups, n_splits=5):
    """GroupKFold CV sobre train; retorna mean ± std por métrica."""
    gkf = GroupKFold(n_splits=n_splits)
    fold_ms = []
    tamanos = []
    for tr, va in gkf.split(X, y, groups):
        model.fit(X[tr], y[tr])
        if y[va].sum() == 0:
            continue
        fold_ms.append(compute_metrics(y[va], model.predict_proba(X[va])[:, 1]))
        tamanos.append((len(tr), len(va)))
    keys = ["auroc", "auprc", "f1_at_youden", "sens_at_spec80"]
    out  = {}
    for k in keys:
        vals = [m[k] for m in fold_ms]
        out[f"cv_{k}_mean"] = round(float(np.mean(vals)), 4)
        out[f"cv_{k}_std"]  = round(float(np.std(vals)),  4)
    # Puntajes por fold: permiten una prueba PAREADA entre configuraciones.
    # Con 125 positivos en test el contraste no tiene potencia; la CV usa los
    # 1.033 positivos de entrenamiento repartidos en 5 folds y los folds son
    # los mismos para todas las configuraciones (GroupKFold es determinista),
    # así que la comparación fold a fold es legítima.
    out["cv_auprc_folds"] = [round(float(m["auprc"]), 4) for m in fold_ms]
    out["cv_auroc_folds"] = [round(float(m["auroc"]), 4) for m in fold_ms]
    out["cv_n_train"] = [t for t, _ in tamanos]
    out["cv_n_val"] = [v for _, v in tamanos]
    return out


# ─────────────────────────────────────────────────────────────
# Modelos
# ─────────────────────────────────────────────────────────────

def make_xgb(y_train):
    """El XGBoost único del pipeline (src/modelos.py): scale_pos_weight exacto, n_jobs fijo."""
    return _modelos.make_xgb(y_train)


def make_lr():
    """La regresión logística única del pipeline (src/modelos.py)."""
    return _modelos.make_lr()


# ─────────────────────────────────────────────────────────────
# Entrenamiento + evaluación de un ablation model
# ─────────────────────────────────────────────────────────────

def train_and_eval(name, algo_name, model,
                   X_tr, y_tr, g_tr,
                   X_val, y_val,
                   X_test, y_test):
    """
    GroupKFold CV en train → fit final → val y test.
    Retorna dict con métricas y la probabilidad predicha en test.
    """
    log.info(f"\n  {name} / {algo_name}  ({X_tr.shape[1]} features)  "
             f"train={len(y_tr):,}  pos={int(y_tr.sum())}")

    # CV
    log.info(f"    CV GroupKFold(5)...")
    cv = cv_eval(model, X_tr, y_tr, g_tr)
    log.info(f"    CV  AUROC={cv['cv_auroc_mean']:.4f}±{cv['cv_auroc_std']:.3f}"
             f"  AUPRC={cv['cv_auprc_mean']:.4f}±{cv['cv_auprc_std']:.3f}")

    # Fit final
    model.fit(X_tr, y_tr)

    val_prob  = model.predict_proba(X_val)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]

    val_m  = compute_metrics(y_val,  val_prob)
    # El punto operativo se hereda de validación: no se re-optimiza en test.
    test_m = compute_metrics(y_test, test_prob,
                             ext_youden=val_m["youden_thr"],
                             ext_spec80=val_m["thr_spec80"])

    log.info(f"    Val   AUROC={val_m['auroc']:.4f}  AUPRC={val_m['auprc']:.4f}")
    log.info(f"    Test  AUROC={test_m['auroc']:.4f}  AUPRC={test_m['auprc']:.4f}"
             f"  F1@Y={test_m['f1_at_youden']:.4f}"
             f"  Sens@Sp80={test_m['sens_at_spec80']:.4f}")

    return {
        "name":     name,
        "algo":     algo_name,
        "n_feats":  int(X_tr.shape[1]),
        "cv":       cv,
        "val":      val_m,
        "test":     test_m,
    }, test_prob


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run():
    # ── Cargar datos ──────────────────────────────────────────
    log.info("Cargando splits y artefactos...")
    train = pd.read_parquet(SPLITS_DIR / "train.parquet")
    val   = pd.read_parquet(SPLITS_DIR / "val.parquet")
    test  = pd.read_parquet(SPLITS_DIR / "test.parquet")

    with open(SPLITS_DIR / "preprocessing.pkl", "rb") as f:
        arts = pickle.load(f)

    feature_cols   = arts["feature_cols"]
    braden_cols    = arts["braden_cols"]
    acute_comorbs  = arts["acute_comorbs"]

    # Grupos de features para cada ablación
    no_braden_cols = [c for c in feature_cols if c not in braden_cols]
    no_acute_cols  = [c for c in feature_cols if c not in acute_comorbs]
    charlson_bin   = [c for c in CHARLSON_BINARIAS if c in feature_cols]

    feature_sets = {
        "M1_Braden":   braden_cols,
        "M2_noBraden": no_braden_cols,
        "M3_Completo": feature_cols,
        "M4_noAcute":  no_acute_cols,
    }
    # v2.1: M5 sin el índice, M6 sin las binarias de Charlson, M7 sin ningún
    # diagnóstico CIE-10 y M8 sin los cinco diagnósticos de alta.
    if "charlson_score" in feature_cols:
        feature_sets["M5_sinCharlson"] = [c for c in feature_cols if c != "charlson_score"]
    feature_sets["M6_sinBinarias"] = [c for c in feature_cols if c not in charlson_bin]
    feature_sets["M7_sinComorb"] = [c for c in feature_cols
                                    if c not in charlson_bin + DX_ALTA + ["charlson_score"]]
    feature_sets["M8_sinDxAlta"] = [c for c in feature_cols if c not in DX_ALTA]
    log.info("Grupos de features:")
    for k, v in feature_sets.items():
        log.info(f"  {k}: {len(v)} features")

    # Matrices numpy
    def get_xy(df, cols):
        return (df[cols].values.astype(np.float32),
                df["target_sacro"].values.astype(int),
                df["subject_id"].values)

    y_train = train["target_sacro"].values.astype(int)
    y_val   = val["target_sacro"].values.astype(int)
    y_test  = test["target_sacro"].values.astype(int)
    g_train = train["subject_id"].values

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    spw   = _modelos.peso_clase(y_train)
    log.info(f"\n  scale_pos_weight = {spw:.4f}  (n_neg={n_neg}, n_pos={n_pos})  n_jobs = {_modelos.N_JOBS}")

    # ── Entrenar todos los modelos ────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  ABLACIONES — XGBoost + LR")
    log.info("=" * 60)

    all_results  = {}
    test_probas  = {}   # mname -> y_prob (para DeLong + bootstrap)
    m3_xgb_model = None

    for mname, fcols in feature_sets.items():
        X_tr, _, _  = get_xy(train, fcols)
        X_va, _, _  = get_xy(val,   fcols)
        X_te, _, _  = get_xy(test,  fcols)

        for algo_name, model in [("XGB", make_xgb(y_train) if HAS_XGB else None),
                                  ("LR",  make_lr())]:
            if model is None:
                log.warning(f"  {mname}/{algo_name}: XGBoost no instalado, skip.")
                continue

            result, t_prob = train_and_eval(
                mname, algo_name, model,
                X_tr, y_train, g_train,
                X_va, y_val,
                X_te, y_test,
            )
            key = f"{mname}_{algo_name}"
            all_results[key] = result
            test_probas[key] = t_prob

            # Guardar modelo M3 XGB para SHAP
            if mname == "M3_Completo" and algo_name == "XGB":
                m3_xgb_model = model
                m3_path = MODELS_DIR / "xgb_m3.pkl"
                with open(m3_path, "wb") as f:
                    pickle.dump({"model": model, "feature_cols": fcols}, f)
                log.info(f"    -> Guardado: {m3_path.name}")

    # ── Pruebas estadísticas en test ──────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  PRUEBAS ESTADÍSTICAS (test set, XGBoost)")
    log.info("=" * 60)

    stat_tests = {}
    pairs = [
        ("M3_Completo_XGB", "M1_Braden_XGB",   "M3 vs M1 (completo vs Braden-solo)"),
        ("M2_noBraden_XGB", "M1_Braden_XGB",   "M2 vs M1 (sin-Braden vs Braden-solo)"),
        ("M3_Completo_XGB", "M4_noAcute_XGB",  "M3 vs M4 (completo vs sin-comorbs-agudas)"),
        ("M3_Completo_XGB", "M5_sinCharlson_XGB", "M3 vs M5 (completo vs sin índice de Charlson)"),
        ("M3_Completo_XGB", "M6_sinBinarias_XGB", "M3 vs M6 (completo vs sin binarias de Charlson)"),
        ("M3_Completo_XGB", "M7_sinComorb_XGB",   "M3 vs M7 (completo vs sin diagnósticos CIE-10)"),
        ("M3_Completo_XGB", "M8_sinDxAlta_XGB",   "M3 vs M8 (completo vs sin diagnósticos de alta)"),
        ("M3_Completo_XGB", "M3_Completo_LR",     "XGBoost vs regresión logística (M3)"),
    ]

    for key1, key2, label in pairs:
        if key1 not in test_probas or key2 not in test_probas:
            log.warning(f"  Skip {label}: falta alguno de los dos modelos.")
            continue

        p1, p2 = test_probas[key1], test_probas[key2]

        # DeLong AUROC
        d_auc, z, p_delong = delong_test(y_test, p1, p2)

        # Bootstrap AUPRC diff
        mean_d, ci_lo, ci_hi, p_boot = bootstrap_auprc_diff(
            y_test, p1, p2, n_boot=2000, seed=SEED
        )
        ic_excluye_cero = not (ci_lo <= 0 <= ci_hi)

        log.info(f"\n  {label}")
        log.info(f"    AUROC diff = {d_auc:+.4f}  z={z:.3f}  p-DeLong={p_delong:.4f}")
        log.info(f"    AUPRC diff = {mean_d:+.4f}  IC95%=[{ci_lo:.4f}, {ci_hi:.4f}]"
                 f"  p-boot={p_boot:.4f}  IC excluye 0: {ic_excluye_cero}")

        auprc1 = all_results[key1]["test"]["auprc"]
        auprc2 = all_results[key2]["test"]["auprc"]
        log.info(f"    AUPRC absolutos: {key1}={auprc1:.4f}  {key2}={auprc2:.4f}")

        stat_tests[f"{key1}_vs_{key2}"] = {
            "label":            label,
            "delong_delta_auc": d_auc,
            "delong_z":         z,
            "delong_p":         p_delong,
            "boot_delta_auprc": mean_d,
            "boot_ci_lower":    ci_lo,
            "boot_ci_upper":    ci_hi,
            "boot_p":           p_boot,
            "ic_excluye_cero":  ic_excluye_cero,
        }

    # ── Contraste PAREADO por fold en validación cruzada ──────
    # El conjunto de prueba tiene pocos positivos y el contraste ahí carece de
    # potencia.  La CV usa los positivos de entrenamiento repartidos en 5 folds
    # que son idénticos entre configuraciones (GroupKFold es determinista con
    # los mismos grupos), de modo que las diferencias pueden compararse fold a
    # fold.  Se usa t pareado: con solo 5 pares, el Wilcoxon tiene un p mínimo
    # de 0,0625 y nunca podría alcanzar 0,05.
    log.info("\n" + "=" * 60)
    log.info("  CONTRASTE PAREADO POR FOLD (validación cruzada, AUPRC)")
    log.info("=" * 60)

    cv_tests = {}
    for key1, key2, label in pairs:
        f1 = all_results.get(key1, {}).get("cv", {}).get("cv_auprc_folds")
        f2 = all_results.get(key2, {}).get("cv", {}).get("cv_auprc_folds")
        if not f1 or not f2 or len(f1) != len(f2):
            continue
        d = np.array(f1, dtype=float) - np.array(f2, dtype=float)
        t_stat, p_val = stats.ttest_rel(f1, f2)
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        if se > 0:
            lo, hi = stats.t.interval(0.95, len(d) - 1, loc=float(d.mean()), scale=se)
        else:
            lo = hi = float(d.mean())
        log.info(f"\n  {label}")
        log.info(f"    AUPRC por fold {key1}: {f1}")
        log.info(f"    AUPRC por fold {key2}: {f2}")
        log.info(f"    Diferencia media = {d.mean():+.4f}  IC95%=[{lo:.4f}, {hi:.4f}]"
                 f"  t={t_stat:.3f}  p={p_val:.4f}")
        n_tr = all_results[key1]["cv"].get("cv_n_train")
        n_va = all_results[key1]["cv"].get("cv_n_val")
        cor = corrected_paired_ttest(f1, f2, n_tr, n_va) if n_tr else None
        cv_tests[f"{key1}_vs_{key2}"] = {
            "label":          label,
            "folds_1":        f1,
            "folds_2":        f2,
            "delta_media":    round(float(d.mean()), 4),
            "ci_lower":       round(float(lo), 4),
            "ci_upper":       round(float(hi), 4),
            "t_stat":         round(float(t_stat), 4),
            "p_valor":        round(float(p_val), 4),
            "ic_excluye_cero": not (lo <= 0 <= hi),
            # Corrección de Nadeau y Bengio (src/stats/corrected_ttest.py)
            "t_corregido":    round(cor["t_corregido"], 4) if cor else None,
            "p_corregido":    round(cor["p_corregido"], 4) if cor else None,
            "ic95_corregido": [round(cor["ic95_cor_inf"], 4), round(cor["ic95_cor_sup"], 4)] if cor else None,
        }

    # ── Guardar resultados ────────────────────────────────────
    output = {
        "feature_groups": {k: len(v) for k, v in feature_sets.items()},
        "results":       all_results,
        "statistical_tests": stat_tests,
        "cv_paired_tests":   cv_tests,
    }
    json_path = RESULTS_DIR / "ablation_braden.json"
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    log.info(f"\nGuardado: {json_path}")

    # Tabla resumen CSV
    rows = []
    for key, res in all_results.items():
        t = res["test"]
        cv = res["cv"]
        rows.append({
            "Modelo":           res["name"],
            "Algoritmo":        res["algo"],
            "N_features":       res["n_feats"],
            "CV_AUROC":         f"{cv['cv_auroc_mean']:.4f}±{cv['cv_auroc_std']:.3f}",
            "CV_AUPRC":         f"{cv['cv_auprc_mean']:.4f}±{cv['cv_auprc_std']:.3f}",
            "Test_AUROC":       t["auroc"],
            "Test_AUPRC":       t["auprc"],
            "Test_F1@Youden":   t["f1_at_youden"],
            "Test_Sens@Spec80": t["sens_at_spec80"],
        })
    df_table = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / "ablation_table.csv"
    df_table.to_csv(csv_path, index=False)
    log.info(f"Guardado: {csv_path}")
    log.info("\n" + df_table.to_string(index=False))

    # Interpretación de hipótesis
    log.info("\n" + "=" * 60)
    log.info("  INTERPRETACION DE HIPOTESIS")
    log.info("=" * 60)
    if "M3_Completo_XGB_vs_M1_Braden_XGB" in stat_tests:
        st = stat_tests["M3_Completo_XGB_vs_M1_Braden_XGB"]
        if st["ic_excluye_cero"] and st["delong_p"] < 0.05:
            log.info("  HIPOTESIS SOSTENIDA: M3 supera a M1-Braden con significacion "
                     "estadistica (IC no cruza 0, p-DeLong < 0.05).")
        elif st["ic_excluye_cero"]:
            log.info("  HIPOTESIS PARCIAL: IC para AUPRC excluye 0 pero DeLong p>0.05.")
        else:
            log.info("  HIPOTESIS NO SOSTENIDA: IC cruza 0 y/o DeLong p>=0.05.")


if __name__ == "__main__":
    run()
