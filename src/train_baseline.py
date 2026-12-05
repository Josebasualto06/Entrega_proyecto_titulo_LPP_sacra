"""
train_baseline.py — Modelos baseline para predicción topográfica de LPP sacra.

PASO 4-5 del pipeline:
  Target: target_sacro (1 = LPP zona sacra, 0 = sin LPP + otras zonas).
  NOTA METODOLÓGICA: la clase negativa es heterogénea (incluye casos sin LPP
  y casos con LPP en otras zonas anatómicas). Esto se reporta en la tesis.

  Modelos:
    1. Regresión Logística: class_weight='balanced'
    2. Random Forest: class_weight='balanced_subsample'
    3. XGBoost: scale_pos_weight = n_neg/n_pos

  CV: GroupKFold(5) por subject_id dentro de train.

  Métricas (nunca accuracy global):
    AUROC, AUPRC, F1@0.5, F1@Youden, Sens@Spec80

  Salidas:
    models/lr_baseline.pkl, rf_baseline.pkl, xgb_baseline.pkl
    results/metrics_baseline.json
    results/feature_importances.csv

PASO 7-8 integrados al final:
  - Verificaciones de integridad (split + features constantes)
  - Table 1 descriptiva (table1_cohorte.csv)

Ejecutar:
    python src/train_baseline.py
"""

import json
import pickle
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    f1_score, roc_curve, precision_recall_curve, confusion_matrix,
)
import scipy.stats as stats

# XGBoost es opcional; se activa si está instalado
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("xgboost no instalado, se omitirá. Instalar con: pip install xgboost")

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
from modelos import N_JOBS, make_lr, make_rf, make_xgb, peso_clase

log = setup_logging()
cfg = get_config()

SPLITS_DIR   = ROOT / cfg["paths"]["splits"]
MODELS_DIR   = ROOT / cfg["paths"]["models"]
RESULTS_DIR  = ROOT / cfg["paths"]["results"]
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# Métricas
# ─────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_prob, threshold: float = 0.5,
                    ext_youden: float = None, ext_spec80: float = None) -> dict:
    """
    Calcula el conjunto completo de métricas.
    Nunca se reporta accuracy global (inútil con clase minoritaria ~3%).

    ext_youden / ext_spec80 (corrección 2026-09-15):
        Umbrales seleccionados en OTRO conjunto (validación).  Cuando se
        entregan, el umbral NO se re-optimiza sobre y_prob: se aplica el umbral
        externo.  Optimizar el umbral en el mismo conjunto donde se reporta la
        métrica produce un sesgo optimista, porque el punto operativo se ajusta
        a la muestra de evaluación.  El protocolo correcto es: elegir en
        validación, aplicar en prueba.

    Además se reportan métricas de utilidad clínica en el punto operativo
    (VPP, número necesario a evaluar y carga de alertas), que son las que
    traducen el rendimiento a consecuencias en la unidad.
    """
    # Umbral fijo 0.5
    y_pred_05 = (y_prob >= threshold).astype(int)

    # Umbral Youden: maximiza J = sensitivity + specificity - 1
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j_scores = tpr - fpr
    if ext_youden is None:
        youden_thr = float(thresholds[np.argmax(j_scores)])
        youden_origen = "propio"
    else:
        youden_thr = float(ext_youden)
        youden_origen = "validacion"
    y_pred_you = (y_prob >= youden_thr).astype(int)

    # Sensitivity @ 80% Specificity
    spec = 1 - fpr
    if ext_spec80 is None:
        idx_spec80 = np.where(spec >= 0.80)[0]
        if len(idx_spec80) > 0:
            # el más restrictivo (threshold más alto) que aún mantiene spec >= 0.80
            idx_s = idx_spec80[np.argmax(tpr[idx_spec80])]
            sens_at_spec80 = float(tpr[idx_s])
            thr_spec80     = float(thresholds[idx_s]) if idx_s < len(thresholds) else 0.0
        else:
            sens_at_spec80 = 0.0
            thr_spec80     = 0.0
        spec_obs_at_spec80 = 0.80
    else:
        thr_spec80 = float(ext_spec80)
        y_pred_s80 = (y_prob >= thr_spec80).astype(int)
        tn8, fp8, fn8, tp8 = confusion_matrix(y_true, y_pred_s80, labels=[0, 1]).ravel()
        sens_at_spec80     = float(tp8 / (tp8 + fn8)) if (tp8 + fn8) else 0.0
        # Especificidad REALMENTE alcanzada en este conjunto con el umbral externo
        spec_obs_at_spec80 = float(tn8 / (tn8 + fp8)) if (tn8 + fp8) else 0.0

    # Utilidad clínica en el punto operativo (umbral de Youden)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_you, labels=[0, 1]).ravel()
    ppv        = float(tp / (tp + fp)) if (tp + fp) else 0.0
    alert_rate = float((tp + fp) / len(y_true))
    nne        = float(1.0 / ppv) if ppv else float("inf")

    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    prevalencia = float(y_true.mean())

    return {
        "auroc":          round(auroc, 4),
        "auprc":          round(auprc, 4),
        "prevalencia":    round(prevalencia, 4),
        # AUPRC normalizada: cuántas veces mejor que el azar. Es la única forma
        # de comparar AUPRC entre cohortes con distinta prevalencia.
        "auprc_lift":     round(auprc / prevalencia, 2) if prevalencia else 0.0,
        "f1_at_05":       round(f1_score(y_true, y_pred_05,  zero_division=0), 4),
        "f1_at_youden":   round(f1_score(y_true, y_pred_you, zero_division=0), 4),
        "youden_thr":     round(youden_thr, 4),
        "youden_origen":  youden_origen,
        "sens_at_spec80": round(sens_at_spec80, 4),
        "spec_obs_at_spec80": round(spec_obs_at_spec80, 4),
        "thr_spec80":     round(thr_spec80, 4),
        # Punto operativo (umbral de Youden)
        "sens_at_youden": round(float(tp / (tp + fn)) if (tp + fn) else 0.0, 4),
        "spec_at_youden": round(float(tn / (tn + fp)) if (tn + fp) else 0.0, 4),
        "ppv_at_youden":  round(ppv, 4),
        "nne_at_youden":  round(nne, 1),
        "alert_rate":     round(alert_rate, 4),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "n_pos":          int(y_true.sum()),
        "n_total":        int(len(y_true)),
    }


def cv_metrics(model, X: np.ndarray, y: np.ndarray,
               groups: np.ndarray, n_splits: int = 5) -> dict:
    """
    GroupKFold CV por subject_id dentro de train.
    Retorna media ± std de cada métrica.
    """
    gkf = GroupKFold(n_splits=n_splits)
    fold_metrics = []
    tamanos = []

    for fold, (tr, va) in enumerate(gkf.split(X, y, groups)):
        model.fit(X[tr], y[tr])
        proba = model.predict_proba(X[va])[:, 1]
        if y[va].sum() == 0:
            log.warning(f"  Fold {fold}: sin positivos en val, skip.")
            continue
        m = compute_metrics(y[va], proba)
        fold_metrics.append(m)
        tamanos.append((len(tr), len(va)))
        log.info(f"    Fold {fold+1}: AUROC={m['auroc']:.4f}  AUPRC={m['auprc']:.4f}")

    # Solo se promedian claves numéricas: compute_metrics también devuelve
    # conteos de la matriz de confusión y la procedencia del umbral (texto).
    excluir = ("n_pos", "n_total", "youden_thr", "thr_spec80", "youden_origen",
               "tp", "fp", "fn", "tn")
    keys = [k for k, v in fold_metrics[0].items()
            if k not in excluir and isinstance(v, (int, float))]
    summary = {}
    for k in keys:
        vals = [m[k] for m in fold_metrics]
        summary[f"cv_{k}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"cv_{k}_std"]  = round(float(np.std(vals)),  4)
    # Métricas y tamaños por fold (v2.1): permiten el t pareado corregido entre
    # los tres algoritmos.  Hasta v2 solo se guardaba el agregado.
    summary["cv_auprc_folds"] = [round(float(m["auprc"]), 4) for m in fold_metrics]
    summary["cv_auroc_folds"] = [round(float(m["auroc"]), 4) for m in fold_metrics]
    summary["cv_n_train"] = [t for t, _ in tamanos]
    summary["cv_n_val"] = [v for _, v in tamanos]
    return summary


# ─────────────────────────────────────────────────────────────
# Carga y preparación
# ─────────────────────────────────────────────────────────────

def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet(SPLITS_DIR / f"{name}.parquet")


def get_XY(df: pd.DataFrame, feature_cols: list):
    X = df[feature_cols].values.astype(np.float32)
    y = df["target_sacro"].values.astype(int)
    g = df["subject_id"].values
    return X, y, g


# ─────────────────────────────────────────────────────────────
# Modelos
# ─────────────────────────────────────────────────────────────

def _get_models_v2(n_neg: int, n_pos: int) -> list:
    """
    Retorna lista de (nombre, modelo) con parámetros anti-desbalance.
    scale_pos_weight para XGBoost: n_neg / n_pos ≈ 64 para sacro.
    """
    spw = round(n_neg / max(n_pos, 1), 1)
    log.info(f"  scale_pos_weight (XGBoost) = {spw:.1f}  ({n_neg}/{n_pos})")

    models = [
        ("LR", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            solver="saga",
            C=0.1,
            random_state=cfg["splits"]["random_seed"],
        )),
        ("RF", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=cfg["splits"]["random_seed"],
        )),
    ]
    if HAS_XGB:
        models.append(("XGB", XGBClassifier(
            objective="binary:logistic",
            scale_pos_weight=spw,
            max_depth=6,
            learning_rate=0.05,
            n_estimators=300,
            eval_metric="aucpr",
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=cfg["splits"]["random_seed"],
            verbosity=0,
            use_label_encoder=False,
        )))
    return models


def get_models(y_train) -> list:
    """
    Los tres modelos, construidos en src/modelos.py (v2.1): scale_pos_weight
    exacto, n_jobs fijo desde configs/config.yaml y la misma regresión logística
    que la ablación.  _get_models_v2 queda solo como registro de la versión anterior.
    """
    log.info(f"  scale_pos_weight (XGBoost) = {peso_clase(y_train):.4f}  |  n_jobs = {N_JOBS}")
    return [("LR", make_lr()), ("RF", make_rf()), ("XGB", make_xgb(y_train))]


# ─────────────────────────────────────────────────────────────
# PASO 8: Table 1 descriptiva
# ─────────────────────────────────────────────────────────────

def make_table1(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """
    Table 1 clínica comparando target_sacro=1 vs 0.
    Variables: edad, grupo etario, sexo, comorbilidades, Charlson, Braden, labs clave.
    """
    df = con.execute("""
        SELECT
            target_sacro,
            age_at_adm,
            CASE
                WHEN age_at_adm BETWEEN 60 AND 74 THEN 'joven 60-74'
                WHEN age_at_adm BETWEEN 75 AND 84 THEN 'viejo 75-84'
                ELSE 'longevo 85+'
            END AS age_group,
            is_female,
            heart_failure, diabetes_uncomplicated, diabetes_complicated,
            renal_disease, hemiplegia, cerebrovascular, malnutrition, anemia,
            sepsis, copd, dementia, malignancy, coagulopathy, incontinence,
            charlson_score,
            braden_total,
            albumin_last,
            hemoglobin_last,
            creatinine_last,
            lactate_last,
            los_hosp_hours,
            los_icu_hours
        FROM ml_features
    """).df()

    numeric_vars = {
        "Edad (años)": "age_at_adm",
        "Charlson CCI": "charlson_score",
        "Braden total": "braden_total",
        "LOS hospitalario (h)": "los_hosp_hours",
        "LOS UCI (h)": "los_icu_hours",
        "Albumina (g/dL)": "albumin_last",
        "Hemoglobina (g/dL)": "hemoglobin_last",
        "Creatinina (mg/dL)": "creatinine_last",
        "Lactato (mmol/L)": "lactate_last",
    }
    binary_vars = {
        "Sexo femenino (%)": "is_female",
        "Insuf. cardíaca (%)": "heart_failure",
        "Diabetes s/compl. (%)": "diabetes_uncomplicated",
        "Diabetes c/compl. (%)": "diabetes_complicated",
        "Insuf. renal (%)": "renal_disease",
        "Hemiplejia (%)": "hemiplegia",
        "Cerebrovasc. (%)": "cerebrovascular",
        "Desnutrición (%)": "malnutrition",
        "Anemia (%)": "anemia",
        "Sepsis (%)": "sepsis",
        "EPOC (%)": "copd",
        "Demencia (%)": "dementia",
        "Neoplasia (%)": "malignancy",
        "Coagulopatía (%)": "coagulopathy",
        "Incontinencia (%)": "incontinence",
    }
    age_groups = ["joven 60-74", "viejo 75-84", "longevo 85+"]

    rows = []
    grp0 = df[df.target_sacro == 0]
    grp1 = df[df.target_sacro == 1]
    n0, n1 = len(grp0), len(grp1)
    col0 = f"No sacro (n={n0:,})"
    col1 = f"Sacro (n={n1})"

    rows.append({"Variable": "N", col0: str(n0), col1: str(n1), "p-valor": ""})

    # Grupos de edad
    for ag in age_groups:
        c0 = (grp0["age_group"] == ag).sum()
        c1 = (grp1["age_group"] == ag).sum()
        rows.append({
            "Variable": f"  {ag} (%)",
            col0: f"{100*c0/n0:.1f}%",
            col1: f"{100*c1/n1:.1f}%",
            "p-valor": "",
        })

    # Numéricas: mediana (IQR) + Mann-Whitney U
    for label, col in numeric_vars.items():
        v0 = grp0[col].dropna()
        v1 = grp1[col].dropna()
        if len(v0) < 5 or len(v1) < 5:
            p = np.nan
        else:
            _, p = stats.mannwhitneyu(v0, v1, alternative="two-sided")
        def fmt(v):
            if len(v) == 0: return "N/A"
            return f"{v.median():.1f} [{v.quantile(0.25):.1f}–{v.quantile(0.75):.1f}]"
        rows.append({
            "Variable": label,
            col0: fmt(v0),
            col1: fmt(v1),
            "p-valor": f"{p:.3f}" if not np.isnan(p) else "",
        })

    # Binarias: % + Chi²
    for label, col in binary_vars.items():
        c0 = grp0[col].fillna(0).sum()
        c1 = grp1[col].fillna(0).sum()
        ct = np.array([[c0, n0 - c0], [c1, n1 - c1]])
        if ct.min() >= 5:
            _, p, _, _ = stats.chi2_contingency(ct)
        else:
            p = np.nan
        rows.append({
            "Variable": label,
            col0: f"{100*c0/n0:.1f}%",
            col1: f"{100*c1/n1:.1f}%",
            "p-valor": f"{p:.3f}" if not np.isnan(p) else "",
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def run():
    # Cargar splits
    log.info("Cargando splits...")
    train = load_split("train")
    val   = load_split("val")
    test  = load_split("test")

    with open(SPLITS_DIR / "preprocessing.pkl", "rb") as f:
        arts = pickle.load(f)
    feature_cols = arts["feature_cols"]

    X_train, y_train, g_train = get_XY(train, feature_cols)
    X_val,   y_val,   _       = get_XY(val,   feature_cols)
    X_test,  y_test,  _       = get_XY(test,  feature_cols)

    n_pos = int(y_train.sum())
    n_neg = int(len(y_train) - n_pos)
    log.info(f"  Train: {len(y_train):,} | pos={n_pos} ({100*n_pos/len(y_train):.2f}%)")
    log.info(f"  Val:   {len(y_val):,}   | pos={int(y_val.sum())}")
    log.info(f"  Test:  {len(y_test):,}  | pos={int(y_test.sum())}")

    # PASO 7b: features constantes en train
    const_cols = [feature_cols[i] for i in range(X_train.shape[1])
                  if len(np.unique(X_train[:, i])) <= 1]
    if const_cols:
        log.warning(f"  Features constantes: {const_cols}")
    else:
        log.info("  [OK] Ninguna feature constante en train.")

    models = get_models(y_train)
    all_metrics = {}
    importances = {}

    for name, model in models:
        log.info(f"\n{'='*60}")
        log.info(f"  Modelo: {name}")
        log.info(f"{'='*60}")

        # CV dentro de train
        log.info(f"  CV GroupKFold(5) en train:")
        cv_res = cv_metrics(model, X_train, y_train, g_train)

        # Fit final en todo train
        log.info(f"  Fit final en train completo...")
        model.fit(X_train, y_train)

        # Val
        val_proba = model.predict_proba(X_val)[:, 1]
        val_m = compute_metrics(y_val, val_proba)
        log.info(f"  Val  — AUROC={val_m['auroc']:.4f}  AUPRC={val_m['auprc']:.4f}"
                 f"  F1@0.5={val_m['f1_at_05']:.4f}"
                 f"  F1@Youden={val_m['f1_at_youden']:.4f}"
                 f"  Sens@Spec80={val_m['sens_at_spec80']:.4f}")

        # Test — los umbrales se HEREDAN de validación (no se re-optimizan aquí)
        test_proba = model.predict_proba(X_test)[:, 1]
        test_m = compute_metrics(y_test, test_proba,
                                 ext_youden=val_m["youden_thr"],
                                 ext_spec80=val_m["thr_spec80"])
        log.info(f"  Test — AUROC={test_m['auroc']:.4f}  AUPRC={test_m['auprc']:.4f}"
                 f"  (lift x{test_m['auprc_lift']})"
                 f"  F1@Youden={test_m['f1_at_youden']:.4f}"
                 f"  Sens@Spec80={test_m['sens_at_spec80']:.4f}")
        log.info(f"         punto operativo (umbral {test_m['youden_thr']} de validación): "
                 f"sens={test_m['sens_at_youden']:.3f}  esp={test_m['spec_at_youden']:.3f}  "
                 f"VPP={test_m['ppv_at_youden']:.3f}  NNE={test_m['nne_at_youden']}  "
                 f"alertados={test_m['alert_rate']*100:.1f}%")

        all_metrics[name] = {
            "cv":   cv_res,
            "val":  val_m,
            "test": test_m,
        }

        # Feature importances (RF y XGB)
        if hasattr(model, "feature_importances_"):
            imp = pd.DataFrame({
                "feature":    feature_cols,
                "importance": model.feature_importances_,
                "model":      name,
            }).sort_values("importance", ascending=False)
            importances[name] = imp
            log.info(f"  Top 10 features ({name}):")
            for _, r in imp.head(10).iterrows():
                log.info(f"    {r['feature']:50s} {r['importance']:.4f}")

        # Guardar modelo
        mpath = MODELS_DIR / f"{name.lower()}_baseline.pkl"
        with open(mpath, "wb") as f:
            pickle.dump({"model": model, "feature_cols": feature_cols}, f)
        log.info(f"  Guardado: {mpath.name}")

    # Guardar métricas
    metrics_path = RESULTS_DIR / "metrics_baseline.json"
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    log.info(f"\nMetricas guardadas: {metrics_path}")

    # Guardar feature importances
    if importances:
        imp_all = pd.concat(importances.values())
        imp_path = RESULTS_DIR / "feature_importances.csv"
        imp_all.to_csv(imp_path, index=False)
        log.info(f"Feature importances guardadas: {imp_path}")

    # PASO 7: Resumen de verificaciones
    log.info("\n" + "=" * 60)
    log.info("  VERIFICACIONES DE INTEGRIDAD (PASO 7)")
    log.info("=" * 60)
    train_subj = set(train["subject_id"])
    val_subj   = set(val["subject_id"])
    test_subj  = set(test["subject_id"])
    assert not (train_subj & val_subj),  "LEAKAGE train/val"
    assert not (train_subj & test_subj), "LEAKAGE train/test"
    assert not (val_subj   & test_subj), "LEAKAGE val/test"
    log.info("  [7a] OK: Cero subject_id compartidos entre splits.")
    log.info(f"  [7b] OK: {len(const_cols)} features constantes en train.")
    for split_name, df_s in [("train", train), ("val", val), ("test", test)]:
        pct = round(100 * df_s["target_sacro"].mean(), 2)
        log.info(f"  [7c] {split_name:5s}: sacro = {pct}%")
    log.info("  [7d] Imputador/escalador NO vieron test (fit en train export_splits.py).")

    # PASO 8: Table 1
    log.info("\n" + "=" * 60)
    log.info("  TABLE 1 DESCRIPTIVA (PASO 8)")
    log.info("=" * 60)
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)   # solo lee
    t1 = make_table1(con)
    con.close()
    t1_path = RESULTS_DIR / "table1_cohorte.csv"
    t1.to_csv(t1_path, index=False, encoding="utf-8-sig")
    log.info(f"  Table 1 guardada: {t1_path}")
    log.info("\n" + t1.to_string(index=False))

    # Resumen comparativo de modelos
    log.info("\n" + "=" * 60)
    log.info("  RESUMEN COMPARATIVO DE MODELOS (TEST SET)")
    log.info("=" * 60)
    rows = []
    for mname, m in all_metrics.items():
        t = m["test"]
        rows.append({
            "Modelo":         mname,
            "AUROC":          t["auroc"],
            "AUPRC":          t["auprc"],
            "F1@0.5":         t["f1_at_05"],
            "F1@Youden":      t["f1_at_youden"],
            "Sens@Spec80":    t["sens_at_spec80"],
        })
    comp_df = pd.DataFrame(rows)
    log.info("\n" + comp_df.to_string(index=False))
    comp_df.to_csv(RESULTS_DIR / "model_comparison_test.csv", index=False)


if __name__ == "__main__":
    run()
