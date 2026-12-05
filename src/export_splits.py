"""
export_splits.py — Split, imputación y escalado del dataset ml_features.

PASO 3 del pipeline:
  a) GroupShuffleSplit por subject_id: 70% train / 15% val / 15% test.
     Verificación: cero subject_id compartidos entre splits.
  b) Imputación: mediana para numéricas, moda para categóricas.
     FIT SOLO en train; transform a val y test.
  c) Escalado: StandardScaler fit solo en train.
  d) Guarda en data/splits/: train.parquet, val.parquet, test.parquet,
     splits_summary.csv, feature_list.json.

Ejecutar:
    python src/export_splits.py
"""

import json
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging
import charlson
from feature_engineering import CHRONIC_COMORBS, ACUTE_COMORBS

warnings.filterwarnings("ignore")
log = setup_logging()
cfg = get_config()

DB_PATH    = ROOT / cfg["paths"]["db"]
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
SPLITS_DIR.mkdir(parents=True, exist_ok=True)

# PASO 1 (2026-06-11): features rescatadas — ya no se podan.
# - temp_c: recuperada añadiendo itemid 223761 (°F) con conversión F→C en SQL.
# - albumin, crp, lactate_std/slope: excluidas explícitamente de la regla >50%
#   porque son biomarcadores clínicamente esenciales para LPP; su ausencia
#   es en sí misma informativa y se captura con el _flag_missing correspondiente.
PRUNED_FEATURES: list = []  # ninguna feature actualmente podada

# Información que no existe a las 48 h de UCI (decisión D7; results/registro_decisiones.md)
ESTANCIA_TOTAL = ["los_hosp_hours", "los_icu_hours"]
DX_ALTA = ["sepsis", "malnutrition", "anemia", "incontinence", "coagulopathy"]

# Columnas que no son features de modelado
NON_FEATURE_COLS = [
    "subject_id", "hadm_id", "stay_id",
    "age_group",          # representada por age_joven/age_viejo/age_longevo
    "admission_type",     # cardinality alta; se incluye como one-hot en este script
    "hospital_expire_flag",
    "zona_anatomica",     # multiclase, se conserva pero no es feature del modelo
    "target_sacro",       # label
]


def load_dataset(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Carga ml_features desde DuckDB, en un orden fijo.

    Sin ORDER BY, el orden de las filas depende de cómo DuckDB guardó la tabla, y
    cambia al reconstruirla.  Ese orden importa: XGBoost submuestrea filas por
    posición.  Ordenar por hadm_id hace que las particiones, y por lo tanto los
    modelos, no dependan del almacenamiento (corregido en v2.1).
    """
    df = con.execute("SELECT * FROM ml_features ORDER BY hadm_id").df()
    log.info(f"  ml_features cargada: {df.shape[0]:,} filas x {df.shape[1]} columnas")
    return df


def select_features(df: pd.DataFrame) -> tuple:
    """
    Selecciona las columnas de features para modelado.
    Retorna (df_X, feature_names, df_meta).
    """
    # One-hot encode admission_type
    at_dummies = pd.get_dummies(df["admission_type"], prefix="adm_type",
                                drop_first=False, dtype=int)
    df = pd.concat([df, at_dummies], axis=1)

    # Índice de Charlson elegido por el autor (decisión D4; src/charlson.py).
    # Se recalcula desde las binarias crudas, antes de imputar y escalar.
    eleccion = cfg["entrenamiento"].get("indice_charlson", "actual")
    if eleccion not in charlson.OPCIONES:
        raise ValueError(f"indice_charlson desconocido: {eleccion}")
    excluir_indice = []
    if eleccion in ("charlson_1987", "quan_2011"):
        df["charlson_score"] = charlson.indice(df, eleccion)
    elif eleccion == "ninguno":
        excluir_indice = ["charlson_score"]
    log.info(f"  Índice de Charlson: {eleccion}")

    # Conjunto de variables (decisión D7).  "estricto" deja solo lo que se conoce a
    # las 48 h de UCI: quita la duración total de la estancia y los cinco
    # diagnósticos que se codifican al alta.
    conjunto = cfg["entrenamiento"].get("conjunto_variables", "completo")
    excluir_conjunto = {"completo": [], "sin_dx_alta": DX_ALTA,
                        "estricto": ESTANCIA_TOTAL + DX_ALTA}.get(conjunto)
    if excluir_conjunto is None:
        raise ValueError(f"conjunto_variables desconocido: {conjunto}")
    log.info(f"  Conjunto de variables: {conjunto}")

    # Columnas excluidas = no-features + podadas + admission_type original
    exclude = set(NON_FEATURE_COLS + PRUNED_FEATURES + excluir_indice + excluir_conjunto)
    feature_cols = [c for c in df.columns
                    if c not in exclude and c not in ["admission_type"]]

    df_X = df[feature_cols].copy()
    df_meta = df[["subject_id", "hadm_id", "zona_anatomica",
                  "target_sacro", "hospital_expire_flag"]].copy()

    log.info(f"  Features seleccionadas: {len(feature_cols)}")
    log.info(f"  Podadas por >50% missing: {len(PRUNED_FEATURES)}")
    return df_X, feature_cols, df_meta


def make_splits_from_assignment(df: pd.DataFrame) -> tuple:
    """
    Reaplica la partición guardada en data/splits/split_assignment.csv.

    REGLA CRÍTICA: nunca se vuelve a ejecutar GroupShuffleSplit.
    El mapeo hadm_id → split fue fijado en la sesión anterior y debe
    mantenerse para preservar comparabilidad con los resultados baseline.
    """
    # Siempre la misma asignación, para cualquier versión de resultados (configs/config.yaml)
    assign_path = ROOT / cfg["paths"]["split_assignment"]
    if not assign_path.exists():
        raise FileNotFoundError(
            f"split_assignment.csv no encontrado en {assign_path}. "
            "Ejecútalo desde los parquets existentes antes de reconstruir features."
        )

    assign = pd.read_csv(assign_path, usecols=["hadm_id", "split"])
    split_map = assign.set_index("hadm_id")["split"]

    df_splits = df["hadm_id"].map(split_map)
    unmapped = df_splits.isna().sum()
    if unmapped > 0:
        log.warning(f"  {unmapped} hadm_ids sin asignación → se asignan a 'train'")
        df_splits = df_splits.fillna("train")

    train_idx = np.where(df_splits == "train")[0]
    val_idx   = np.where(df_splits == "val")[0]
    test_idx  = np.where(df_splits == "test")[0]

    log.info(f"  Split reaplied desde CSV: "
             f"train={len(train_idx):,}  val={len(val_idx):,}  test={len(test_idx):,}")
    return train_idx, val_idx, test_idx


def impute_and_scale(X_train, X_val, X_test,
                     feature_cols: list, df_X_all: pd.DataFrame):
    """
    Imputación: mediana numérica / moda categórica, fit SOLO en train.
    Escalado: StandardScaler fit solo en train.
    """
    X_train = X_train.copy()
    X_val   = X_val.copy()
    X_test  = X_test.copy()

    # Columnas numéricas y binarias/flag
    binary_cols  = [c for c in feature_cols if c.startswith(("is_", "age_joven",
                    "age_viejo", "age_longevo", "adm_type_"))
                    or c.endswith("_flag_missing")
                    or c in ("myocardial_infarction",
                             "heart_failure", "peripheral_vascular", "cerebrovascular",
                             "dementia", "copd", "connective_tissue", "peptic_ulcer",
                             "liver_mild", "diabetes_uncomplicated", "diabetes_complicated",
                             "hemiplegia", "renal_disease", "malignancy", "liver_severe",
                             "metastatic_cancer", "aids_hiv", "malnutrition", "anemia",
                             "sepsis", "incontinence", "coagulopathy",
                             "hospital_expire_flag")]
    numeric_cols = [c for c in feature_cols if c not in binary_cols]

    # Imputación mediana para numéricas (fit en train)
    medians = X_train[numeric_cols].median()
    X_train[numeric_cols] = X_train[numeric_cols].fillna(medians)
    X_val[numeric_cols]   = X_val[numeric_cols].fillna(medians)
    X_test[numeric_cols]  = X_test[numeric_cols].fillna(medians)

    # Imputación con 0 para binarias (0 = ausente/no)
    X_train[binary_cols]  = X_train[binary_cols].fillna(0)
    X_val[binary_cols]    = X_val[binary_cols].fillna(0)
    X_test[binary_cols]   = X_test[binary_cols].fillna(0)

    # Log % imputado por columna (top 20)
    null_frac = df_X_all[feature_cols].isna().mean()
    top_imputed = null_frac[null_frac > 0.01].sort_values(ascending=False)
    if len(top_imputed):
        log.info("  % imputado por columna (> 1% missing, referencia sobre todo el dataset):")
        for c, pct in top_imputed.items():
            log.info(f"    {c:50s}: {pct*100:.1f}%")

    # StandardScaler SOLO en numéricas, fit en train
    scaler = StandardScaler()
    X_train[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_val[numeric_cols]   = scaler.transform(X_val[numeric_cols])
    X_test[numeric_cols]  = scaler.transform(X_test[numeric_cols])

    return X_train, X_val, X_test, scaler, medians, binary_cols, numeric_cols


def verify_integrity(train_idx, val_idx, test_idx, subjects):
    """PASO 7a: verifica cero subject_id compartidos entre splits."""
    s_train = set(subjects[train_idx])
    s_val   = set(subjects[val_idx])
    s_test  = set(subjects[test_idx])

    overlap_tv = s_train & s_val
    overlap_tt = s_train & s_test
    overlap_vt = s_val   & s_test

    assert len(overlap_tv) == 0, f"LEAKAGE: {len(overlap_tv)} sujetos en train y val"
    assert len(overlap_tt) == 0, f"LEAKAGE: {len(overlap_tt)} sujetos en train y test"
    assert len(overlap_vt) == 0, f"LEAKAGE: {len(overlap_vt)} sujetos en val y test"
    log.info("  [OK] Cero subject_id compartidos entre splits.")


def build_summary(splits: dict, meta: pd.DataFrame) -> pd.DataFrame:
    """Tabla resumen con N total y N sacro por split."""
    rows = []
    for name, idx in splits.items():
        sub = meta.iloc[idx]
        n_total = len(sub)
        n_sacro = sub["target_sacro"].sum()
        rows.append({
            "split":     name,
            "n_total":   n_total,
            "n_sacro":   int(n_sacro),
            "pct_sacro": round(100 * n_sacro / n_total, 2),
            "n_subjects": sub["subject_id"].nunique(),
        })
    return pd.DataFrame(rows)


def run():
    log.info(f"BD: {DB_PATH}")
    con = duckdb.connect(str(DB_PATH), read_only=True)   # solo lee: permite corridas en paralelo
    df = load_dataset(con)
    con.close()

    # 1. Seleccionar features
    df_X, feature_cols, df_meta = select_features(df)

    # 2. Reaplica la partición fija desde split_assignment.csv
    log.info("\n  Reaplcando partición desde split_assignment.csv...")
    train_idx, val_idx, test_idx = make_splits_from_assignment(df)

    subjects = df["subject_id"].values
    verify_integrity(train_idx, val_idx, test_idx, subjects)

    X_train = df_X.iloc[train_idx]
    X_val   = df_X.iloc[val_idx]
    X_test  = df_X.iloc[test_idx]

    # 3. Imputación y escalado
    log.info("\n  Imputando y escalando...")
    X_train_s, X_val_s, X_test_s, scaler, medians, binary_cols, numeric_cols = \
        impute_and_scale(X_train, X_val, X_test, feature_cols, df_X)

    # 4. Reconstruir DataFrames completos con meta-columnas
    def build_output(X_scaled, idx):
        out = X_scaled.reset_index(drop=True)
        m   = df_meta.iloc[idx].reset_index(drop=True)
        return pd.concat([m, out], axis=1)

    train_out = build_output(X_train_s, train_idx)
    val_out   = build_output(X_val_s,   val_idx)
    test_out  = build_output(X_test_s,  test_idx)

    # 5. Guardar Parquet
    train_out.to_parquet(SPLITS_DIR / "train.parquet", index=False)
    val_out.to_parquet(  SPLITS_DIR / "val.parquet",   index=False)
    test_out.to_parquet( SPLITS_DIR / "test.parquet",  index=False)
    log.info(f"\n  Guardados en {SPLITS_DIR}/")
    log.info(f"    train.parquet: {len(train_out):,} filas")
    log.info(f"    val.parquet  : {len(val_out):,} filas")
    log.info(f"    test.parquet : {len(test_out):,} filas")

    # 6. Resumen de splits
    splits_summary = build_summary(
        {"train": train_idx, "val": val_idx, "test": test_idx}, df_meta
    )
    splits_summary.to_csv(SPLITS_DIR / "splits_summary.csv", index=False)
    log.info("\n  splits_summary.csv:")
    log.info("\n" + splits_summary.to_string(index=False))

    # 7. Verificar proporciones similares de sacro entre splits (PASO 7c)
    sacro_pcts = splits_summary.set_index("split")["pct_sacro"]
    max_diff = sacro_pcts.max() - sacro_pcts.min()
    if max_diff > 0.5:
        log.warning(f"  Proporcion de sacro difiere en {max_diff:.2f}% entre splits")
    else:
        log.info(f"  [OK] Proporcion de sacro consistente (diff max={max_diff:.2f}%)")

    # 8. Verificar features no constantes en train (PASO 7b)
    const_cols = [c for c in feature_cols
                  if X_train_s[c].nunique() <= 1]
    if const_cols:
        log.warning(f"  Features constantes en train (eliminar del modelo): {const_cols}")
    else:
        log.info("  [OK] Ninguna feature constante en train.")

    # 9. Guardar artefactos de preprocesamiento
    # chronic_comorbs / acute_comorbs: grupos para ablación (PASO 2/3).
    # Solo se guardan los que efectivamente están en feature_cols.
    braden_cols_in_model = [c for c in feature_cols if c.startswith("braden_")]
    chronic_in_model = [c for c in CHRONIC_COMORBS if c in feature_cols]
    acute_in_model   = [c for c in ACUTE_COMORBS   if c in feature_cols]
    log.info(f"  Grupo Braden en modelo:   {len(braden_cols_in_model)} cols")
    log.info(f"  Grupo cronicas en modelo: {len(chronic_in_model)} cols")
    log.info(f"  Grupo agudas en modelo:   {len(acute_in_model)} cols → {acute_in_model}")

    artifacts = {
        "scaler":           scaler,
        "medians":          medians.to_dict(),
        "feature_cols":     feature_cols,
        "binary_cols":      binary_cols,
        "numeric_cols":     numeric_cols,
        "pruned":           PRUNED_FEATURES,
        "const_cols":       const_cols,
        "braden_cols":      braden_cols_in_model,
        "chronic_comorbs":  chronic_in_model,
        "acute_comorbs":    acute_in_model,
    }
    with open(SPLITS_DIR / "preprocessing.pkl", "wb") as f:
        pickle.dump(artifacts, f)

    # feature list para notebook
    with open(SPLITS_DIR / "feature_list.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    log.info(f"\n  preprocessing.pkl y feature_list.json guardados.")
    log.info(f"  Total features en modelo: {len(feature_cols)}")


if __name__ == "__main__":
    run()
