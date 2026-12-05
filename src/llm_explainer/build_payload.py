"""
build_payload.py — Contrato de datos SHAP -> LLM (Fase 1, Proyecto de Título).

El LLM nunca recibe texto clínico libre: solo el JSON estructurado que arma este
módulo. Función pura: entra un hadm_id, sale un dict serializable.

Fuentes de datos (confirmadas en la auditoría de Fase 0, no supuestas):
  - results/shap_values_sacro.parquet : valores SHAP por hadm_id, calculados por
    src/shap_analysis.py sobre TreeSHAP sobre data/splits/test.parquet. Define
    QUÉ features importaron y en qué dirección para este caso puntual.
  - db/mimic4_lpp.duckdb, tabla ml_features : valores clínicos SIN escalar
    (charlson_score=6, no 1.34). data/splits/test.parquet tiene las columnas
    numéricas escaladas (StandardScaler fit en train) porque así se entrenaron
    los modelos — sirve para predict_proba, NO para mostrarle un valor "humano"
    al LLM.
  - models/{xgb_m3,xgb_baseline,lr,rf}_baseline.pkl : para risk_score. Nota:
    xgb_m3.pkl y xgb_baseline.pkl son el mismo booster entrenado (verificado
    byte a byte) — cualquiera de los dos sirve, se usa xgb_m3 por consistencia
    con el informe del Seminario.
  - results/metrics_baseline.json : umbral de Youden por modelo, para decidir
    "positivo"/"negativo" de forma clínicamente motivada en vez de 0.5 fijo
    (con 0.5, XGBoost solo detecta 26/125 positivos en test; con Youden, 111/125
    — ver results/confusion_matrices_test.csv).

Excepción conocida: 9 columnas one-hot `adm_type_*` (creadas en export_splits.py
vía pd.get_dummies, nunca persistidas en ml_features) no existen en la base de
datos. Para esas se usa el valor de data/splits/test.parquet directamente, que
es válido sin escalar porque export_splits.py NO les aplica StandardScaler
(están en binary_cols, no en numeric_cols).

Ejecutar como smoke test (Fase 1: "Testéala con 1-2 casos reales"):
    python -m src.llm_explainer.build_payload
"""

import argparse
import json
import pickle
import sys
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()

DB_PATH = ROOT / cfg["paths"]["db"]
SPLITS_DIR = ROOT / cfg["paths"]["splits"]
MODELS_DIR = ROOT / cfg["paths"]["models"]

# Calibrador de Platt por modelo (src/llm_explainer/calibrador.py), ajustado en validación
CALIBRADORES = {"xgb_m3": "platt_xgb.pkl", "xgb_baseline": "platt_xgb.pkl",
                "lr": "platt_lr.pkl", "lr_baseline": "platt_lr.pkl",
                "rf": "platt_rf.pkl", "rf_baseline": "platt_rf.pkl"}
RESULTS_DIR = ROOT / cfg["paths"]["results"]

MODEL_FILES = {
    "xgb_m3": "xgb_m3.pkl",
    "xgb_baseline": "xgb_baseline.pkl",
    "lr": "lr_baseline.pkl",
    "rf": "rf_baseline.pkl",
    # Alias explícitos de los 3 modelos base, para la comparación entre modelos
    "lr_baseline": "lr_baseline.pkl",
    "rf_baseline": "rf_baseline.pkl",
}

# Parquet de SHAP por modelo (generados por src/shap_analysis_multi.py).
# xgb_m3 conserva el archivo original del Seminario: se verificó que es idéntico
# al recalculado para xgb_baseline (dif. máx. 9.5e-07, ruido de float32), porque
# ambos .pkl contienen el mismo booster entrenado.
SHAP_FILES = {
    "xgb_m3": "shap_values_sacro.parquet",
    "xgb_baseline": "shap_values_sacro_xgb.parquet",
    "lr": "shap_values_sacro_lr.parquet",
    "lr_baseline": "shap_values_sacro_lr.parquet",
    "rf": "shap_values_sacro_rf.parquet",
    "rf_baseline": "shap_values_sacro_rf.parquet",
}

# metrics_baseline.json usa estas claves para LR/RF/XGB; xgb_m3 y xgb_baseline
# comparten el mismo booster, así que comparten el mismo umbral de Youden.
METRICS_KEY = {"xgb_m3": "XGB", "xgb_baseline": "XGB", "lr": "LR", "rf": "RF",
               "lr_baseline": "LR", "rf_baseline": "RF"}


# ─────────────────────────────────────────────────────────────
# Carga con cache — cada archivo se lee una sola vez por proceso
# ─────────────────────────────────────────────────────────────

@lru_cache(maxsize=6)
def _load_shap_df(model_name: str = "xgb_m3") -> pd.DataFrame:
    """SHAP del modelo indicado. Cacheado por modelo (hasta 6 en memoria)."""
    fname = SHAP_FILES.get(model_name)
    if fname is None:
        raise ValueError(f"Sin parquet SHAP para '{model_name}'. "
                          f"Disponibles: {sorted(SHAP_FILES)}")
    path = RESULTS_DIR / fname
    if not path.exists():
        raise FileNotFoundError(
            f"No existe {path.name}. Genéralo con: python -m src.shap_analysis_multi"
        )
    df = pd.read_parquet(path)
    return df.set_index(df["hadm_id"].astype(int))


@lru_cache(maxsize=1)
def _load_test_df() -> pd.DataFrame:
    df = pd.read_parquet(SPLITS_DIR / "test.parquet")
    return df.set_index(df["hadm_id"].astype(int))


@lru_cache(maxsize=1)
def _load_preprocessing() -> dict:
    with open(SPLITS_DIR / "preprocessing.pkl", "rb") as f:
        return pickle.load(f)


@lru_cache(maxsize=1)
def _load_thresholds() -> dict:
    path = RESULTS_DIR / "metrics_baseline.json"
    if not path.exists():
        log.warning(f"{path} no encontrado; se usará umbral 0.5 por defecto.")
        return {}
    with open(path) as f:
        metrics = json.load(f)
    out = {}
    for model_name, metrics_key in METRICS_KEY.items():
        thr = metrics.get(metrics_key, {}).get("test", {}).get("youden_thr")
        if thr is not None:
            out[model_name] = float(thr)
    return out


@lru_cache(maxsize=4)
def _load_model(model_name: str):
    if model_name not in MODEL_FILES:
        raise ValueError(f"model_name debe ser uno de {list(MODEL_FILES)}, recibido '{model_name}'")
    path = MODELS_DIR / MODEL_FILES[model_name]
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["model"], obj["feature_cols"]


@lru_cache(maxsize=1)
def _ml_features_columns() -> frozenset:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    cols = frozenset(c[0] for c in con.execute("DESCRIBE ml_features").fetchall())
    con.close()
    return cols


# ─────────────────────────────────────────────────────────────
# Pre-traducción de nombres técnicos a descripción clínica
# ─────────────────────────────────────────────────────────────
# Motivo (test real 2026-09-07, 5 casos x 3 corridas con gemma3:4b): el LLM
# interpretó mal la semántica de los sufijos. Ejemplos observados:
#   - hematocrit_std = 0.9192  -> lo describió como "hematocrito bajo (0.92)"
#     (leyó una desviación estándar como si fuera el valor absoluto; un
#     hematocrito de 0,92 % es incompatible con la vida).
#   - creatinine_std = 0.9955  -> "creatinina con tendencia descendente"
#     (inventó una tendencia temporal a partir de una desviación estándar).
#   - platelet_slope = +3.857  -> "tendencia descendente de plaquetas"
#     (invirtió el signo de una pendiente positiva).
# La corrección traslada el trabajo semántico al pipeline: el LLM ya no tiene
# que inferir qué significa un sufijo, se lo decimos en texto.

_BASE_CLINICA = {
    "hemoglobin": "hemoglobina", "hematocrit": "hematocrito",
    "creatinine": "creatinina", "platelet": "plaquetas",
    "lactate": "lactato", "albumin": "albumina", "glucose": "glucosa",
    "sodium": "sodio", "bun": "nitrogeno ureico (BUN)", "inr": "INR",
    "crp": "proteina C reactiva", "heart_rate": "frecuencia cardiaca",
    "sbp": "presion arterial sistolica", "dbp": "presion arterial diastolica",
    "spo2": "saturacion de oxigeno", "rr": "frecuencia respiratoria",
    "temp_c": "temperatura corporal",
    "gcs_eye": "respuesta ocular (Glasgow)",
    "gcs_verbal": "respuesta verbal (Glasgow)",
    "gcs_motor": "respuesta motora (Glasgow)",
    "braden_sensory": "percepcion sensorial (subescala Braden)",
    "braden_moisture": "humedad (subescala Braden)",
    "braden_activity": "actividad (subescala Braden)",
    "braden_mobility": "movilidad (subescala Braden)",
    "braden_nutrition": "nutricion (subescala Braden)",
    "braden_friction": "friccion/cizallamiento (subescala Braden)",
}

_SUFIJO_CLINICO = {
    "mean":   "promedio de {b} en las primeras 48h de UCI",
    "median": "mediana de {b} en las primeras 48h de UCI",
    "min":    "valor minimo de {b} en las primeras 48h de UCI",
    "max":    "valor maximo de {b} en las primeras 48h de UCI",
    "last":   "ultimo valor registrado de {b} dentro de las primeras 48h de UCI",
    "std":    "VARIABILIDAD (desviacion estandar) de {b} en 48h -- este numero NO es "
              "el valor de {b}, es cuanto fluctuo",
    "count":  "CANTIDAD de mediciones de {b} en 48h -- este numero NO es el valor de "
              "{b}, es cuantas veces se midio",
    "slope":  "TENDENCIA de {b} durante las primeras 48h de UCI -- el valor ya viene "
              "evaluado como etiqueta de texto, no como numero",
    "flag_missing": "indicador de que {b} no se midio en 48h (1 = sin mediciones)",
}

_ESPECIALES = {
    "charlson_score": "indice de comorbilidad de Charlson (carga de enfermedad cronica; "
                       "mayor = mas comorbilidad)",
    "braden_total": "puntaje total de la escala de Braden (rango 6-23; menor = mayor "
                     "riesgo funcional)",
    "braden_any_flag_missing": "indicador de que no se registro escala de Braden en 48h",
    "los_hosp_hours": "horas totales de estancia hospitalaria",
    "los_icu_hours": "horas totales de estancia en UCI",
    "age_at_adm": "edad al ingreso, en anios",
    "is_female": "sexo femenino (1 = si, 0 = no)",
    "age_joven": "grupo etario 60-74 anios (1 = si)",
    "age_viejo": "grupo etario 75-84 anios (1 = si)",
    "age_longevo": "grupo etario 85 o mas anios (1 = si)",
    "hospital_expire_flag": "fallecimiento durante la hospitalizacion (1 = si)",
}

# Comorbilidades CIE-10 binarias: mismo patrón de descripción
_COMORBILIDADES = {
    "sepsis": "sepsis", "malnutrition": "desnutricion", "anemia": "anemia",
    "incontinence": "incontinencia", "heart_failure": "insuficiencia cardiaca",
    "renal_disease": "enfermedad renal cronica", "dementia": "demencia",
    "copd": "EPOC", "hemiplegia": "hemiplejia", "malignancy": "neoplasia",
    "metastatic_cancer": "cancer metastasico", "coagulopathy": "coagulopatia",
    "cerebrovascular": "enfermedad cerebrovascular", "liver_mild": "hepatopatia leve",
    "liver_severe": "hepatopatia severa", "peptic_ulcer": "ulcera peptica",
    "peripheral_vascular": "enfermedad vascular periferica",
    "diabetes_uncomplicated": "diabetes sin complicaciones",
    "diabetes_complicated": "diabetes con complicaciones",
    "connective_tissue": "enfermedad del tejido conectivo",
    "aids_hiv": "VIH/SIDA", "myocardial_infarction": "infarto de miocardio",
}


@lru_cache(maxsize=1)
def _acciones_config() -> dict:
    """Vocabulario cerrado de acciones preventivas (ver configs/llm_config.yaml)."""
    from utils import get_llm_config
    return get_llm_config().get("acciones_preventivas", {}) or {}


@lru_cache(maxsize=1)
def _umbrales_activacion() -> dict:
    from utils import get_llm_config
    return get_llm_config().get("activadores_umbral", {}) or {}


_OPS = {
    "<=": lambda v, u: v <= u,
    "<": lambda v, u: v < u,
    ">=": lambda v, u: v >= u,
    ">": lambda v, u: v > u,
}


def _activador_justificado(base: str, features: list) -> bool:
    """
    ¿Hay en este caso una feature de la categoría `base` cuyo VALOR justifique la acción?

    No basta con que la categoría esté presente (bug detectado en la 5ª corrida:
    braden_total=19 —sin riesgo funcional— habilitaba superficie de redistribución).
    Además, solo cuentan los sufijos clínicamente comparables: un `_count` o un `_std`
    no dicen nada sobre el estado del paciente, aunque compartan el nombre base.
    """
    regla = _umbrales_activacion().get(base)
    if regla is None:
        return False  # categoría sin umbral definido: no habilita nada

    op = _OPS.get(regla.get("op"))
    umbral = regla.get("valor")
    sufijos = regla.get("sufijos_validos") or [""]
    if op is None or umbral is None:
        return False

    nombres_validos = {base + s for s in sufijos}
    for f in features:
        if f["name"] not in nombres_validos:
            continue
        v = f.get("value")
        if v is None or isinstance(v, str):  # etiquetas de texto (_slope) no aplican
            continue
        try:
            if op(float(v), float(umbral)):
                return True
        except (TypeError, ValueError):
            continue
    return False


def acciones_habilitadas(features: list) -> list:
    """
    Acciones del vocabulario cerrado respaldadas por ESTE caso, con doble condición:
    la categoría debe estar presente Y su valor debe justificarla (ver
    _activador_justificado).

    Motivo original (4ª corrida): gemma3:4b sugirió "prevenir complicaciones
    trombóticas" en un caso sin datos de coagulación → se cerró el vocabulario.
    Motivo del refuerzo (5ª corrida): con vocabulario cerrado pero gate por sola
    presencia, un paciente de riesgo 0,00 % y Braden 19 recibía superficie de
    redistribución de presión.

    Estas acciones se pasan a Ollama como `enum` del JSON schema: la restricción se
    aplica en el sampler, no como instrucción que el modelo pueda ignorar.
    """
    habilitadas = []
    for clave, spec in _acciones_config().items():
        activadores = spec.get("activada_por") or []
        if not activadores:  # sin activadores => siempre disponible
            habilitadas.append(clave)
            continue
        if any(_activador_justificado(base, features) for base in activadores):
            habilitadas.append(clave)
    return habilitadas


def texto_de_accion(clave: str) -> str:
    """Traduce la clave del enum a su texto clínico para la salida final."""
    return _acciones_config().get(clave, {}).get("texto", clave.replace("_", " "))


@lru_cache(maxsize=1)
def _slope_thresholds() -> dict:
    """Umbrales por variable *_slope, derivados de percentiles reales (ver llm_config.yaml)."""
    from utils import get_llm_config
    return get_llm_config().get("slope_thresholds", {}) or {}


def slope_label(name: str, value) -> str:
    """
    Convierte el valor numérico de una variable *_slope a etiqueta de texto.

    Motivo (test 2026-09-07): gemma3:4b leyó `platelet_slope = 3.857` y lo describió
    como "pendiente descendente" y como "es negativo (3.857)" en corridas distintas,
    pese a que la descripción clínica explicaba la regla del signo. Igual que con el
    score, la solución es que el pipeline resuelva la semántica y el LLM reciba una
    etiqueta, nunca el número crudo.

    Umbral = P75 del |valor| de esa variable en ml_features (trazable en
    configs/llm_config.yaml, con n y percentiles de respaldo).
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "sin tendencia calculable (menos de 2 mediciones en la ventana)"
    umbral = _slope_thresholds().get(name)
    if umbral is None:  # variable _slope sin umbral configurado: no arriesgar signo
        return "tendencia no evaluada"
    v = float(value)
    if abs(v) < float(umbral):
        return "estable"
    return "en aumento" if v > 0 else "en descenso"


def describe_feature(name: str) -> str:
    """Traduce un nombre técnico de feature a una descripción clínica en texto."""
    if name in _ESPECIALES:
        return _ESPECIALES[name]
    if name in _COMORBILIDADES:
        return f"{_COMORBILIDADES[name]} documentada en el episodio (1 = presente)"
    if name.startswith("adm_type_"):
        return f"tipo de admision '{name.replace('adm_type_', '')}' (1 = si)"

    # base + sufijo (ej. hemoglobin_last, creatinine_std, platelet_slope)
    for sufijo, plantilla in _SUFIJO_CLINICO.items():
        if name.endswith(f"_{sufijo}"):
            base = name[: -(len(sufijo) + 1)]
            base_txt = _BASE_CLINICA.get(base, base.replace("_", " "))
            return plantilla.format(b=base_txt)

    return _BASE_CLINICA.get(name, name.replace("_", " "))


# ─────────────────────────────────────────────────────────────
# Valores clínicos crudos (sin escalar)
# ─────────────────────────────────────────────────────────────

def _raw_values(hadm_id: int, feature_names: list) -> dict:
    """
    Devuelve {feature_name: valor_clinico_real} para las features pedidas.
    Prioridad: ml_features en DuckDB (valores sin escalar). Fallback: la fila
    de test.parquet (válido solo para columnas binarias/one-hot que
    export_splits.py nunca escala — ver docstring del módulo).
    """
    ml_cols = _ml_features_columns()
    from_db = [f for f in feature_names if f in ml_cols]
    from_test = [f for f in feature_names if f not in ml_cols]

    values = {}

    if from_db:
        con = duckdb.connect(str(DB_PATH), read_only=True)
        cols_sql = ", ".join(f'"{c}"' for c in from_db)
        row = con.execute(
            f"SELECT {cols_sql} FROM ml_features WHERE hadm_id = ?", [hadm_id]
        ).fetchone()
        con.close()
        if row is None:
            raise ValueError(f"hadm_id {hadm_id} no encontrado en ml_features")
        values.update(dict(zip(from_db, row)))

    if from_test:
        test_row = _load_test_df().loc[hadm_id]
        for f in from_test:
            values[f] = test_row[f]

    # Tipos nativos de Python (json.dumps no serializa np.float64/np.int64)
    clean = {}
    for k, v in values.items():
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        if isinstance(v, float) and pd.isna(v):
            v = None
        clean[k] = v
    return clean


# ─────────────────────────────────────────────────────────────
# Construcción del payload
# ─────────────────────────────────────────────────────────────

def _top_features_for(hadm_id: int, top_n: int, n_aumenta: int = 3,
                       model_name: str = "xgb_m3") -> tuple:
    """
    Selecciona features con representación GARANTIZADA de ambas direcciones.

    Motivo del cambio (test real del 2026-09-07, hadm_id=26329173): con el criterio
    anterior —top-N por |SHAP| sin distinguir signo— el payload salió 5/5 factores
    protectores, porque los factores que sí apuntaban a riesgo en ese caso
    (charlson_score +0,097, braden_total +0,091, braden_mobility_last +0,093,
    los_hosp_hours +0,099) tienen magnitud ~4x menor que los protectores (0,35-0,42).
    El LLM no podía mencionar el riesgo real: nunca lo recibió.

    Criterio nuevo: top `n_aumenta` con direction="aumenta_riesgo" + el resto
    (top_n - n_aumenta) con direction="disminuye_riesgo", cada grupo ordenado por
    magnitud.

    Fallback documentado: si un caso no tiene suficientes features en una dirección,
    se completa el cupo con features de la otra dirección (las siguientes por
    magnitud). El payload registra en "_meta" si hubo fallback, para que quede
    auditable en el JSON guardado.

    Devuelve (features, meta).
    """
    shap_row = _load_shap_df(model_name).loc[hadm_id]
    feature_cols = [c for c in shap_row.index if c not in ("hadm_id", "target_sacro")]
    shap_vals = shap_row[feature_cols].astype(float)

    n_disminuye = top_n - n_aumenta
    positivos = shap_vals[shap_vals >= 0].sort_values(ascending=False)
    negativos = shap_vals[shap_vals < 0].sort_values(ascending=True)

    sel_pos = list(positivos.head(n_aumenta).index)
    sel_neg = list(negativos.head(n_disminuye).index)

    # Fallback: completar el cupo faltante con la otra dirección
    faltan_pos = n_aumenta - len(sel_pos)
    faltan_neg = n_disminuye - len(sel_neg)
    fallback = None
    if faltan_pos > 0:
        extra = [f for f in negativos.index if f not in sel_neg][:faltan_pos]
        sel_neg += extra
        fallback = (f"solo habia {len(sel_pos)} features aumenta_riesgo; se completo "
                    f"con {len(extra)} adicionales de disminuye_riesgo")
    if faltan_neg > 0:
        extra = [f for f in positivos.index if f not in sel_pos][:faltan_neg]
        sel_pos += extra
        fallback = (f"solo habia {len(sel_neg)} features disminuye_riesgo; se completo "
                    f"con {len(extra)} adicionales de aumenta_riesgo")

    names = sel_pos + sel_neg
    raw = _raw_values(hadm_id, names)

    features = []
    for name in names:
        sv = float(shap_vals[name])
        valor_crudo = raw.get(name)
        # Las *_slope se entregan como etiqueta de texto, nunca como número:
        # el LLM no debe tener que interpretar un signo (ver slope_label).
        valor_llm = slope_label(name, valor_crudo) if name.endswith("_slope") else valor_crudo
        f = {
            # descripcion_clinica va PRIMERA a propósito: es lo que el LLM debe
            # usar para redactar. "name" se conserva solo para trazabilidad.
            "descripcion_clinica": describe_feature(name),
            "value": valor_llm,
            "direction": "aumenta_riesgo" if sv >= 0 else "disminuye_riesgo",
            "shap_value": round(sv, 4),
            "name": name,
        }
        if name.endswith("_slope"):
            # Número original solo para auditoría; se elimina antes de ir al LLM
            # (ollama_client filtra las claves con prefijo "_").
            f["_valor_numerico_original"] = valor_crudo
        features.append(f)

    meta = {
        "modelo_shap": model_name,
        "archivo_shap": SHAP_FILES.get(model_name),
        "criterio_seleccion": f"top-{n_aumenta} aumenta_riesgo + top-{n_disminuye} disminuye_riesgo",
        "n_aumenta_disponibles_en_el_caso": int((shap_vals >= 0).sum()),
        "n_disminuye_disponibles_en_el_caso": int((shap_vals < 0).sum()),
        "fallback_aplicado": fallback,
    }
    return features, meta


@lru_cache(maxsize=6)
def _load_calibrador(model_name: str):
    """Calibrador de Platt del modelo, o None si todavía no se generó."""
    archivo = CALIBRADORES.get(model_name)
    path = MODELS_DIR / archivo if archivo else None
    if path is None or not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def bloque_riesgo(score: float, model_name: str):
    """
    El riesgo tal como debe comunicarse: probabilidad calibrada, umbral de alerta en
    la misma escala y prevalencia basal de la cohorte.  Lo calcula Python; el LLM
    nunca deriva la clasificación ni transforma el número.  Sin calibrador, None.
    """
    cal = _load_calibrador(model_name)
    if cal is None:
        return None
    p = float(cal["calibrador"].predict_proba(np.clip([[score]], 1e-6, 1 - 1e-6))[0, 1])
    umbral, prev = cal["umbral_calibrado"], cal["prevalencia_basal_cohorte"]
    alerta = score >= cal["umbral_crudo"]
    return {
        "score_crudo": round(score, 4),
        "probabilidad_calibrada": round(p, 4),
        "metodo_calibracion": cal["metodo"],
        "umbral_alerta_calibrado": round(umbral, 4),
        "alerta": bool(alerta),
        "clasificacion": "sobre el umbral de alerta" if alerta else "bajo el umbral de alerta",
        "prevalencia_basal_cohorte": round(prev, 4),
        "veces_sobre_basal": round(p / prev, 2),
    }


def _score_one(hadm_id: int, model_name: str) -> dict:
    model, feature_cols = _load_model(model_name)
    test_row = _load_test_df().loc[hadm_id]
    X = test_row[feature_cols].values.astype(np.float32).reshape(1, -1)
    proba = float(model.predict_proba(X)[0, 1])
    thr = _load_thresholds().get(model_name, 0.5)
    pred = "positivo" if proba >= thr else "negativo"
    return {"risk_score": round(proba, 4), "prediction": pred, "threshold_used": thr,
            "riesgo": bloque_riesgo(proba, model_name)}


def build_payload(hadm_id: int, model_name: str = "xgb_m3",
                   top_n: int = 5, mode: str = "single_model",
                   n_aumenta: int = 3) -> dict:
    """
    mode="single_model": contrato original (Fase 1).
    mode="multi_model"  : agrega LR y RF junto a XGB (ver Fase 7 — sin resolver
                           todavía cuál lectura es la correcta; el flag permite
                           ambas sin reescribir el módulo).
    Los top_features siempre vienen del SHAP de XGBoost: es el único modelo con
    TreeExplainer calculado (LR/RF no tienen SHAP en este pipeline).

    n_aumenta: cuántas de las top_n features deben ser de direction="aumenta_riesgo"
    (el resto son "disminuye_riesgo"). Ver _top_features_for para el fallback.

    La clave "_meta" (prefijo _) es solo para auditoría en el JSON guardado;
    ollama_client la elimina antes de mandar el payload al LLM.
    """
    if mode not in ("single_model", "multi_model"):
        raise ValueError("mode debe ser 'single_model' o 'multi_model'")

    hadm_id = int(hadm_id)
    case_id = f"anon_{hadm_id % 100000:05d}"
    top_features, meta = _top_features_for(hadm_id, top_n, n_aumenta, model_name)

    permitidas = acciones_habilitadas(top_features)

    # Pre-agrupado por dirección, hecho en Python desde el campo `direction` que ya
    # calcula el pipeline. El LLM deja de decidir membresía: la recibe resuelta.
    # Motivo (5ª corrida): en 2/3 corridas agrupó braden_mobility_last
    # (aumenta_riesgo) junto a hemoglobin_last (disminuye_riesgo) y le asignó a
    # ambas la dirección equivocada.
    def _resumen(f):
        return {"descripcion_clinica": f["descripcion_clinica"], "value": f["value"]}

    aumentan = [_resumen(f) for f in top_features if f["direction"] == "aumenta_riesgo"]
    disminuyen = [_resumen(f) for f in top_features if f["direction"] == "disminuye_riesgo"]

    if mode == "single_model":
        scored = _score_one(hadm_id, model_name)
        payload = {
            "case_id": case_id,
            "model_used": model_name,
            "risk_score": scored["risk_score"],
            "prediction": scored["prediction"],
            # Probabilidad calibrada, umbral y prevalencia basal (v2.1).  Es lo que
            # se comunica; risk_score queda solo como puntaje crudo para auditoría.
            "riesgo": scored["riesgo"],
            "aumentan_riesgo": aumentan,
            "disminuyen_riesgo": disminuyen,
            "top_features": top_features,
            # Vocabulario cerrado, ya filtrado a lo que respaldan las features de
            # ESTE caso. Se envía al LLM como enum del JSON schema (ollama_client),
            # y SOLO en la llamada de acciones — nunca junto a los factores.
            "acciones_permitidas": permitidas,
        }
    else:
        payload = {
            "case_id": case_id,
            "models": {
                m: _score_one(hadm_id, m) for m in ("xgb_m3", "lr", "rf")
            },
            "top_features": top_features,
            "top_features_source": "xgb_m3 (unico modelo con SHAP calculado)",
            "acciones_permitidas": permitidas,
        }

    payload["_meta"] = meta
    return payload


# ─────────────────────────────────────────────────────────────
# Smoke test — Fase 1: "Testéala con 1-2 casos reales antes de seguir"
# ─────────────────────────────────────────────────────────────

def _pick_example_cases() -> tuple:
    test_df = _load_test_df()
    pos = test_df[test_df["target_sacro"] == 1].index[0]
    neg = test_df[test_df["target_sacro"] == 0].index[0]
    return int(pos), int(neg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construir payload SHAP->LLM para un caso")
    parser.add_argument("--hadm_id", type=int, default=None)
    parser.add_argument("--model", default="xgb_m3", choices=list(MODEL_FILES))
    parser.add_argument("--top_n", type=int, default=5)
    parser.add_argument("--mode", default="single_model", choices=["single_model", "multi_model"])
    args = parser.parse_args()

    if args.hadm_id is not None:
        payload = build_payload(args.hadm_id, args.model, args.top_n, args.mode)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        pos_id, neg_id = _pick_example_cases()
        log.info(f"Smoke test — caso positivo real (hadm_id={pos_id}, target_sacro=1):")
        print(json.dumps(build_payload(pos_id, args.model, args.top_n, args.mode), indent=2, ensure_ascii=False))
        log.info(f"\nSmoke test — caso negativo real (hadm_id={neg_id}, target_sacro=0):")
        print(json.dumps(build_payload(neg_id, args.model, args.top_n, args.mode), indent=2, ensure_ascii=False))
