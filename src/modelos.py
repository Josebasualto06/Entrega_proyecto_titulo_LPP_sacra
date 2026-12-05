"""
modelos.py — Una sola definición de cada modelo para todo el pipeline.

Por qué existe: hasta v2, cada script construía su propio XGBoost.  Diferían en
el redondeo de scale_pos_weight, en n_jobs y en el tipo de dato de entrada, y
por eso convivían dos "modelos completos" distintos
(results/diagnostico_scale_pos_weight.md).  Desde v2.1, todos los scripts usan
estas funciones.

Decisiones que aplica (results/registro_decisiones.md):
  - scale_pos_weight = n_neg / n_pos, exacto (D2).
  - n_jobs fijo, leído de configs/config.yaml; nunca -1.
  - Entrada siempre en float32, con as_matrix().
"""

import json
import os
import platform
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from utils import get_config

_cfg = get_config()
N_JOBS = int(_cfg["entrenamiento"]["n_jobs"])
SEMILLA = int(_cfg["splits"]["random_seed"])
LR_MAX_ITER = int(_cfg["entrenamiento"]["lr_max_iter"])

if N_JOBS < 1:
    raise ValueError("entrenamiento.n_jobs debe ser un entero positivo: -1 depende de la máquina")


def as_matrix(df, cols) -> np.ndarray:
    """Matriz de entrada única para todos los modelos: float32, en el orden de cols."""
    return df[list(cols)].to_numpy(dtype=np.float32)


def peso_clase(y) -> float:
    """scale_pos_weight = negativos / positivos del conjunto de entrenamiento, sin redondear."""
    y = np.asarray(y)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("El conjunto de entrenamiento no tiene positivos")
    return float((len(y) - n_pos) / n_pos)


def make_xgb(y_train, semilla: int = SEMILLA, n_jobs: int = N_JOBS) -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=peso_clase(y_train),
        random_state=semilla,
        n_jobs=n_jobs,
        verbosity=0,
    )


def make_rf(semilla: int = SEMILLA, n_jobs: int = N_JOBS) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced_subsample",
        random_state=semilla,
        n_jobs=n_jobs,
    )


def make_lr(semilla: int = SEMILLA) -> LogisticRegression:
    return LogisticRegression(
        class_weight="balanced",
        solver="saga",
        C=0.1,
        max_iter=LR_MAX_ITER,
        random_state=semilla,
    )


def registrar_entorno(destino: Path) -> dict:
    """Escribe el entorno de ejecución junto a los resultados (regla del autor)."""
    import scipy
    import sklearn
    import xgboost

    entorno = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "version_resultados": _cfg["version"],
        "n_jobs": N_JOBS,
        "semilla_base": SEMILLA,
        "cpu": platform.processor() or platform.machine(),
        "nucleos_logicos": os.cpu_count(),
        "sistema_operativo": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python": platform.python_version(),
        "xgboost": xgboost.__version__,
        "numpy": np.__version__,
        "scikit-learn": sklearn.__version__,
        "scipy": scipy.__version__,
    }
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(entorno, ensure_ascii=False, indent=2), encoding="utf-8")
    return entorno
