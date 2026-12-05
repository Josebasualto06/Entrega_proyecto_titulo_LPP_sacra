"""Utilidades de rutas y logging para el pipeline LPP."""

import logging
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# Versión de resultados.  Sin la variable de entorno, todo apunta a las rutas de
# configs/config.yaml (la versión vigente, v2).  Con LPP_VERSION=v2_1, las
# particiones, los modelos y los resultados van a carpetas propias, para que una
# versión nueva nunca pise a la anterior mientras no se adopte.  La base DuckDB
# es una sola para todas las versiones.
VERSION_ENV = "LPP_VERSION"
# Permite correr una variante con otro índice de Charlson sin editar la
# configuración (por ejemplo, la corrida de comparación con Charlson 1987).
INDICE_ENV = "LPP_INDICE_CHARLSON"
# Conjunto de variables (decisión D7): completo, sin_dx_alta o estricto.
VARIABLES_ENV = "LPP_VARIABLES"


def get_config() -> dict:
    with open(ROOT / "configs" / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    version = os.environ.get(VERSION_ENV)
    if version:
        cfg["paths"]["splits"] = f"data/splits_{version}"
        cfg["paths"]["results"] = f"results/{version}"
        cfg["paths"]["models"] = f"models/{version}"
    cfg["version"] = version or "v2"
    indice = os.environ.get(INDICE_ENV)
    if indice:
        cfg["entrenamiento"]["indice_charlson"] = indice
    variables = os.environ.get(VARIABLES_ENV)
    if variables:
        cfg["entrenamiento"]["conjunto_variables"] = variables
    return cfg


def get_llm_config() -> dict:
    with open(ROOT / "configs" / "llm_config.yaml") as f:
        return yaml.safe_load(f)


def get_db_path() -> Path:
    cfg = get_config()
    p = ROOT / cfg["paths"]["db"]
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("lpp")
