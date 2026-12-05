"""
umbrales_pendiente.py — Recalcula los umbrales que convierten las variables
*_slope en etiqueta de texto ("en aumento", "estable", "en descenso").

Por qué: los umbrales de configs/llm_config.yaml se calcularon el 2026-09-07 sobre
las 54.657 filas de la cohorte v0, que incluía la era CIE-9.  La capa LLM los usa
hoy sobre la cohorte v2 (28.902 admisiones).  El criterio no cambia: el umbral es
el percentil 75 del valor absoluto de la pendiente de cada variable.

Reescribe solo el bloque slope_thresholds de configs/llm_config.yaml y deja el
anterior en results/llm/umbrales_pendiente.csv para comparar.

Ejecutar:
    python -m src.llm_explainer.umbrales_pendiente
"""

import re
import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()
CONFIG = ROOT / "configs" / "llm_config.yaml"


def main():
    texto = CONFIG.read_text(encoding="utf-8")
    anteriores = yaml.safe_load(texto)["slope_thresholds"]

    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    n_total = con.execute("SELECT COUNT(*) FROM ml_features").fetchone()[0]
    filas, lineas = [], []
    for var in anteriores:
        n, p50, p75, p90 = con.execute(f"""
            SELECT COUNT({var}), quantile_cont(ABS({var}), 0.5), quantile_cont(ABS({var}), 0.75),
                   quantile_cont(ABS({var}), 0.9) FROM ml_features
        """).fetchone()
        filas.append({"variable": var, "umbral_v0": anteriores[var], "umbral_v2": round(p75, 4),
                      "n_v2": int(n), "p50_v2": round(p50, 4), "p90_v2": round(p90, 4)})
        lineas.append(f"  {var}: {p75:.4f}   # n={n}, P50|v|={p50:.4f}, P90|v|={p90:.4f}")
    con.close()

    bloque = "slope_thresholds:\n" + "\n".join(lineas) + "\n"
    nuevo, n_sub = re.subn(r"slope_thresholds:\n(?:  [^\n]*\n)+", bloque, texto)
    if n_sub != 1:
        raise SystemExit("No se encontró el bloque slope_thresholds")
    nuevo, n_cab = re.subn(
        r"# percentil 75 del VALOR ABSOLUTO de su pendiente, calculado sobre las\n# [^\n]*\n",
        "# percentil 75 del VALOR ABSOLUTO de su pendiente, calculado sobre las\n"
        f"# {n_total:,} filas de ml_features (cohorte v2, db/mimic4_lpp.duckdb), el {date.today().isoformat()}.\n"
        "# (Hasta el 2026-11-09 venían de la cohorte v0; la comparación está en\n"
        "# results/llm/umbrales_pendiente.csv.)\n",
        nuevo)
    if n_cab != 1:
        raise SystemExit("No se encontró la cabecera del bloque")
    CONFIG.write_text(nuevo, encoding="utf-8")

    out = ROOT / cfg["paths"]["results"] / "llm"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_csv(out / "umbrales_pendiente.csv", index=False, encoding="utf-8")
    log.info(f"{len(filas)} umbrales recalculados sobre {n_total:,} admisiones")


if __name__ == "__main__":
    main()
