"""
figuras_metodologia.py — Diagramas del capítulo 3 (figuras 3.1 y 3.2), en TikZ.

Responde a la observación del profesor: "diagrama 3.2 más ordenado, la diagonal
hace ruido, darle toque humano; lo mismo con la figura 3.2".  Reglas aplicadas:
  - flujo ortogonal de arriba hacia abajo, sin diagonales;
  - como máximo 8 nodos por figura;
  - dos niveles visuales: etapas en rectángulos, artefactos (datos) en otra forma;
  - grises sobrios, sin degradados ni sombras, con la tipografía del informe.

Las cifras salen de archivos, nunca escritas a mano:
  results/tables/flujo_cohorte.csv     (src/flujo_cohorte.py)
  data/splits*/feature_list.json, splits_summary o los parquet

Salidas (fragmentos TikZ que el informe incluye con \\input):
  INFORME SEMINARIO TITULO FINAL/Integridad/fig_cohorte.tex
  INFORME SEMINARIO TITULO FINAL/Integridad/fig_pipeline.tex

Ejecutar (con la versión de resultados que use el informe):
    LPP_VERSION=v2_1 python src/figuras_metodologia.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, setup_logging

log = setup_logging()
cfg = get_config()
DESTINO = ROOT / "INFORME SEMINARIO TITULO FINAL" / "Integridad"
CABECERA = ("% Generado por src/figuras_metodologia.py a partir de archivos de results/ y data/.\n"
            "% No editar a mano: volver a correr el script.\n")


def miles(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def pct(x, nd=2) -> str:
    return f"{100 * x:.{nd}f}".replace(".", ",") + "\\,\\%"


# Sin los caracteres < ni >: babel en español los vuelve activos y rompen la sintaxis
# de flechas de TikZ (por eso se usa -{Latex[...]} en vez de ->).
ESTILOS = r"""
  font=\small,
  node distance=5mm and 9mm,
  flecha/.style={-{Latex[length=2.2mm]}, draw=black!70, line width=0.6pt},
"""


def fig_cohorte() -> str:
    f = pd.read_csv(ROOT / "results" / "tables" / "flujo_cohorte.csv", dtype={"paso": str}).set_index("paso")
    a = {p: f.loc[p, "admisiones"] for p in f.index}
    exc = {p: f.loc[p, "excluidas_en_este_paso"] for p in ("1", "2", "3", "4")}
    pac_final = f.loc["4", "pacientes"]
    prev = a["5"] / a["4"]
    return CABECERA + r"""\begin{tikzpicture}[""" + ESTILOS + r"""
  paso/.style={draw=black!70, line width=0.6pt, rectangle, align=flush center,
               text width=6.4cm, minimum height=10mm, fill=black!3},
  final/.style={paso, fill=black!12, line width=0.9pt},
  excl/.style={draw=black!40, dashed, rectangle, align=flush left, text width=6.3cm,
               font=\footnotesize, inner sep=4pt},
]
\node[paso] (p0) {Admisiones en MIMIC-IV v3.1\\ \textbf{""" + miles(a["0"]) + r"""}};
\node[paso, below=15mm of p0] (p1) {Edad al ingreso $\geq$ """ + str(cfg["cohort"]["min_age"]) + r""" años\\ \textbf{""" + miles(a["1"]) + r"""}};
\node[paso, below=15mm of p1] (p2) {Hospitalización $\geq$ """ + str(cfg["cohort"]["min_los_hours"]) + r""" horas\\ \textbf{""" + miles(a["2"]) + r"""}};
\node[paso, below=15mm of p2] (p3) {Al menos una estancia en UCI\\ \textbf{""" + miles(a["3"]) + r"""}};
\node[final, below=24mm of p3] (p4) {Cohorte final\\ \textbf{""" + miles(a["4"]) + r"""} admisiones de """ + miles(pac_final) + r""" pacientes};
\node[paso, below=9mm of p4] (p5) {Etiqueta por admisión (CIE-10 L89.15x)\\ \textbf{""" + miles(a["5"]) + r"""} positivas (""" + pct(prev) + r""")};

\foreach \i/\j in {p0/p1, p1/p2, p2/p3, p3/p4, p4/p5} { \draw[flecha] (\i) -- (\j); }

\path (p0) -- (p1) coordinate[pos=0.5] (m1);
\path (p1) -- (p2) coordinate[pos=0.5] (m2);
\path (p2) -- (p3) coordinate[pos=0.5] (m3);
\path (p3) -- (p4) coordinate[pos=0.5] (m4);
\node[excl, right=14mm of m1] (e1) {Menores de """ + str(cfg["cohort"]["min_age"]) + r""" años: """ + miles(exc["1"]) + r"""};
\node[excl, right=14mm of m2] (e2) {Hospitalización de menos de """ + str(cfg["cohort"]["min_los_hours"]) + r""" horas: """ + miles(exc["2"]) + r"""};
\node[excl, right=14mm of m3] (e3) {Sin estancia en UCI: """ + miles(exc["3"]) + r"""};
\node[excl, right=14mm of m4] (e4) {Sin códigos CIE-10: """ + miles(exc["4"]) + r"""\\
  """ + miles(a["4c"]) + r""" solo con CIE-9\\
  (""" + miles(a["4b"]) + r""" de ellas con 707.03)\\
  """ + miles(a["4d"]) + r""" sin diagnósticos};
\foreach \m/\e in {m1/e1, m2/e2, m3/e3, m4/e4} { \draw[flecha, draw=black!45] (\m) -- (\e); }
\end{tikzpicture}
"""


def fig_pipeline() -> str:
    splits = ROOT / cfg["paths"]["splits"]
    n_vars = len(json.load(open(splits / "feature_list.json", encoding="utf-8")))
    n = {s: len(pd.read_parquet(splits / f"{s}.parquet", columns=["hadm_id"])) for s in ("train", "val", "test")}
    f = pd.read_csv(ROOT / "results" / "tables" / "flujo_cohorte.csv", dtype={"paso": str}).set_index("paso")
    pv = 100 * cfg["splits"]["val_size"]
    pt = 100 * cfg["splits"]["test_size"]
    pe = 100 - pv - pt
    ventana = cfg["features"]["vitals_window_hours"]
    return CABECERA + r"""\begin{tikzpicture}[""" + ESTILOS + r"""
  etapa/.style={draw=black!75, line width=0.7pt, rectangle, align=flush left,
                text width=6.6cm, minimum height=13mm, inner sep=5pt},
  dato/.style={draw=black!40, rounded corners=3pt, fill=black!10, align=flush center,
               text width=4.3cm, minimum height=10mm, font=\footnotesize},
  base/.style={dato, cylinder, shape border rotate=90, aspect=0.18, rounded corners=0pt},
]
\node[etapa] (s1) {\textbf{1. Cohorte y etiqueta}\\ Criterios de inclusión sobre MIMIC-IV v3.1; etiqueta L89.15x por admisión};
\node[etapa, below=9mm of s1] (s2) {\textbf{2. Variables y partición}\\ Primeras """ + str(ventana) + r""" h de UCI; partición """ + f"{pe:.0f}/{pv:.0f}/{pt:.0f}" + r""" por paciente};
\node[etapa, below=9mm of s2] (s3) {\textbf{3. Modelos y evaluación}\\ Regresión logística, bosque aleatorio y XGBoost frente a Braden};
\node[etapa, below=9mm of s3] (s4) {\textbf{4. Interpretación y explicación}\\ SHAP por paciente; un modelo de lenguaje local traduce, sin decidir};

\node[base, right=12mm of s1] (d1) {Base DuckDB\\ """ + miles(f.loc["4", "admisiones"]) + r""" admisiones};
\node[dato, right=12mm of s2] (d2) {Particiones (""" + str(n_vars) + r""" variables)\\ """ + miles(n["train"]) + " / " + miles(n["val"]) + " / " + miles(n["test"]) + r""" admisiones};
\node[dato, right=12mm of s3] (d3) {Modelos, métricas\\ y pruebas estadísticas};
\node[dato, right=12mm of s4] (d4) {Reporte para\\ enfermería};

\foreach \i/\j in {s1/s2, s2/s3, s3/s4} { \draw[flecha] (\i) -- (\j); }
\foreach \s/\d in {s1/d1, s2/d2, s3/d3, s4/d4} { \draw[flecha, draw=black!45] (\s) -- (\d); }
\end{tikzpicture}
"""


def _sin_lineas_vacias(txt: str) -> str:
    # Una línea vacía dentro de un tikzpicture es un fin de párrafo y rompe la compilación
    return "\n".join(l for l in txt.splitlines() if l.strip()) + "\n"


def main():
    DESTINO.mkdir(parents=True, exist_ok=True)
    (DESTINO / "fig_cohorte.tex").write_text(_sin_lineas_vacias(fig_cohorte()), encoding="utf-8")
    (DESTINO / "fig_pipeline.tex").write_text(_sin_lineas_vacias(fig_pipeline()), encoding="utf-8")
    log.info(f"Escritos fig_cohorte.tex y fig_pipeline.tex en {DESTINO} (versión {cfg['version']})")


if __name__ == "__main__":
    main()
