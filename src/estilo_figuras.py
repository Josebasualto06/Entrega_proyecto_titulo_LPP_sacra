"""
estilo_figuras.py — Estilo común de las figuras del informe (ronda 2, Fase 4).

Una sola paleta para todo el informe, apta para personas con daltonismo (validada con el
validador de paletas: separación CVD adyacente mínima ΔE 9,2), con una codificación secundaria
(estilo de línea o marcador) para que nada dependa solo del color:

  entidad                       color      línea
  XGBoost (modelo principal)    #2a78d6    continua, más gruesa
  Bosque aleatorio              #eb6834    discontinua
  Regresión logística           #1baf7a    punto y raya
  Puntaje de Braden             #c98500    punteada
  Otras configuraciones (M1…)   gris

Tipografía: Times, como el texto. Cada figura se genera al ancho exacto con que se inserta en el
informe (ANCHO_NORMAL = 0,8 \\textwidth o ANCHO_COMPACTO = 0,6 \\textwidth), de modo que los
tamaños de letra del código son los impresos (mínimo 8 pt).
"""
import csv
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TEXTWIDTH_IN = (21.59 - 2 * 2.5) / 2.54          # carta, márgenes de 2,5 cm (pucv_inf_2024.sty)
ANCHO_NORMAL = 0.8 * TEXTWIDTH_IN                  # \includegraphics[width=0.8\textwidth]
ANCHO_COMPACTO = 0.6 * TEXTWIDTH_IN                # \includegraphics[width=0.6\textwidth]

XGB, RF, LR, BRADEN = "#2a78d6", "#eb6834", "#1baf7a", "#c98500"
COLOR = {"XGB": XGB, "RF": RF, "LR": LR, "Braden": BRADEN}
LINEA = {"XGB": "-", "RF": "--", "LR": "-.", "Braden": ":"}
MARCADOR = {"XGB": "o", "RF": "s", "LR": "^", "Braden": "D"}
GRIS, GRIS_CLARO, GRIS_OSCURO, TINTA = "#8a8a86", "#d4d4d0", "#52514e", "#0b0b0b"
CON_LPP = "#6250d6"                                # clase positiva (distribuciones)
ERROR_DIRECCION = "#d55181"                        # frase con un factor invertido (capa de explicación)
DIV_BAJO, DIV_MEDIO, DIV_ALTO = "#2a78d6", "#f0efec", "#e34948"   # par divergente (SHAP)

LETRA = 9
LETRA_CHICA = 8


def aplicar_estilo():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": LETRA, "axes.labelsize": LETRA, "xtick.labelsize": LETRA_CHICA,
        "ytick.labelsize": LETRA_CHICA, "legend.fontsize": LETRA_CHICA, "axes.titlesize": LETRA,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRIS_OSCURO,
        "axes.labelcolor": TINTA, "xtick.color": GRIS_OSCURO, "ytick.color": GRIS_OSCURO,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
        "lines.linewidth": 1.4, "hatch.linewidth": 0.6,
    })


def coma_decimal(x, _pos=None):
    return f"{x:.10g}".replace(".", ",")


def datos_graficados(fig, nombre):
    """Resumen de lo que dibuja la figura (para comprobar que regenerarla no cambia ningún valor)."""
    filas = []
    for i, ax in enumerate(fig.axes):
        for j, l in enumerate(ax.get_lines()):
            xy = np.asarray(l.get_xydata(), dtype=float)
            if xy.size:
                filas.append((nombre, i, f"linea{j}", len(xy), *np.round(np.sort(xy[:, 0])[[0, -1]], 6),
                              round(float(np.nansum(xy[:, 0])), 6), round(float(np.nansum(xy[:, 1])), 6)))
        rect = [p for p in ax.patches if hasattr(p, "get_height") and hasattr(p, "get_width")]
        if rect:
            v = np.array([[p.get_x(), p.get_y(), p.get_width(), p.get_height()] for p in rect], dtype=float)
            filas.append((nombre, i, "barras", len(v), round(float(v[:, 2].sum()), 6), round(float(v[:, 3].sum()), 6),
                          round(float(np.abs(v[:, 2] * v[:, 3]).sum()), 6), 0.0))
        for j, c in enumerate(ax.collections):
            o = np.asarray(c.get_offsets(), dtype=float)
            if o.size:
                filas.append((nombre, i, f"puntos{j}", len(o), round(float(np.nansum(o[:, 0])), 6),
                              round(float(np.nansum(o[:, 1])), 6), 0.0, 0.0))
    return filas


def registrar_datos(fig, nombre):
    destino = os.environ.get("LPP_DATOS_FIGURAS")
    if not destino:
        return
    nuevo = not Path(destino).exists()
    with open(destino, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["figura", "eje", "elemento", "n", "a", "b", "c", "d"])
        w.writerows(datos_graficados(fig, nombre))


def guardar_exacto(fig, ruta_sin_ext, ancho, alto, png=True):
    """Guarda la figura con el ancho exacto de inserción (sin recorte automático)."""
    fig.set_size_inches(ancho, alto)
    if not fig.get_layout_engine():
        fig.tight_layout(pad=0.3)
    exts = ("pdf", "png") if png else ("pdf",)
    for ext in exts:
        fig.savefig(f"{ruta_sin_ext}.{ext}", dpi=300)
