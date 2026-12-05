"""Acuerdo entre etiquetadores de la referencia de inversiones (Fase 1 de la ronda 2).

Compara:
- la pasada A con la pasada B (asistente de IA, dos pasadas independientes);
- la etiqueta final con la revisión ciega del autor, cuando `REVISION_AUTOR_ETIQUETADO.csv` tiene
  etiquetas.

Informa el porcentaje de acuerdo y el kappa de Cohen con tres categorías (si / no / ambiguo) y con
dos (si frente a no o ambiguo). No lee el veredicto de la regla de detección.

Uso:
    .venv/Scripts/python.exe src/llm_explainer/acuerdo_etiquetado.py
"""
from __future__ import annotations

import csv
import io
import unicodedata
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

RAIZ = Path(__file__).resolve().parents[2]
CARPETA = RAIZ / "etiquetado_asistido"
CATEGORIAS = ["si", "no", "ambiguo"]


def leer_csv_flexible(ruta: Path) -> pd.DataFrame:
    """Lee un CSV separado por "," o por ";" (Excel con configuración regional de Chile usa ";")."""
    texto = ruta.read_text(encoding="utf-8-sig")
    try:
        sep = csv.Sniffer().sniff(texto.splitlines()[0], delimiters=",;").delimiter
    except csv.Error:
        sep = ";" if texto.splitlines()[0].count(";") > texto.splitlines()[0].count(",") else ","
    return pd.read_csv(io.StringIO(texto), sep=sep, dtype=str, keep_default_na=False)


def normalizar(etiqueta: str) -> str:
    """'Sí', ' SI ', 'si' -> 'si'; 'Ambigua' -> 'ambiguo'. Vacío -> ''."""
    e = unicodedata.normalize("NFKD", str(etiqueta)).encode("ascii", "ignore").decode().strip().lower()
    if e in {"si", "s", "yes", "1"}:
        return "si"
    if e in {"no", "n", "0"}:
        return "no"
    if e.startswith("ambig"):
        return "ambiguo"
    return e


def binaria(e: str) -> str:
    return "si" if e == "si" else "no_o_ambiguo"


def acuerdo(x: list[str], y: list[str], etiquetas: list[str]) -> dict:
    n = len(x)
    iguales = sum(a == b for a, b in zip(x, y))
    if len(set(x) | set(y)) == 1:
        kappa = float("nan")  # una sola categoría en ambos: kappa indefinido
    else:
        kappa = cohen_kappa_score(x, y, labels=etiquetas)
    return {"n": n, "acuerdos": iguales, "pct_acuerdo": 100 * iguales / n, "kappa": kappa}


def comparar(x: list[str], y: list[str], nombre: str) -> list[dict]:
    filas = []
    r3 = acuerdo(x, y, CATEGORIAS)
    filas.append({"comparacion": nombre, "categorias": "tres (si / no / ambiguo)", **r3})
    xb, yb = [binaria(e) for e in x], [binaria(e) for e in y]
    r2 = acuerdo(xb, yb, ["si", "no_o_ambiguo"])
    filas.append({"comparacion": nombre, "categorias": "dos (si frente a no o ambiguo)", **r2})
    return filas


def main():
    a = leer_csv_flexible(CARPETA / "pasada_A.csv")
    b = leer_csv_flexible(CARPETA / "pasada_B.csv")
    ab = a.merge(b, on="id", suffixes=("_A", "_B"))
    assert len(ab) == 60, len(ab)
    ea = [normalizar(e) for e in ab["etiqueta_A"]]
    eb = [normalizar(e) for e in ab["etiqueta_B"]]
    filas = comparar(ea, eb, "pasada A frente a pasada B")

    # Tabla de contingencia A x B
    tab = pd.crosstab(pd.Series(ea, name="A"), pd.Series(eb, name="B"))
    tab.to_csv(CARPETA / "acuerdo_A_B_contingencia.csv", encoding="utf-8")

    # Revisión ciega del autor (si ya tiene etiquetas)
    rev = leer_csv_flexible(RAIZ / "REVISION_AUTOR_ETIQUETADO.csv")
    col = next(c for c in rev.columns if c.startswith("mi_etiqueta"))
    rev["mi_etiqueta"] = rev[col].map(normalizar)
    completas = rev[rev["mi_etiqueta"].isin(CATEGORIAS)]
    if len(completas):
        mapa = pd.read_csv(CARPETA / "revision_autor_correspondencia.csv", dtype=str)
        final = leer_csv_flexible(RAIZ / "ETIQUETADO_MANUAL.csv")
        col_final = next(c for c in final.columns if c.startswith("hay_inversion"))
        final = final[["id", col_final]].rename(columns={col_final: "etiqueta_final"})
        m = completas.merge(mapa, on="numero").merge(final, on="id")
        filas += comparar([normalizar(e) for e in m["etiqueta_final"]], list(m["mi_etiqueta"]),
                          f"etiqueta final frente al autor ({len(m)} de 20 completas)")
        m[["numero", "id", "etiqueta_final", "mi_etiqueta"]].to_csv(
            CARPETA / "acuerdo_autor_detalle.csv", index=False, encoding="utf-8")

    res = pd.DataFrame(filas)
    res.to_csv(CARPETA / "acuerdo.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 160)
    print(res.to_string(index=False))
    print()
    print(tab)


if __name__ == "__main__":
    main()
