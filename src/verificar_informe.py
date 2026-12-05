"""
verificar_informe.py — Ningún número del informe sin archivo de respaldo.

Extrae de los .tex del informe (y, con --presentacion, de la presentación) cada
número con forma de métrica o conteo y lo contrasta, como texto exacto, contra
results/<v>/cifras_informe.csv, la tabla que src/tablas_informe.py genera leyendo
los archivos de resultados.  Cada fila de esa tabla dice de qué archivo y de qué
campo sale la cifra.

Reglas:
  - Los fragmentos generados por script (primera línea "% Generado por") se dan
    por respaldados: su contenido sale de archivos por construcción.
  - Los números del resumen en inglés (después de \\chapter*{Abstract}) se leen en
    formato inglés (28,902 y 0.2415) y se contrastan con la columna texto_en.
  - No se revisan: años, números de ley, códigos CIE, referencias internas,
    longitudes de LaTeX, umbrales de p escritos como "< 0,001" ni enteros de una
    cifra.
  - Un número sin respaldo es "huérfano".  Si además aparece en algún resultado
    de versiones anteriores, se marca como "posible cifra antigua".
  - El informe final muestra solo la versión vigente: la tabla de cifras ya no
    contiene cifras de versiones anteriores, así que cualquiera que quede en el
    texto aparece como huérfana.

Salida: results/verificacion_coherencia_informe.md.  Código de salida 1 si hay
huérfanos.

Ejecutar:
    LPP_VERSION=v2_1_estricto python src/verificar_informe.py
    LPP_VERSION=v2_1_estricto python src/verificar_informe.py --presentacion
"""

import argparse
import bisect
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config

cfg = get_config()
RES = ROOT / cfg["paths"]["results"]
INFORME = ROOT / "INFORME SEMINARIO TITULO FINAL"
PRESENTACION = ROOT / "Presentacioón SEMINARIO FINAL"
GENERADO = "% Generado por"

NUM_ES = re.compile(r"(?<![\w.,])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+|\d{2,})(?![\w]|[.,]\d)")
NUM_EN = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{2,})(?![\w]|[.,]\d)")
IGNORAR_LINEA = re.compile(r"^\s*(%|\\(usepackage|documentclass|label|input|include|includegraphics|bibliography"
                           r"|addbibresource|newcolumntype|usetikzlibrary|setlength))")
LATEX_LONGITUD = re.compile(r"-?\d*[.,]?\d+\s*(?:cm|mm|pt|em|ex|in|bp)\b|\d*\.?\d+\\(?:textwidth|linewidth|textheight|columnwidth)")
COMANDOS_CON_ARG = re.compile(r"\\(?:cite|parencite|textcite|ref|label|eqref|autoref|url|href|includegraphics"
                              r"|input|path|texttt|setlength|vspace|hspace|resizebox|definecolor|frametitle)\*?"
                              r"(?:\[[^\]]*\])?\{[^}]*\}"
                              r"|\\put\([^)]*\)|\\\\\[[^\]]*\]|\\addtocounter\{[^}]*\}\{[^}]*\}"
                              r"|\\fontsize\{[^}]*\}\{[^}]*\}")
PREFIJOS = re.compile(r"(Cap[ií]tulo|Secci[oó]n|Figura|Tabla|Anexo|Ley|ley|N[º°]|n\.?º|CIE-?|ICD-?|ítem|itemid|"
                      r"semilla|seed|random_state|v|L|<|\$<\$|\\leq|\\geq|\$\\leq\$|\$\\geq\$|p\s*<)\s*~?\{?$")


def _normal(s: str) -> str:
    return s.replace("{,}", ",").replace("{.}", ".")


def cifras():
    p = RES / "cifras_informe.csv"
    if not p.exists():
        raise SystemExit(f"Falta {p}: correr src/tablas_informe.py con la misma LPP_VERSION")
    d = pd.read_csv(p, dtype=str).fillna("")
    es, en = {}, {}
    for col, dic in (("texto", es), ("texto_en", en)):
        for t, v in zip(d[col], d.version):
            # el texto puede citar una diferencia negativa sin signo ("superó en 0,0067"): se acepta el valor absoluto
            for forma in {_normal(t), _normal(t).lstrip("-")}:
                if forma and (dic.get(forma) in (None, "v0")):    # si una forma es v0 y vigente, gana la vigente
                    dic[forma] = v
    return es, en, p


def pool_historico() -> list:
    """Valores numéricos de resultados v0 y v2 (para avisar si un huérfano es una cifra antigua)."""
    vals = set()
    raices = [ROOT / "versiones"] + [p for p in (ROOT / "results").iterdir()
                                     if p.is_file() or (p.is_dir() and not p.name.startswith("v2_1"))]
    for base in raices:
        archivos = [base] if base.is_file() else base.rglob("*")
        for f in archivos:
            if not f.is_file() or f.suffix.lower() not in (".csv", ".json", ".md") or f.name.startswith("verificacion"):
                continue
            try:
                texto = f.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in re.finditer(r"\d+(?:\.\d+)?", texto):
                try:
                    vals.add(float(m.group(0)))
                except ValueError:
                    pass
    return sorted(vals)


def en_pool(s: str, ingles: bool, orden: list) -> bool:
    v = float(s.replace(",", "")) if ingles else float(s.replace(".", "").replace(",", "."))
    nd = len(s.split("." if ingles else ",")[1]) if ("." if ingles else ",") in s else 0
    tol = 0.5 * 10 ** (-nd) + 1e-9
    for x in (v, v / 100):
        i = bisect.bisect_left(orden, x - tol)
        if i < len(orden) and orden[i] <= x + tol:
            return True
    return False


def revisar(carpeta, es, en, hist):
    huerf, v0 = [], []
    for tex in sorted(carpeta.rglob("*.tex")):
        if "plantillas" in tex.parts:          # plantillas con @@clave@@: se revisa el texto ya llenado
            continue
        lineas = tex.read_text(encoding="utf-8", errors="ignore").splitlines()
        if lineas and lineas[0].startswith(GENERADO):
            continue
        ingles = False
        for n, linea in enumerate(lineas, 1):
            if "\\chapter*{Abstract}" in linea:
                ingles = True
            if IGNORAR_LINEA.match(linea):
                continue
            limpia = _normal(re.sub(r"(?<!\\)%.*", "", linea))
            limpia = COMANDOS_CON_ARG.sub(" ", LATEX_LONGITUD.sub(" ", limpia))
            patron, tabla = (NUM_EN, en) if ingles else (NUM_ES, es)
            for m in patron.finditer(limpia):
                s = m.group(0)
                if not ("," in s or "." in s) and 1900 <= int(s) <= 2100:
                    continue
                if PREFIJOS.search(limpia[max(0, m.start() - 14):m.start()]):
                    continue
                ctx = limpia[max(0, m.start() - 60):m.end() + 40].strip()
                fila = (tex.relative_to(ROOT).as_posix(), n, s, ctx)
                if s in tabla:
                    if tabla[s] == "v0":
                        v0.append(fila)
                    continue
                huerf.append(fila + (en_pool(s, ingles, hist),))
    return huerf, v0


def _tabla(filas, extra=False):
    cab = "| Archivo | Línea | Número | Contexto |" + (" ¿Cifra antigua? |" if extra else "")
    L = [cab, "|---|---:|---|---|" + ("---|" if extra else "")]
    for f in filas:
        fila = f"| `{f[0]}` | {f[1]} | {f[2]} | {f[3].replace('|', '/')} |"
        if extra:
            fila += " posible (aparece en resultados v0 o v2) |" if f[4] else " no |"
        L.append(fila)
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presentacion", action="store_true", help="revisar también la presentación")
    args = ap.parse_args()
    es, en, fuente = cifras()
    hist = pool_historico()
    carpetas = [INFORME] + ([PRESENTACION] if args.presentacion else [])
    huerf, v0 = [], []
    for c in carpetas:
        h, z = revisar(c, es, en, hist)
        huerf += h
        v0 += z
    antiguas = sum(1 for f in huerf if f[4])
    L = ["# Verificación de coherencia: números del informe sin archivo de respaldo\n",
         f"Generado por `src/verificar_informe.py` (versión `{cfg.get('version')}`). Tabla de cifras: "
         f"`{fuente.relative_to(ROOT).as_posix()}` ({len(es)} formas en español, {len(en)} en inglés), generada por "
         "`src/tablas_informe.py` desde los archivos de resultados. Carpetas revisadas: "
         + ", ".join(f"`{c.name}`" for c in carpetas) + ".\n",
         "Las tablas generadas por script (`tablas/*.tex`, `Integridad/fig_*.tex`) se dan por respaldadas.\n",
         f"**Números sin respaldo (huérfanos): {len(huerf)}**, de los cuales {antiguas} aparecen en resultados v0 o v2.  ",
         f"**Cifras v0 citadas (admitidas solo en la corrección metodológica): {len(v0)}**\n"]
    if huerf:
        L += ["## Huérfanos\n"] + _tabla(huerf, extra=True) + [""]
    if v0:
        L += ["## Cifras v0 citadas\n"] + _tabla(v0)
    out = ROOT / "results" / "verificacion_coherencia_informe.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"Huerfanos: {len(huerf)} ({antiguas} posibles cifras antiguas); cifras v0: {len(v0)} -> {out}")
    sys.exit(1 if huerf else 0)


if __name__ == "__main__":
    main()
