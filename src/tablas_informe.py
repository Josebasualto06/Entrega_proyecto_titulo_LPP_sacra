"""
tablas_informe.py — Tablas y cifras del informe, generadas desde los archivos de resultados.

Regla del proyecto: ningún número del informe se escribe de memoria.  Este script
lee los archivos de results/ y escribe:

  1. Fragmentos LaTeX de cada tabla del informe en
     "INFORME SEMINARIO TITULO FINAL/tablas/<nombre>.tex".  Llevan en la primera
     línea "% Generado por src/tablas_informe.py": no se editan a mano.
  2. results/<v>/cifras_informe.csv: cada cifra que el texto cita, con la forma
     exacta en que se escribe (español y, cuando corresponde, inglés), el archivo de
     origen y el campo.  src/verificar_informe.py contrasta el .tex con esta tabla.

Versiones:
  principal  = LPP_VERSION (por defecto, la de configs/config.yaml -> modelo_principal)
  completo   = results/v2_1 (mismo flujo con las 238 variables; análisis de sensibilidad)

Ejecutar:
    LPP_VERSION=v2_1_estricto python src/tablas_informe.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ROOT, get_config, get_llm_config, setup_logging

log = setup_logging()
cfg = get_config()
V = cfg.get("version") or "v2_1_estricto"
RES = ROOT / cfg["paths"]["results"]
SPL = ROOT / cfg["paths"]["splits"]
RES_COMP = ROOT / "results" / "v2_1"
RES_T = ROOT / "results" / "tables"
OUT_TEX = ROOT / "INFORME SEMINARIO TITULO FINAL" / "tablas"
OUT_TEX.mkdir(exist_ok=True)
CABECERA = "% Generado por src/tablas_informe.py ({v}) desde {src}. No editar a mano.\n"

CIFRAS = []
NOMBRE = {"LR": "Regresión logística", "RF": "Bosque aleatorio", "XGB": "XGBoost"}


# ── Formato ─────────────────────────────────────────────────────────────────
def dec(x, n=4):
    return f"{float(x):.{n}f}".replace(".", ",")


def dec_en(x, n=4):
    return f"{float(x):.{n}f}"


def miles(n):
    return f"{int(round(float(n))):,}".replace(",", ".")


def miles_en(n):
    return f"{int(round(float(n))):,}"


def pval(p, n=4):
    """p con 4 decimales; si redondea a cero, '< 0,0001' (nunca 'p = < 0,0001')."""
    p = float(p)
    return "$<$ 0,0001" if p < 0.00005 else dec(p, n)


def pct(x, n=1):
    """Porcentaje con espacio fino antes del signo, para las tablas."""
    return f"{dec(x, n)}\\,\\%"


def cifra(clave, valor, texto, archivo, campo, texto_en=None, version=None):
    CIFRAS.append({"clave": clave, "valor": valor, "texto": texto, "texto_en": texto_en or "",
                   "archivo": str(archivo).replace(str(ROOT) + "\\", "").replace("\\", "/"),
                   "campo": campo, "version": version or V})
    return texto


def rel(p):
    return str(p).replace(str(ROOT) + "\\", "").replace("\\", "/")


def _derecha(espec: str) -> str:
    """Las columnas 'c' del primer tabular pasan a 'r' (números alineados a la derecha); lo que está
    entre llaves, como P{4.6cm}, no se toca."""
    out, prof = [], 0
    for ch in espec:
        prof += (ch == "{") - (ch == "}")
        out.append("r" if ch == "c" and prof == 0 else ch)
    return "".join(out)


def escribir_tabla(nombre, src, cuerpo, nota=None):
    """Escribe una tabla del informe. Las columnas numéricas van a la derecha y la nota, si existe, va
    debajo de la tabla y empieza con "Nota." (ronda 2, Fase 5)."""
    i = cuerpo.find("\\begin{tabular}{")
    if i >= 0:
        j, prof = i + len("\\begin{tabular}{"), 1
        k = j
        while prof:
            prof += (cuerpo[k] == "{") - (cuerpo[k] == "}")
            k += 1
        cuerpo = cuerpo[:j] + _derecha(cuerpo[j:k - 1]) + cuerpo[k - 1:]
    if nota:
        cuerpo += ("\n\\vspace{0.4em}\n\\begin{minipage}{0.97\\linewidth}\\footnotesize\n\\textit{Nota.} " + nota +
                   "\n\\end{minipage}\n")
    cuerpo = re.sub(r"(?<![\w$-])-(?=\d)", "$-$", cuerpo)        # signo menos tipográfico
    (OUT_TEX / f"{nombre}.tex").write_text(CABECERA.format(v=V, src=src) + cuerpo, encoding="utf-8")


def leer_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ── Cohorte y particiones ──────────────────────────────────────────────────
def cohorte():
    f = pd.read_csv(RES_T / "flujo_cohorte.csv", dtype={"paso": str}).set_index("paso")
    src = RES_T / "flujo_cohorte.csv"
    for paso, clave in [("0", "mimic"), ("1", "edad"), ("2", "estancia24"), ("3", "uci"), ("4", "cohorte")]:
        cifra(f"adm_{clave}", f.loc[paso, "admisiones"], miles(f.loc[paso, "admisiones"]), src, f"paso {paso}",
              miles_en(f.loc[paso, "admisiones"]))
        if paso != "0":
            cifra(f"excl_{clave}", f.loc[paso, "excluidas_en_este_paso"], miles(f.loc[paso, "excluidas_en_este_paso"]),
                  src, f"paso {paso} excluidas")
    cifra("pac_uci", f.loc["3", "pacientes"], miles(f.loc["3", "pacientes"]), src, "paso 3 pacientes")
    cifra("pac_cohorte", f.loc["4", "pacientes"], miles(f.loc["4", "pacientes"]), src, "paso 4 pacientes",
          miles_en(f.loc["4", "pacientes"]))
    pos = f.loc["5", "admisiones"]
    cifra("positivos", pos, miles(pos), src, "paso 5", miles_en(pos))
    prev = 100 * pos / f.loc["4", "admisiones"]
    cifra("prevalencia_pct", prev, dec(prev, 2), src, "paso 5 / paso 4", dec_en(prev, 2))
    for paso, clave in [("4b", "excl_70703"), ("4c", "excl_con_cie9"), ("4d", "excl_sin_dx")]:
        cifra(clave, f.loc[paso, "admisiones"], miles(f.loc[paso, "admisiones"]), src, f"paso {paso}")
    pct_cie9 = 100 * f.loc["4", "excluidas_en_este_paso"] / f.loc["3", "admisiones"]
    cifra("pct_excluidas_cie9", pct_cie9, dec(pct_cie9, 1), src, "excluidas paso 4 / paso 3")

    e = pd.read_csv(RES_T / "correccion_etiqueta.csv").set_index("medida")["valor"]
    src_e = RES_T / "correccion_etiqueta.csv"
    for k in e.index:
        txt = dec(e[k], 2) if "pct" in k else miles(e[k])
        cifra(f"etiqueta_{k}", e[k], txt, src_e, k)

    s = pd.read_csv(SPL / "splits_summary.csv").set_index("split")
    src_s = SPL / "splits_summary.csv"
    nombres = {"train": "Entrenamiento", "val": "Validación", "test": "Prueba"}
    filas = []
    for sp in ("train", "val", "test"):
        r = s.loc[sp]
        cifra(f"n_{sp}", r.n_total, miles(r.n_total), src_s, f"{sp}.n_total")
        cifra(f"pos_{sp}", r.n_sacro, miles(r.n_sacro), src_s, f"{sp}.n_sacro")
        cifra(f"prev_{sp}", r.pct_sacro, dec(r.pct_sacro, 2), src_s, f"{sp}.pct_sacro")
        cifra(f"pac_{sp}", r.n_subjects, miles(r.n_subjects), src_s, f"{sp}.n_subjects")
        filas.append(f"{nombres[sp]} & {miles(r.n_total)} & {miles(r.n_subjects)} & {miles(r.n_sacro)} & "
                     f"{dec(r.pct_sacro, 2)} \\\\")
    neg, posit = s.loc["train", "n_total"] - s.loc["train", "n_sacro"], s.loc["train", "n_sacro"]
    cifra("scale_pos_weight", neg / posit, dec(neg / posit, 4), src_s, "(n_total - n_sacro) / n_sacro en train")
    escribir_tabla("particiones", rel(src_s), "\\begin{tabular}{lrrrr}\n\\toprule\n"
                   "\\textbf{Conjunto} & \\textbf{Admisiones} & \\textbf{Pacientes} & \\textbf{LPP sacra} & "
                   "\\textbf{Prevalencia (\\percentsign)} \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n")


# ── Variables de entrada ───────────────────────────────────────────────────
def variables():
    comp = pd.read_csv(RES_COMP / "tables" / "variables_entrada_resumen.csv")
    pri = pd.read_csv(RES / "tables" / "variables_entrada_resumen.csv").set_index("bloque")["variables"]
    filas = []
    for _, r in comp.iterrows():
        if r.bloque == "TOTAL":
            continue
        n_pri = int(pri.get(r.bloque, 0)) if r.bloque in pri.index else 0
        nombre = {"Comorbilidades CIE-10 (Charlson)": "Comorbilidades crónicas CIE-10",
                  "Comorbilidades CIE-10 (riesgo de LPP)": "Diagnósticos de alta CIE-10 (riesgo de LPP)",
                  "Estancia": "Duración de la estancia"}.get(r.bloque, r.bloque)
        disp = str(r.disponible_a_48h).replace("sí, con calificación", "sí, con salvedad")  # ronda 3
        filas.append(f"{nombre} & {disp} & {int(r.variables)} & {n_pri} \\\\")
    src_c = RES_COMP / "tables" / "variables_entrada_resumen.csv"
    for _, r in comp.iterrows():
        cifra(f"bloque_{r.bloque}", r.variables, str(int(r.variables)), src_c, f"{r.bloque}.variables")
    for b, n in pri.items():
        cifra(f"bloque_principal_{b}", n, str(int(n)), RES / "tables" / "variables_entrada_resumen.csv", f"{b}.variables")
    pv = RES_COMP / "tables" / "variables_entrada.csv"
    ve = pd.read_csv(pv)
    for bloque, clave in (("Signos vitales", "n_vitales_base"), ("Laboratorio", "n_labs_base")):
        bases = {v[:-5] for v in ve[ve.bloque == bloque].variable if v.endswith("_mean")}
        cifra(clave, len(bases), str(len(bases)), pv, f"variables *_mean del bloque {bloque}")
    tot_c = int(comp.set_index("bloque").loc["TOTAL", "variables"])
    tot_p = int(pri.loc["TOTAL"])
    cifra("n_var_completo", tot_c, str(tot_c), RES_COMP / "tables" / "variables_entrada_resumen.csv", "TOTAL")
    cifra("n_var_principal", tot_p, str(tot_p), RES / "tables" / "variables_entrada_resumen.csv", "TOTAL", str(tot_p))
    escribir_tabla("variables_entrada", f"{rel(RES_COMP / 'tables' / 'variables_entrada_resumen.csv')} y "
                   f"{rel(RES / 'tables' / 'variables_entrada_resumen.csv')}",
                   "\\begin{tabular}{P{5.4cm} P{2.6cm} r r}\n\\toprule\n\\textbf{Bloque} & \\textbf{Disponible a las 48 h} "
                   "& \\textbf{Modelo completo} & \\textbf{Modelo principal} \\\\\n\\midrule\n" + "\n".join(filas) +
                   f"\n\\midrule\nTotal & & {tot_c} & {tot_p} \\\\\n\\bottomrule\n\\end{{tabular}}\n")


# ── Tabla 1: características de la cohorte ─────────────────────────────────
def redondeo(x, n=0):
    """Redondeo aritmético (0,5 hacia arriba), no el bancario de Python."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(1).scaleb(-n)
    return str(Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)).replace(".", ",")


def p3(p):
    """p con 3 decimales para la tabla descriptiva; bajo 0,001 se escribe '< 0,001'."""
    return "$<$ 0,001" if float(p) < 0.001 else dec(p, 3)


# Las 17 comorbilidades crónicas del modelo, en el orden de CHARLSON_BINARIAS (src/ablation_study.py)
COMORBILIDADES_T1 = [
    ("myocardial_infarction", "Infarto agudo de miocardio"),
    ("heart_failure", "Insuficiencia cardíaca"),
    ("peripheral_vascular", "Enfermedad vascular periférica"),
    ("cerebrovascular", "Enfermedad cerebrovascular"),
    ("dementia", "Demencia"),
    ("copd", "Enfermedad pulmonar obstructiva crónica"),
    ("connective_tissue", "Enfermedad del tejido conectivo"),
    ("peptic_ulcer", "Úlcera péptica"),
    ("liver_mild", "Enfermedad hepática leve"),
    ("diabetes_uncomplicated", "Diabetes sin complicaciones"),
    ("diabetes_complicated", "Diabetes con complicaciones"),
    ("hemiplegia", "Hemiplejía"),
    ("renal_disease", "Enfermedad renal"),
    ("malignancy", "Neoplasia"),
    ("liver_severe", "Enfermedad hepática moderada o grave"),
    ("metastatic_cancer", "Tumor sólido metastásico"),
    ("aids_hiv", "VIH/sida"),
]


def tabla1():
    """Características de la cohorte, calculadas desde ml_features (solo lectura).

    Filas agrupadas por bloque; las que no entran al modelo principal van en un bloque propio.
    Variables continuas: mediana [RIC] y Mann-Whitney U.  Categóricas: porcentaje y chi cuadrado.
    """
    import duckdb
    from scipy import stats
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    df = con.sql("""
        SELECT subject_id, target_sacro, age_at_adm, is_female, braden_total,
               albumin_last, hemoglobin_last, creatinine_last, lactate_last,
               los_hosp_hours / 24.0 AS los_hosp_dias, los_icu_hours / 24.0 AS los_icu_dias,
               """ + ", ".join(c for c, _ in COMORBILIDADES_T1) + """,
               malnutrition, anemia, sepsis, coagulopathy, incontinence
        FROM ml_features""").df()
    con.close()
    g0, g1 = df[df.target_sacro == 0], df[df.target_sacro == 1]
    n0, n1 = len(g0), len(g1)
    src = "db/mimic4_lpp.duckdb (tabla ml_features)"
    cifra("t1_n_sin", n0, miles(n0), src, "admisiones con target_sacro = 0")
    cifra("t1_n_con", n1, miles(n1), src, "admisiones con target_sacro = 1")
    ambos = len(set(g0.subject_id) & set(g1.subject_id))
    cifra("t1_pacientes_ambos_grupos", ambos, miles(ambos), src, "pacientes con admisiones en ambos grupos")
    cifra("t1_pacientes_sin", g0.subject_id.nunique(), miles(g0.subject_id.nunique()), src, "pacientes con target_sacro = 0")
    cifra("t1_pacientes_con", g1.subject_id.nunique(), miles(g1.subject_id.nunique()), src, "pacientes con target_sacro = 1")

    registro, filas = [], []

    def bloque(titulo):
        filas.append(f"\\addlinespace\n\\multicolumn{{5}}{{l}}{{\\textbf{{{titulo}}}}} \\\\")

    def continua(etiqueta, col, n, faltantes=False):
        a, b = g0[col].dropna(), g1[col].dropna()
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        f = lambda v: f"{redondeo(v.median(), n)} [{redondeo(v.quantile(.25), n)}--{redondeo(v.quantile(.75), n)}]"
        f0, f1 = 100 * g0[col].isna().mean(), 100 * g1[col].isna().mean()
        falt = f"{dec(f0, 1)} / {dec(f1, 1)}" if faltantes else "--"
        filas.append(f"\\quad {etiqueta} & {f(a)} & {f(b)} & {falt} & {p3(p)} \\\\")
        registro.append({"variable": etiqueta, "sin_lpp_sacra": f(a), "con_lpp_sacra": f(b),
                         "faltantes_sin_pct": round(f0, 1), "faltantes_con_pct": round(f1, 1),
                         "p": p, "prueba": "Mann-Whitney U"})
        for g, v in (("sin", a), ("con", b)):
            for q, nom in ((.5, "mediana"), (.25, "q1"), (.75, "q3")):
                cifra(f"t1_{col}_{g}_{nom}", v.quantile(q), redondeo(v.quantile(q), n), src, f"{col} {nom} ({g} LPP sacra)")
        if faltantes:
            cifra(f"t1_{col}_faltantes_sin_pct", f0, dec(f0, 1), src, f"{col} faltante, sin LPP sacra")
            cifra(f"t1_{col}_faltantes_con_pct", f1, dec(f1, 1), src, f"{col} faltante, con LPP sacra")
            ft = 100 * df[col].isna().mean()
            cifra(f"t1_{col}_faltantes_total_pct", ft, dec(ft, 1), src, f"{col} faltante, toda la cohorte")

    def binaria(etiqueta, col, unidad=""):
        c0, c1 = g0[col].fillna(0).sum(), g1[col].fillna(0).sum()
        p = stats.chi2_contingency(np.array([[c0, n0 - c0], [c1, n1 - c1]]))[1]
        filas.append(f"\\quad {etiqueta}{unidad} & {dec(100 * c0 / n0, 1)} & {dec(100 * c1 / n1, 1)} & -- & {p3(p)} \\\\")
        registro.append({"variable": etiqueta, "sin_lpp_sacra": f"{100 * c0 / n0:.1f} %",
                         "con_lpp_sacra": f"{100 * c1 / n1:.1f} %", "p": p, "prueba": "chi cuadrado"})
        cifra(f"t1_{col}_sin_pct", 100 * c0 / n0, dec(100 * c0 / n0, 1), src, f"{col} = 1, sin LPP sacra")
        cifra(f"t1_{col}_con_pct", 100 * c1 / n1, dec(100 * c1 / n1, 1), src, f"{col} = 1, con LPP sacra")

    bloque("Demografía")
    continua("Edad (años)", "age_at_adm", 0)
    grupos = pd.cut(df.age_at_adm, [59, 74, 84, 200], labels=["60--74", "75--84", "85 o más"])
    tabla = pd.crosstab(grupos, df.target_sacro)
    p_edad = stats.chi2_contingency(tabla.to_numpy())[1]
    filas.append(f"\\quad Grupo etario (años; \\%) & & & -- & {p3(p_edad)} \\\\")
    for g in tabla.index:
        a, b = 100 * tabla.loc[g, 0] / n0, 100 * tabla.loc[g, 1] / n1
        filas.append(f"\\quad\\quad {g} & {dec(a, 1)} & {dec(b, 1)} & & \\\\")
        registro.append({"variable": f"Grupo etario {g}".replace("--", "-"), "sin_lpp_sacra": f"{a:.1f} %",
                         "con_lpp_sacra": f"{b:.1f} %", "p": p_edad, "prueba": "chi cuadrado 3 x 2"})
        cifra(f"t1_edad_{g}_sin_pct", a, dec(a, 1), src, f"grupo etario {g}, sin LPP sacra")
        cifra(f"t1_edad_{g}_con_pct", b, dec(b, 1), src, f"grupo etario {g}, con LPP sacra")
    binaria("Sexo femenino", "is_female", " (\\percentsign)")

    bloque("Escala de Braden (último registro en las primeras 48 h de UCI)")
    continua("Puntaje total", "braden_total", 0, faltantes=True)

    bloque("Laboratorios (último valor en las primeras 48 h de UCI)")
    continua("Albúmina (g/dL)", "albumin_last", 1, faltantes=True)
    continua("Hemoglobina (g/dL)", "hemoglobin_last", 1, faltantes=True)
    continua("Creatinina (mg/dL)", "creatinine_last", 2, faltantes=True)
    continua("Lactato (mmol/L)", "lactate_last", 1, faltantes=True)

    bloque("Comorbilidades crónicas (\\%; las 17 que entran al modelo)")
    for col, etiqueta in COMORBILIDADES_T1:
        binaria(etiqueta, col)
    # Celdas con menos de 10 admisiones: la tabla solo muestra porcentajes de grupos de 1.000 o más
    # admisiones, sin cruzar con otras variables, así que sigue siendo agregada.
    pocas = [(col, g, int(v[col].fillna(0).sum())) for col, _ in COMORBILIDADES_T1
             for g, v in (("sin", g0), ("con", g1)) if v[col].fillna(0).sum() < 10]
    pd.DataFrame(pocas, columns=["variable", "grupo", "admisiones"]).to_csv(
        RES / "tables" / "tabla1_celdas_menores_10.csv", index=False, encoding="utf-8")

    bloque("Diagnósticos de alta (\\percentsign) y estancia (no entran al modelo principal)")
    for etiqueta, col in (("Sepsis", "sepsis"), ("Desnutrición", "malnutrition"), ("Anemia", "anemia"),
                          ("Coagulopatía", "coagulopathy"), ("Incontinencia", "incontinence")):
        binaria(etiqueta, col)
    continua("Estancia hospitalaria (días)", "los_hosp_dias", 1)
    continua("Estancia en UCI (días)", "los_icu_dias", 1)

    out = RES / "tables" / "tabla1_cohorte.csv"
    pd.DataFrame(registro).to_csv(out, index=False, encoding="utf-8")
    filas[0] = filas[0].replace("\\addlinespace\n", "")
    nombre_t1 = dict(COMORBILIDADES_T1)
    grupo_t1 = {"sin": "sin LPP sacra", "con": "con LPP sacra"}
    nota_pocas = (" " + "; ".join(f"{nombre_t1[c]} tiene menos de 10 admisiones {grupo_t1[g]}" for c, g, _ in pocas) +
                  ", y se informa solo como porcentaje.") if pocas else ""
    notas = ("Mediana [rango intercuartílico] o porcentaje. N cuenta admisiones, no pacientes: "
             f"{miles(ambos)} pacientes tienen admisiones en ambos grupos. "
             "Faltantes: porcentaje de admisiones sin registro de la variable (sin LPP sacra / con LPP sacra); "
             "las medianas se calculan sobre los valores disponibles. "
             "Valores p de la prueba U de Mann-Whitney (variables continuas) y de $\\chi^2$ (porcentajes); "
             "ambas pruebas tratan las admisiones como independientes. "
             "Las comorbilidades son las 17 condiciones del índice de Charlson, que entran al modelo como variables "
             "binarias." + nota_pocas + " Estancias en días, con un decimal.")
    escribir_tabla("tabla1_cohorte", f"{src}; copia en {rel(out)}",
                   "\\begin{tabular}{P{6.6cm}cccc}\n\\toprule\n\\textbf{Variable} & "
                   f"\\shortstack{{\\textbf{{Sin LPP sacra}}\\\\(n = {miles(n0)})}} & "
                   f"\\shortstack{{\\textbf{{Con LPP sacra}}\\\\(n = {miles(n1)})}} & "
                   "\\shortstack{\\textbf{Faltantes}\\\\(\\percentsign)} & \\textbf{p} \\\\\n\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n", nota=notas)


# ── Rendimiento en prueba de los tres modelos ──────────────────────────────
def modelos(res=RES, sufijo="", version=None):
    p = res / "metrics_baseline.json"
    m = leer_json(p)
    filas = []
    for k in ("LR", "RF", "XGB"):
        t = m[k]["test"]
        assert t["youden_origen"] == "validacion"
        c = f"{k.lower()}{sufijo}"
        cifra(f"{c}_auroc", t["auroc"], dec(t["auroc"]), p, f"{k}.test.auroc", dec_en(t["auroc"]), version)
        cifra(f"{c}_auprc", t["auprc"], dec(t["auprc"]), p, f"{k}.test.auprc", dec_en(t["auprc"]), version)
        cifra(f"{c}_lift", t["auprc_lift"], dec(t["auprc_lift"], 2), p, f"{k}.test.auprc_lift",
              dec_en(t["auprc_lift"], 2), version)
        cifra(f"{c}_sens", t["sens_at_youden"], dec(t["sens_at_youden"], 3), p, f"{k}.test.sens_at_youden",
              dec_en(t["sens_at_youden"], 3), version)
        cifra(f"{c}_sens_pct", 100 * t["sens_at_youden"], dec(100 * t["sens_at_youden"], 1), p,
              f"{k}.test.sens_at_youden x 100", dec_en(100 * t["sens_at_youden"], 1), version)
        cifra(f"{c}_esp", t["spec_at_youden"], dec(t["spec_at_youden"], 3), p, f"{k}.test.spec_at_youden", None, version)
        cifra(f"{c}_alertados_pct", 100 * t["alert_rate"], dec(100 * t["alert_rate"], 1), p,
              f"{k}.test.alert_rate x 100", dec_en(100 * t["alert_rate"], 1), version)
        cifra(f"{c}_vpp", t["ppv_at_youden"], dec(t["ppv_at_youden"], 3), p, f"{k}.test.ppv_at_youden", None, version)
        cifra(f"{c}_vpp_pct", 100 * t["ppv_at_youden"], dec(100 * t["ppv_at_youden"], 1), p,
              f"{k}.test.ppv_at_youden x 100", None, version)
        cifra(f"{c}_esp_pct", 100 * t["spec_at_youden"], dec(100 * t["spec_at_youden"], 1), p,
              f"{k}.test.spec_at_youden x 100", None, version)
        cifra(f"{c}_nne", t["nne_at_youden"], dec(t["nne_at_youden"], 1), p, f"{k}.test.nne_at_youden",
              dec_en(t["nne_at_youden"], 1), version)
        cifra(f"{c}_umbral", t["youden_thr"], dec(t["youden_thr"], 4), p, f"{k}.test.youden_thr", None, version)
        cifra(f"{c}_alertados_val_pct", 100 * m[k]["val"]["alert_rate"], dec(100 * m[k]["val"]["alert_rate"], 1),
              p, f"{k}.val.alert_rate x 100", None, version)
        cifra(f"{c}_cv_auprc", m[k]["cv"]["cv_auprc_mean"], dec(m[k]["cv"]["cv_auprc_mean"]), p,
              f"{k}.cv.cv_auprc_mean", None, version)
        cifra(f"{c}_cv_auprc_sd", m[k]["cv"]["cv_auprc_std"], dec(m[k]["cv"]["cv_auprc_std"]), p,
              f"{k}.cv.cv_auprc_std", None, version)
        for q in ("tp", "fp", "fn", "tn"):
            cifra(f"{c}_{q}", t[q], miles(t[q]), p, f"{k}.test.{q}", None, version)
        filas.append(f"{NOMBRE[k]} & {dec(t['auroc'])} & {dec(t['auprc'])} & {dec(t['auprc_lift'], 2)} & "
                     f"{dec(100 * t['sens_at_youden'], 1)} & {dec(100 * t['alert_rate'], 1)} & "
                     f"{dec(100 * t['ppv_at_youden'], 1)} & {dec(t['nne_at_youden'], 1)} \\\\")
    prev = m["XGB"]["test"]["prevalencia"]
    cifra(f"prev_test_frac{sufijo}", prev, dec(prev, 4), p, "XGB.test.prevalencia", None, version)
    if not sufijo:
        cifra("xgb_auroc_2d", m["XGB"]["test"]["auroc"], dec(m["XGB"]["test"]["auroc"], 2), p, "XGB.test.auroc, 2 decimales")
        cifra("xgb_auprc_2d", m["XGB"]["test"]["auprc"], dec(m["XGB"]["test"]["auprc"], 2), p, "XGB.test.auprc, 2 decimales")
    if sufijo:
        return
    escribir_tabla("modelos_prueba", rel(p),
                   "\\begin{tabular}{lccccccc}\n\\toprule\n\\textbf{Modelo} & \\textbf{AUROC} & \\textbf{AUPRC} & "
                   "\\textbf{AUPRC/prev.} & \\textbf{Sens. (\\percentsign)} & \\textbf{\\% con alerta} & \\textbf{VPP (\\percentsign)} & "
                   "\\textbf{NNE} \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota=f"AUPRC/prev.: razón entre el AUPRC y la prevalencia de prueba ({dec(100 * prev, 2)}\\,\\%). "
                   "Sens.: sensibilidad; \\% con alerta: proporción de pacientes con alerta; VPP: valor predictivo "
                   "positivo; NNE: número necesario a evaluar. Las cuatro últimas columnas corresponden al umbral de "
                   "Youden elegido en validación.")
    t = m["XGB"]["test"]
    escribir_tabla("matriz_xgb", rel(p),
                   "\\begin{tabular}{lcc}\n\\toprule\n & \\textbf{Alerta} & \\textbf{Sin alerta} \\\\\n\\midrule\n"
                   f"\\textbf{{Con LPP sacra}} & VP = {miles(t['tp'])} & FN = {miles(t['fn'])} \\\\\n"
                   f"\\textbf{{Sin LPP sacra}} & FP = {miles(t['fp'])} & VN = {miles(t['tn'])} \\\\\n"
                   "\\bottomrule\n\\end{tabular}\n",
                   nota="VP: verdaderos positivos; FN: falsos negativos; FP: falsos positivos; VN: verdaderos negativos.")


def carga_fija():
    p = RES / "tables" / "punto_operativo_carga_fija.csv"
    d = pd.read_csv(p)
    filas = []
    for carga, g in d.groupby("carga_objetivo"):
        g = g.set_index("modelo")
        celdas = []
        for k in ("LR", "RF", "XGB"):
            r = g.loc[k]
            celdas.append(f"{miles(r.detectados)} & {dec(100 * r.sensibilidad_prueba, 1)}")
            cifra(f"carga{int(100 * carga)}_{k.lower()}_detectados", r.detectados, miles(r.detectados), p,
                  f"{k} carga {carga} detectados")
            cifra(f"carga{int(100 * carga)}_{k.lower()}_sens_pct", 100 * r.sensibilidad_prueba,
                  dec(100 * r.sensibilidad_prueba, 1), p, f"{k} carga {carga} sensibilidad x 100")
            cifra(f"carga{int(100 * carga)}_{k.lower()}_alertados_pct", 100 * r.alertados_prueba,
                  dec(100 * r.alertados_prueba, 1), p, f"{k} carga {carga} alertados x 100")
        filas.append(f"{int(round(100 * carga))} & " + " & ".join(celdas) + " \\\\")
    cifra("positivos_test_carga", d.positivos.iloc[0], miles(d.positivos.iloc[0]), p, "positivos")
    escribir_tabla("carga_fija", rel(p),
                   "\\begin{tabular}{lcccccc}\n\\toprule\n & \\multicolumn{2}{c}{\\textbf{Regresión logística}} & "
                   "\\multicolumn{2}{c}{\\textbf{Bosque aleatorio}} & \\multicolumn{2}{c}{\\textbf{XGBoost}} \\\\\n"
                   "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
                   "\\textbf{\\% con alerta} & \\textbf{Casos} & \\textbf{Sens. (\\percentsign)} & \\textbf{Casos} & "
                   "\\textbf{Sens. (\\percentsign)} & \\textbf{Casos} & \\textbf{Sens. (\\percentsign)} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota=f"\\% con alerta: fracción de pacientes que recibe alerta; el umbral que la produce se fija en "
                   f"validación. Casos: positivos de prueba detectados, de {miles(d.positivos.iloc[0])}. Sens.: sensibilidad.")


# ── Ablación (CV repetida 5 x 5) ───────────────────────────────────────────
ETIQ_ABL = {"M1": "M1: solo Braden", "M2": "M2: sin Braden", "M3": "M3: modelo principal",
            "M6": "M6: sin comorbilidades"}


def ablacion():
    """Ablación con el mismo protocolo que los contrastes: CV repetida 5 x 5 (src/analisis_version_final.py)."""
    p = RES / "tables" / "ablacion_cv_repetida.csv"
    d = pd.read_csv(p)
    filas = []
    for _, r in d.iterrows():
        c = r.configuracion.lower()
        cifra(f"abl_{c}_n", r.n_variables, str(int(r.n_variables)), p, f"{r.configuracion} n_variables")
        for col in ("cv_auprc_media", "cv_auprc_sd", "cv_auroc_media", "cv_auroc_sd", "test_auprc", "test_auroc"):
            cifra(f"abl_{c}_{col}", r[col], dec(r[col]), p, f"{r.configuracion} {col}")
        cifra(f"abl_{c}_razon", r.test_razon_auprc_prevalencia, dec(r.test_razon_auprc_prevalencia, 2), p,
              f"{r.configuracion} test_razon_auprc_prevalencia")
        filas.append(f"{ETIQ_ABL[r.configuracion]} & {int(r.n_variables)} & {dec(r.cv_auprc_media)} $\\pm$ "
                     f"{dec(r.cv_auprc_sd)} & {dec(r.cv_auroc_media)} $\\pm$ {dec(r.cv_auroc_sd)} & "
                     f"{dec(r.test_auprc)} & {dec(r.test_auroc)} \\\\")
    escribir_tabla("ablacion", rel(p),
                   "\\begin{tabular}{lccccc}\n\\toprule\n & & \\multicolumn{2}{c}{\\textbf{Validación cruzada 5 $\\times$ 5}} & "
                   "\\multicolumn{2}{c}{\\textbf{Prueba}} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
                   "\\textbf{Configuración} & \\textbf{Variables} & \\textbf{AUPRC} & \\textbf{AUROC} & "
                   "\\textbf{AUPRC} & \\textbf{AUROC} \\\\\n\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Validación cruzada 5 $\\times$ 5: media $\\pm$ desviación estándar en los 25 pliegues de la "
                   "validación cruzada repetida. Prueba: conjunto de prueba.")
    pc = RES / "tables" / "ablacion_cv_repetida_contrastes.csv"
    for _, r in pd.read_csv(pc).iterrows():
        c = f"abl55_{r.comparacion.replace(' vs ', '__')}_{r.metrica.lower()}"
        cifra(f"{c}_delta", r.diferencia_media, dec(r.diferencia_media), pc, f"{r.comparacion} {r.metrica} diferencia_media")
        cifra(f"{c}_t", r.t_sin_corregir, dec(r.t_sin_corregir, 2), pc, f"{r.comparacion} {r.metrica} t_sin_corregir")
        cifra(f"{c}_tc", r.t_corregido, dec(r.t_corregido, 2), pc, f"{r.comparacion} {r.metrica} t_corregido")
        cifra(f"{c}_p", r.p_sin_corregir, pval(r.p_sin_corregir), pc, f"{r.comparacion} {r.metrica} p_sin_corregir")
        cifra(f"{c}_pc", r.p_corregido, pval(r.p_corregido), pc, f"{r.comparacion} {r.metrica} p_corregido")
        cifra(f"{c}_ic_inf", r.ic95_cor_inf, dec(r.ic95_cor_inf), pc, f"{r.comparacion} {r.metrica} ic95_cor_inf")
        cifra(f"{c}_ic_sup", r.ic95_cor_sup, dec(r.ic95_cor_sup), pc, f"{r.comparacion} {r.metrica} ic95_cor_sup")
    # DeLong y bootstrap del modelo principal contra M1 (sobre prueba; no se corrigen)
    pj = RES / "ablation_braden.json"
    a = leer_json(pj)
    for mname in ("M1_Braden", "M2_noBraden", "M3_Completo", "M6_sinBinarias"):
        cv = a["results"][f"{mname}_XGB"]["cv"]
        c = mname.split("_")[0].lower()
        cifra(f"abl_{c}_cv5_auprc", cv["cv_auprc_mean"], dec(cv["cv_auprc_mean"]), pj, f"{mname}_XGB.cv.cv_auprc_mean")
    st = a["statistical_tests"]["M3_Completo_XGB_vs_M1_Braden_XGB"]
    cifra("delong_m3_m1_delta", st["delong_delta_auc"], dec(st["delong_delta_auc"]), pj, "M3 vs M1 delong_delta_auc")
    cifra("delong_m3_m1_p", st["delong_p"], pval(st["delong_p"]), pj, "M3 vs M1 delong_p")
    cifra("boot_m3_m1_delta", st["boot_delta_auprc"], dec(st["boot_delta_auprc"]), pj, "M3 vs M1 boot_delta_auprc")
    cifra("boot_m3_m1_ic_inf", st["boot_ci_lower"], dec(st["boot_ci_lower"]), pj, "M3 vs M1 boot_ci_lower")
    cifra("boot_m3_m1_ic_sup", st["boot_ci_upper"], dec(st["boot_ci_upper"]), pj, "M3 vs M1 boot_ci_upper")
    cifra("boot_m3_m1_p", st["boot_p"], pval(st["boot_p"]), pj, "M3 vs M1 boot_p")


# ── Pacientes con más de una admisión ──────────────────────────────────────
def pacientes_unicos():
    """Modelo principal y M1 sobre la primera admisión de cada paciente, y bootstrap por paciente."""
    p = RES / "tables" / "sensibilidad_pacientes_unicos.csv"
    d = pd.read_csv(p)
    filas = []
    for i, (_, r) in enumerate(d.iterrows()):
        c = ("todas" if r.conjunto.startswith("todas") else "primera") + "_" + r.modelo[:2].lower()
        cifra(f"pu_{c}_n", r.n_admisiones, miles(r.n_admisiones), p, f"{r.conjunto} n_admisiones")
        cifra(f"pu_{c}_pos", r.positivos, miles(r.positivos), p, f"{r.conjunto} positivos")
        cifra(f"pu_{c}_prev_pct", 100 * r.prevalencia, dec(100 * r.prevalencia, 2), p, f"{r.conjunto} prevalencia x 100")
        cifra(f"pu_{c}_auroc", r.auroc, dec(r.auroc), p, f"{r.conjunto} {r.modelo} auroc")
        cifra(f"pu_{c}_auprc", r.auprc, dec(r.auprc), p, f"{r.conjunto} {r.modelo} auprc")
        cifra(f"pu_{c}_razon", r.razon_auprc_prevalencia, dec(r.razon_auprc_prevalencia, 2), p,
              f"{r.conjunto} {r.modelo} razon_auprc_prevalencia")
        conj = r.conjunto[0].upper() + r.conjunto[1:] if i % 2 == 0 else ""
        if i == 2:
            filas.append("\\addlinespace")
        filas.append(f"{conj} & {r.modelo.replace('M3 (modelo principal)', 'Modelo principal (M3)')} & "
                     f"{miles(r.n_admisiones) if i % 2 == 0 else ''} & {miles(r.positivos) if i % 2 == 0 else ''} & "
                     f"{dec(r.auroc)} & {dec(r.auprc)} & {dec(r.razon_auprc_prevalencia, 2)} \\\\")
    escribir_tabla("pacientes_unicos", rel(p),
                   "\\begin{tabular}{P{3.0cm}P{2.6cm}ccccc}\n\\toprule\n\\textbf{Conjunto de prueba} & \\textbf{Modelo} & "
                   "\\textbf{Admisiones} & \\textbf{Positivos} & \\textbf{AUROC} & \\textbf{AUPRC} & "
                   "\\textbf{AUPRC/prev.} \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Positivos: admisiones con LPP sacra. AUPRC/prev.: razón entre el AUPRC y la prevalencia del "
                   "conjunto. Los modelos no se reentrenaron.")
    pb = RES / "tables" / "bootstrap_conglomerados.csv"
    b = pd.read_csv(pb)
    nombres = {"admisión": "Admisión", "paciente (conglomerado)": "Paciente (conglomerado)",
               "admisión = paciente": "Paciente (una admisión por paciente)"}
    filas = []
    for _, r in b.iterrows():
        c = {"admisión": "adm", "paciente (conglomerado)": "pac", "admisión = paciente": "primera"}[r.unidad_remuestreo]
        cifra(f"boot_{c}_delta_obs", r.delta_auprc_observado, dec(r.delta_auprc_observado), pb, f"{r.unidad_remuestreo} delta_auprc_observado")
        cifra(f"boot_{c}_delta", r.delta_auprc_media_boot, dec(r.delta_auprc_media_boot), pb, f"{r.unidad_remuestreo} delta_auprc_media_boot")
        cifra(f"boot_{c}_ic_inf", r.ic95_inf, dec(r.ic95_inf), pb, f"{r.unidad_remuestreo} ic95_inf")
        cifra(f"boot_{c}_ic_sup", r.ic95_sup, dec(r.ic95_sup), pb, f"{r.unidad_remuestreo} ic95_sup")
        cifra(f"boot_{c}_unidades", r.n_unidades, miles(r.n_unidades), pb, f"{r.unidad_remuestreo} n_unidades")
        filas.append(f"{r.conjunto[0].upper() + r.conjunto[1:]} & {nombres[r.unidad_remuestreo]} & {miles(r.n_unidades)} & "
                     f"{dec(r.delta_auprc_observado)} & [{dec(r.ic95_inf)}; {dec(r.ic95_sup)}] \\\\")
    cifra("boot_remuestreos", b.remuestreos.iloc[0], miles(b.remuestreos.iloc[0]), pb, "remuestreos")
    escribir_tabla("bootstrap_conglomerados", rel(pb),
                   "\\begin{tabular}{P{4.2cm}P{4.6cm}ccc}\n\\toprule\n\\textbf{Conjunto de prueba} & \\textbf{Unidad de remuestreo} & "
                   "\\textbf{Unidades} & $\\boldsymbol{\\Delta}$\\textbf{AUPRC} & \\textbf{IC 95\\,\\%} \\\\\n\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota=f"$\\Delta$AUPRC: AUPRC del modelo principal menos el de M1. IC 95\\,\\%: intervalo de percentiles "
                   f"de {miles(b.remuestreos.iloc[0])} remuestreos.")


# ── Contrastes con t corregido (CV 5 x 5) ──────────────────────────────────
ETIQ_C = {
    "XGB_M3 vs XGB_M1_Braden": "Modelo principal (M3) vs M1",
    "XGB_M3 vs Braden_crudo": "Modelo principal (M3) vs puntaje de Braden",
    "XGB_M1_Braden vs Braden_crudo": "M1 vs puntaje de Braden",
    "M2 vs M1": "M2 (sin Braden) vs M1",
    "M3 vs M6": "Modelo principal (M3) vs M6 (sin comorbilidades)",
    "XGB_M3 vs LR_M3": "XGBoost vs regresión logística",
    "XGB_M3 vs RF_M3": "XGBoost vs bosque aleatorio",
    "RF_M3 vs LR_M3": "Bosque aleatorio vs regresión logística",
}


def contrastes():
    p = RES / "tables" / "contraste_cv_repetida.csv"
    d = pd.read_csv(p)
    filas = []
    for _, r in d[d.metrica == "AUPRC"].iterrows():
        if r.comparacion not in ETIQ_C:
            continue
        c = r.comparacion.replace(" vs ", "__")
        cifra(f"cv55_{c}_delta", r.diferencia_media, dec(r.diferencia_media), p, f"{r.comparacion} AUPRC diferencia_media",
              dec_en(r.diferencia_media))
        cifra(f"cv55_{c}_t", r.t_sin_corregir, dec(r.t_sin_corregir, 2), p, f"{r.comparacion} t_sin_corregir")
        cifra(f"cv55_{c}_tc", r.t_corregido, dec(r.t_corregido, 2), p, f"{r.comparacion} t_corregido", dec_en(r.t_corregido, 2))
        cifra(f"cv55_{c}_p", r.p_sin_corregir, pval(r.p_sin_corregir), p, f"{r.comparacion} p_sin_corregir")
        cifra(f"cv55_{c}_pc", r.p_corregido, pval(r.p_corregido), p, f"{r.comparacion} p_corregido",
              pval(r.p_corregido).replace(",", "."))   # ronda 3: el Abstract cita el p corregido
        cifra(f"cv55_{c}_ic_inf", r.ic95_cor_inf, dec(r.ic95_cor_inf), p, f"{r.comparacion} ic95_cor_inf")
        cifra(f"cv55_{c}_ic_sup", r.ic95_cor_sup, dec(r.ic95_cor_sup), p, f"{r.comparacion} ic95_cor_sup")
        cifra(f"cv55_{c}_media_a", r.media_a, dec(r.media_a), p, f"{r.comparacion} media_a", dec_en(r.media_a))
        cifra(f"cv55_{c}_media_b", r.media_b, dec(r.media_b), p, f"{r.comparacion} media_b", dec_en(r.media_b))
        filas.append(f"{ETIQ_C[r.comparacion]} & {dec(r.diferencia_media)} & {dec(r.t_sin_corregir, 2)} & "
                     f"{pval(r.p_sin_corregir)} & {dec(r.t_corregido, 2)} & {pval(r.p_corregido)} & "
                     f"[{dec(r.ic95_cor_inf)}; {dec(r.ic95_cor_sup)}] \\\\")
    # Contrastes de la ablación, en los mismos pliegues (src/analisis_version_final.py)
    pa = RES / "tables" / "ablacion_cv_repetida_contrastes.csv"
    extra = []
    for _, r in pd.read_csv(pa).iterrows():
        if r.metrica == "AUPRC" and r.comparacion in ETIQ_C:
            extra.append(f"{ETIQ_C[r.comparacion]} & {dec(r.diferencia_media)} & {dec(r.t_sin_corregir, 2)} & "
                         f"{pval(r.p_sin_corregir)} & {dec(r.t_corregido, 2)} & {pval(r.p_corregido)} & "
                         f"[{dec(r.ic95_cor_inf)}; {dec(r.ic95_cor_sup)}] \\\\")
    # D8 (ronda 3): las tres comparaciones entre algoritmos se informan solo en la Tabla de algoritmos;
    # sus cifras siguen registradas arriba para el texto.
    filas = filas[:3] + extra
    r0 = d.iloc[0]
    k_tot = int(r0.k_total)
    fac = (1 / k_tot + r0.razon_n2_n1) / (1 / k_tot)
    cifra("cv55_razon_n2_n1", r0.razon_n2_n1, dec(r0.razon_n2_n1, 2), p, "razon_n2_n1")
    cifra("cv55_factor_varianza", fac, dec(fac, 2), p, "(1/k + n2/n1) / (1/k)")
    p5 = RES / "tables" / "contraste_pareado_corregido.csv"
    if p5.exists():
        d5 = pd.read_csv(p5)
        cifra("cv5_factor_varianza", d5.factor_varianza.iloc[0], dec(d5.factor_varianza.iloc[0], 2), p5, "factor_varianza")
        cifra("cv5_gl", d5.gl.iloc[0], str(int(d5.gl.iloc[0])), p5, "gl")
    if p5.exists():
        corto = {"M3 completo vs M1 solo Braden (XGB)": "m3_m1", "M3 completo (XGB) vs Braden crudo": "m3_crudo",
                 "M1 solo Braden (XGB) vs Braden crudo": "m1_crudo", "M2 sin Braden vs M1 solo Braden (XGB)": "m2_m1",
                 "M3 completo vs M4 sin sepsis (XGB)": "m3_m4", "XGBoost vs regresión logística (M3)": "xgb_lr"}
        for _, r in d5.iterrows():
            if r.comparacion not in corto:
                continue
            c = f"cv5_{corto[r.comparacion]}_{r.metrica.lower()}"
            for col, n in (("diferencia_media", 4), ("t_sin_corregir", 2), ("t_corregido", 2)):
                cifra(f"{c}_{col}", r[col], dec(r[col], n), p5, f"{r.comparacion} {r.metrica} {col}")
            for col in ("p_sin_corregir", "p_corregido"):
                cifra(f"{c}_{col}", r[col], pval(r[col]), p5, f"{r.comparacion} {r.metrica} {col}")
    gl = int(d.gl.iloc[0])
    cifra("cv55_gl", gl, str(gl), p, "gl")
    cifra("cv55_k", int(d.k_total.iloc[0]), str(int(d.k_total.iloc[0])), p, "k_total")
    escribir_tabla("contrastes_cv55", rel(p),
                   "\\begin{tabular}{P{4.6cm}cccccc}\n\\toprule\n\\textbf{Comparación (AUPRC)} & $\\boldsymbol{\\Delta}$ & "
                   "\\textbf{t} & \\textbf{p} & \\textbf{t corr.} & \\textbf{p corr.} & \\textbf{IC 95\\,\\% corr.} \\\\\n"
                   "\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota=f"Validación cruzada repetida 5 $\\times$ 5: {k_tot} pares y {gl} grados de libertad. $\\Delta$: "
                   "diferencia media de AUPRC (primero menos segundo). t y p: t pareado sin corregir. t corr., p corr. e "
                   f"IC 95\\,\\% corr.: con la corrección de Nadeau y Bengio, que multiplica la varianza por {dec(fac, 2)}.")


def algoritmos():
    """Los tres algoritmos en AUPRC y AUROC (CV 5 x 5, t corregido): sustenta la decisión D8."""
    p = RES / "tables" / "contraste_cv_repetida.csv"
    d = pd.read_csv(p)
    d = d[d.pregunta == "selección de algoritmo"]
    filas = []
    for _, r in d.iterrows():
        c = r.comparacion.replace(" vs ", "__")
        if r.metrica == "AUROC":          # las de AUPRC ya las registra contrastes()
            for col, n in (("media_a", 4), ("media_b", 4), ("diferencia_media", 4), ("t_corregido", 2)):
                cifra(f"cv55auroc_{c}_{col}", r[col], dec(r[col], n), p, f"{r.comparacion} AUROC {col}")
            cifra(f"cv55auroc_{c}_pc", r.p_corregido, pval(r.p_corregido), p, f"{r.comparacion} AUROC p_corregido")
        # Las filas de AUPRC repiten tres contrastes de la Tabla de contrastes, pero solo aquí están las medias
        # (0,2269 y 0,2278); quitarlas haría desaparecer cifras existentes (DECISIONES_PENDIENTES.md, punto 22).
        filas.append(f"{ETIQ_C[r.comparacion]} & {r.metrica} & {dec(r.media_a)} & {dec(r.media_b)} & "
                     f"{dec(r.diferencia_media)} & {dec(r.t_corregido, 2)} & {pval(r.p_corregido)} \\\\")
    escribir_tabla("algoritmos_cv55", rel(p),
                   "\\begin{tabular}{P{4.6cm}cccccc}\n\\toprule\n\\textbf{Comparación (A vs B)} & \\textbf{Métrica} & "
                   "\\textbf{Media A} & \\textbf{Media B} & $\\boldsymbol{\\Delta}$ & \\textbf{t corr.} & "
                   "\\textbf{p corr.} \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Media A y Media B: media de la métrica en los 25 pliegues. $\\Delta$: media de A menos media de B. "
                   "t corr. y p corr.: t pareado con la corrección de Nadeau y Bengio y su valor p.")


def calibracion_modelos():
    """Calibración de los tres algoritmos, sin calibrar y con Platt ajustado en validación."""
    p = RES / "calibracion_utilidad.json"
    mods = leer_json(p)["modelos"]
    pc = RES / "llm" / "calibradores.json"
    umb = leer_json(pc)["modelos"] if pc.exists() else {}
    filas = []
    for k in ("LR", "RF", "XGB"):
        sc, pl = mods[k]["calibracion"]["sin_calibrar"], mods[k]["calibracion"]["platt"]
        vals = [("sin_media", sc["prob_media_predicha"], 4), ("sin_pendiente", sc["pendiente_calibracion"], 3),
                ("platt_media", pl["prob_media_predicha"], 4), ("platt_pendiente", pl["pendiente_calibracion"], 3),
                ("platt_brier", pl["brier"], 4)]
        for nombre, v, n in vals:
            cifra(f"calm_{k}_{nombre}", v, dec(v, n), p, f"{k} {nombre}")
        if k in umb:
            u = 100 * umb[k]["umbral_calibrado"]
            cifra(f"calm_{k}_umbral_pct", u, dec(u, 1), pc, f"{k} umbral_calibrado x 100")
        filas.append(f"{NOMBRE[k]} & " + " & ".join(dec(v, n) for _, v, n in vals) + " \\\\")
    escribir_tabla("calibracion_modelos", rel(p),
                   "\\begin{tabular}{lccccc}\n\\toprule\n & \\multicolumn{2}{c}{\\textbf{Sin calibrar}} & "
                   "\\multicolumn{3}{c}{\\textbf{Platt (ajustado en validación)}} \\\\\n"
                   "\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}\n\\textbf{Modelo} & \\textbf{Media} & \\textbf{Pendiente} & "
                   "\\textbf{Media} & \\textbf{Pendiente} & \\textbf{Brier} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Media: probabilidad media predicha; la fracción observada de casos es "
                   f"{dec(mods['XGB']['calibracion']['sin_calibrar']['fraccion_observada'])}. Pendiente: pendiente de "
                   "calibración (1 indica calibración perfecta). Brier: error cuadrático medio de la probabilidad.")


def literatura():
    """Cifras de estudios publicados que cita el estado del arte (capítulo 2).  Cada una se verificó
    en la fuente publicada el 2026-11-12; el archivo de respaldo es la entrada bibliográfica."""
    bib = ROOT / "INFORME SEMINARIO TITULO FINAL" / "ref_bib.bib"
    datos = [("alderden2018", "pacientes", 6376, "6.376"), ("alderden2018", "auroc", 0.79, "0,79"),
             ("cramer2019", "admisiones", 50851, "50.851"), ("cramer2019", "horas", 24, "24"),
             ("cramer2019", "precision_braden", 0.09, "0,09"), ("cramer2019", "recobrado_braden", 0.50, "0,50"),
             ("ladiosmartin2020", "pacientes", 6694, "6.694"), ("ladiosmartin2020", "prospectiva", 2417, "2.417"),
             ("sin2022", "exactitud_pct", 96, "96"),
             ("padula2024", "hospitalizaciones", 35001, "35.001"), ("padula2024", "auroc", 0.72, "0,72"),
             ("padula2024", "auroc_habitual", 0.52, "0,52"),
             ("alderden2024", "pacientes", 28395, "28.395"), ("alderden2024", "incidencia_pct", 4.9, "4,9"),
             ("alderden2024", "auroc", 0.80, "0,80"), ("alderden2024", "horas", 48, "48"),
             ("nguyen2025", "variables", 35, "35"), ("nguyen2025", "auroc_min", 0.83, "0,83"),
             ("nguyen2025", "auroc_max", 0.85, "0,85"),
             ("qu2022", "estudios", 25, "25"), ("qu2022", "participantes", 237397, "237.397"),
             ("alves2025", "estudios", 14, "14")]
    for clave, campo, v, txt in datos:
        cifra(f"lit_{clave}_{campo}", v, txt, bib, f"{clave}: {campo} (verificado en la fuente el 2026-11-12)",
              version="referencia")
    # Tabla de revisiones (ronda 2): datos del resumen publicado de cada revisión, leído en Europe PMC el
    # 2026-11-18 (Qu 2022, PMID 36387440; Dweekat 2023, PMID 36613118; Pei 2023, PMID 37340520;
    # Toffaha 2023, PMID 37295900; Alves 2025, PMID 40338264).
    revisiones = [("qu2022", "auc_rf", 0.95, "0,95"), ("qu2022", "auc_rf_inf", 0.93, "0,93"),
                  ("qu2022", "auc_rf_sup", 0.97, "0,97"), ("qu2022", "auc_dt_svm", 0.88, "0,88"),
                  ("qu2022", "auc_lr", 0.84, "0,84"), ("qu2022", "auc_nn", 0.82, "0,82"),
                  ("dweekat2023revision", "estudios", 90, "90"), ("dweekat2023revision", "antes_pct", 48, "48"),
                  ("dweekat2023revision", "al_ocurrir_pct", 16, "16"), ("dweekat2023revision", "despues_pct", 36, "36"),
                  ("dweekat2023revision", "especialidades", 16, "16"),
                  ("pei2023", "estudios", 18, "18"), ("pei2023", "metaanalisis", 14, "14"), ("pei2023", "auc", 0.94, "0,94"),
                  ("pei2023", "sensibilidad", 0.79, "0,79"), ("pei2023", "especificidad", 0.87, "0,87"),
                  ("toffaha2023", "incluidos", 39, "39"), ("toffaha2023", "encontrados", 319, "319"),
                  ("toffaha2023", "ia", 27, "27"), ("toffaha2023", "apoyo_decision", 12, "12"),
                  ("toffaha2023", "eeuu_pct", 40, "40"), ("alves2025", "variables_max", 86, "86"),
                  # Literatura 2024-2026 agregada el 2026-11-18 (Europe PMC y Crossref; PMID 39913541, 39073235,
                  # 39992749, 40428232, 41466406 y 41606067)
                  ("hillier2025", "revisiones", 26, "26"), ("hillier2025", "exactitud", 19, "19"),
                  ("hillier2025", "herramientas", 70, "70"), ("hillier2025", "escalas", 39, "39"),
                  ("hillier2025", "modelos_ml", 31, "31"), ("hillier2025", "sens_min", 53, "53"),
                  ("hillier2025", "sens_max", 97, "97"), ("hillier2025", "esp_min", 46, "46"),
                  ("hillier2025", "esp_max", 84, "84"),
                  ("ma2025", "estudios", 62, "62"), ("ma2025", "modelos", 99, "99"), ("ma2025", "auc_min", 0.70, "0,70"),
                  ("ma2025", "auc_max_des", 0.99, "0,99"), ("ma2025", "auc_max_val", 0.98, "0,98"),
                  ("xu2026", "incluidos", 25, "25"), ("xu2026", "encontrados", 837, "837"), ("xu2026", "modelos", 32, "32"),
                  ("xu2026", "participantes", 26142, "26.142"), ("xu2026", "auc_min", 0.702, "0,702"),
                  ("xu2026", "auc_max", 0.984, "0,984"), ("xu2026", "incidencia_min", 4.1, "4,1"),
                  ("xu2026", "incidencia_max", 41.75, "41,75"), ("xu2026", "un_centro_pct", 88, "88"),
                  ("kahveci2025", "pacientes", 200, "200"), ("kahveci2025", "exactitud_pct", 99, "99"),
                  ("kahveci2025", "auc", 1.00, "1,00"),
                  ("cheng2025", "pacientes", 12222, "12.222"), ("cheng2025", "externa", 355, "355"),
                  ("cheng2025", "edad", 60, "60"), ("cheng2025", "auc_interno", 0.857, "0,857"),
                  ("cheng2025", "auc_externo", 0.783, "0,783"),
                  ("barriga2026", "pacientes", 446, "446"), ("barriga2026", "auc_pct", 82.4, "82,4")]
    for clave, campo, v, txt in revisiones:
        cifra(f"lit_{clave}_{campo}", v, txt, bib, f"{clave}: {campo} (resumen publicado, Europe PMC, 2026-11-18)",
              version="referencia")
    # Ronda 3 (2026-11-20): resumen publicado en Europe PMC (Labeau 2021, PMID 33034686; Hyun 2013,
    # PMID 24186823; Wei 2020, PMID 31985893).
    ronda3 = [("labeau2021", "ucis", 1117, "1.117"), ("labeau2021", "paises", 90, "90"),
              ("labeau2021", "prevalencia_pct", 26.6, "26,6"), ("labeau2021", "sacro_pct", 37, "37"),
              ("hyun2013", "pacientes", 7790, "7.790"), ("hyun2013", "corte", 16, "16"),
              ("hyun2013", "sensibilidad", 0.954, "0,954"), ("hyun2013", "especificidad", 0.207, "0,207"),
              ("wei2020", "estudios", 11, "11"), ("wei2020", "sensibilidad", 0.89, "0,89"),
              ("wei2020", "especificidad", 0.28, "0,28"),
              ("martens2025", "convincentes_pct", 90, "90")]
    for clave, campo, v, txt in ronda3:
        cifra(f"lit_{clave}_{campo}", v, txt, bib, f"{clave}: {campo} (resumen publicado, Europe PMC, 2026-11-20)",
              version="referencia")


def contrastes_cv5():
    """Contraste con una sola validación cruzada de 5 pliegues (Bloque 1), para el anexo."""
    p = RES / "tables" / "contraste_pareado_corregido.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    nombres = {"M3 completo vs M1 solo Braden (XGB)": "Modelo principal (M3) vs M1",
               "M3 completo (XGB) vs Braden crudo": "Modelo principal (M3) vs puntaje de Braden",
               "M1 solo Braden (XGB) vs Braden crudo": "M1 vs puntaje de Braden",
               "M2 sin Braden vs M1 solo Braden (XGB)": "M2 (sin Braden) vs M1",
               "XGBoost vs regresión logística (M3)": "XGBoost vs regresión logística"}
    filas = []
    for _, r in d[d.metrica == "AUPRC"].iterrows():
        if r.comparacion not in nombres or not np.isfinite(r.t_sin_corregir):
            continue                    # sin t finito: configuraciones idénticas (M4 = modelo en el estricto)
        filas.append(f"{nombres[r.comparacion]} & {dec(r.diferencia_media)} & {dec(r.t_sin_corregir, 2)} & "
                     f"{pval(r.p_sin_corregir)} & {dec(r.t_corregido, 2)} & {pval(r.p_corregido)} \\\\")
    escribir_tabla("contrastes_cv5", rel(p),
                   "\\begin{tabular}{P{5.0cm}ccccc}\n\\toprule\n\\textbf{Comparación (AUPRC)} & $\\boldsymbol{\\Delta}$ & "
                   "\\textbf{t} & \\textbf{p} & \\textbf{t corr.} & \\textbf{p corr.} \\\\\n\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota=f"Una validación cruzada de 5 pliegues: {int(d.gl.iloc[0])} grados de libertad. $\\Delta$: "
                   "diferencia media de AUPRC (primero menos segundo). t y p: sin corregir. t corr. y p corr.: con la "
                   f"corrección de Nadeau y Bengio, que aquí multiplica la varianza por {dec(d.factor_varianza.iloc[0], 2)}.")


def charlson_ablacion():
    """Ablación del índice de comorbilidad sobre el modelo principal (src/analisis_version_final.py)."""
    p = RES / "tables" / "charlson_ablacion_principal.csv"
    pc = RES / "tables" / "charlson_ablacion_principal_contrastes.csv"
    d = pd.read_csv(p)
    c = pd.read_csv(pc)
    c = c[c.metrica == "AUPRC"].set_index("comparacion")
    nombres = {"sin_indice": "Sin índice (modelo principal, M3)", "indice_codigo": "Con el índice del código",
               "charlson_1987": "Con pesos de Charlson (1987)", "quan_2011": "Con pesos de Quan (2011)"}
    filas = []
    for _, r in d.iterrows():
        k = r.variante
        cifra(f"chp_{k}_n", r.n_variables, str(int(r.n_variables)), p, f"{k} n_variables")
        cifra(f"chp_{k}_cv_auprc", r.cv_auprc_media, dec(r.cv_auprc_media), p, f"{k} cv_auprc_media")
        cifra(f"chp_{k}_cv_auprc_sd", r.cv_auprc_sd, dec(r.cv_auprc_sd), p, f"{k} cv_auprc_sd")
        cifra(f"chp_{k}_test_auprc", r.test_auprc, dec(r.test_auprc), p, f"{k} test_auprc")
        cifra(f"chp_{k}_razon", r.test_razon_auprc_prevalencia, dec(r.test_razon_auprc_prevalencia, 2), p,
              f"{k} test_razon_auprc_prevalencia")
        if k == "sin_indice":
            delta, pcor = "--", "--"
        else:
            x = c.loc[f"sin_indice vs {k}"]
            delta, pcor = dec(x.diferencia_media), pval(x.p_corregido)
            cifra(f"chp_{k}_delta", x.diferencia_media, dec(x.diferencia_media), pc, f"sin_indice vs {k} diferencia_media")
            cifra(f"chp_{k}_p", x.p_sin_corregir, pval(x.p_sin_corregir), pc, f"sin_indice vs {k} p_sin_corregir")
            cifra(f"chp_{k}_pc", x.p_corregido, pval(x.p_corregido), pc, f"sin_indice vs {k} p_corregido")
            cifra(f"chp_{k}_tc", x.t_corregido, dec(x.t_corregido, 2), pc, f"sin_indice vs {k} t_corregido")
        filas.append(f"{nombres[k]} & {int(r.n_variables)} & {dec(r.cv_auprc_media)} $\\pm$ {dec(r.cv_auprc_sd)} & "
                     f"{delta} & {pcor} & {dec(r.test_auprc)} & {dec(r.test_razon_auprc_prevalencia, 2)} \\\\")
    escribir_tabla("charlson_ablacion", f"{rel(p)} y {rel(pc)}",
                   "\\begin{tabular}{P{3.6cm}cccccc}\n\\toprule\n\\textbf{Variante} & \\textbf{Variables} & "
                   "\\textbf{AUPRC} & $\\boldsymbol{\\Delta}$ & \\textbf{p corr.} & "
                   "\\textbf{AUPRC} & \\textbf{AUPRC/prev.} \\\\\n & & \\textbf{(CV)} & & & \\textbf{(prueba)} & \\\\\n"
                   "\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="AUPRC (CV): media $\\pm$ desviación estándar en la validación cruzada repetida 5 $\\times$ 5. "
                   "$\\Delta$: AUPRC medio del modelo sin índice menos el de la variante. p corr.: t pareado con la "
                   "corrección de Nadeau y Bengio. AUPRC/prev.: razón entre el AUPRC de prueba y la prevalencia de prueba.")
    ps = RES_COMP / "tables" / "charlson_shap_comparacion.csv"
    if ps.exists():
        sh = pd.read_csv(ps).set_index("version")
        r = sh.loc["v2_1_charlson1987"]
        cifra("chshap_indice_shap", r.indice_shap_medio, dec(r.indice_shap_medio), ps, "v2_1_charlson1987 indice_shap_medio")
        cifra("chshap_indice_lugar", r.indice_lugar, str(int(r.indice_lugar)), ps, "v2_1_charlson1987 indice_lugar")
        cifra("chshap_cond_con", r.condiciones_shap_suma, dec(r.condiciones_shap_suma), ps, "v2_1_charlson1987 condiciones_shap_suma")
        cifra("chshap_cond_sin", sh.loc["v2_1", "condiciones_shap_suma"], dec(sh.loc["v2_1", "condiciones_shap_suma"]), ps,
              "v2_1 condiciones_shap_suma")


def costo_estricto():
    """Costo de restringir el modelo a las primeras 48 horas frente al completo (CV 5 x 5)."""
    p = RES_COMP / "tables" / "contraste_estricto_cv_repetida.csv"
    d = pd.read_csv(p)
    filas = []
    for _, r in d.iterrows():
        var = r.comparacion.split(" vs ")[1].replace("XGB_", "")
        c = f"costo_{var}_{r.metrica.lower()}"
        cifra(f"{c}_delta", r.diferencia_media, dec(r.diferencia_media), p, f"{r.comparacion} {r.metrica} diferencia_media",
              dec_en(r.diferencia_media))
        cifra(f"{c}_pc", r.p_corregido, pval(r.p_corregido), p, f"{r.comparacion} {r.metrica} p_corregido")
        cifra(f"{c}_p", r.p_sin_corregir, pval(r.p_sin_corregir), p, f"{r.comparacion} {r.metrica} p_sin_corregir")
        cifra(f"{c}_media_completo", r.media_completo, dec(r.media_completo), p, f"{r.metrica} media_completo")
        cifra(f"{c}_media_variante", r.media_variante, dec(r.media_variante), p, f"{r.metrica} media_variante")
        cifra(f"{c}_ic_inf", r.ic95_cor_inf, dec(r.ic95_cor_inf), p, f"{r.metrica} ic95_cor_inf")
        cifra(f"{c}_ic_sup", r.ic95_cor_sup, dec(r.ic95_cor_sup), p, f"{r.metrica} ic95_cor_sup")
        nom = {"sin_estancia": "Sin duración de la estancia",
               "estricto": "Sin ambos (modelo principal, M3)"}.get(var, var)
        filas.append(f"{nom} & {r.metrica} & {dec(r.media_completo)} & {dec(r.media_variante)} & "
                     f"{dec(r.diferencia_media)} & {pval(r.p_sin_corregir)} & {pval(r.p_corregido)} \\\\")
    p8 = RES_COMP / "tables" / "contraste_cv_repetida.csv"
    d8 = pd.read_csv(p8)
    for _, r in d8[d8.comparacion == "XGB_M3 vs XGB_M8_sinDxAlta"].iterrows():
        cifra(f"costo_sin_dx_alta_{r.metrica.lower()}_delta", r.diferencia_media, dec(r.diferencia_media), p8,
              f"{r.comparacion} {r.metrica} diferencia_media")
        cifra(f"costo_sin_dx_alta_{r.metrica.lower()}_pc", r.p_corregido, pval(r.p_corregido), p8,
              f"{r.comparacion} {r.metrica} p_corregido")
        cifra(f"costo_sin_dx_alta_{r.metrica.lower()}_p", r.p_sin_corregir, pval(r.p_sin_corregir), p8,
              f"{r.comparacion} {r.metrica} p_sin_corregir")
        filas.insert(0, f"Sin diagnósticos de alta & {r.metrica} & {dec(r.media_a)} & {dec(r.media_b)} & "
                        f"{dec(r.diferencia_media)} & {pval(r.p_sin_corregir)} & {pval(r.p_corregido)} \\\\")
    orden_var = ["Sin diagnósticos", "Sin duración", "Sin ambos"]
    filas.sort(key=lambda f: (next(i for i, v in enumerate(orden_var) if f.startswith(v)), "AUROC" in f))
    escribir_tabla("costo_estricto", f"{rel(p)} y {rel(p8)}",
                   "\\begin{tabular}{P{4.6cm}cccccc}\n\\toprule\n\\textbf{Variante} & \\textbf{Métrica} & "
                   "\\textbf{Modelo completo} & \\textbf{Variante} & $\\boldsymbol{\\Delta}$ & \\textbf{p} & "
                   "\\textbf{p corr.} \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Medias en la validación cruzada repetida 5 $\\times$ 5. $\\Delta$: modelo completo menos variante. "
                   "p: t pareado sin corregir; p corr.: con la corrección de Nadeau y Bengio.")
    # Sensibilidad temporal sobre prueba (una partición)
    ps = RES_COMP / "sensibilidad_temporal.csv"
    s = pd.read_csv(ps, encoding="utf-8-sig").set_index("configuracion")
    for conf in s.index:
        cifra(f"st_{conf}_auprc", s.loc[conf, "test_auprc"], dec(s.loc[conf, "test_auprc"]), ps, f"{conf}.test_auprc")
        cifra(f"st_{conf}_auroc", s.loc[conf, "test_auroc"], dec(s.loc[conf, "test_auroc"]), ps, f"{conf}.test_auroc")
        cifra(f"st_{conf}_n", s.loc[conf, "n_features"], str(int(s.loc[conf, "n_features"])), ps, f"{conf}.n_features")


# ── Braden clínico ─────────────────────────────────────────────────────────
def braden():
    p = RES / "braden_clinico_test.json"
    b = leer_json(p)
    o = b["ordenador_de_riesgo"]
    cifra("braden_auroc", o["auroc"], dec(o["auroc"]), p, "ordenador_de_riesgo.auroc")
    cifra("braden_auprc", o["auprc"], dec(o["auprc"]), p, "ordenador_de_riesgo.auprc")
    cifra("braden_lift", o["auprc_lift"], dec(o["auprc_lift"], 2), p, "ordenador_de_riesgo.auprc_lift")
    cifra("braden_sin_registro", b["n_sin_braden"], miles(b["n_sin_braden"]), p, "n_sin_braden")
    cifra("braden_sin_registro_pct", b["pct_sin_braden"], dec(b["pct_sin_braden"], 2), p, "pct_sin_braden")
    filas = []
    for c in b["puntos_de_corte"]:
        k = c["corte"].replace("<= ", "")
        cifra(f"braden{k}_sens_pct", 100 * c["sensibilidad"], dec(100 * c["sensibilidad"], 1), p, f"corte {k} sensibilidad x 100")
        cifra(f"braden{k}_alertados_pct", c["pct_alertados"], dec(c["pct_alertados"], 1), p, f"corte {k} pct_alertados")
        cifra(f"braden{k}_vpp", c["vpp"], dec(c["vpp"], 3), p, f"corte {k} vpp")
        cifra(f"braden{k}_vpp_pct", 100 * c["vpp"], dec(100 * c["vpp"], 1), p, f"corte {k} vpp x 100")
        cifra(f"braden{k}_esp_pct", 100 * c["especificidad"], dec(100 * c["especificidad"], 1), p, f"corte {k} especificidad x 100")
        cifra(f"braden{k}_nne", c["nne"], dec(c["nne"], 1), p, f"corte {k} nne")
        cifra(f"braden{k}_tp", c["tp"], miles(c["tp"]), p, f"corte {k} tp")
        filas.append(f"$\\leq$ {k} & {dec(100 * c['sensibilidad'], 1)} & {dec(100 * c['especificidad'], 1)} & "
                     f"{dec(100 * c['vpp'], 1)} & {dec(c['nne'], 1)} & {dec(c['pct_alertados'], 1)} \\\\")
    escribir_tabla("braden_cortes", rel(p),
                   "\\begin{tabular}{lccccc}\n\\toprule\n\\textbf{Corte de Braden} & \\textbf{Sens. (\\percentsign)} & "
                   "\\textbf{Esp. (\\percentsign)} & \\textbf{VPP (\\percentsign)} & \\textbf{NNE} & \\textbf{\\% con alerta} \\\\\n\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Sens.: sensibilidad; Esp.: especificidad; VPP: valor predictivo positivo; NNE: número necesario "
                   "a evaluar; \\% con alerta: proporción de pacientes con alerta. Las admisiones sin registro de Braden "
                   "en la ventana se cuentan como sin alerta.")


# ── Calibración y estabilidad ──────────────────────────────────────────────
def calibracion():
    p = RES / "calibracion_utilidad.json"
    c = leer_json(p)["modelos"]["XGB"]["calibracion"]
    sc = c["sin_calibrar"]
    cifra("cal_media_pred", sc["prob_media_predicha"], dec(sc["prob_media_predicha"]), p, "XGB sin_calibrar prob_media_predicha")
    cifra("cal_observada", sc["fraccion_observada"], dec(sc["fraccion_observada"]), p, "XGB sin_calibrar fraccion_observada")
    cifra("cal_pendiente", sc["pendiente_calibracion"], dec(sc["pendiente_calibracion"], 3), p, "XGB sin_calibrar pendiente")
    cifra("cal_brier", sc["brier"], dec(sc["brier"], 4), p, "XGB sin_calibrar brier")
    for k, v in c.items():
        if k == "sin_calibrar" or not isinstance(v, dict):
            continue
        cifra(f"cal_{k}_media_pred", v["prob_media_predicha"], dec(v["prob_media_predicha"]), p, f"XGB {k} prob_media_predicha")
        cifra(f"cal_{k}_pendiente", v["pendiente_calibracion"], dec(v["pendiente_calibracion"], 3), p, f"XGB {k} pendiente")
        cifra(f"cal_{k}_brier", v["brier"], dec(v["brier"], 4), p, f"XGB {k} brier")
    pc = RES / "llm" / "calibradores.json"
    if pc.exists():
        k = leer_json(pc)
        x = k["modelos"]["XGB"]
        cifra("platt_umbral_crudo", x["umbral_crudo"], dec(x["umbral_crudo"]), pc, "XGB umbral_crudo")
        cifra("platt_umbral_calibrado", x["umbral_calibrado"], dec(x["umbral_calibrado"]), pc, "XGB umbral_calibrado")
        cifra("platt_umbral_calibrado_pct", 100 * x["umbral_calibrado"], dec(100 * x["umbral_calibrado"], 1), pc,
              "XGB umbral_calibrado x 100")
        cifra("platt_pendiente", x["pendiente_calibracion"], dec(x["pendiente_calibracion"], 3), pc, "XGB pendiente")
        cifra("platt_media_pred", x["prob_media_predicha"], dec(x["prob_media_predicha"]), pc, "XGB prob_media_predicha")


def estabilidad():
    p = RES / "tables" / "estabilidad_modelos_resumen.csv"
    d = pd.read_csv(p).set_index("modelo")
    filas = []
    for k in ("LR", "RF", "XGB"):
        r = d.loc[k]
        for col, n in (("test_auprc", 4), ("test_auroc", 4), ("test_lift", 2), ("alertados_prueba", 1),
                       ("sensibilidad_prueba", 3)):
            esc = 100 if col in ("alertados_prueba", "sensibilidad_prueba") else 1
            n = 1 if col == "sensibilidad_prueba" else n
            # Ronda 4: forma en inglés para el Abstract (AUPRC medio de cinco semillas)
            cifra(f"sem_{k.lower()}_{col}_media", esc * r[f"{col}_mean"], dec(esc * r[f"{col}_mean"], n), p, f"{k} {col}_mean",
                  texto_en=dec_en(esc * r[f"{col}_mean"], n))
            cifra(f"sem_{k.lower()}_{col}_sd", esc * r[f"{col}_std"], dec(esc * r[f"{col}_std"], n), p, f"{k} {col}_std")
        filas.append(f"{NOMBRE[k]} & {dec(r.test_auprc_mean)} $\\pm$ {dec(r.test_auprc_std)} & "
                     f"{dec(r.test_auroc_mean)} $\\pm$ {dec(r.test_auroc_std)} & "
                     f"{dec(100 * r.alertados_prueba_mean, 1)} $\\pm$ {dec(100 * r.alertados_prueba_std, 1)} & "
                     f"{dec(100 * r.sensibilidad_prueba_mean, 1)} $\\pm$ {dec(100 * r.sensibilidad_prueba_std, 1)} \\\\")
    escribir_tabla("estabilidad_semillas", rel(p),
                   "\\begin{tabular}{lcccc}\n\\toprule\n\\textbf{Modelo} & \\textbf{AUPRC} & \\textbf{AUROC} & "
                   "\\textbf{\\% con alerta} & \\textbf{Sens. (\\percentsign)} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Media $\\pm$ desviación estándar de cinco entrenamientos con semillas distintas. \\% con alerta y "
                   "Sens. (sensibilidad) al umbral de Youden elegido en validación.")
    pn = RES / "tables" / "barrido_n_jobs.csv"
    n = pd.read_csv(pn)
    cifra("njobs_auprc_min", n.test_auprc.min(), dec(n.test_auprc.min()), pn, "min test_auprc")
    cifra("njobs_auprc_max", n.test_auprc.max(), dec(n.test_auprc.max()), pn, "max test_auprc")
    rango = n.test_auprc.max() - n.test_auprc.min()
    cifra("njobs_auprc_rango", rango, dec(rango), pn, "max - min test_auprc")


# ── SHAP y atribución ──────────────────────────────────────────────────────
def atribucion():
    p = RES / "tables" / "atribucion_top_global.csv"
    if not p.exists():
        log.warning("Falta atribucion_top_global.csv: correr src/comparacion_atribucion.py")
        return
    d = pd.read_csv(p)
    x = d[d.modelo == "XGB"].head(10)
    from figuras_informe import etiqueta
    filas = [f"{int(r.rango)} & {etiqueta(r.variable)} & \\texttt{{{r.variable.replace('_', chr(92) + '_')}}} & "
             f"{dec(r.shap_abs_medio, 3)} \\\\" for _, r in x.iterrows()]
    for _, r in x.iterrows():
        cifra(f"shap_xgb_{int(r.rango)}", r.shap_abs_medio, dec(r.shap_abs_medio, 3), p, f"XGB rango {int(r.rango)} {r.variable}")
    escribir_tabla("shap_top", rel(p), "\\begin{tabular}{rllc}\n\\toprule\n\\textbf{Rango} & \\textbf{Variable} & "
                   "\\textbf{Nombre en los datos} & \\textbf{|SHAP| medio} \\\\\n\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="|SHAP| medio: valor absoluto medio de SHAP en el conjunto de prueba, en escala logit.")
    ps = RES / "tables" / "atribucion_solapamiento.csv"
    s = pd.read_csv(ps)
    j_pos = leer_json(RES / "atribucion_resumen.json")["positivos_test"]
    nom = {"XGB-RF": "XGBoost -- Bosque aleatorio", "XGB-LR": "XGBoost -- Regresión logística",
           "RF-LR": "Bosque aleatorio -- Regresión logística"}
    filas = []
    for _, r in s.iterrows():
        cifra(f"sol_{r.par}_top10", r.top10_global_compartidas, str(r.top10_global_compartidas), ps, f"{r.par} top10")
        cifra(f"sol_{r.par}_caso_pct", r.top5_por_caso_pct, dec(r.top5_por_caso_pct, 1), ps, f"{r.par} top5_por_caso_pct")
        filas.append(f"{nom[r.par]} & {r.top10_global_compartidas} & {dec(r.top5_por_caso_media, 2)} & "
                     f"{dec(r.top5_por_caso_pct, 1)} \\\\")
    escribir_tabla("solapamiento_atribucion", rel(ps),
                   "\\begin{tabular}{lccc}\n\\toprule\n & \\textbf{Diez principales} & "
                   "\\multicolumn{2}{c}{\\textbf{Cinco principales por positivo}} \\\\\n\\cmidrule(lr){3-4}\n"
                   "\\textbf{Par de modelos} & \\textbf{(de 10)} & \\textbf{Media (de 5)} & \\textbf{\\%} \\\\\n"
                   "\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota=f"Diez principales: variables compartidas entre las diez con mayor |SHAP| medio de cada modelo. "
                   f"Cinco principales por positivo: variables compartidas, en promedio, entre las cinco con mayor |SHAP| "
                   f"de cada modelo en cada uno de los {miles(j_pos)} positivos de prueba.")
    pj = RES / "atribucion_resumen.json"
    j = leer_json(pj)
    for k in ("positivos_sin_variable_comun_a_los_tres_top5", "lr_pares_colineales_signo_opuesto",
              "admisiones_discrepantes", "positivos_discrepantes", "fn_xgb", "fn_xgb_detectados_por_otro_modelo",
              "positivos_test"):
        cifra(f"atr_{k}", j[k], miles(j[k]), pj, k)
    cifra("atr_unanime_pct", j["clasificacion_unanime_pct"], dec(j["clasificacion_unanime_pct"], 1), pj,
          "clasificacion_unanime_pct")
    cifra("atr_umbral_correlacion", j["lr_umbral_correlacion"], dec(j["lr_umbral_correlacion"], 1), pj,
          "lr_umbral_correlacion")
    cifra("atr_conteos_top10_lr", j["conteos_en_top10"]["LR"], str(j["conteos_en_top10"]["LR"]), pj, "conteos_en_top10.LR")
    pc = RES / "tables" / "colinealidad_lr_pares.csv"
    c = pd.read_csv(pc)
    for _, r in c.head(5).iterrows():
        cifra(f"col_{r.variable_A}_{r.variable_B}_r", r.correlacion, dec(r.correlacion, 3), pc, f"{r.variable_A}/{r.variable_B}")
        cifra(f"col_{r.variable_A}_coef", r.coef_A, dec(r.coef_A, 3), pc, f"coef {r.variable_A}")
        cifra(f"col_{r.variable_B}_coef", r.coef_B, dec(r.coef_B, 3), pc, f"coef {r.variable_B}")


def llm_v21():
    """Evaluación de la capa LLM sobre el modelo principal (src/llm_explainer/barrido_temperatura.py)."""
    p = RES / "tables" / "llm_evaluacion.csv"
    pr = RES / "llm" / "barrido_temperatura.csv"
    if not p.exists() or not pr.exists():
        log.warning("Sin evaluación LLM para esta versión: correr barrido_temperatura.py")
        return
    a = pd.read_csv(p)
    raw = pd.read_csv(pr, keep_default_na=False)
    filas = []
    for _, r in a.iterrows():
        t = dec(r.temperatura, 1)
        c = f"llm_t{str(r.temperatura).replace('.', '')}"
        cifra(f"{c}_reportes", r.reportes, miles(r.reportes), p, f"T={r.temperatura} reportes")
        cifra(f"{c}_temperatura", r.temperatura, t, p, "temperatura del barrido")
        cifra(f"{c}_con_inversion", r.reportes_con_inversion, miles(r.reportes_con_inversion), p, f"T={r.temperatura} reportes_con_inversion")
        cifra(f"{c}_invertidos", r.invertidos, miles(r.invertidos), p, f"T={r.temperatura} invertidos")
        cifra(f"{c}_menciones", r.menciones, miles(r.menciones), p, f"T={r.temperatura} menciones")
        cifra(f"{c}_tasa_inversion_pct", 100 * r.tasa_inversion, dec(100 * r.tasa_inversion, 1), p, f"T={r.temperatura} tasa_inversion x 100")
        cifra(f"{c}_cobertura_pct", 100 * r.cobertura, dec(100 * r.cobertura, 1), p, f"T={r.temperatura} cobertura x 100")
        cifra(f"{c}_alucinados", r.alucinados, miles(r.alucinados), p, f"T={r.temperatura} alucinados")
        cifra(f"{c}_numeros", r.numeros, miles(r.numeros), p, f"T={r.temperatura} numeros")
        cifra(f"{c}_det_factores_pct", 100 * r.det_factores, dec(100 * r.det_factores, 1), p, f"T={r.temperatura} det_factores x 100")
        cifra(f"{c}_formato_pct", 100 * r.formato_valido, dec(100 * r.formato_valido, 1), p, f"T={r.temperatura} formato_valido x 100")
        cifra(f"{c}_segundos", r.segundos, dec(r.segundos, 1), p, f"T={r.temperatura} segundos medios")
        filas.append(f"{t} & {miles(r.reportes)} & {dec(100 * r.formato_valido, 1)} & {dec(100 * r.cobertura, 1)} & "
                     f"{miles(r.reportes_con_inversion)} & {dec(100 * r.tasa_inversion, 1)} & "
                     f"{miles(r.alucinados)} de {miles(r.numeros)} & {dec(100 * r.det_factores, 1)} \\\\")
    tot = {"reportes": int(a.reportes.sum()), "con_inversion": int(a.reportes_con_inversion.sum()),
           "invertidos": int(a.invertidos.sum()), "menciones": int(a.menciones.sum()),
           "alucinados": int(a.alucinados.sum()), "numeros": int(a.numeros.sum()), "sin_verbo": int(a.sin_verbo.sum())}
    for k, v in tot.items():
        cifra(f"llm_total_{k}", v, miles(v), p, f"suma de {k}", miles_en(v))
    cifra("llm_n_reportes", tot["reportes"], miles(tot["reportes"]), p, "suma de reportes", miles_en(tot["reportes"]))
    cifra("llm_total_con_inversion_pct", 100 * tot["con_inversion"] / tot["reportes"],
          dec(100 * tot["con_inversion"] / tot["reportes"], 1), p, "reportes con inversión / reportes")
    cifra("llm_total_tasa_inversion_pct", 100 * tot["invertidos"] / tot["menciones"],
          dec(100 * tot["invertidos"] / tot["menciones"], 1), p, "invertidos / menciones")
    # Ejemplos textuales (se incluyen en el informe con \VerbatimInput): primera corrida a la temperatura del proyecto
    t_proy = float(get_llm_config()["ollama"]["temperature"])
    for caso in ("A", "E"):
        f = raw[(raw.caso == caso) & (raw.temperatura == t_proy) & (raw.corrida == 1)]
        if len(f):
            (OUT_TEX / f"llm_ejemplo_{caso}.txt").write_text(f.texto_final.iloc[0] + "\n", encoding="utf-8")
            cifra(f"llm_ejemplo_{caso}_hadm", f.hadm_id.iloc[0], str(f.hadm_id.iloc[0]), pr, f"hadm_id del caso {caso}",
                  version="identificador")
            r = f.iloc[0]
            cifra(f"llm_ejemplo_{caso}_invertidos", r.dir_invertidos, str(r.dir_invertidos), pr, f"caso {caso} dir_invertidos")
            cifra(f"llm_ejemplo_{caso}_mencionados", r.dir_mencionados, str(r.dir_mencionados), pr, f"caso {caso} dir_mencionados")
    cifra("llm_temperatura_proyecto", t_proy, dec(t_proy, 1), ROOT / "configs" / "llm_config.yaml", "ollama.temperature")
    cifra("llm_n_casos", raw.caso.nunique(), str(raw.caso.nunique()), pr, "casos distintos")
    cifra("llm_n_temperaturas", raw.temperatura.nunique(), str(raw.temperatura.nunique()), pr, "temperaturas")
    ps = RES / "llm" / "experimento_semilla.csv"
    if ps.exists():
        s = pd.read_csv(ps)
        for _, r in s.iterrows():
            cifra(f"llm_semilla_{r.caso}_identicos", r.pares_identicos, str(int(r.pares_identicos)), ps, f"{r.caso} pares_identicos")
            cifra(f"llm_semilla_{r.caso}_pares", r.pares_totales, str(int(r.pares_totales)), ps, f"{r.caso} pares_totales")
            cifra(f"llm_semilla_{r.caso}_distintos", r.textos_distintos, str(int(r.textos_distintos)), ps, f"{r.caso} textos_distintos")
    escribir_tabla("llm_evaluacion", rel(p),
                   "\\begin{tabular}{cccccccc}\n\\toprule\n\\textbf{T} & \\textbf{Reportes} & \\textbf{Formato} & "
                   "\\textbf{Cobertura} & \\textbf{Con} & \\textbf{Inversiones} & \\textbf{Cifras} & "
                   "\\textbf{Idénticos} \\\\\n & & \\textbf{(\\percentsign)} & \\textbf{(\\percentsign)} & \\textbf{inversión} & "
                   "\\textbf{(\\percentsign)} & \\textbf{ajenas} & \\textbf{(\\percentsign)} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota="T: temperatura. Formato: reportes con la estructura esperada. Cobertura: factores de entrada "
                   "mencionados en el texto. Con inversión: reportes con al menos un factor en la dirección contraria a su "
                   "contribución SHAP. Inversiones: factores invertidos sobre factores mencionados. Cifras ajenas: números "
                   "del texto que no están en la entrada, sobre los números del texto. Idénticos: pares de ejecuciones con "
                   "la misma frase de atribución.")


# ── Capa de lenguaje: muestra ampliada, verificador, plantilla y casos (Fase 3B) ─────────────
def _ic(pct_, lo, hi):
    return f"{dec(pct_, 1)} [{dec(lo, 1)}; {dec(hi, 1)}]"


def llm_ampliada():
    """Tablas de src/llm_explainer/evaluacion_ampliada.py y textos de los casos (anexo)."""
    t = RES / "tables"
    pr = t / "llm_ampliada_resumen.csv"
    if not pr.exists():
        log.warning("Falta la evaluación ampliada: correr src/llm_explainer/evaluacion_ampliada.py")
        return
    r = pd.read_csv(pr).set_index("grupo")
    medidas = [("Reportes con al menos un factor invertido", "reportes_con_inversion"),
               ("Factores invertidos, sobre los mencionados", "inversion_por_factor"),
               ("Reportes con cifras ajenas a la entrada", "reportes_con_cifras_ajenas"),
               ("Cobertura: factores mencionados, sobre los de la entrada", "cobertura"),
               ("Reportes con formato válido", "formato_valido")]
    grupos = [("Todos", "todos"), ("Con LPP sacra", "con"), ("Sin LPP sacra", "sin"), ("Con alerta", "alerta"),
              ("Sin alerta", "sinalerta")]
    filas = []
    for nombre, c in medidas:
        celdas = []
        for g, gk in grupos:
            x = r.loc[g]
            celdas.append(f"{dec(x[c + '_pct'], 1)} [{dec(x[c + '_ic_inf'], 1)}; {dec(x[c + '_ic_sup'], 1)}]")
            cifra(f"llma_{gk}_{c}_pct", x[c + "_pct"], dec(x[c + "_pct"], 1), pr, f"{g} {c}_pct", dec_en(x[c + "_pct"], 1))
            cifra(f"llma_{gk}_{c}_ic_inf", x[c + "_ic_inf"], dec(x[c + "_ic_inf"], 1), pr, f"{g} {c}_ic_inf")
            cifra(f"llma_{gk}_{c}_ic_sup", x[c + "_ic_sup"], dec(x[c + "_ic_sup"], 1), pr, f"{g} {c}_ic_sup")
            cifra(f"llma_{gk}_{c}_k", x[c + "_k"], miles(x[c + "_k"]), pr, f"{g} {c}_k")
            cifra(f"llma_{gk}_{c}_n", x[c + "_n"], miles(x[c + "_n"]), pr, f"{g} {c}_n")
        filas.append(f"{nombre} & " + " & ".join(celdas[:3]) + " \\\\")
    for g, gk in grupos:
        x = r.loc[g]
        for col in ("casos", "reportes", "casos_con_inversion"):
            cifra(f"llma_{gk}_{col}", x[col], miles(x[col]), pr, f"{g} {col}", miles_en(x[col]))
    tod = r.loc["Todos"]
    escribir_tabla("llm_ampliada", rel(pr),
                   "\\begin{tabular}{P{5.0cm}ccc}\n\\toprule\n & "
                   f"\\textbf{{Todos}} & \\textbf{{Con LPP sacra}} & \\textbf{{Sin LPP sacra}} \\\\\n"
                   f" & ({miles(tod.reportes)} reportes) & ({miles(r.loc['Con LPP sacra'].reportes)}) & "
                   f"({miles(r.loc['Sin LPP sacra'].reportes)}) \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Porcentaje [intervalo de confianza de 95\\,\\% de Wilson].")

    # Dónde ocurren las inversiones
    pdg = t / "llm_inversiones_desglose.csv"
    d = pd.read_csv(pdg)
    filas, previa = [], None
    for _, x in d.iterrows():
        # Ronda 4 (Fase 6.4): la categoría "Demografía y admisión" (5 menciones) ya no se omite, para que el tipo de
        # variable sume los 2.344 factores mencionados; su intervalo amplio muestra la incertidumbre.
        clave = f"llmd_{x.dimension}_{x.categoria}".replace(" ", "_").replace(",", "")
        cifra(f"{clave}_tasa", x.tasa_pct, dec(x.tasa_pct, 1), pdg, f"{x.dimension} / {x.categoria} tasa_pct")
        cifra(f"{clave}_inf", x.ic_inf, dec(x.ic_inf, 1), pdg, f"{x.dimension} / {x.categoria} ic_inf")
        cifra(f"{clave}_sup", x.ic_sup, dec(x.ic_sup, 1), pdg, f"{x.dimension} / {x.categoria} ic_sup")
        cifra(f"{clave}_inv", x.invertidos, miles(x.invertidos), pdg, f"{x.dimension} / {x.categoria} invertidos")
        cifra(f"{clave}_men", x.mencionados, miles(x.mencionados), pdg, f"{x.dimension} / {x.categoria} mencionados")
        if x.dimension in ("Clase del caso", "Alerta del caso"):
            continue                                    # ya están en la tabla de la muestra ampliada
        if x.dimension != previa:
            if previa is not None:
                filas.append("\\addlinespace")
            rotulo = {"Ambigüedad para el detector": "Ambigüedad para la regla de detección"}.get(x.dimension, x.dimension)
            filas.append(f"\\multicolumn{{4}}{{l}}{{\\textbf{{{rotulo}}}}} \\\\")
            previa = x.dimension
        cat = x.categoria.replace("Aumenta el riesgo, posición", "Aumenta el riesgo,").replace(
            "Disminuye el riesgo, posición", "Disminuye el riesgo,")
        filas.append(f"\\quad {cat} & {miles(x.mencionados)} & {miles(x.invertidos)} & "
                     f"{_ic(x.tasa_pct, x.ic_inf, x.ic_sup)} \\\\")
    escribir_tabla("llm_desglose", rel(pdg),
                   "\\begin{tabular}{P{6.6cm}ccc}\n\\toprule\n\\textbf{Factor} & \\textbf{Mencionados} & "
                   "\\textbf{Invertidos} & \\textbf{\\% [IC 95\\,\\%]} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Invertidos sobre mencionados, con intervalo de confianza de 95\\,\\% de Wilson. Las posiciones 1 a 3 "
                   "son las de la lista que aumenta el riesgo, y 4 y 5, las de la lista que lo disminuye.")

    # Segunda llamada
    ps = t / "llm_segunda_llamada.csv"
    sg = pd.read_csv(ps).set_index("grupo")
    for g, gk in (("Todos", "todos"), ("Con alerta", "alerta"), ("Sin alerta", "sinalerta")):
        x = sg.loc[g]
        for col in ("casos", "reportes", "acciones_fuera_del_vocabulario", "reportes_con_claves_repetidas",
                    "reportes_con_1", "reportes_con_2", "reportes_con_3", "casos_con_mismas_acciones", "casos_comparados"):
            cifra(f"llms_{gk}_{col}", x[col], miles(x[col]), ps, f"{g} {col}")
        for col, n in (("acciones_media", 2), ("permitidas_media", 2), ("casos_con_mismas_acciones_pct", 1),
                       ("ic_inf", 1), ("ic_sup", 1), ("jaccard_medio", 3)):
            cifra(f"llms_{gk}_{col}", x[col], dec(x[col], n), ps, f"{g} {col}")
    filas = []
    for etiqueta, col, fmt in (("Reportes", "reportes", "n"), ("Acciones fuera del vocabulario", "acciones_fuera_del_vocabulario", "n"),
                               ("Reportes con acciones repetidas", "reportes_con_claves_repetidas", "n"),
                               ("Acciones permitidas por caso (media)", "permitidas_media", "d"),
                               ("Acciones elegidas por reporte (media)", "acciones_media", "d"),
                               ("Reportes con 1 / 2 / 3 acciones", None, "t"),
                               ("Casos con las mismas acciones en las 3 ejecuciones", None, "c")):
        celdas = []
        for g in ("Con alerta", "Sin alerta", "Todos"):
            x = sg.loc[g]
            if fmt == "n":
                celdas.append(miles(x[col]))
            elif fmt == "d":
                celdas.append(dec(x[col], 2))
            elif fmt == "t":
                celdas.append(f"{miles(x.reportes_con_1)} / {miles(x.reportes_con_2)} / {miles(x.reportes_con_3)}")
            else:
                celdas.append(f"{miles(x.casos_con_mismas_acciones)} de {miles(x.casos_comparados)} "
                              f"({pct(x.casos_con_mismas_acciones_pct)})")
        filas.append(f"{etiqueta} & " + " & ".join(celdas) + " \\\\")
    escribir_tabla("llm_segunda", rel(ps),
                   "\\begin{tabular}{P{5.6cm}ccc}\n\\toprule\n\\textbf{Medida} & \\textbf{Con alerta} & "
                   "\\textbf{Sin alerta} & \\textbf{Todos} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   # Ronda 4 (Fase 9.4): nota que define las filas
                   nota="Con alerta y sin alerta: según el umbral de alerta elegido en validación. Acciones permitidas: las "
                   "que el código habilitó para el caso según los valores de sus factores (Tabla \\ref{tab:llm_vocabulario}); "
                   "acciones elegidas: las que eligió el modelo de lenguaje en la segunda llamada. Acciones repetidas: la "
                   "misma acción más de una vez en un reporte. Casos con las mismas acciones: admisiones en que las tres "
                   "ejecuciones eligieron el mismo conjunto de acciones.")

    # Plantilla frente al modelo de lenguaje, y verificador
    pp = t / "llm_plantilla_vs_modelo.csv"
    pv = pd.read_csv(pp).set_index("redaccion")
    filas = []
    for red in ("Modelo de lenguaje", "Plantilla"):
        x = pv.loc[red]
        k = "llmp_modelo" if red.startswith("Modelo") else "llmp_plantilla"
        for col in ("frases", "factores", "mencionados", "factores_invertidos", "frases_marcadas", "cifras_ajenas", "cifras"):
            cifra(f"{k}_{col}", x[col], miles(x[col]), pp, f"{red} {col}")
        for col, n in (("cobertura_pct", 1), ("cobertura_ic_inf", 1), ("cobertura_ic_sup", 1), ("palabras_media", 1),
                       ("palabras_mediana", 0), ("palabras_p90", 0)):
            cifra(f"{k}_{col}", x[col], dec(x[col], n), pp, f"{red} {col}")
        filas.append(f"{red} & {miles(x.frases)} & {_ic(x.cobertura_pct, x.cobertura_ic_inf, x.cobertura_ic_sup)} & "
                     f"{miles(x.frases_marcadas)} & {miles(x.cifras_ajenas)} & {dec(x.palabras_mediana, 0)} \\\\")
    escribir_tabla("llm_plantilla", rel(pp),
                   "\\begin{tabular}{lccccc}\n\\toprule\n\\textbf{Redacción} & \\textbf{Frases} & "
                   "\\textbf{Cobertura (\\percentsign)} & \\textbf{Marcadas} & \\textbf{Cifras} & \\textbf{Palabras} \\\\\n"
                   " & & \\textbf{[IC 95\\,\\%]} & \\textbf{por la regla} & \\textbf{ajenas} & \\textbf{(mediana)} \\\\\n"
                   "\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Cobertura: factores mencionados sobre los de la entrada, con intervalo de Wilson. Marcadas por la "
                   "regla: frases en que la regla de detección encontró al menos un factor invertido. Cifras ajenas: frases "
                   "con números que no están en la entrada.")
    pver = t / "llm_verificador.csv"
    ver = pd.read_csv(pver)
    nombres = {"Bloqueados por el verificador": "bloqueados", "  por dirección de un factor": "bloq_direccion",
               "  por cifras ajenas": "bloq_cifras", "  por formato": "bloq_formato",
               "Recuperados al regenerar una vez": "regenerados", "Resueltos con la frase de plantilla": "plantilla",
               "Reportes finales redactados por el modelo de lenguaje": "finales_modelo",
               "Error detectado sin verificador": "error_sin", "Error detectado con verificador": "error_con",
               "Frases de plantilla marcadas por el detector (falsos positivos)": "plantilla_marcada"}
    for _, x in ver.iterrows():
        if x.medida not in nombres:
            continue
        k = f"llmv_{nombres[x.medida]}"
        cifra(f"{k}_k", x.k, miles(x.k), pver, f"{x.medida.strip()} k")
        cifra(f"{k}_n", x.n, miles(x.n), pver, f"{x.medida.strip()} n")
        for col in ("pct", "ic_inf", "ic_sup"):
            cifra(f"{k}_{col}", x[col], dec(x[col], 1), pver, f"{x.medida.strip()} {col}")
    vv = ver.set_index("medida")
    plant_tot = 100 * vv.loc["Resueltos con la frase de plantilla", "k"] / vv.loc["Reportes generados", "n"]
    cifra("llmv_plantilla_sobre_total_pct", plant_tot, dec(plant_tot, 1), pver,
          "reportes resueltos con plantilla / reportes generados")

    # Tiempos y equipo
    pt = t / "llm_ampliada_tiempos.json"
    tj = leer_json(pt)
    for col in ("casos", "casos_por_clase", "reportes", "ejecuciones_por_caso", "etiquetado_reportes",
                "etiquetado_marcados_en_muestra", "reportes_marcados_por_el_detector",
                "reportes_con_pausa_del_equipo_excluidos_del_tiempo"):
        cifra(f"llmt_{col}", tj[col], miles(tj[col]), pt, col)
    for col in ("segundos_por_reporte_mediana", "segundos_por_reporte_media", "segundos_por_reporte_p90",
                "segundos_modelo_sin_regenerar_mediana"):
        cifra(f"llmt_{col}", tj[col], dec(tj[col], 1), pt, col)
    cifra("llmt_horas", tj["horas_de_generacion"], dec(tj["horas_de_generacion"], 1), pt, "horas_de_generacion")
    for s_ in tj["semillas"]:
        cifra(f"llmt_semilla_{s_}", s_, str(s_), pt, "semillas", version="protocolo")
    pe = RES / "llm" / "muestra_ampliada" / "entorno.json"
    if pe.exists():
        e = leer_json(pe)
        cifra("llme_n_pos", e["n_positivos"], str(e["n_positivos"]), pe, "n_positivos", version="protocolo")
        positivos_test = int(pd.read_parquet(SPL / "test.parquet", columns=["target_sacro"]).target_sacro.sum())
        est = 2 * positivos_test * 3 * tj["segundos_por_reporte_mediana"] / 3600
        cifra("llme_horas_estimadas_completo", est, dec(est, 1), pt,
              "2 x positivos de prueba x 3 ejecuciones x mediana de segundos / 3600")
        cifra("llme_reportes_completo", 2 * positivos_test * 3, miles(2 * positivos_test * 3), pt,
              "2 x positivos de prueba x 3 ejecuciones")
    pt2 = t / "llm_temperatura_ic.csv"
    for _, x in pd.read_csv(pt2).iterrows():
        k = f"llmtemp_{str(x.temperatura).replace('.', '')}"
        for col in ("con_inversion_pct", "ic_inf", "ic_sup", "identicos_pct"):
            cifra(f"{k}_{col}", x[col], dec(x[col], 1), pt2, f"T={x.temperatura} {col}")

    # Casos de error del modelo predictivo
    pc = RES / "llm" / "casos_error" / "casos.csv"
    if pc.exists():
        c = pd.read_csv(pc, keep_default_na=False)
        for _, x in c.iterrows():
            k = "llme_fn" if x.tipo == "falso_negativo" else "llme_fp"
            cifra(f"{k}_hadm", x.hadm_id, str(x.hadm_id), pc, f"{x.tipo} hadm_id", version="identificador")
            cifra(f"{k}_prob_pct", 100 * x.probabilidad_calibrada, dec(100 * x.probabilidad_calibrada, 1), pc,
                  f"{x.tipo} probabilidad_calibrada x 100")
            cifra(f"{k}_n_fp", x.n_falsos_positivos, miles(x.n_falsos_positivos), pc, "falsos positivos de prueba")
            (OUT_TEX / f"llm_error_{k[-2:]}.txt").write_text(x.texto_final + "\n", encoding="utf-8")
            (OUT_TEX / f"llm_error_{k[-2:]}_frase_modelo.txt").write_text(x.frase_modelo + "\n", encoding="utf-8")
            for f_ in str(x.aumentan).split(" | ") + str(x.disminuyen).split(" | "):
                if "=" in f_:
                    nombre, valor = f_.split("=", 1)
                    try:
                        v = float(valor)
                        cifra(f"{k}_{nombre}", v, dec(v, 1), pc, f"{x.tipo} {nombre}")
                        cifra(f"{k}_{nombre}_raw", v, valor.replace(".", ","), pc, f"{x.tipo} {nombre}")
                        cifra(f"{k}_{nombre}_g", v, f"{v:g}".replace(".", ","), pc, f"{x.tipo} {nombre}")
                    except ValueError:
                        pass

    # Reportes completos de los cinco casos de la evaluación por temperatura (anexo), sin editar
    raw = pd.read_csv(RES / "llm" / "barrido_temperatura.csv", keep_default_na=False)
    t_proy = float(get_llm_config()["ollama"]["temperature"])
    sel = pd.read_csv(RES / "llm" / "seleccion_casos_v2.csv").set_index("caso")
    bloques = []
    # Ronda 4 (Fase 7.4): los casos A y E no se repiten; su reporte, idéntico, está en las Secciones 4.11.1
    # (llm_ejemplo_A.txt) y 4.11.5 (llm_error_fn.txt), y el anexo remite a ellas.
    for caso in ("B", "C", "D"):
        f_ = raw[(raw.caso == caso) & (raw.temperatura == t_proy) & (raw.corrida == 1)]
        if len(f_):
            criterio = {"A": "positivo con la probabilidad más alta", "B": "positivo con alerta típico",
                        "C": "caso más cercano al umbral de alerta", "D": "negativo típico",
                        "E": "falso negativo con la probabilidad más baja"}[caso]
            bloques.append(f"Caso {caso} ({criterio}):\n{f_.texto_final.iloc[0]}\n")
    (OUT_TEX / "llm_casos_anexo.txt").write_text("\n".join(bloques), encoding="utf-8")

    # Vocabulario cerrado de acciones y su regla de habilitación (configs/llm_config.yaml)
    lc = get_llm_config()
    acc, umb = lc["acciones_preventivas"], lc["activadores_umbral"]
    feats = set(json.load(open(SPL / "feature_list.json", encoding="utf-8")))
    sufijo_txt = {"": "", "_last": " (último)", "_min": " (mínimo)", "_mean": " (media)", "_max": " (máximo)"}
    from figuras_informe import BASE
    filas = []
    for clave, spec in acc.items():
        reglas = []
        for base in spec.get("activada_por") or []:
            u = umb.get(base)
            if u is None:
                continue
            validos = [base + sf for sf in u["sufijos_validos"] if base + sf in feats]
            if not validos:
                continue                                  # la variable no está en el modelo principal
            op = {"<=": "$\\leq$", "<": "$<$", ">=": "$\\geq$", ">": "$>$"}[u["op"]]
            v = f"{u['valor']:g}".replace(".", ",")
            nom = BASE.get(base, base)
            reglas.append(f"{nom} {op} {v}")
        regla = "; ".join(reglas) if reglas else ("siempre habilitada" if not spec.get("activada_por") else
                                                   "no aplicable al modelo principal")
        filas.append(f"{spec['texto'][0].upper() + spec['texto'][1:]} & {regla} \\\\")
    escribir_tabla("llm_vocabulario", "configs/llm_config.yaml (acciones_preventivas y activadores_umbral)",
                   "\\begin{tabular}{P{5.2cm} P{8.4cm}}\n\\toprule\n\\textbf{Acción} & "
                   "\\textbf{Se habilita si entre los cinco factores del caso hay} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n")
    cfgp = ROOT / "configs" / "llm_config.yaml"
    o = lc["ollama"]
    for k, v in (("repeat_penalty", o["repeat_penalty"]), ("num_ctx", o["num_ctx"]), ("num_predict", o["num_predict"]),
                 ("max_acciones", lc["structured_output"]["max_acciones"])):
        cifra(f"llmcfg_{k}", v, f"{v:g}".replace(".", ","), cfgp, k, version="protocolo")
    cifra("llmcfg_n_acciones", len(acc), str(len(acc)), cfgp, "acciones_preventivas", version="protocolo")


def llm_tasa_ponderada():
    """Tasa de reportes con inversión ponderada por la prevalencia de prueba (ronda 4, Fase 6.3;
    src/llm_explainer/tasa_ponderada.py)."""
    p = RES / "tables" / "llm_tasa_ponderada.csv"
    if not p.exists():
        return
    d = pd.read_csv(p).set_index("grupo")
    t = float(d.loc["Ponderada por la prevalencia de prueba", "tasa"]) * 100
    cifra("llm_tasa_ponderada_pct", t, dec(t, 1), p, "Ponderada por la prevalencia de prueba / tasa x 100")
    prev = float(d["prevalencia_prueba"].iloc[0]) * 100
    cifra("llm_tasa_ponderada_prev", prev, dec(prev, 2), p, "prevalencia_prueba x 100")


def llm_validez():
    """Validez de la regla de detección frente a la referencia etiquetada (ronda 2, Fase 1).

    Lee las salidas de src/llm_explainer/validez_detector.py.  La referencia la etiquetó un asistente
    de IA en dos pasadas independientes (etiquetado_asistido/); el autor revisa 20 reportes a ciegas.
    """
    t = RES / "tables"
    pv = t / "llm_validez_detector.csv"
    if not pv.exists():
        log.warning("Falta la validez de la regla: correr src/llm_explainer/validez_detector.py")
        return
    v = pd.read_csv(pv)
    clave_med = {"VPP": "vpp", "VPN": "vpn", "Sensibilidad": "sens", "Especificidad": "esp", "prev_real": "tasa"}
    for _, x in v.iterrows():
        esc = "final" if x.escenario == "etiqueta final" else "juntocon"
        med = next(k for p, k in clave_med.items() if x.medida.startswith(p))
        k = f"llmval_{esc}_amb{x.ambiguo_contado_como}_{med}"
        for col in ("pct", "ic_inf", "ic_sup", "rango_wilson_inf", "rango_wilson_sup"):
            if pd.notna(x.get(col)):
                cifra(f"{k}_{col}", x[col], dec(x[col], 1), pv, f"{x.escenario} / ambiguo={x.ambiguo_contado_como} / {x.medida} {col}",
                      dec_en(x[col], 1))
        for col in ("k", "n"):
            if pd.notna(x.get(col)):
                cifra(f"{k}_{col}", x[col], miles(x[col]), pv, f"{x.escenario} / {x.medida} {col}", miles_en(x[col]))
        if x.escenario != "etiqueta final":
            cifra(f"llmval_juntocon_amb{x.ambiguo_contado_como}_n_ambiguos", x.n_ambiguos, miles(x.n_ambiguos), pv,
                  "n_ambiguos (lectura alternativa de 'junto con')")
    cifra("llmval_reportes", v.reportes_etiquetados.iloc[0], miles(v.reportes_etiquetados.iloc[0]), pv,
          "reportes_etiquetados", miles_en(v.reportes_etiquetados.iloc[0]))
    cifra("llmval_admisiones", v.admisiones_distintas.iloc[0], miles(v.admisiones_distintas.iloc[0]), pv,
          "admisiones_distintas", miles_en(v.admisiones_distintas.iloc[0]))

    # Acuerdo entre etiquetadores
    pa = t / "llm_validez_acuerdo.csv"
    ac = pd.read_csv(pa)
    for _, x in ac.iterrows():
        if pd.isna(x.get("kappa")):
            continue
        if x.comparacion.startswith("pasada"):
            k = "llmval_acuerdo_AB"
        elif "revisión conjunta" in x.comparacion:          # el autor, después de revisar los desacuerdos
            k = "llmval_acuerdo_autor_rev"
        else:                                                # el autor, a ciegas
            k = "llmval_acuerdo_autor"
        k += "_3" if x.categorias.startswith("tres") else "_2"
        cifra(f"{k}_kappa", x.kappa, dec(x.kappa, 2), pa, f"{x.comparacion} / {x.categorias} kappa", dec_en(x.kappa, 2))
        cifra(f"{k}_pct", x.pct_acuerdo, dec(x.pct_acuerdo, 1), pa, f"{x.comparacion} / {x.categorias} pct_acuerdo")
        cifra(f"{k}_acuerdos", x.acuerdos, miles(x.acuerdos), pa, f"{x.comparacion} / {x.categorias} acuerdos")
        cifra(f"{k}_n", x.n, miles(x.n), pa, f"{x.comparacion} / {x.categorias} n")
        cifra(f"{k}_desacuerdos", x.n - x.acuerdos, miles(x.n - x.acuerdos), pa,
              f"{x.comparacion} / {x.categorias} n - acuerdos")

    # Inversión por posición del factor: referencia y regla en los 60 reportes
    pp = t / "llm_validez_posicion.csv"
    for _, x in pd.read_csv(pp).iterrows():
        k = f"llmval_pos_{x.codigo}"
        for col in ("referencia_tasa_pct", "referencia_tasa_ponderada_pct", "regla_en_los_60_tasa_pct"):
            cifra(f"{k}_{col}", x[col], dec(x[col], 1), pp, f"{x.codigo} {col}")
        for col in ("referencia_mencionados", "referencia_invertidos"):
            cifra(f"{k}_{col}", x[col], miles(x[col]), pp, f"{x.codigo} {col}")

    # Concordancia factor por factor
    pf = t / "llm_validez_factores.csv"
    f = pd.read_csv(pf).set_index("regla")
    inv_regla = int(f.loc["INVERTIDO"].sum())
    inv_ref = int(f["invertido"].sum())
    inv_ambos = int(f.loc["INVERTIDO", "invertido"])
    cifra("llmval_fac_regla_invertidos", inv_regla, miles(inv_regla), pf, "suma de la fila INVERTIDO")
    cifra("llmval_fac_ref_invertidos", inv_ref, miles(inv_ref), pf, "suma de la columna invertido")
    cifra("llmval_fac_ambos", inv_ambos, miles(inv_ambos), pf, "INVERTIDO x invertido")
    cifra("llmval_fac_solo_regla", inv_regla - inv_ambos, miles(inv_regla - inv_ambos), pf,
          "INVERTIDO para la regla y no invertido para la referencia")
    cifra("llmval_fac_total", int(f.to_numpy().sum()), miles(int(f.to_numpy().sum())), pf, "factores revisados")

    # Intervalo del 41,0 % con bootstrap por admisión (1.7: pendiente de aprobación; solo se registra)
    pi = t / "llm_validez_ic_por_admision.csv"
    for _, x in pd.read_csv(pi).iterrows():
        k = "llmval_icadm_wilson" if x.metodo.startswith("Wilson") else "llmval_icadm_boot"
        for col in ("ic_inf", "ic_sup"):
            cifra(f"{k}_{col}", x[col], dec(x[col], 1), pi, f"{x.metodo} {col}")
        if pd.notna(x.get("efecto_de_diseno")):
            cifra(f"{k}_efecto_diseno", x.efecto_de_diseno, dec(x.efecto_de_diseno, 2), pi, "efecto_de_diseno")

    # Tabla del informe
    fin = v[(v.escenario == "etiqueta final") & (v.ambiguo_contado_como == "no")].set_index(
        v[(v.escenario == "etiqueta final") & (v.ambiguo_contado_como == "no")].medida.map(
            lambda m: next(k for p, k in clave_med.items() if m.startswith(p))))
    amp = pd.read_csv(t / "llm_ampliada_resumen.csv").set_index("grupo").loc["Todos"]
    tj = leer_json(t / "llm_ampliada_tiempos.json")
    marc, tot = tj["reportes_marcados_por_el_detector"], tj["reportes"]
    cifra("llmval_no_marcados", tot - marc, miles(tot - marc), t / "llm_ampliada_tiempos.json",
          "reportes - reportes_marcados_por_el_detector")
    ic = lambda lo, hi: f"[{dec(lo, 1)}; {dec(hi, 1)}]"

    def fila(nombre, med, reportes, metodo):
        x = fin.loc[med]
        rango = ic(x.rango_wilson_inf, x.rango_wilson_sup) if pd.notna(x.rango_wilson_inf) else "--"
        return f"{nombre} & {reportes} & {dec(x.pct, 1)} & {ic(x.ic_inf, x.ic_sup)} & {metodo} & {rango} \\\\"

    filas = [
        fila("VPP", "vpp", f"{int(fin.loc['vpp'].k)} de {int(fin.loc['vpp'].n)}", "Wilson"),
        fila("VPN", "vpn", f"{int(fin.loc['vpn'].k)} de {int(fin.loc['vpn'].n)}", "Wilson"),
        fila("Sensibilidad ponderada", "sens", "--", "\\textit{Bootstrap}"),
        fila("Especificidad ponderada", "esp", "--", "\\textit{Bootstrap}"),
        "\\addlinespace",
        f"Reportes marcados por la regla & {miles(amp.reportes_con_inversion_k)} de {miles(amp.reportes_con_inversion_n)} & "
        f"{dec(amp.reportes_con_inversion_pct, 1)} & {ic(amp.reportes_con_inversion_ic_inf, amp.reportes_con_inversion_ic_sup)} & "
        "Wilson & -- \\\\",
        fila("Tasa de inversión corregida", "tasa", "--", "\\textit{Bootstrap}"),
    ]
    n_rep, n_adm = int(v.reportes_etiquetados.iloc[0]), int(v.admisiones_distintas.iloc[0])
    nota = (f"VPP: valor predictivo positivo; VPN: valor predictivo negativo. Referencia: "
            f"{n_rep} reportes de {n_adm} admisiones, etiquetados por un asistente de IA en dos pasadas independientes "
            f"(Sección \\ref{{sec:validez_regla}}). La muestra tiene {int(fin.loc['vpp'].n)} reportes marcados por la regla "
            f"y {int(fin.loc['vpn'].n)} no marcados; la sensibilidad, la especificidad y la tasa corregida ponderan cada "
            f"estrato por su peso en los {miles(tot)} reportes ({miles(marc)} marcados y {miles(tot - marc)} no marcados). "
            "Tasa corregida: proporción de reportes marcados por el VPP más la de no marcados por (1 $-$ VPN). "
            "\\textit{Bootstrap}: estratificado, de 2.000 remuestreos; como ningún reporte no marcado tuvo una inversión, "
            "el remuestreo no varía en ese estrato. Rango de Wilson: valores que resultan de combinar los límites de los "
            "intervalos de Wilson del VPP y del VPN.")
    escribir_tabla("llm_validez", f"{rel(pv)} y {rel(t / 'llm_ampliada_resumen.csv')}",
                   "\\begin{tabular}{P{4.4cm}rrrlr}\n\\toprule\n\\textbf{Medida} & \\textbf{Reportes} & "
                   "\\textbf{\\%} & \\textbf{IC 95\\,\\%} & \\textbf{Método} & \\textbf{Rango de Wilson} \\\\\n\\midrule\n" +
                   "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n", nota=nota)


def llm_entorno():
    """Parámetros efectivos del modelo de lenguaje y equipo usado (tabla de la metodología)."""
    pc = ROOT / "results" / "llm" / "configuracion_llm.json"
    pe = RES / "llm" / "muestra_ampliada" / "equipo.json"
    if not pc.exists() or not pe.exists():
        return
    c = leer_json(pc)
    e = json.loads(pe.read_text(encoding="utf-8-sig"))
    quien = {"proyecto": "Configuración del proyecto", "Modelfile": "Archivo de configuración del modelo",
             "nadie": "No se fija"}
    filas = []
    for x in c["parametros"]:
        if x["parametro"] == "stop":
            continue
        v = str(x["valor_efectivo"])
        if x["parametro"] == "seed":
            v = "no se fija en el uso; 42, 43 y 44 en la muestra ampliada"
        else:
            cifra(f"llmpar_{x['parametro']}", x["valor_efectivo"], v.replace(".", ","), pc, x["parametro"], version="protocolo")
        f = next((t for k, t in quien.items() if x["fijado_por"].startswith(k)), x["fijado_por"])
        if x["parametro"] == "seed":
            # Ronda 4 (Fase 3.6): en el uso normal nadie la fija; en la muestra ampliada la fija la
            # configuración del proyecto (muestra_ampliada.py, una semilla por ejecución).
            f = "Nadie en el uso normal; la configuración del proyecto en la muestra ampliada"
        filas.append(f"\\texttt{{{x['parametro'].replace('_', chr(92) + '_')}}} & {v.replace('.', ',')} & {f} \\\\")
    escribir_tabla("llm_parametros", f"{rel(pc)}", "\\begin{tabular}{lP{5.6cm}P{5.0cm}}\n\\toprule\n"
                   "\\textbf{Parámetro} & \\textbf{Valor} & \\textbf{Quién lo fija} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n")
    millones = c["parametros_modelo"] / 1e6
    cifra("llm_parametros_millones", millones, miles(round(millones / 100) * 100), pc, "parametros_modelo / 1e6, redondeado")
    cifra("llm_gb_modelo", c["bytes"] / 1e9, dec(c["bytes"] / 1e9, 1), pc, "bytes / 1e9")
    cifra("llm_contexto_max", c["contexto_maximo_modelo"], miles(c["contexto_maximo_modelo"]), pc, "contexto_maximo_modelo")
    cifra("equipo_memoria_gb", e["memoria_gb"], dec(e["memoria_gb"], 1), pe, "memoria_gb", version="protocolo")
    cifra("equipo_nucleos", e["nucleos_fisicos"], str(e["nucleos_fisicos"]), pe, "nucleos_fisicos", version="protocolo")
    cifra("equipo_hilos", e["nucleos_logicos"], str(e["nucleos_logicos"]), pe, "nucleos_logicos", version="protocolo")
    cifra("equipo_cpu", 8845, "8845", pe, "procesador (modelo)", version="identificador")
    cifra("equipo_gpu", 780, "780", pe, "procesador (gráfica integrada, sin uso)", version="identificador")
    cifra("gemma_tamanos_min", 1000, "1.000", ROOT / "INFORME SEMINARIO TITULO FINAL" / "ref_bib.bib",
          "gemma2025: tamaños de 1B a 27B", version="referencia")
    cifra("gemma_tamanos_max", 27000, "27.000", ROOT / "INFORME SEMINARIO TITULO FINAL" / "ref_bib.bib",
          "gemma2025: tamaños de 1B a 27B", version="referencia")
    cifra("ley_numero", 21719, "21.719", ROOT / "INFORME SEMINARIO TITULO FINAL" / "ref_bib.bib", "ley21719",
          version="referencia")


def posthoc():
    """Friedman y Holm exploratorios (src/posthoc_friedman.py), para el anexo."""
    p = RES / "tables" / "posthoc_friedman.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    f = d.iloc[0]
    cifra("friedman_chi2", f.estadistico, dec(f.estadistico, 2), p, "Friedman estadístico")
    cifra("friedman_p", f.p, pval(f.p), p, "Friedman p")
    filas = []
    for _, r in d.iloc[1:].iterrows():
        cifra(f"posthoc_{r.prueba[:8]}_{r.comparacion}_pholm", r.p_holm, pval(r.p_holm), p, f"{r.comparacion} p_holm")
        comp = r.comparacion
        for a, b in (("XGB_M1_Braden", "M1"), ("Braden_crudo", "puntaje de Braden"), ("XGB_M3", "XGBoost"),
                     ("LR_M3", "regresión logística"), ("RF_M3", "bosque aleatorio")):
            comp = comp.replace(a, b)
        comp = comp.replace("XGBoost vs M1", "Modelo principal (M3) vs M1").replace(
            "XGBoost vs puntaje", "Modelo principal (M3) vs puntaje")
        comp = comp[0].upper() + comp[1:]
        filas.append(f"{r.prueba.replace('Nadeau-Bengio', 'Nadeau y Bengio')} & {comp} & {pval(r.p)} & {pval(r.p_holm)} \\\\")
    escribir_tabla("posthoc", rel(p),
                   "\\begin{tabular}{P{4.4cm}P{5.2cm}cc}\n\\toprule\n\\textbf{Prueba} & \\textbf{Comparación} & "
                   "\\textbf{p} & \\textbf{p (Holm)} \\\\\n\\midrule\n" + "\n".join(filas) +
                   "\n\\bottomrule\n\\end{tabular}\n",
                   nota="p (Holm): valor p ajustado por el método de Holm dentro de cada familia de comparaciones. "
                   "Wilcoxon sobre los pliegues de la validación cruzada repetida; t corregido como en la Tabla "
                   "\\ref{tab:contrastes}.")


def charlson():
    p = RES_T / "charlson_pesos_comparacion.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    for _, r in d.iterrows():
        c = f"{r.version_a}__{r.version_b}".replace("|", "_")
        cifra(f"charlson_rho_{c}", r.spearman_rho, dec(r.spearman_rho), p, f"{r.version_a} vs {r.version_b} spearman_rho")
        cifra(f"charlson_cambian_pct_{c}", r.pct_que_cambian, dec(r.pct_que_cambian, 1), p,
              f"{r.version_a} vs {r.version_b} pct_que_cambian")
        cifra(f"charlson_cambian_pct2_{c}", r.pct_que_cambian, dec(r.pct_que_cambian, 2), p,
              f"{r.version_a} vs {r.version_b} pct_que_cambian, 2 decimales")


def dependencia():
    """Pacientes con más de una admisión y composición de la clase negativa (limitaciones)."""
    import duckdb
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    n = con.sql("SELECT subject_id, count(*) AS n FROM ml_features GROUP BY 1").df()
    otras = con.sql("""
        SELECT count(DISTINCT m.hadm_id) FROM ml_features m JOIN diagnoses_icd d USING (hadm_id)
        WHERE m.target_sacro = 0 AND d.icd_version = 10 AND d.icd_code LIKE 'L89%'""").fetchone()[0]
    neg = con.sql("SELECT count(*) FROM ml_features WHERE target_sacro = 0").fetchone()[0]
    con.close()
    src = "db/mimic4_lpp.duckdb (tabla ml_features)"
    multi = int((n.n > 1).sum())
    cifra("dep_pacientes_multi", multi, miles(multi), src, "pacientes con más de una admisión")
    cifra("dep_pacientes_multi_pct", 100 * multi / len(n), dec(100 * multi / len(n), 1), src,
          "pacientes con más de una admisión / pacientes")
    cifra("dep_admisiones_repetidas", int((n.n - 1).sum()), miles((n.n - 1).sum()), src, "admisiones más allá de la primera")
    test = pd.read_parquet(SPL / "test.parquet", columns=["subject_id"])
    rep_test = len(test) - test.subject_id.nunique()
    cifra("dep_test_repetidas", rep_test, miles(rep_test), SPL / "test.parquet", "admisiones de prueba más allá de la primera")
    cifra("dep_test_repetidas_pct", 100 * rep_test / len(test), dec(100 * rep_test / len(test), 1), SPL / "test.parquet",
          "admisiones repetidas / admisiones de prueba")
    cifra("neg_con_lpp_otra_zona", otras, miles(otras), "db/mimic4_lpp.duckdb (ml_features y diagnoses_icd)",
          "admisiones negativas con un código L89 de otra zona")
    cifra("neg_con_lpp_otra_zona_pct", 100 * otras / neg, dec(100 * otras / neg, 1),
          "db/mimic4_lpp.duckdb (ml_features y diagnoses_icd)", "negativas con L89 de otra zona / negativas")


def variables_anexo():
    """Anexo de variables de entrada (ronda 4, Fase 3.1): una fila por medición, con su origen en MIMIC-IV
    (tabla e itemid), su unidad y el rango con que src/feature_engineering.py descarta valores imposibles;
    una fila por bloque para la demografía, el tipo de admisión y las comorbilidades.

    Los itemid y los rangos se leen de las constantes de src/feature_engineering.py.  Las unidades vienen
    de los comentarios de esas constantes (laboratorios) y de la columna unitname de icu.d_items (signos
    vitales); los nombres en español, de la Tabla 1 y del texto del informe."""
    import feature_engineering as fe
    fuente = ROOT / "src" / "feature_engineering.py"
    resumen = RES / "tables" / "variables_entrada_resumen.csv"
    n = pd.read_csv(resumen).set_index("bloque")["variables"]
    nombre = {"heart_rate": "Frecuencia cardíaca", "sbp": "Presión arterial sistólica (no invasiva)",
              "dbp": "Presión arterial diastólica (no invasiva)", "spo2": "Saturación de oxígeno (oximetría de pulso)",
              "rr": "Frecuencia respiratoria", "temp_c": "Temperatura", "gcs_eye": "Glasgow: apertura ocular",
              "gcs_verbal": "Glasgow: respuesta verbal", "gcs_motor": "Glasgow: respuesta motora",
              "albumin": "Albúmina", "hemoglobin": "Hemoglobina", "creatinine": "Creatinina", "glucose": "Glucosa",
              "bun": "Nitrógeno ureico (BUN)", "sodium": "Sodio", "platelet": "Plaquetas", "hematocrit": "Hematocrito",
              "crp": "Proteína C reactiva", "inr": "INR", "lactate": "Lactato",
              "braden_sensory": "Percepción sensorial", "braden_moisture": "Humedad", "braden_activity": "Actividad",
              "braden_mobility": "Movilidad", "braden_nutrition": "Nutrición",
              "braden_friction": "Fricción y cizallamiento"}
    unidad = {"heart_rate": "lpm", "sbp": "mmHg", "dbp": "mmHg", "spo2": "\\%", "rr": "rpm", "temp_c": "°C",
              "gcs_eye": "puntos", "gcs_verbal": "puntos", "gcs_motor": "puntos", "albumin": "g/dL",
              "hemoglobin": "g/dL", "creatinine": "mg/dL", "glucose": "mg/dL", "bun": "mg/dL", "sodium": "mEq/L",
              "platelet": "miles/\\textmu L", "hematocrit": "\\%", "crp": "mg/L", "inr": "--", "lactate": "mmol/L"}

    def num(x):
        """Como en el código: 0.5 -> 0,5; 30.0 -> 30,0; 2000 -> 2.000."""
        return miles(x) if isinstance(x, int) and abs(x) >= 1000 else str(x).replace(".", ",")

    def filas(items, rangos, tabla, origen_temp=None):
        out = []
        for iid, var in items.items():
            lo, hi = rangos[iid]
            orig = f"{iid}"
            if var == "temp_c":
                orig = f"{iid} (°C) y {fe.TEMP_F_ITEMID} (°F, convertida a °C)"
                cifra("anexo_itemid_temp_f", fe.TEMP_F_ITEMID, str(fe.TEMP_F_ITEMID), fuente, "TEMP_F_ITEMID",
                      version="protocolo")
            out.append(f"{nombre[var]} & {orig} & {unidad[var]} & {num(lo)}--{num(hi)} \\\\")
            cifra(f"anexo_itemid_{var}", iid, str(iid), fuente, f"{tabla}: {var}", version="protocolo")
            cifra(f"anexo_rango_{var}_min", lo, num(lo), fuente, f"rango de {var} (mínimo)", version="protocolo")
            cifra(f"anexo_rango_{var}_max", hi, num(hi), fuente, f"rango de {var} (máximo)", version="protocolo")
        return out

    def encabezado(texto):
        return f"\\multicolumn{{4}}{{l}}{{{texto}}} \\\\"

    def bloque(nombre_b, texto):
        return f"{nombre_b} & \\multicolumn{{3}}{{P{{10.2cm}}}}{{{texto}}} \\\\"

    lineas = [encabezado(f"\\textbf{{Signos vitales}}: \\texttt{{icu.chartevents}}; {n['Signos vitales']} variables")]
    lineas += filas(fe.VITAL_ITEMS, fe.VITAL_RANGES, "VITAL_ITEMS")
    lineas += ["\\addlinespace", encabezado(f"\\textbf{{Laboratorios}}: \\texttt{{hosp.labevents}}; {n['Laboratorio']} variables")]
    lineas += filas(fe.LAB_ITEMS, fe.LAB_RANGES, "LAB_ITEMS")
    lineas += ["\\addlinespace", encabezado(f"\\textbf{{Escala de Braden}}: \\texttt{{icu.chartevents}}; "
                                            f"{n['Escala de Braden']} variables")]
    for iid, var in fe.BRADEN_ITEMS.items():
        hi = 3 if var == "braden_friction" else 4
        lineas.append(f"{nombre[var]} & {iid} & puntos & 1--{hi} (escala, sin filtro) \\\\")
        cifra(f"anexo_itemid_{var}", iid, str(iid), fuente, f"BRADEN_ITEMS: {var}", version="protocolo")
    lineas.append("Puntaje total & Suma de los últimos valores de las seis subescalas & puntos & 6--23 \\\\")
    lineas += ["\\addlinespace", encabezado("\\textbf{Otros bloques}")]
    lineas.append(bloque("Demografía", f"Edad al ingreso, reconstruida con \\texttt{{patients.anchor\\_age}}, "
                         f"\\texttt{{anchor\\_year}} y \\texttt{{admissions.admittime}}; sexo "
                         f"(\\texttt{{patients.gender}}), y tres indicadores de grupo etario (60 a 74, 75 a 84 y 85 "
                         f"años o más). {n['Demografía']} variables."))
    tipos = pd.read_csv(RES / "tables" / "variables_entrada.csv")
    tipos = [v.replace("adm_type_", "") for v in tipos.variable if v.startswith("adm_type_")]
    lineas.append(bloque("Tipo de admisión", "Un indicador por categoría de \\texttt{admissions.admission\\_type}, "
                         "que se asigna al ingreso: " + ", ".join(f"\\texttt{{\\footnotesize {t}}}" for t in tipos) +
                         f". {n['Administrativa']} variables."))
    lineas.append(bloque("Comorbilidades crónicas", "Un indicador por cada una de las 17 condiciones del índice de "
                         "Charlson, a partir de los códigos CIE-10 de la misma admisión en "
                         "\\texttt{hosp.diagnoses\\_icd}; cada condición se define por prefijos de código en "
                         f"\\texttt{{src/db\\_build.py}}. {n['Comorbilidades CIE-10 (Charlson)']} variables."))
    lineas.append(bloque("Solo en el modelo completo", "Duración de la hospitalización y de la estancia en UCI, que se "
                         "conocen al alta, y cinco diagnósticos de alta: sepsis, desnutrición, anemia, incontinencia y "
                         "coagulopatía (Sección \\ref{sec:variables})."))
    (OUT_TEX / "variables_anexo.tex").write_text(
        CABECERA.format(v=V, src=f"{rel(fuente)} (constantes) y {rel(resumen)}") + LONGTABLE_VARIABLES.format(
            filas="\n".join(lineas)), encoding="utf-8")


# Tabla larga del Anexo E. Va completa en el archivo generado: dentro de un longtable, \input no deja que la
# primera fila empiece con \multicolumn.
LONGTABLE_VARIABLES = r"""{{\footnotesize
\begin{{longtable}}{{P{{4.3cm}} P{{4.6cm}} P{{1.8cm}} P{{3.6cm}}}}
\caption[Variables de entrada del modelo principal]{{Variables de entrada del modelo principal: origen en MIMIC-IV v3.1, unidad y rango de plausibilidad.}}
\label{{tab:variables_anexo}} \\
\toprule
\textbf{{Variable}} & \textbf{{\texttt{{itemid}}}} & \textbf{{Unidad}} & \textbf{{Rango}} \\
\midrule
\endfirsthead
\multicolumn{{4}}{{l}}{{\textit{{Tabla \thetable{{}} (continuación)}}}} \\
\toprule
\textbf{{Variable}} & \textbf{{\texttt{{itemid}}}} & \textbf{{Unidad}} & \textbf{{Rango}} \\
\midrule
\endhead
\bottomrule
\multicolumn{{4}}{{P{{14.9cm}}}}{{\textit{{Nota.}} lpm: latidos por minuto; rpm: respiraciones por minuto. Los rangos de los signos vitales y de los laboratorios son los de \path|src/feature_engineering.py|; las subescalas de Braden no se filtran y su rango es el de la escala.}} \\
\endlastfoot
\bottomrule
\endfoot
{filas}
\end{{longtable}}
}}
"""


def configuracion():
    """Parámetros del diseño que el texto cita (configs/config.yaml y constantes de los scripts)."""
    p = ROOT / "configs" / "config.yaml"
    e = cfg["entrenamiento"]
    for clave, v in (("edad_minima", cfg["cohort"]["min_age"]), ("estancia_minima_h", cfg["cohort"]["min_los_hours"]),
                     ("ventana_h", cfg["features"]["vitals_window_hours"]), ("cv_folds", e["cv_folds"]),
                     ("cv_repeticiones", e["cv_repeticiones"]), ("lr_max_iter", e["lr_max_iter"]),
                     ("cie_version", cfg["labels"]["icd_version"])):
        cifra(f"cfg_{clave}", v, str(v), p, clave, str(v))
    for s in e["semillas_estabilidad"]:
        cifra(f"cfg_semilla_{s}", s, str(s), p, "semillas_estabilidad")
    cifra("cfg_semilla_base", cfg["splits"]["random_seed"], str(cfg["splits"]["random_seed"]), p, "splits.random_seed")
    pa = ROOT / "src" / "ablation_study.py"
    texto = pa.read_text(encoding="utf-8")
    nb = int(re.search(r"n_boot=(\d+), seed=SEED", texto).group(1))
    cifra("n_bootstrap", nb, miles(nb), pa, "bootstrap_auprc_diff(n_boot)", miles_en(nb))
    hiperparametros()
    cifra("pct_particion_train", 70, "70", ROOT / "data" / "splits" / "split_assignment.csv", "proporción de train")
    cifra("pct_particion_valtest", 15, "15", p, "splits.val_size / test_size")


def hiperparametros():
    """Tabla de hiperparámetros leída de los modelos que construye src/modelos.py."""
    import numpy as np
    import modelos as M
    s = pd.read_csv(SPL / "splits_summary.csv").set_index("split")
    y = np.r_[np.ones(int(s.loc["train", "n_sacro"])), np.zeros(int(s.loc["train", "n_total"] - s.loc["train", "n_sacro"]))]
    claves = {
        "LR": ["l1_ratio", "C", "solver", "class_weight", "max_iter", "random_state"],
        "RF": ["n_estimators", "max_depth", "class_weight", "n_jobs", "random_state"],
        "XGB": ["n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree", "scale_pos_weight",
                "eval_metric", "n_jobs", "random_state"],
    }
    construir = {"LR": lambda: M.make_lr(), "RF": lambda: M.make_rf(), "XGB": lambda: M.make_xgb(y)}
    filas = []
    for k in ("LR", "RF", "XGB"):
        prm = construir[k]().get_params()
        partes = []
        for c in claves[k]:
            v = prm.get(c)
            if v is None:
                continue
            if isinstance(v, float):
                v = f"{v:.4f}".rstrip("0").rstrip(".") if c == "scale_pos_weight" else f"{v:g}"
            esc = str(v).replace("_", "\\_")
            partes.append(f"\\texttt{{{c.replace('_', chr(92) + '_')}={esc}}}")
            cifra(f"hp_{k.lower()}_{c}", v, str(v).replace(".", ","), ROOT / "src" / "modelos.py", f"{k}.{c}")
        filas.append(f"{NOMBRE[k]} & " + ", ".join(partes) + ". \\\\")
    escribir_tabla("hiperparametros", "src/modelos.py (get_params de cada modelo)",
                   "\\begin{tabular}{P{2.8cm} P{10.6cm}}\n\\toprule\n\\textbf{Modelo} & \\textbf{Configuración} \\\\\n"
                   "\\midrule\n" + "\n".join(filas) + "\n\\bottomrule\n\\end{tabular}\n",
                   nota="Valores escritos con la sintaxis de las bibliotecas (punto decimal); los no listados quedan en "
                   "el valor por omisión de scikit-learn o de xgboost.")


def constantes():
    """Constantes que el texto cita y que no son resultados: definición de la escala de Braden y
    puntos operativos del protocolo.  Se registran con su fuente para que el verificador las acepte."""
    braden = ROOT / "INFORME SEMINARIO TITULO FINAL" / "ref_bib.bib"
    for v in (1, 3, 4, 6, 9, 10, 12, 13, 14, 15, 18, 19, 23):
        cifra(f"braden_escala_{v}", v, str(v), braden, "braden1987: rango y categorías de la escala", version="referencia")
    for clave, v, txt in (("ramadan_n", 37, "37"), ("ramadan_d", 92, "92"), ("ramadan_pct", 40.2, "40,2")):
        cifra(clave, v, txt, braden, "ramadan2025 (JAMA Netw Open 2025;8(12):e2550454, Resultados; verificado "
              "en la versión publicada el 2026-11-10)", version="referencia")
    cifra("charlson_condiciones", 17, "17", braden, "charlson1987: 17 condiciones", version="referencia")
    cifra("auroc_azar", 0.5, "0,5", ROOT / "src" / "tablas_informe.py", "valor del AUROC por azar (definición)", version="definicion")
    cifra("alfa", 0.05, "0,05", ROOT / "src" / "tablas_informe.py", "nivel de significancia del protocolo (definición)",
          version="protocolo")
    pc = ROOT / "src" / "punto_operativo_carga_fija.py"
    for v in (15, 20, 25, 30):
        cifra(f"carga_{v}", v, str(v), pc, "cargas de alerta evaluadas", version="protocolo")
    cifra("especificidad_80", 80, "80", ROOT / "src" / "train_baseline.py", "sensibilidad con especificidad 80 %",
          "80", version="protocolo")
    pf = RES_T / "flujo_cohorte.csv"
    f = pd.read_csv(pf, dtype={"paso": str}).set_index("paso")
    acc = 100 * (1 - f.loc["5", "admisiones"] / f.loc["4", "admisiones"])
    cifra("accuracy_trivial_pct", acc, dec(acc, 2), pf, "100 x (1 - positivos / cohorte)")


def entorno():
    p = RES / "entorno.json"
    e = leer_json(p)
    cifra("n_jobs", e["n_jobs"], str(e["n_jobs"]), p, "n_jobs")
    for k in ("python", "xgboost", "numpy", "scikit-learn", "scipy"):
        cifra(f"ver_{k}", e[k], str(e[k]), p, k)


def main():
    for fn in (cohorte, variables, tabla1, dependencia, modelos, carga_fija, ablacion, pacientes_unicos, contrastes, contrastes_cv5,
               charlson_ablacion, costo_estricto, braden,
               calibracion, estabilidad, atribucion, llm_v21, posthoc, charlson, configuracion, constantes, entorno,
               algoritmos, calibracion_modelos, literatura, llm_ampliada, llm_validez, llm_entorno, variables_anexo, llm_tasa_ponderada):
        fn()
    modelos(RES_COMP, sufijo="_completo", version="v2_1")
    d = pd.DataFrame(CIFRAS)
    out = RES / "cifras_informe.csv"
    d.to_csv(out, index=False, encoding="utf-8")
    # Copias de las instrucciones del LLM dentro de la carpeta del informe (el anexo las incluye;
    # así el informe compila también fuera del repositorio, por ejemplo en Overleaf)
    import shutil
    for nombre in ("system_prompt_frase.txt", "system_prompt_acciones.txt"):
        shutil.copy(ROOT / "src" / "llm_explainer" / nombre, OUT_TEX.parent / "Anexos" / nombre)
    log.info(f"{len(d)} cifras -> {out}; tablas -> {OUT_TEX}")


if __name__ == "__main__":
    main()
