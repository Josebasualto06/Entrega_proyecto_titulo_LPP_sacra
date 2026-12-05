"""
figuras_informe.py — Figuras del capítulo 4 y del Anexo A, una idea por figura.

Reglas:
  - un gráfico por figura (retroalimentación del profesor del 29/10);
  - PDF vectorial con la tipografía del informe (Times) y al ancho exacto con que se inserta
    (0,8 o 0,6 \\textwidth), de modo que ningún texto queda bajo 8 pt impreso (ronda 2, Fase 4);
  - una sola paleta apta para daltonismo y una codificación secundaria (estilo de línea o
    marcador); ver src/estilo_figuras.py;
  - sin títulos dentro de la figura (el texto va en el pie), coma decimal y nombres clínicos;
  - ninguna cifra escrita a mano: todo se lee de results/, models/ y data/.

Salida: por defecto results/<versión>/figs_informe/*.{pdf,png}.  Con --salida se escribe en otra
carpeta, por ejemplo la del informe (solo PDF), sin tocar results/:

    LPP_VERSION=v2_1_estricto LPP_VARIABLES=estricto python src/figuras_informe.py \\
        --salida "INFORME SEMINARIO TITULO FINAL/figs_v21" --solo-pdf

Con LPP_DATOS_FIGURAS=<archivo.csv>, cada figura registra un resumen de los datos que dibuja, para
comprobar que regenerarla no cambia ningún valor.
"""

import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estilo_figuras as E
from utils import ROOT, get_config, setup_logging

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve

warnings.filterwarnings("ignore")
log = setup_logging()
cfg = get_config()
RES = ROOT / cfg["paths"]["results"]
SPL = ROOT / cfg["paths"]["splits"]
MOD = ROOT / cfg["paths"]["models"]
OUT = RES / "figs_informe"
SOLO_PDF = False
ESTRICTO = "estricto" in str(cfg.get("version") or "")
E.aplicar_estilo()
INDICE = []

NOMBRE = {"XGB": "XGBoost", "RF": "Bosque aleatorio", "LR": "Regresión logística", "Braden": "Puntaje de Braden"}

BASE = {"braden_total": "Braden: puntaje total", "braden_friction": "Braden: fricción", "braden_mobility": "Braden: movilidad",
        "braden_activity": "Braden: actividad", "braden_moisture": "Braden: humedad", "braden_nutrition": "Braden: nutrición",
        "braden_sensory": "Braden: percepción sensorial", "los_hosp_hours": "Horas de hospitalización",
        "los_icu_hours": "Horas en UCI", "age_at_adm": "Edad", "heart_rate": "Frecuencia cardíaca", "sbp": "Presión sistólica",
        "dbp": "Presión diastólica", "spo2": "Saturación de oxígeno", "rr": "Frecuencia respiratoria", "temp_c": "Temperatura",
        "gcs_eye": "Glasgow ocular", "gcs_verbal": "Glasgow verbal", "gcs_motor": "Glasgow motor", "albumin": "Albúmina",
        "hemoglobin": "Hemoglobina", "creatinine": "Creatinina", "glucose": "Glucosa", "bun": "Nitrógeno ureico", "sodium": "Sodio",
        "platelet": "Plaquetas", "hematocrit": "Hematocrito", "crp": "Proteína C reactiva", "inr": "INR", "lactate": "Lactato",
        "sepsis": "Sepsis", "malnutrition": "Desnutrición", "anemia": "Anemia", "incontinence": "Incontinencia",
        "coagulopathy": "Coagulopatía", "heart_failure": "Insuficiencia cardíaca", "renal_disease": "Enfermedad renal",
        "charlson_score": "Índice de Charlson", "is_female": "Sexo femenino", "dementia": "Demencia",
        "diabetes_complicated": "Diabetes con complicaciones", "diabetes_uncomplicated": "Diabetes sin complicaciones",
        "copd": "Enfermedad pulmonar obstructiva crónica", "hemiplegia": "Hemiplejía", "malignancy": "Neoplasia",
        "metastatic_cancer": "Tumor sólido metastásico", "cerebrovascular": "Enfermedad cerebrovascular",
        "peripheral_vascular": "Enfermedad vascular periférica", "myocardial_infarction": "Infarto agudo de miocardio",
        "liver_mild": "Enfermedad hepática leve", "liver_severe": "Enfermedad hepática moderada o grave",
        "peptic_ulcer": "Úlcera péptica", "connective_tissue": "Enfermedad del tejido conectivo", "aids_hiv": "VIH/sida",
        "age_joven": "Edad 60-74", "age_viejo": "Edad 75-84", "age_longevo": "Edad 85 o más",
        "braden_any_flag_missing": "Braden sin registro"}
SUF = {"mean": "promedio", "std": "variabilidad", "min": "mínimo", "max": "máximo", "median": "mediana",
       "count": "n.º de mediciones", "last": "último", "slope": "tendencia", "flag_missing": "sin medición"}


def etiqueta(v: str) -> str:
    if v in BASE:
        return BASE[v]
    if v.startswith("adm_type_"):
        return "Tipo de admisión: " + v[len("adm_type_"):].lower()
    for s, t in SUF.items():
        if v.endswith("_" + s) and v[: -(len(s) + 1)] in BASE:
            return f"{BASE[v[: -(len(s) + 1)]]} ({t})"
    return v


def coma(ax, ejes="xy"):
    """Coma decimal en los ejes numéricos lineales con el formateador por defecto."""
    from matplotlib.ticker import FuncFormatter, ScalarFormatter
    for eje, escala in (("x", ax.get_xscale()), ("y", ax.get_yscale())):
        a = ax.xaxis if eje == "x" else ax.yaxis
        if eje in ejes and escala == "linear" and type(a.get_major_formatter()) is ScalarFormatter:
            a.set_major_formatter(FuncFormatter(E.coma_decimal))


def _traducir(fig):
    """Los gráficos de la librería shap traen textos en inglés y punto decimal."""
    import re as _re
    reemplazos = [(r"(\d+) other features", r"otras \1 variables"), (r"^High$", "Alto"), (r"^Low$", "Bajo"),
                  (r"\$?E\[f\(X\)\]\$?", "valor base"), (r"\$?f\(x\)\$?", "predicción"),
                  (r"(\d)\.(\d)", r"\1,\2")]
    for ax in fig.axes:
        for eje in (ax.xaxis, ax.yaxis):
            etiquetas = [t.get_text() for t in eje.get_ticklabels()]
            nuevas = etiquetas[:]
            for i, t in enumerate(etiquetas):
                for patron, rep in reemplazos:
                    nuevas[i] = _re.sub(patron, rep, nuevas[i])
            if nuevas != etiquetas:
                eje.set_ticks(eje.get_ticklocs())
                eje.set_ticklabels(nuevas)
        for t in ax.texts:
            for patron, rep in reemplazos:
                t.set_text(_re.sub(patron, rep, t.get_text()))


def guardar(fig, nombre: str, fuente: str, idea: str, ancho=E.ANCHO_NORMAL, alto=3.0, coma_ejes=True):
    OUT.mkdir(parents=True, exist_ok=True)
    if coma_ejes:
        for ax in fig.axes:
            coma(ax)
    E.registrar_datos(fig, nombre)
    E.guardar_exacto(fig, OUT / nombre, ancho, alto, png=not SOLO_PDF)
    plt.close(fig)
    INDICE.append({"figura": nombre, "idea": idea, "fuente": fuente, "script": "src/figuras_informe.py",
                   "ancho_textwidth": round(ancho / E.TEXTWIDTH_IN, 2)})


def _j(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def _predicciones():
    test = pd.read_parquet(SPL / "test.parquet")
    y = test["target_sacro"].to_numpy()
    p = {}
    for k, archivo in (("XGB", "xgb_baseline.pkl"), ("RF", "rf_baseline.pkl"), ("LR", "lr_baseline.pkl")):
        o = pickle.load(open(MOD / archivo, "rb"))
        p[k] = o["model"].predict_proba(test[o["feature_cols"]].to_numpy(dtype=np.float32))[:, 1]
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    b = con.sql("SELECT hadm_id, braden_total FROM ml_features").df()
    con.close()
    b = test[["hadm_id"]].merge(b, on="hadm_id", how="left")["braden_total"]
    p["Braden"] = -b.fillna(99).to_numpy()
    return test, y, p


def matriz(modelo: str, nombre: str):
    cm = pd.read_csv(RES / "confusion_matrices_test.csv")
    r = cm[(cm.model == modelo) & (cm.threshold_type == "Youden")].iloc[0]
    m = np.array([[r.tp, r.fn], [r.fp, r.tn]])
    fig, ax = plt.subplots()
    ax.imshow(np.array([[1, 0.25], [0.25, 0.08]]), cmap="Blues", vmin=0, vmax=1.4)
    for i in range(2):
        for k in range(2):
            ax.text(k, i, f"{int(m[i, k]):,}".replace(",", "."), ha="center", va="center", fontsize=11,
                    color="white" if (i, k) == (0, 0) else E.TINTA)
    ax.set_xticks([0, 1], ["Alerta", "Sin alerta"])
    ax.set_yticks([0, 1], ["Con LPP sacra", "Sin LPP sacra"])
    ax.set_xlabel("Predicción del modelo (umbral de validación)")
    ax.set_ylabel("Diagnóstico real")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    guardar(fig, nombre, "results/<v>/confusion_matrices_test.csv (umbral de validación)",
            f"Matriz de confusión de {NOMBRE[modelo]} en prueba", ancho=E.ANCHO_COMPACTO, alto=2.9, coma_ejes=False)


def _calibrada(p, modelo):
    cal = pickle.load(open(MOD / f"platt_{modelo.lower()}.pkl", "rb"))
    q = cal["calibrador"].predict_proba(np.clip(p[modelo], 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
    return cal, q


def distribuciones(test, y, p):
    """Una figura por modelo, con los mismos tramos y la misma escala en las tres."""
    qs = {k: _calibrada(p, k)[1] for k in ("LR", "RF", "XGB")}
    lo = min(q.min() for q in qs.values())
    hi = max(q.max() for q in qs.values())
    bins = np.logspace(np.log10(lo), np.log10(hi), 40)
    for k in ("LR", "RF", "XGB"):
        distribucion(test, y, p, k, bins)


def distribucion(test, y, p, modelo="XGB", bins=None):
    cal, q = _calibrada(p, modelo)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    if bins is None:
        bins = np.logspace(np.log10(q.min()), np.log10(q.max()), 35)
    fig, ax = plt.subplots()
    # Proporción de admisiones de cada clase en cada tramo (no densidad, que exagera los tramos angostos)
    ax.hist(q[y == 0], bins=bins, weights=np.full((y == 0).sum(), 1 / (y == 0).sum()),
            color=E.GRIS_CLARO, label="Sin LPP sacra")
    ax.hist(q[y == 1], bins=bins, weights=np.full((y == 1).sum(), 1 / (y == 1).sum()),
            alpha=0.75, color=E.CON_LPP, label="Con LPP sacra")
    ax.axvline(cal["umbral_calibrado"], color=E.TINTA, lw=1.1, ls="--", label="Umbral de alerta (validación)")
    ax.axvline(cal["prevalencia_basal_cohorte"], color=E.GRIS_OSCURO, lw=1.1, ls=":", label="Prevalencia de la cohorte")
    ax.set_xscale("log")
    marcas = [m for m in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.4, 0.7)
              if bins[0] * 0.95 <= m <= bins[-1] * 1.05]
    ax.xaxis.set_major_locator(FixedLocator(marcas))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: E.coma_decimal(round(100 * x, 1)) + " %"))
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel(f"Probabilidad calibrada de LPP sacra según {NOMBRE[modelo]} (%, escala logarítmica)")
    ax.set_ylabel("Proporción de admisiones de la clase")
    ax.legend(loc="upper right")
    m = modelo.lower()
    guardar(fig, f"distribucion_probabilidad_{m}", f"modelos/<v>/{m}_baseline.pkl + platt_{m}.pkl + test.parquet",
            f"Separación de las clases y dónde cae el umbral ({NOMBRE[modelo]})", alto=2.9)


def distribuciones_paneles(test, y, p):
    """Ronda 4 (Fase 7.3): las tres distribuciones en una figura de tres paneles, (a) regresión logística,
    (b) bosque aleatorio y (c) XGBoost, con los mismos tramos, la misma escala logarítmica en x y el mismo
    eje y, para compararlas a simple vista. Cada panel dibuja lo mismo que distribucion()."""
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    qs = {k: _calibrada(p, k) for k in ("LR", "RF", "XGB")}
    lo = min(q.min() for _, q in qs.values())
    hi = max(q.max() for _, q in qs.values())
    bins = np.logspace(np.log10(lo), np.log10(hi), 40)
    fig, ejes = plt.subplots(3, 1, sharex=True, sharey=True)
    for ax, k, letra in zip(ejes, ("LR", "RF", "XGB"), "abc"):
        cal, q = qs[k]
        ax.hist(q[y == 0], bins=bins, weights=np.full((y == 0).sum(), 1 / (y == 0).sum()),
                color=E.GRIS_CLARO, label="Sin LPP sacra")
        ax.hist(q[y == 1], bins=bins, weights=np.full((y == 1).sum(), 1 / (y == 1).sum()),
                alpha=0.75, color=E.CON_LPP, label="Con LPP sacra")
        ax.axvline(cal["umbral_calibrado"], color=E.TINTA, lw=1.1, ls="--", label="Umbral de alerta (validación)")
        ax.axvline(cal["prevalencia_basal_cohorte"], color=E.GRIS_OSCURO, lw=1.1, ls=":",
                   label="Prevalencia de la cohorte")
        ax.text(0.01, 0.95, f"({letra}) {NOMBRE[k]}" + (" (modelo principal)" if k == "XGB" else ""),
                transform=ax.transAxes, ha="left", va="top", fontsize=E.LETRA)
        ax.set_xscale("log")
    marcas = [m for m in (0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.4, 0.7) if bins[0] * 0.95 <= m <= bins[-1] * 1.05]
    ejes[-1].xaxis.set_major_locator(FixedLocator(marcas))
    ejes[-1].xaxis.set_minor_locator(NullLocator())
    ejes[-1].xaxis.set_major_formatter(FuncFormatter(lambda x, _p: E.coma_decimal(round(100 * x, 1)) + " %"))
    ejes[-1].set_xlim(bins[0], bins[-1])
    ejes[-1].set_xlabel("Probabilidad calibrada de LPP sacra (%, escala logarítmica)")
    ejes[1].set_ylabel("Proporción de admisiones de la clase")
    h, l = ejes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=2)
    fig.set_layout_engine("constrained")
    guardar(fig, "distribucion_probabilidad", "modelos/<v>/{lr,rf,xgb}_baseline.pkl + platt_*.pkl + test.parquet",
            "Separación de las clases y dónde cae el umbral, en los tres modelos con la misma escala", alto=5.4)


def curvas_pr(y, p):
    fig, ax = plt.subplots()
    for k in ("XGB", "RF", "LR", "Braden"):
        pr, rc, _ = precision_recall_curve(y, p[k])
        ax.plot(rc, pr, color=E.COLOR[k], lw=1.9 if k == "XGB" else 1.4, ls=E.LINEA[k], label=NOMBRE[k])
    ax.axhline(y.mean(), color=E.TINTA, lw=0.7, ls="-", label="Azar (prevalencia de prueba)")
    ax.set_xlabel("Sensibilidad")
    ax.set_ylabel("Precisión (VPP)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper right")
    guardar(fig, "curvas_precision_sensibilidad", "modelos/<v> + test.parquet + ml_features (Braden)",
            "Los tres modelos frente a Braden en todo el rango de umbrales", alto=3.5)


def ablacion(metrica="AUPRC"):
    """Una figura por métrica (AUPRC, la primaria, y AUROC), en la validación cruzada repetida 5 × 5."""
    t = pd.read_csv(RES / "tables" / "ablacion_cv_repetida.csv")
    col = metrica.lower()
    nombres = {"M1": "M1: solo Braden", "M2": "M2: sin Braden", "M3": "M3: modelo principal",
               "M6": "M6: sin comorbilidades"}
    t["nombre"] = t.configuracion.map(nombres)
    fig, ax = plt.subplots()
    colores = [E.XGB if m == "M3" else E.GRIS for m in t.configuracion]
    ax.barh(t.nombre, t[f"cv_{col}_media"], xerr=t[f"cv_{col}_sd"], color=colores, ecolor=E.GRIS_OSCURO,
            capsize=2, height=0.6)
    ax.axvline(t.loc[t.configuracion == "M3", f"cv_{col}_media"].iloc[0], color=E.XGB, lw=0.9, ls="--")
    ax.invert_yaxis()
    if metrica == "AUROC":
        ax.set_xlim(0.5, 1.0)          # 0,5 es el azar en AUROC
    ax.set_xlabel(f"{metrica} en validación cruzada repetida 5 × 5 (media ± desviación)")
    guardar(fig, f"ablacion_{metrica.lower()}", "results/<v>/tables/ablacion_cv_repetida.csv",
            f"Qué aporta cada bloque de variables ({metrica})", alto=0.42 * len(t) + 0.75)


def escalera():
    c = pd.read_csv(RES / "tables" / "contraste_cv_repetida.csv")
    c = c[c.metrica == "AUPRC"]
    crudo = c[c.comparacion == "XGB_M3 vs Braden_crudo"].iloc[0]
    m1 = c[c.comparacion == "XGB_M1_Braden vs Braden_crudo"].iloc[0]
    prev = pd.read_parquet(SPL / "train.parquet", columns=["target_sacro"])["target_sacro"].mean()
    etiquetas = ["Puntaje de\nBraden", "M1\n(solo Braden)", "Modelo\nprincipal (M3)"]
    valores = [crudo.media_b, m1.media_a, crudo.media_a]
    fig, ax = plt.subplots()
    ax.bar(etiquetas, valores, color=[E.BRADEN, E.GRIS, E.XGB], width=0.6)
    for i, v in enumerate(valores):
        ax.text(i, v + 0.004, f"{v:.4f}".replace(".", ",") + "\n(" + f"{v / prev:.2f}".replace(".", ",") + ")",
                ha="center", va="bottom", fontsize=E.LETRA_CHICA)
    ax.axhline(prev, color=E.TINTA, lw=0.8, ls=":", label="Azar (prevalencia)")
    ax.legend(loc="upper left")
    ax.set_ylabel("AUPRC (validación cruzada 5 × 5)")
    ax.set_ylim(0, max(valores) * 1.4)
    guardar(fig, "comparacion_braden", "results/<v>/tables/contraste_cv_repetida.csv + train.parquet",
            "Cuánto aporta modelar Braden y cuánto sumar información clínica", ancho=E.ANCHO_COMPACTO, alto=3.0)


def shap_importancia():
    s = pd.read_parquet(RES / "shap_values_sacro.parquet")
    cols = [c for c in s.columns if c not in ("hadm_id", "target_sacro")]
    top = s[cols].abs().mean().sort_values(ascending=False).head(15)[::-1]
    fig, ax = plt.subplots()
    es_braden = [v.startswith("braden") for v in top.index]
    barras = ax.barh([etiqueta(v) for v in top.index], top.values,
                     color=[E.BRADEN if b else E.XGB for b in es_braden], height=0.65)
    for barra, b in zip(barras, es_braden):
        if b:
            barra.set_hatch("///")
            barra.set_edgecolor("white")
    ax.set_xlabel("Valor absoluto medio de SHAP en prueba (escala logit)")
    ax.legend(handles=[Patch(facecolor=E.BRADEN, hatch="///", edgecolor="white", label="Variables de Braden"),
                       Patch(facecolor=E.XGB, label="Otras variables")], loc="lower right")
    guardar(fig, "shap_importancia", "results/<v>/shap_values_sacro.parquet",
            "Variables que más influyen en el modelo (Braden con trama)", alto=4.0)


def _divergente():
    """Valor de la variable, de bajo (azul) a alto (rojo), pasando por violeta: ningún tramo se
    confunde con el fondo blanco, y el eje azul-rojo se conserva en las formas comunes de daltonismo."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("bajo_alto", [E.DIV_BAJO, "#8f5bb5", E.DIV_ALTO])


def shap_beeswarm(test):
    import shap
    s = pd.read_parquet(RES / "shap_values_sacro.parquet").set_index("hadm_id")
    cols = [c for c in s.columns if c != "target_sacro"]
    X = test.set_index("hadm_id").loc[s.index, cols]
    # Ronda 4 (Fase 9.4): al ancho completo del texto y más alta, para que los puntos y los rótulos se lean
    shap.summary_plot(s[cols].to_numpy(), X, feature_names=[etiqueta(c) for c in cols], max_display=15,
                      show=False, plot_size=(E.TEXTWIDTH_IN, 5.6), color_bar_label="Valor de la variable",
                      cmap=_divergente())
    fig = plt.gcf()
    fig.axes[0].set_xlabel("Valor SHAP en escala logit (a la derecha, más riesgo)")
    for ax in fig.axes:
        ax.tick_params(labelsize=E.LETRA_CHICA)
        ax.xaxis.label.set_size(E.LETRA)
        ax.yaxis.label.set_size(E.LETRA)
    _traducir(fig)
    guardar(fig, "shap_beeswarm", "results/<v>/shap_values_sacro.parquet + test.parquet",
            "Dirección del efecto de las 15 variables principales", ancho=E.TEXTWIDTH_IN, alto=5.6)


def _parecido(c1, c2, tol=0.08):
    from matplotlib.colors import to_rgb
    return all(abs(a - b) < tol for a, b in zip(to_rgb(c1), to_rgb(c2)))


def _valores_en_flechas(fig, ancho, alto, letra=E.LETRA, holgura_pt=3):
    """Ubica el valor de cada flecha de la cascada con el tamaño final de la figura.

    shap decide si el valor cabe dentro de la flecha con su propio tamaño de figura (8 pulgadas de ancho) y
    letra de 12 puntos; al llevarla al ancho del informe, algunos valores dejan de caber y se cortan. Aquí se
    decide con el ancho final y la letra del informe: si el valor no cabe con holgura, va a continuación de
    la punta, del color de la flecha. _traducir() amplía el eje principal al fijar las marcas con coma
    decimal; los ejes auxiliares de "valor base" y "predicción" se igualan al principal para que sus
    rótulos queden sobre sus líneas.
    """
    import re
    from matplotlib.patches import FancyArrow
    ax = fig.axes[0]
    flechas = [p for p in ax.patches if isinstance(p, FancyArrow)]
    textos = [t for t in ax.texts if t.get_text().strip()]
    for t in textos:
        t.set_fontsize(letra)
        # shap borra el cero final ("+0,2"); todos los valores van con dos decimales
        s = t.get_text().strip()
        if re.fullmatch(r"[+−-]\d+,\d", s):
            t.set_text(s + "0")
        elif re.fullmatch(r"[+−-]\d+", s):
            t.set_text(s + ",00")
    fig.set_size_inches(ancho, alto)
    px = fig.dpi / 72 * holgura_pt                                   # holgura en píxeles

    def a_datos(pixeles):
        inv = ax.transData.inverted()
        return abs(inv.transform((pixeles, 0))[0] - inv.transform((0, 0))[0])

    for _ in range(4):
        for aux in fig.axes[1:]:
            aux.set_xlim(ax.get_xlim())
        fig.tight_layout(pad=0.3)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        for t in textos:
            y = t.get_position()[1]
            fila = [f for f in flechas if abs(f.get_xy()[:, 1].mean() - y) < 0.3]
            if not fila:
                continue
            x0, x1 = fila[0].get_xy()[:, 0].min(), fila[0].get_xy()[:, 0].max()
            t.set_position(((x0 + x1) / 2, y))
            t.set_ha("center")
            t.set_color("white")
            if t.get_window_extent(r).width + 2 * px > fila[0].get_window_extent(r).width:
                positivo = not t.get_text().lstrip().startswith(("−", "-"))
                t.set_position((x1 + a_datos(px), y) if positivo else (x0 - a_datos(px), y))
                t.set_ha("left" if positivo else "right")
                t.set_color(fila[0].get_facecolor())
        caja = ax.get_window_extent(r)
        izq = caja.x0 - min(t.get_window_extent(r).x0 for t in textos)      # > 0: un valor sale por la izquierda
        der = max(t.get_window_extent(r).x1 for t in textos) - caja.x1      # > 0: un valor sale por la derecha
        if izq <= 0 and der <= 0:
            break
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin - (a_datos(izq + px) if izq > 0 else 0), xmax + (a_datos(der + px) if der > 0 else 0))
    for aux in fig.axes[1:]:
        aux.set_xlim(ax.get_xlim())


def shap_cascada():
    import shap
    sel = pd.read_csv(RES / "llm" / "seleccion_casos_v2.csv")
    h = int(sel.loc[sel.caso == "A", "hadm_id"].iloc[0])
    o = pickle.load(open(MOD / "xgb_baseline.pkl", "rb"))
    test = pd.read_parquet(SPL / "test.parquet").set_index("hadm_id")
    expl = shap.TreeExplainer(o["model"])
    fila = test.loc[[h], o["feature_cols"]].to_numpy(dtype=np.float32)
    v = expl.shap_values(fila)[0]
    con = duckdb.connect(str(ROOT / cfg["paths"]["db"]), read_only=True)
    crudos = con.execute("SELECT * FROM ml_features WHERE hadm_id = ?", [h]).df().iloc[0]
    con.close()
    datos = [crudos[c] if c in crudos.index else test.loc[h, c] for c in o["feature_cols"]]
    e = shap.Explanation(values=v, base_values=float(np.ravel(expl.expected_value)[0]),
                         data=np.array(datos, dtype=object), feature_names=[etiqueta(c) for c in o["feature_cols"]])
    shap.plots.waterfall(e, max_display=10, show=False)
    fig = plt.gcf()
    rojo, azul = shap.plots.colors.red_rgb, shap.plots.colors.blue_rgb
    for ax in fig.axes:
        for parche in ax.patches:
            fc = parche.get_facecolor()
            if _parecido(fc, rojo):
                parche.set_facecolor(E.DIV_ALTO)
                parche.set_edgecolor(E.DIV_ALTO)
            elif _parecido(fc, azul):
                parche.set_facecolor(E.DIV_BAJO)
                parche.set_edgecolor(E.DIV_BAJO)
        for t in ax.texts:
            if _parecido(t.get_color(), rojo):
                t.set_color(E.DIV_ALTO)
            elif _parecido(t.get_color(), azul):
                t.set_color(E.DIV_BAJO)
        ax.tick_params(labelsize=E.LETRA_CHICA)
    _traducir(fig)
    # Los rótulos "valor base" y "predicción" del eje superior e inferior auxiliares se alinean hacia
    # dentro de la figura para que no se corten en el borde. La escala logit se declara en el pie.
    for ax in fig.axes[1:]:
        textos = [t.get_text() for t in ax.get_xticklabels()]
        if len(textos) == 2 and any(p in textos[0] for p in ("predicción", "valor base")):
            salto = textos[0][: len(textos[0]) - len(textos[0].lstrip("\n"))]   # shap baja el rótulo con "\n"
            rotulo = salto + (textos[0].strip() + " " + textos[1].replace("$", "").strip()).replace(".", ",")
            ax.set_xticks(ax.get_xticks(), [rotulo, ""])
            ax.get_xticklabels()[0].set_ha("right" if "predicción" in rotulo else "left")
    _valores_en_flechas(fig, E.ANCHO_NORMAL, 4.2)
    guardar(fig, "shap_cascada_caso_A", "modelos/<v>/xgb_baseline.pkl + seleccion_casos_v2.csv + ml_features",
            "Por qué el modelo alertó en un caso concreto (caso A)", alto=4.2)


def calibracion(y, p):
    cal = pickle.load(open(MOD / "platt_xgb.pkl", "rb"))
    q = cal["calibrador"].predict_proba(np.clip(p["XGB"], 1e-6, 1 - 1e-6).reshape(-1, 1))[:, 1]
    fig, ax = plt.subplots()
    for prob, nombre, color, ls, mk in ((p["XGB"], "Sin calibrar", E.GRIS, "--", "s"),
                                        (q, "Calibrado (Platt)", E.XGB, "-", "o")):
        fo, mp = calibration_curve(y, prob, n_bins=10, strategy="quantile")
        ax.plot(mp, fo, marker=mk, ms=4, color=color, ls=ls, label=nombre)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], color=E.TINTA, lw=0.7, ls=":", label="Calibración perfecta")
    ax.set_xlabel("Probabilidad predicha (media por decil)")
    ax.set_ylabel("Fracción observada de LPP sacra")
    ax.legend(loc="upper left")
    guardar(fig, "calibracion_xgb", "modelos/<v>/xgb_baseline.pkl + platt_xgb.pkl + test.parquet",
            "El puntaje crudo sobrestima; Platt lo corrige", ancho=E.ANCHO_COMPACTO, alto=3.7)


def semillas():
    s = pd.read_csv(RES / "tables" / "estabilidad_modelos_semillas.csv")
    fig, ax = plt.subplots()
    for i, k in enumerate(("XGB", "RF", "LR")):
        d = s[s.modelo == k]
        ax.scatter(np.full(len(d), i) + np.linspace(-0.12, 0.12, len(d)), d.test_auprc, color=E.COLOR[k],
                   marker=E.MARCADOR[k], s=18, zorder=3)
        ax.hlines(d.test_auprc.mean(), i - 0.25, i + 0.25, color=E.COLOR[k], lw=1.5)
    ax.set_xticks(range(3), [NOMBRE[k] for k in ("XGB", "RF", "LR")])
    ax.set_ylabel("AUPRC en prueba")
    guardar(fig, "estabilidad_semillas", "results/<v>/tables/estabilidad_modelos_semillas.csv",
            "Cuánto cambia el resultado al reentrenar con otra semilla", ancho=E.ANCHO_COMPACTO, alto=2.8)


def barrido_njobs():
    b = pd.read_csv(RES / "tables" / "barrido_n_jobs.csv")
    fig, ax = plt.subplots()
    ax.plot(b.orden, b.test_auprc, marker="o", ls="none", color=E.XGB)   # categorías: sin líneas que sugieran continuidad
    ax.set_xticks(b.orden, [f"{n}" + ("\n(repetido)" if i > 0 and n in list(b.n_jobs[:i]) else "")
                            for i, n in enumerate(b.n_jobs)])
    ax.set_xlabel("Número de hilos de ejecución\n(misma semilla, mismos datos)")
    ax.set_ylabel("AUPRC en el conjunto de prueba")
    # Ronda 4 (Fase 9.4): marcas cada 0,005 con tres decimales (antes el formateador mezclaba 2, 3 y 4 decimales)
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.3f}".replace(".", ",")))
    guardar(fig, "barrido_hilos", "results/<v>/tables/barrido_n_jobs.csv",
            "Cambiar solo el número de hilos modifica el resultado; repetir el mismo valor lo reproduce",
            ancho=E.ANCHO_COMPACTO, alto=2.9)


def main():
    global OUT, SOLO_PDF
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", help="carpeta de salida (por defecto results/<v>/figs_informe)")
    ap.add_argument("--solo-pdf", action="store_true", help="no escribir PNG")
    ap.add_argument("--solo", nargs="*", help="generar solo estas figuras (nombres sin extensión)")
    a = ap.parse_args()
    if a.salida:
        OUT = (ROOT / a.salida) if not Path(a.salida).is_absolute() else Path(a.salida)
    SOLO_PDF = a.solo_pdf
    quiere = (lambda n: n in a.solo) if a.solo else (lambda n: True)
    test, y, p = _predicciones()
    for modelo, nombre in (("XGB", "matriz_confusion_xgb"), ("RF", "anexo_matriz_confusion_rf"),
                           ("LR", "anexo_matriz_confusion_lr")):
        if quiere(nombre):
            matriz(modelo, nombre)
    if any(quiere(f"distribucion_probabilidad_{m}") for m in ("lr", "rf", "xgb")):
        distribuciones(test, y, p)
    if quiere("distribucion_probabilidad"):
        distribuciones_paneles(test, y, p)
    tareas = [("curvas_precision_sensibilidad", lambda: curvas_pr(y, p)), ("ablacion_auprc", lambda: ablacion("AUPRC")),
              ("ablacion_auroc", lambda: ablacion("AUROC")), ("comparacion_braden", escalera),
              ("shap_importancia", shap_importancia), ("shap_beeswarm", lambda: shap_beeswarm(test)),
              ("shap_cascada_caso_A", shap_cascada), ("calibracion_xgb", lambda: calibracion(y, p)),
              ("estabilidad_semillas", semillas), ("barrido_hilos", barrido_njobs)]
    for nombre, f in tareas:
        if quiere(nombre):
            f()
    if not a.salida:                       # el índice va con los resultados, no en la carpeta del informe
        pd.DataFrame(INDICE).to_csv(OUT / "indice_figuras.csv", index=False, encoding="utf-8")
    log.info(f"{len(INDICE)} figuras en {OUT}")


if __name__ == "__main__":
    main()
