"""
correr_lote_v2_1.py — Corre la etapa 2 del lote v2.1 completo, en orden, y deja
constancia de todo.

Por qué existe: la auditoría encontró resultados de versiones distintas mezclados
en la misma carpeta, y dos "modelos completos" que no coincidían.  Este
orquestador regenera en una sola corrida todo lo que depende de los modelos, con
la misma configuración, y al final verifica que no haya modelos divergentes.

Antes de correrlo, el autor debe haber fijado entrenamiento.indice_charlson en
configs/config.yaml (decisión D4).

Salidas, además de las de cada script:
  results/v2_1/logs/<script>.log      salida completa de cada paso
  results/v2_1/manifest_version.json  versión, hash, tamaño, fecha y script de
                                      cada archivo de results/, models/ y data/
  results/v2_1/controles_integridad.json

Ejecutar:
    python src/correr_lote_v2_1.py                       # índice de configs/config.yaml
    python src/correr_lote_v2_1.py --version v2_1_charlson1987 --indice charlson_1987
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_ap = argparse.ArgumentParser()
_ap.add_argument("--version", default="v2_1", help="carpeta de salida (results/<version>, ...)")
_ap.add_argument("--indice", default=None,
                 help="actual | charlson_1987 | quan_2011 | ninguno (por defecto, el de configs/config.yaml)")
_ap.add_argument("--variables", default=None,
                 help="completo | sin_dx_alta | estricto (por defecto, el de configs/config.yaml)")
ARGS = _ap.parse_args()
VERSION = ARGS.version
PY = sys.executable

PASOS = [
    "export_splits.py",
    "train_baseline.py",
    "ablation_study.py",
    "shap_analysis.py",
    "shap_analysis_multi.py",
    "braden_clinico.py",
    "calibracion_utilidad.py",
    "sensibilidad_temporal.py",
    "generate_confusion_matrices.py",
    "contraste_pareado_corregido.py",
    "estabilidad_modelos.py",
    "variables_entrada.py",
]

CARPETAS = {
    "results": ROOT / "results" / VERSION,
    "models": ROOT / "models" / VERSION,
    "data": ROOT / "data" / f"splits_{VERSION}",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def correr():
    env = {**os.environ, "LPP_VERSION": VERSION, "PYTHONIOENCODING": "utf-8"}
    if ARGS.indice:
        env["LPP_INDICE_CHARLSON"] = ARGS.indice
    if ARGS.variables:
        env["LPP_VARIABLES"] = ARGS.variables
    logs = CARPETAS["results"] / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    registro = []
    for paso in PASOS:
        t0 = time.time()
        inicio = datetime.now().isoformat(timespec="seconds")
        with open(logs / f"{Path(paso).stem}.log", "w", encoding="utf-8") as f:
            r = subprocess.run([PY, str(ROOT / "src" / paso)], cwd=ROOT, env=env,
                               stdout=f, stderr=subprocess.STDOUT)
        segundos = round(time.time() - t0, 1)
        registro.append({"paso": paso, "inicio": inicio, "segundos": segundos, "codigo_salida": r.returncode})
        print(f"{paso:35s} {segundos:8.1f} s  salida={r.returncode}", flush=True)
        if r.returncode != 0:
            print(f"Se detiene: {paso} falló. Ver {logs / (Path(paso).stem + '.log')}", flush=True)
            break
    return registro


def controles():
    import pickle
    res = CARPETAS["results"]
    out = {}
    m3, base = CARPETAS["models"] / "xgb_m3.pkl", CARPETAS["models"] / "xgb_baseline.pkl"
    if m3.exists() and base.exists():
        out["xgb_m3_identico_a_xgb_baseline"] = _sha(m3) == _sha(base)
    mb = res / "metrics_baseline.json"
    st = res / "sensibilidad_temporal.json"
    if mb.exists() and st.exists():
        a = json.loads(mb.read_text(encoding="utf-8"))["XGB"]["test"]["auprc"]
        b = json.loads(st.read_text(encoding="utf-8"))["configuraciones"]["completo"]["test"]["auprc"]
        out["auprc_publicado"] = a
        out["auprc_completo_sensibilidad"] = b
        out["un_solo_modelo_completo"] = a == b
    if base.exists():
        p = pickle.load(open(base, "rb"))["model"].get_params()
        out["xgb_scale_pos_weight"] = p["scale_pos_weight"]
        out["xgb_n_jobs"] = p["n_jobs"]
    return out


def manifiesto(registro):
    productor = {
        "train.parquet": "export_splits.py", "val.parquet": "export_splits.py",
        "test.parquet": "export_splits.py", "feature_list.json": "export_splits.py",
        "preprocessing.pkl": "export_splits.py", "splits_summary.csv": "export_splits.py",
        "lr_baseline.pkl": "train_baseline.py", "rf_baseline.pkl": "train_baseline.py",
        "xgb_baseline.pkl": "train_baseline.py", "metrics_baseline.json": "train_baseline.py",
        "model_comparison_test.csv": "train_baseline.py", "feature_importances.csv": "train_baseline.py",
        "table1_cohorte.csv": "train_baseline.py", "xgb_m3.pkl": "ablation_study.py",
        "ablation_braden.json": "ablation_study.py", "ablation_table.csv": "ablation_study.py",
        "shap_values_sacro.parquet": "shap_analysis.py",
        "braden_clinico_test.json": "braden_clinico.py", "braden_clinico_cortes.csv": "braden_clinico.py",
        "calibracion_utilidad.json": "calibracion_utilidad.py",
        "sensibilidad_temporal.json": "sensibilidad_temporal.py",
        "sensibilidad_temporal.csv": "sensibilidad_temporal.py",
        "confusion_matrices_test.csv": "generate_confusion_matrices.py",
        "confusion_matrix_xgb_test_youden.csv": "generate_confusion_matrices.py",
        "contraste_pareado_corregido.csv": "contraste_pareado_corregido.py",
        "contraste_pareado_corregido_folds.json": "contraste_pareado_corregido.py",
        "contraste_cv_repetida.csv": "estabilidad_modelos.py", "cv_repetida_folds.json": "estabilidad_modelos.py",
        "estabilidad_modelos_semillas.csv": "estabilidad_modelos.py",
        "estabilidad_modelos_resumen.csv": "estabilidad_modelos.py",
        "barrido_n_jobs.csv": "estabilidad_modelos.py",
        "variables_entrada.csv": "variables_entrada.py", "variables_entrada_resumen.csv": "variables_entrada.py",
        "auditoria_fuga_columnas.csv": "variables_entrada.py",
        "admission_type_frecuencias.csv": "variables_entrada.py",
        "charlson_ablacion.csv": "charlson_ablacion.py (etapa 1)",
        "charlson_ablacion_contrastes.csv": "charlson_ablacion.py (etapa 1)",
        "charlson_ablacion_folds.json": "charlson_ablacion.py (etapa 1)",
        "entorno.json": "modelos.registrar_entorno",
    }
    archivos = []
    for carpeta in CARPETAS.values():
        for p in sorted(carpeta.rglob("*")):
            if not p.is_file() or "_prueba_rapida" in p.parts or p.name == "manifest_version.json":
                continue
            nombre = p.name
            prod = productor.get(nombre, "")
            if not prod and nombre.startswith("shap_values_sacro_"):
                prod = "shap_analysis_multi.py"
            if not prod and p.parent.name == "logs":
                prod = "correr_lote_v2_1.py"
            if not prod and nombre.startswith("shap_") and nombre.endswith(".png"):
                prod = "shap_analysis.py"
            archivos.append({
                "ruta": p.relative_to(ROOT).as_posix(), "version": VERSION, "sha256": _sha(p)[:16],
                "bytes": p.stat().st_size,
                "modificado": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
                "script": prod,
            })
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    sys.path.insert(0, str(ROOT / "src"))
    os.environ["LPP_VERSION"] = VERSION
    if ARGS.indice:
        os.environ["LPP_INDICE_CHARLSON"] = ARGS.indice
    if ARGS.variables:
        os.environ["LPP_VARIABLES"] = ARGS.variables
    from utils import get_config
    ent = get_config()["entrenamiento"]
    return {"version": VERSION, "indice_charlson": ent["indice_charlson"],
            "conjunto_variables": ent["conjunto_variables"], "commit_de_codigo": commit,
            "generado": datetime.now().isoformat(timespec="seconds"),
            "pasos": registro, "archivos": archivos}


def main():
    registro = correr()
    ctrl = controles()
    (CARPETAS["results"] / "controles_integridad.json").write_text(
        json.dumps(ctrl, ensure_ascii=False, indent=2), encoding="utf-8")
    man = manifiesto(registro)
    (CARPETAS["results"] / "manifest_version.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(ctrl, ensure_ascii=False, indent=2))
    sin_productor = [a["ruta"] for a in man["archivos"] if not a["script"]]
    if sin_productor:
        print(f"Archivos sin script asignado en el manifiesto: {sin_productor}")


if __name__ == "__main__":
    main()
