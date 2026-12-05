"""
corrected_ttest.py — t pareado corregido para comparar modelos con validación cruzada.

El problema
───────────
Cuando dos modelos se comparan fold a fold en una validación cruzada, las k
diferencias no son independientes: los conjuntos de entrenamiento de los folds
se solapan (con k = 5, dos folds comparten 3/4 de su entrenamiento).  El t
pareado estándar las trata como independientes, subestima la varianza y entrega
p-valores demasiado pequeños (error tipo I inflado).  Lo mostró Dietterich (1998).

La corrección
─────────────
Nadeau y Bengio (2003) probaron que no existe un estimador insesgado de esa
varianza, pero propusieron corregirla agregando el término n2/n1, que aproxima
la correlación entre folds:

    t sin corregir = mean(d) / sqrt( s²(d) / k )
    t corregido    = mean(d) / sqrt( (1/k + n2/n1) · s²(d) )        gl = k − 1

    d   : diferencias de la métrica por fold (modelo A − modelo B)
    k   : número de folds (o de remuestreos, r·k, si la CV es repetida)
    n1  : tamaño del conjunto de entrenamiento de cada fold
    n2  : tamaño del conjunto de validación de cada fold
    s²  : varianza muestral de d (ddof = 1)

Con k = 5 y n2/n1 ≈ 1/4, la varianza se multiplica por (1/5 + 1/4) / (1/5) = 2,25
y el t se divide por 1,5.  Bouckaert y Frank (2004) estudiaron su replicabilidad
y la extendieron a la validación cruzada repetida.

A qué NO se aplica: al bootstrap sobre el conjunto de prueba ni a DeLong.  Ahí
hay un único modelo entrenado evaluado sobre un conjunto independiente; su
incertidumbre es de muestreo del conjunto de prueba, no de solapamiento de
entrenamientos.

Referencias
───────────
- Dietterich, T. G. (1998). Approximate statistical tests for comparing
  supervised classification learning algorithms. Neural Computation, 10(7),
  1895-1923.
- Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error.
  Machine Learning, 52(3), 239-281.
- Bouckaert, R. R., & Frank, E. (2004). Evaluating the replicability of
  significance tests for comparing learning algorithms. PAKDD 2004, LNCS 3056,
  3-12.
"""

import numpy as np
from scipy import stats


def corrected_paired_ttest(a, b, n_train, n_test, alpha: float = 0.05) -> dict:
    """
    Compara dos modelos con sus métricas por fold, con y sin la corrección.

    a, b      : métrica por fold de cada modelo (misma longitud, mismos folds).
    n_train   : tamaño de entrenamiento por fold (escalar o una lista por fold).
    n_test    : tamaño de validación por fold (escalar o una lista por fold).

    Si los tamaños varían entre folds, como ocurre con GroupKFold, se usa la media
    de n2/n1 por fold y se devuelve para reportarla.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError("a y b deben ser vectores de igual largo, con al menos 2 folds")

    d = a - b
    k = len(d)
    gl = k - 1
    media = float(d.mean())
    sd = float(d.std(ddof=1))

    n1 = np.broadcast_to(np.asarray(n_train, dtype=float), d.shape)
    n2 = np.broadcast_to(np.asarray(n_test, dtype=float), d.shape)
    razon = float(np.mean(n2 / n1))

    t_crit = float(stats.t.ppf(1 - alpha / 2, gl))

    def _prueba(factor_var):
        se = float(np.sqrt(factor_var * sd ** 2))
        t = media / se if se > 0 else float("inf")
        p = float(2 * stats.t.sf(abs(t), gl))
        return t, p, media - t_crit * se, media + t_crit * se

    t_sin, p_sin, lo_sin, hi_sin = _prueba(1.0 / k)
    t_cor, p_cor, lo_cor, hi_cor = _prueba(1.0 / k + razon)

    return {
        "k": k, "gl": gl,
        "diferencia_media": media, "sd_diferencias": sd,
        "t_sin_corregir": t_sin, "p_sin_corregir": p_sin,
        "ic95_sin_inf": lo_sin, "ic95_sin_sup": hi_sin,
        "t_corregido": t_cor, "p_corregido": p_cor,
        "ic95_cor_inf": lo_cor, "ic95_cor_sup": hi_cor,
        "n1_medio": float(n1.mean()), "n2_medio": float(n2.mean()),
        "razon_n2_n1": razon,
        "factor_varianza": (1.0 / k + razon) / (1.0 / k),
    }
