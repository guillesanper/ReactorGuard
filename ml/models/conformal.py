"""Split conformal normalizado por sensor y umbral de anchura (F5-M3, T8.2 y T8.3).

Score de conformidad (D5-3), por instante y sensor, con la media `mu` y la
desviacion `sigma` de la predictiva del BNN (misma unidad que `y`):

    s = |y - mu| / sigma

Cuantil por sensor sobre los instantes normales de val con prediccion (n por
sensor), con la correccion de muestra finita: el estadistico de orden

    k = ceil((n + 1) (1 - alpha))

de los scores ordenados de menor a mayor (decision del usuario en F5-M3: el
k-esimo, el mismo que MAPIE 1.x; `np.quantile(..., k / n, method="higher")`
devolveria el (k + 1)-esimo). Si k > n el intervalo seria infinito y se rechaza.
Con intercambiabilidad, P(y en el intervalo) >= 1 - alpha en cada sensor.

Intervalo y anchura:

    [mu - q sigma, mu + q sigma],      anchura = 2 q sigma

Umbral de anchura (`calibrate_width_threshold`, TDD 5.3; agregacion decidida en
F5-M3): cada anchura se divide por la mediana de la anchura de su sensor en los
normales de val y el instante se resume con el maximo entre sensores (anchura
relativa). El umbral es el percentil 95 (por defecto) de esa anchura relativa en
los mismos instantes de val, y `uncertainty_flag` marca los instantes que lo
superan (informativo, D5-9). Un instante sin prediccion (primero de su run) tiene
anchura NaN y no se marca.

Todo es numpy puro: no depende de la PINN ni de torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

DEFAULT_ALPHA = 0.05
"""Nivel de error del intervalo (D5-3)."""

DEFAULT_WIDTH_PERCENTILE = 95.0
"""Percentil de la anchura relativa en val que fija el umbral (TDD 5.3)."""


def conformal_rank(n: int, alpha: float) -> int:
    """Return the 1-based order statistic k = ceil((n + 1)(1 - alpha)).

    Args:
        n: Scores de calibracion del sensor.
        alpha: Nivel de error, en (0, 1).

    Returns:
        k, in 1..n.

    Raises:
        ValueError: If alpha is outside (0, 1), n < 1 or k > n (infinite interval).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"conformal: alpha must be in (0, 1), got {alpha}.")
    if n < 1:
        raise ValueError(f"conformal: needs at least one calibration score, got {n}.")
    # Redondeo antes del ceil: un (n + 1)(1 - alpha) entero no debe subir un rango por
    # el error de coma flotante (20 * 0,95 = 19,000000000000004 en float64).
    k = math.ceil(round((n + 1) * (1.0 - alpha), 9))
    if k > n:
        raise ValueError(
            f"conformal: rank {k} > n = {n} for alpha {alpha}: the interval would be infinite."
        )
    return k


def conformity_scores(
    y: NDArray[np.float64], mu: NDArray[np.float64], sigma: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return |y - mu| / sigma (NaN where any input is NaN).

    Raises:
        ValueError: If the shapes differ or a finite sigma is not > 0.
    """
    if not (y.shape == mu.shape == sigma.shape):
        raise ValueError(
            f"conformal: y, mu and sigma must share a shape, got {y.shape}, {mu.shape}, "
            f"{sigma.shape}."
        )
    finite = np.isfinite(sigma)
    if (sigma[finite] <= 0.0).any():
        raise ValueError("conformal: sigma must be > 0.")
    out: NDArray[np.float64] = np.abs(y - mu) / sigma
    return out


@dataclass(frozen=True, eq=False)
class ConformalCalibration:
    """Cuantiles por sensor fijados en val y aplicados tal cual a test.

    Attributes:
        alpha: Nivel de error.
        quantiles: Array (n_sensors,) con el cuantil q de cada sensor.
        n_calibration: Array (n_sensors,) con los scores usados por sensor.
        ranks: Array (n_sensors,) con el estadistico de orden k de cada sensor.
    """

    alpha: float
    quantiles: NDArray[np.float64]
    n_calibration: NDArray[np.int64]
    ranks: NDArray[np.int64]


def fit_conformal(
    scores: NDArray[np.float64], rows: NDArray[np.bool_], alpha: float = DEFAULT_ALPHA
) -> ConformalCalibration:
    """Fit the per-sensor conformal quantile on the calibration rows.

    Args:
        scores: Matriz (n, n_sensors) de `conformity_scores`.
        rows: Filas de calibracion (normales de val con prediccion); las celdas NaN
            se descartan por sensor.
        alpha: Nivel de error.

    Returns:
        The ConformalCalibration.

    Raises:
        ValueError: If rows does not match scores, or a sensor has too few finite
            scores for alpha (`conformal_rank`).
    """
    if scores.ndim != 2 or rows.shape != (scores.shape[0],):
        raise ValueError(
            f"conformal: needs a 2-D score matrix and one row flag per row, got {scores.shape} "
            f"and {rows.shape}."
        )
    chosen = scores[rows]
    n_sensors = scores.shape[1]
    quantiles = np.empty(n_sensors, dtype=np.float64)
    counts = np.empty(n_sensors, dtype=np.int64)
    ranks = np.empty(n_sensors, dtype=np.int64)
    for j in range(n_sensors):
        column = chosen[:, j]
        column = np.sort(column[np.isfinite(column)])
        k = conformal_rank(len(column), alpha)
        quantiles[j] = column[k - 1]
        counts[j] = len(column)
        ranks[j] = k
    return ConformalCalibration(alpha=alpha, quantiles=quantiles, n_calibration=counts, ranks=ranks)


def interval_width(
    sigma: NDArray[np.float64], quantiles: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return 2 q sigma per instant and sensor (NaN where sigma is NaN)."""
    out: NDArray[np.float64] = 2.0 * quantiles * sigma
    return out


def intervals(
    mu: NDArray[np.float64], sigma: NDArray[np.float64], quantiles: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the lower and upper bounds mu -+ q sigma."""
    half = quantiles * sigma
    return mu - half, mu + half


def covered(
    y: NDArray[np.float64], lower: NDArray[np.float64], upper: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """Return lower <= y <= upper (False where any value is NaN)."""
    flags: NDArray[np.bool_] = (lower <= y) & (y <= upper)
    return flags


@dataclass(frozen=True)
class CoverageSummary:
    """Cobertura empirica de unos intervalos sobre unas filas.

    Attributes:
        per_sensor: Cobertura de cada sensor (celdas finitas de las filas).
        overall: Cobertura por lectura agregada (todas las celdas finitas).
        joint: Fraccion de instantes con todos sus sensores finitos cubiertos.
        n_rows: Instantes usados.
        n_cells: Lecturas usadas.
    """

    per_sensor: tuple[float, ...]
    overall: float
    joint: float
    n_rows: int
    n_cells: int


def coverage_summary(
    y: NDArray[np.float64],
    lower: NDArray[np.float64],
    upper: NDArray[np.float64],
    rows: NDArray[np.bool_],
) -> CoverageSummary:
    """Return the CoverageSummary of the intervals on some rows.

    Raises:
        ValueError: If no finite cell is selected or a sensor has none.
    """
    finite = np.isfinite(y) & np.isfinite(lower) & np.isfinite(upper)
    hit = covered(y, lower, upper)[rows]
    finite = finite[rows]
    per_count = finite.sum(axis=0)
    if per_count.sum() == 0 or (per_count == 0).any():
        raise ValueError("conformal: every sensor needs finite cells to measure coverage.")
    per_sensor = (hit & finite).sum(axis=0) / per_count
    any_finite = finite.any(axis=1)
    joint_hit = (hit | ~finite).all(axis=1) & any_finite
    return CoverageSummary(
        per_sensor=tuple(float(v) for v in per_sensor),
        overall=float((hit & finite).sum() / finite.sum()),
        joint=float(joint_hit.sum() / any_finite.sum()),
        n_rows=int(any_finite.sum()),
        n_cells=int(finite.sum()),
    )


@dataclass(frozen=True, eq=False)
class WidthThreshold:
    """Umbral de anchura fijado en val (T8.3).

    Attributes:
        reference: Array (n_sensors,) con la mediana de la anchura de cada sensor.
        threshold: Percentil de la anchura relativa agregada.
        percentile: Percentil usado.
    """

    reference: NDArray[np.float64]
    threshold: float
    percentile: float


def relative_width(
    width: NDArray[np.float64], reference: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return max over sensors of width / reference (NaN if the row has no finite width)."""
    ratio = width / reference
    finite = np.isfinite(ratio)
    out = np.full(width.shape[0], np.nan, dtype=np.float64)
    has = finite.any(axis=1)
    out[has] = np.where(finite[has], ratio[has], -np.inf).max(axis=1)
    return out


def calibrate_width_threshold(
    width: NDArray[np.float64],
    rows: NDArray[np.bool_],
    percentile: float = DEFAULT_WIDTH_PERCENTILE,
) -> WidthThreshold:
    """Fit the per-sensor width reference and the relative-width threshold.

    Args:
        width: Matriz (n, n_sensors) de `interval_width`.
        rows: Filas de calibracion (normales de val con prediccion).
        percentile: Percentil en [0, 100].

    Returns:
        The WidthThreshold.

    Raises:
        ValueError: If percentile is outside [0, 100], no row is selected or a
            sensor has no finite, positive median width.
    """
    if not 0.0 <= percentile <= 100.0:
        raise ValueError(f"conformal: percentile must be in [0, 100], got {percentile}.")
    chosen = width[rows]
    if chosen.shape[0] == 0:
        raise ValueError("conformal: no calibration rows to fit the width threshold.")
    finite = np.isfinite(chosen)
    if not finite.any(axis=0).all():
        raise ValueError("conformal: every sensor needs a finite calibration width.")
    reference = np.nanmedian(chosen, axis=0)
    if (reference <= 0.0).any():
        raise ValueError("conformal: the median calibration width must be > 0.")
    aggregated = relative_width(chosen, reference)
    threshold = float(np.percentile(aggregated[np.isfinite(aggregated)], percentile))
    return WidthThreshold(reference=reference, threshold=threshold, percentile=percentile)


def uncertainty_flag(width: NDArray[np.float64], calibration: WidthThreshold) -> NDArray[np.bool_]:
    """Return where the relative width is above the calibrated threshold (False if NaN)."""
    aggregated = relative_width(width, calibration.reference)
    flags: NDArray[np.bool_] = np.isfinite(aggregated) & (aggregated > calibration.threshold)
    return flags
