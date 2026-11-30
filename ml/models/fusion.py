"""Fusion parcial PINN + reglas (F4-M6, T7.4; D4-13).

    score = w * s_pinn + (1 - w) * r,      s_pinn = min(1, residuo / tau)

con `w` = 0,5 (Plan_Fases, Fase 4; el BNN entra en Fase 5) y `r` = 1 si alguna regla
evaluable del Rule Engine se viola en la MEDICION del instante. Override (TDD 5.4):
una regla violada es CRITICAL aunque el score quede bajo el umbral, de modo que

    alerta = (score >= umbral) or r.

Residuo (decisiones del usuario al abrir F4-M6):

- por sensor, medicion(t) - prediccion(t) desde x(t-1), en unidades de ingenieria;
- normalizado por la desviacion tipica del residuo de ese sensor en los instantes
  normales de val (`fit_residual_scale`): el flujo neutronico, cuyo residuo normal es
  ~4 veces su ruido (M3-4), no domina;
- agregado con el MAXIMO entre sensores (un fallo suele tocar pocos canales);
- en el primer instante de cada run no hay prediccion: residuo NaN y s_pinn = 0
  (solo reglas).

`tau` es un percentil del residuo agregado de los normales de val y el umbral se
calibra en val (`calibrate_threshold`); test se evalua una sola vez con ambos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

DEFAULT_SCORE_WEIGHT = 0.5
"""Peso de s_pinn en la fusion parcial (Plan_Fases, Fase 4)."""


def residuals(measured: NDArray[np.float64], predicted: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return measured - predicted (NaN where there is no prediction)."""
    out: NDArray[np.float64] = measured - predicted
    return out


def fit_residual_scale(
    residual: NDArray[np.float64], rows: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return the per-sensor standard deviation of the residual on some rows.

    Args:
        residual: Matriz (n, n_sensors) de residuos.
        rows: Filas de calibracion (normales de val con prediccion).

    Returns:
        Array (n_sensors,) with the population standard deviation of each column.

    Raises:
        ValueError: If no row is selected or a sensor has a non-positive or
            non-finite scale.
    """
    chosen = residual[rows]
    if chosen.shape[0] == 0:
        raise ValueError("fusion: no calibration rows to fit the residual scale.")
    scale: NDArray[np.float64] = np.nanstd(chosen, axis=0)
    bad = ~np.isfinite(scale) | (scale <= 0.0)
    if bad.any():
        columns = [int(i) for i in np.flatnonzero(bad)]
        raise ValueError(f"fusion: residual scale must be finite and > 0 (columns {columns}).")
    return scale


def aggregate_residual(
    residual: NDArray[np.float64], scale: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Return the maximum of |residual| / scale across sensors (NaN if no finite sensor).

    Args:
        residual: Matriz (n, n_sensors).
        scale: Escala por sensor (`fit_residual_scale`).

    Returns:
        Array (n,).
    """
    normalized = np.abs(residual) / scale
    out = np.full(normalized.shape[0], np.nan, dtype=np.float64)
    finite = np.isfinite(normalized).any(axis=1)
    out[finite] = np.nanmax(normalized[finite], axis=1)
    return out


def fit_tau(aggregated: NDArray[np.float64], rows: NDArray[np.bool_], percentile: float) -> float:
    """Return a percentile of the aggregated residual on some rows.

    Args:
        aggregated: Residuo agregado (`aggregate_residual`).
        rows: Filas de calibracion (normales de val).
        percentile: Percentil en (0, 100] (interpolacion lineal de numpy).

    Returns:
        tau (> 0).

    Raises:
        ValueError: If the percentile is out of range, no selected row is finite
            or tau is not positive.
    """
    if not 0.0 < percentile <= 100.0:
        raise ValueError(f"fusion: percentile must be in (0, 100], got {percentile}.")
    chosen = aggregated[rows]
    chosen = chosen[np.isfinite(chosen)]
    if chosen.size == 0:
        raise ValueError("fusion: no finite calibration rows to fit tau.")
    tau = float(np.percentile(chosen, percentile))
    if not tau > 0.0:
        raise ValueError(f"fusion: tau must be > 0, got {tau}.")
    return tau


def pinn_score(aggregated: NDArray[np.float64], tau: float) -> NDArray[np.float64]:
    """Return s_pinn = min(1, residual / tau), 0 where the residual is NaN."""
    if not (math.isfinite(tau) and tau > 0.0):
        raise ValueError(f"fusion: tau must be finite and > 0, got {tau}.")
    score = np.minimum(1.0, aggregated / tau)
    out: NDArray[np.float64] = np.where(np.isfinite(score), score, 0.0)
    return out


def fused_score(
    s_pinn: NDArray[np.float64],
    rule_violated: NDArray[np.bool_],
    weight: float = DEFAULT_SCORE_WEIGHT,
) -> NDArray[np.float64]:
    """Return weight * s_pinn + (1 - weight) * r.

    Raises:
        ValueError: If weight is not in (0, 1).
    """
    if not 0.0 < weight < 1.0:
        raise ValueError(f"fusion: weight must be in (0, 1), got {weight}.")
    out: NDArray[np.float64] = weight * s_pinn + (1.0 - weight) * rule_violated.astype(np.float64)
    return out


def alerts(
    score: NDArray[np.float64], rule_violated: NDArray[np.bool_], threshold: float
) -> NDArray[np.bool_]:
    """Return (score >= threshold) or a rule violated (override)."""
    flags: NDArray[np.bool_] = (score >= threshold) | rule_violated
    return flags


@dataclass(frozen=True)
class ThresholdCalibration:
    """Umbral de alerta calibrado en val.

    Attributes:
        threshold: Umbral elegido, en (0, 1].
        feasible: Si algun umbral cumple a la vez el recall y el tope de falsos
            positivos (entonces es el mas alto que cumple el recall).
        recall: Recall CRITICAL por instante en val con el umbral.
        false_positive_rate: Fraccion de normales de val en alerta con el umbral.
        n_candidates: Umbrales candidatos examinados.
    """

    threshold: float
    feasible: bool
    recall: float
    false_positive_rate: float
    n_candidates: int


def _alert_counts(
    candidates: NDArray[np.float64],
    score: NDArray[np.float64],
    rule_violated: NDArray[np.bool_],
    rows: NDArray[np.bool_],
) -> NDArray[np.int64]:
    """Return, per candidate threshold, how many of the rows are in alert."""
    by_rule = int((rows & rule_violated).sum())
    free = np.sort(score[rows & ~rule_violated])
    above = free.size - np.searchsorted(free, candidates, side="left")
    counts: NDArray[np.int64] = by_rule + above.astype(np.int64)
    return counts


def calibrate_threshold(
    score: NDArray[np.float64],
    rule_violated: NDArray[np.bool_],
    critical: NDArray[np.bool_],
    normal: NDArray[np.bool_],
    min_recall: float,
    max_false_positive_rate: float,
) -> ThresholdCalibration:
    """Choose the alert threshold on a calibration partition.

    Candidatos: los valores distintos del score en (0, 1] y 1. El recall y la tasa
    de falsos positivos no crecen con el umbral. Regla (decisiones del usuario en
    F4-M6):

    - el umbral MAS ALTO con recall >= min_recall; si su tasa de falsos positivos
      es <= max_false_positive_rate, la calibracion es factible;
    - si no, ningun umbral cumple ambas cosas: se toma el umbral MAS BAJO con
      falsos positivos <= max_false_positive_rate (maximo recall dentro del tope)
      y la calibracion se marca no factible; si ni el mas alto lo cumple (las
      reglas solas lo superan), el umbral es 1.

    Args:
        score: Score fusionado por instante.
        rule_violated: Override por instante.
        critical: Instantes CRITICAL.
        normal: Instantes normales.
        min_recall: Recall CRITICAL minimo, en (0, 1].
        max_false_positive_rate: Tasa maxima de falsos positivos, en [0, 1].

    Returns:
        The ThresholdCalibration.

    Raises:
        ValueError: If there is no CRITICAL or no normal instant, or a bound is
            out of range.
    """
    if not 0.0 < min_recall <= 1.0:
        raise ValueError(f"fusion: min_recall must be in (0, 1], got {min_recall}.")
    if not 0.0 <= max_false_positive_rate <= 1.0:
        raise ValueError(
            f"fusion: max_false_positive_rate must be in [0, 1], got {max_false_positive_rate}."
        )
    n_critical, n_normal = int(critical.sum()), int(normal.sum())
    if n_critical == 0 or n_normal == 0:
        raise ValueError("fusion: calibration needs CRITICAL and normal instants.")
    values = score[(score > 0.0) & (score <= 1.0)]
    candidates = np.unique(np.append(values, 1.0))
    recall = _alert_counts(candidates, score, rule_violated, critical) / n_critical
    fpr = _alert_counts(candidates, score, rule_violated, normal) / n_normal
    meets_recall = np.flatnonzero(recall >= min_recall)
    within_fpr = np.flatnonzero(fpr <= max_false_positive_rate)
    if meets_recall.size and fpr[meets_recall[-1]] <= max_false_positive_rate:
        chosen, feasible = int(meets_recall[-1]), True
    elif within_fpr.size:
        chosen, feasible = int(within_fpr[0]), False
    else:
        chosen, feasible = len(candidates) - 1, False
    return ThresholdCalibration(
        threshold=float(candidates[chosen]),
        feasible=feasible,
        recall=float(recall[chosen]),
        false_positive_rate=float(fpr[chosen]),
        n_candidates=len(candidates),
    )
