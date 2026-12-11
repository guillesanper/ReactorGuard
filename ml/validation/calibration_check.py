"""Calibracion de la incertidumbre de la BNN sobre test (F5-M4, T8.4).

Criterios 1 a 3 de la Fase 5, con el conformal y la escala calibrados SOLO en val y
test evaluado una sola vez:

- **D5-4 (cobertura)**: cobertura del intervalo conformal `mu +- q sigma`
  (`ml.models.conformal`, cuantil k-esimo por sensor sobre los normales de val con
  prediccion, alpha = `bnn.alpha`) por LECTURA AGREGADA (las 27 x n celdas) sobre
  los normales de test con prediccion: CUMPLIDO si >= 95 %. Por sensor, conjunta por
  instante, instantes con fallo y val se publican y no deciden.
- **D5-5 (ECE)**: ECE de regresion (Kuleshov 2018, PIT unilateral) de la predictiva
  gaussiana N(mu, sigma^2) de la BNN SIN recalibrar, media sobre los 19 niveles
  p = 0,05..0,95 de |fraccion de celdas con Phi((y - mu) / sigma) <= p - p|, con todas
  las celdas de los normales de test juntas: CUMPLIDO si < 0,05. Por sensor, el
  intervalo central, los instantes con fallo y la version con una escala de sigma
  por sensor ajustada en val (raiz de la media de z^2) son informativos.
- **D5-6 (adaptatividad)**: Pearson entre la anchura conformal 2 q sigma y el error
  absoluto |y - mu|, ambos divididos por la escala del residuo de la PINN de cada
  sensor (`fusion.fit_residual_scale` sobre los normales de val, la misma que usa la
  fusion), sobre TODAS las celdas de test con prediccion (normales y con fallo):
  CUMPLIDO si > 0,6. Spearman, por sensor, solo normales y solo fallo, informativos.

Prediccion: para cada instante t con t-1 en su run, la entrada es x(t-1) medido con
su contexto (D4-2) en el z-score del checkpoint (el de la PINN, D5-2); la predictiva
de K pasadas con el banco fijo (D5-10) se desnormaliza a unidades de ingenieria
(mu = media * std + mean, sigma = desviacion * std). El primer instante de cada run
no tiene prediccion y no cuenta. Normales = instantes sin etiqueta.

Tambien se informa el `uncertainty_flag` (D5-9, umbral de anchura relativa en val)
en val, en los normales de test y en los instantes con fallo.

El JSON no lleva reloj ni rutas, con claves ordenadas: es estable en bytes.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from scipy.stats import norm, pearsonr, spearmanr

from data.simulation.dataset_builder import file_sha256
from data.simulation.sensor_catalog import load_sensor_catalog
from data.simulation.simulation_params import load_simulation_params
from ml.models.conformal import (
    ConformalCalibration,
    CoverageSummary,
    WidthThreshold,
    calibrate_width_threshold,
    conformity_scores,
    coverage_summary,
    fit_conformal,
    interval_width,
    intervals,
    uncertainty_flag,
)
from ml.models.fusion import fit_residual_scale, residuals
from ml.training.bnn_params import (
    DEFAULT_PARAMS_PATH,
    BnnCalibrationParams,
    BnnPinnInputs,
    check_calibration_apart,
    load_bnn_calibration_params,
    load_bnn_pinn_inputs,
)
from ml.training.checkpoint import MODEL_FILE, LoadedModel, load_checkpoint, write_json
from ml.training.pinn_data import context_features
from ml.training.sim_dataset import ASSIGNMENT_NAME, value_columns
from ml.training.train_bnn import LoadedBnn, load_bnn_checkpoint
from ml.validation.physics_check import (
    check_tags,
    first_of_run,
    partition_columns,
    predict_next,
    torch_threads,
)

_LOG = logging.getLogger(__name__)

METRICS_VERSION = 1
"""Version del JSON de metricas de calibration_check."""

CALIBRATION_SPLIT = "val"
"""Particion en la que se calibran el conformal, la escala del residuo y la de sigma."""

EVALUATION_SPLIT = "test"
"""Particion evaluada una sola vez (criterios 1 a 3)."""

COVERAGE_THRESHOLD = 0.95
"""D5-4: cobertura agregada minima (>=)."""

ECE_THRESHOLD = 0.05
"""D5-5: ECE de regresion sin recalibrar estrictamente menor."""

PEARSON_THRESHOLD = 0.6
"""D5-6: Pearson anchura-error estrictamente mayor."""

ECE_LEVELS: tuple[float, ...] = tuple(i / 20 for i in range(1, 20))
"""Los 19 niveles 0,05..0,95 del ECE de regresion."""

PREDICT_CHUNK = 4096
"""Instantes por lote de la predictiva (fijo: la salida no depende del tamano de la particion)."""


# ----------------------------------------------------------------------
# Utilidades numericas
# ----------------------------------------------------------------------


def _number(value: float) -> float | None:
    """Return value with 12 significant digits (None if not finite)."""
    if not np.isfinite(value):
        return None
    return float(f"{float(value):.12g}")


def _per_sensor(tags: Sequence[str], values: Sequence[float]) -> dict[str, float | None]:
    """Return tag -> value with 12 significant digits."""
    return {tag: _number(float(v)) for tag, v in zip(tags, values, strict=True)}


# ----------------------------------------------------------------------
# Prediccion
# ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PartitionPrediction:
    """Medicion, predictiva de la BNN y residuo de la PINN de una particion.

    Attributes:
        measured: Matriz (n, n_sensors) medida, unidades de ingenieria.
        mu: Media de la predictiva de la BNN (NaN en el primer instante de cada run).
        sigma: Desviacion de la predictiva (NaN donde mu lo es).
        pinn_residual: medicion - prediccion de la PINN (NaN donde no hay prediccion).
        normal: Instantes sin etiqueta.
        predicted: Instantes con prediccion (t-1 en su run).
    """

    measured: NDArray[np.float64]
    mu: NDArray[np.float64]
    sigma: NDArray[np.float64]
    pinn_residual: NDArray[np.float64]
    normal: NDArray[np.bool_]
    predicted: NDArray[np.bool_]

    @property
    def normal_rows(self) -> NDArray[np.bool_]:
        """Normal instants with a prediction."""
        out: NDArray[np.bool_] = self.normal & self.predicted
        return out

    @property
    def fault_rows(self) -> NDArray[np.bool_]:
        """Labelled instants with a prediction."""
        out: NDArray[np.bool_] = ~self.normal & self.predicted
        return out

    @property
    def error(self) -> NDArray[np.float64]:
        """|y - mu| (NaN where there is no prediction)."""
        out: NDArray[np.float64] = np.abs(self.measured - self.mu)
        return out


def bnn_inputs(
    loaded: LoadedBnn,
    frame: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
    target: NDArray[np.int64],
) -> torch.Tensor:
    """Return the normalised input x(t-1) + context of the BNN for some target instants.

    Es la entrada de `physics_check.model_inputs` (misma concatenacion y z-score en
    float64 pasado a float32), con los estadisticos guardados en el checkpoint de la BNN.

    Raises:
        ValueError: If the instants of a run are not consecutive and in order.
    """
    stats = loaded.stats
    context = context_features(frame, stats.tags, roles)
    measured = frame[value_columns(stats.tags)].to_numpy(dtype=np.float64)
    origin = target - 1
    raw = np.concatenate([measured[origin], context[origin]], axis=1)
    mean = np.asarray(stats.input_mean, dtype=np.float64)
    std = np.asarray(stats.input_std, dtype=np.float64)
    return torch.from_numpy(np.ascontiguousarray((raw - mean) / std, dtype=np.float32))


def predict_bnn(
    loaded: LoadedBnn, frame: pd.DataFrame, roles: Mapping[str, Sequence[str]]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return the BNN predictive mean and std of every instant, in engineering units.

    Args:
        loaded: BNN cargada (banco fijo y z-score).
        frame: Frame ancho de una particion (instantes de cada run consecutivos).
        roles: Rol -> tags (contexto de D4-2).

    Returns:
        (mu, sigma), each (len(frame), n_sensors), NaN on the first instant of each run.
    """
    tags = loaded.stats.tags
    target = np.flatnonzero(~first_of_run(frame))
    mu = np.full((len(frame), len(tags)), np.nan, dtype=np.float64)
    sigma = np.full_like(mu, np.nan)
    if len(target) == 0:
        return mu, sigma
    mean = np.asarray(loaded.stats.sensor_mean, dtype=np.float64)
    std = np.asarray(loaded.stats.sensor_std, dtype=np.float64)
    inputs = bnn_inputs(loaded, frame, roles, target)
    with torch.no_grad():
        for start in range(0, len(target), PREDICT_CHUNK):
            rows = target[start : start + PREDICT_CHUNK]
            predictive = loaded.model.predictive(inputs[start : start + PREDICT_CHUNK], loaded.bank)
            mu[rows] = predictive.mean.double().numpy() * std + mean
            sigma[rows] = predictive.std.double().numpy() * std
    return mu, sigma


def partition_prediction(
    bnn: LoadedBnn, pinn: LoadedModel, frame: pd.DataFrame, roles: Mapping[str, Sequence[str]]
) -> PartitionPrediction:
    """Return the PartitionPrediction of a frame."""
    measured = frame[value_columns(bnn.stats.tags)].to_numpy(dtype=np.float64)
    mu, sigma = predict_bnn(bnn, frame, roles)
    return PartitionPrediction(
        measured=measured,
        mu=mu,
        sigma=sigma,
        pinn_residual=residuals(measured, predict_next(pinn, frame, roles)),
        normal=~frame["labelled"].to_numpy(dtype=np.bool_),
        predicted=~first_of_run(frame),
    )


# ----------------------------------------------------------------------
# Medidas
# ----------------------------------------------------------------------


def regression_ece(z: NDArray[np.float64], levels: Sequence[float] = ECE_LEVELS) -> float:
    """Return the regression ECE (one-sided PIT) of standardised errors z = (y - mu) / sigma.

    Args:
        z: Errores estandarizados (cualquier forma; los NaN se descartan).
        levels: Niveles p en (0, 1).

    Returns:
        mean over p of |fraction(Phi(z) <= p) - p|.

    Raises:
        ValueError: If no finite value is given.
    """
    values = np.asarray(z, dtype=np.float64).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("calibration_check: no finite cell to measure the ECE.")
    pit = norm.cdf(values)
    return float(np.mean([abs(float(np.mean(pit <= p)) - p) for p in levels]))


def central_ece(z: NDArray[np.float64], levels: Sequence[float] = ECE_LEVELS) -> float:
    """Return the ECE of the central intervals |z| <= Phi^-1((1 + p) / 2) (informative)."""
    values = np.abs(np.asarray(z, dtype=np.float64).ravel())
    values = values[np.isfinite(values)]
    if values.size == 0:
        raise ValueError("calibration_check: no finite cell to measure the ECE.")
    return float(
        np.mean([abs(float(np.mean(values <= norm.ppf(0.5 + p / 2))) - p) for p in levels])
    )


def standardized(
    prediction: PartitionPrediction, scale: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """Return (y - mu) / (sigma * scale) (scale 1 if None)."""
    sigma = prediction.sigma if scale is None else prediction.sigma * scale
    out: NDArray[np.float64] = (prediction.measured - prediction.mu) / sigma
    return out


def fit_sigma_scale(
    prediction: PartitionPrediction, rows: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Return the per-sensor factor sqrt(mean z^2) on some rows (informative recalibration).

    Raises:
        ValueError: If no row is selected or a sensor has no finite z.
    """
    z = standardized(prediction)[rows]
    if z.shape[0] == 0 or not np.isfinite(z).any(axis=0).all():
        raise ValueError("calibration_check: every sensor needs finite cells to fit the scale.")
    out: NDArray[np.float64] = np.sqrt(np.nanmean(z * z, axis=0))
    return out


def correlation(
    width: NDArray[np.float64], error: NDArray[np.float64], rows: NDArray[np.bool_]
) -> dict[str, Any]:
    """Return Pearson and Spearman of width and error over the finite cells of some rows.

    Returns:
        {"pearson", "spearman", "n_cells"}; the coefficients are None if undefined.
    """
    a = width[rows].ravel()
    b = error[rows].ravel()
    finite = np.isfinite(a) & np.isfinite(b)
    a = a[finite]
    b = b[finite]
    constant = a.size < 2 or np.ptp(a) == 0.0 or np.ptp(b) == 0.0
    return {
        "pearson": None if constant else _number(float(pearsonr(a, b)[0])),
        "spearman": None if constant else _number(float(spearmanr(a, b)[0])),
        "n_cells": int(a.size),
    }


# ----------------------------------------------------------------------
# Calibracion en val
# ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class ValCalibration:
    """Todo lo que se ajusta en los normales de val con prediccion.

    Attributes:
        conformal: Cuantiles conformales por sensor (D5-3).
        residual_scale: Escala del residuo de la PINN por sensor (D5-6).
        sigma_scale: Factor de sigma por sensor (ECE informativo).
        width: Umbral de anchura relativa (D5-9, informativo).
    """

    conformal: ConformalCalibration
    residual_scale: NDArray[np.float64]
    sigma_scale: NDArray[np.float64]
    width: WidthThreshold


def calibrate(val: PartitionPrediction, alpha: float) -> ValCalibration:
    """Fit the conformal quantiles, the residual and sigma scales and the width threshold."""
    rows = val.normal_rows
    conformal = fit_conformal(conformity_scores(val.measured, val.mu, val.sigma), rows, alpha)
    return ValCalibration(
        conformal=conformal,
        residual_scale=fit_residual_scale(val.pinn_residual, rows),
        sigma_scale=fit_sigma_scale(val, rows),
        width=calibrate_width_threshold(interval_width(val.sigma, conformal.quantiles), rows),
    )


# ----------------------------------------------------------------------
# Bloques del JSON
# ----------------------------------------------------------------------


def _coverage(
    prediction: PartitionPrediction, calibration: ValCalibration, rows: NDArray[np.bool_]
) -> CoverageSummary:
    """Return the conformal coverage of a prediction on some rows."""
    lower, upper = intervals(prediction.mu, prediction.sigma, calibration.conformal.quantiles)
    return coverage_summary(prediction.measured, lower, upper, rows)


def _coverage_brief(summary: CoverageSummary) -> dict[str, Any]:
    """Return overall, joint, per-sensor extremes and counts of a coverage summary."""
    return {
        "overall": _number(summary.overall),
        "joint": _number(summary.joint),
        "min_sensor": _number(min(summary.per_sensor)),
        "max_sensor": _number(max(summary.per_sensor)),
        "n_rows": summary.n_rows,
        "n_cells": summary.n_cells,
    }


def coverage_block(
    val: PartitionPrediction,
    test: PartitionPrediction,
    calibration: ValCalibration,
    tags: Sequence[str],
) -> dict[str, Any]:
    """Return criterion 1 (D5-4) and its informative coverages."""
    normal = _coverage(test, calibration, test.normal_rows)
    value = _number(normal.overall)
    return {
        "criterion": "D5-4",
        "threshold": COVERAGE_THRESHOLD,
        "value": value,
        "passed": value is not None and normal.overall >= COVERAGE_THRESHOLD,
        "normal": {
            **_coverage_brief(normal),
            "per_sensor": _per_sensor(tags, normal.per_sensor),
            "sensors_below_threshold": sum(v < COVERAGE_THRESHOLD for v in normal.per_sensor),
        },
        "fault": _coverage_brief(_coverage(test, calibration, test.fault_rows)),
        "all": _coverage_brief(_coverage(test, calibration, test.predicted)),
        CALIBRATION_SPLIT: _coverage_brief(_coverage(val, calibration, val.normal_rows)),
    }


def ece_block(
    val: PartitionPrediction,
    test: PartitionPrediction,
    calibration: ValCalibration,
    tags: Sequence[str],
) -> dict[str, Any]:
    """Return criterion 2 (D5-5) and its informative variants."""
    z = standardized(test)
    normal = z[test.normal_rows]
    value = regression_ece(normal)
    per_sensor = [regression_ece(normal[:, j]) for j in range(normal.shape[1])]
    return {
        "criterion": "D5-5",
        "threshold": ECE_THRESHOLD,
        "levels": len(ECE_LEVELS),
        "value": _number(value),
        "passed": bool(value < ECE_THRESHOLD),
        "normal": {
            "central": _number(central_ece(normal)),
            "per_sensor": _per_sensor(tags, per_sensor),
            "worst_sensor": _number(max(per_sensor)),
            "scaled": _number(
                regression_ece(standardized(test, calibration.sigma_scale)[test.normal_rows])
            ),
            "n_cells": int(np.isfinite(normal).sum()),
        },
        "fault": _number(regression_ece(z[test.fault_rows])),
        CALIBRATION_SPLIT: _number(regression_ece(standardized(val)[val.normal_rows])),
    }


def correlation_block(
    test: PartitionPrediction, calibration: ValCalibration, tags: Sequence[str]
) -> dict[str, Any]:
    """Return criterion 3 (D5-6) and its informative variants."""
    scale = calibration.residual_scale
    width = interval_width(test.sigma, calibration.conformal.quantiles) / scale
    error = test.error / scale
    everything = correlation(width, error, test.predicted)
    per_sensor = [
        correlation(width[:, [j]], error[:, [j]], test.predicted)["pearson"]
        for j in range(len(tags))
    ]
    defined = [v for v in per_sensor if v is not None]
    value = everything["pearson"]
    return {
        "criterion": "D5-6",
        "threshold": PEARSON_THRESHOLD,
        "value": value,
        "passed": value is not None and value > PEARSON_THRESHOLD,
        "all": everything,
        "normal": correlation(width, error, test.normal_rows),
        "fault": correlation(width, error, test.fault_rows),
        "per_sensor": dict(zip(tags, per_sensor, strict=True)),
        "median_sensor": _number(float(np.median(defined))) if defined else None,
        "mean_width_over_scale": _per_sensor(
            tags, np.nanmean(width[test.normal_rows], axis=0).tolist()
        ),
    }


def _rate(flags: NDArray[np.bool_], rows: NDArray[np.bool_]) -> float | None:
    """Return the fraction of rows flagged (None if no row)."""
    n = int(rows.sum())
    return None if n == 0 else _number(int((flags & rows).sum()) / n)


def flag_block(
    val: PartitionPrediction, test: PartitionPrediction, calibration: ValCalibration
) -> dict[str, Any]:
    """Return the uncertainty_flag rates (D5-9, informative)."""
    quantiles = calibration.conformal.quantiles
    val_flags = uncertainty_flag(interval_width(val.sigma, quantiles), calibration.width)
    test_flags = uncertainty_flag(interval_width(test.sigma, quantiles), calibration.width)
    return {
        "threshold": _number(calibration.width.threshold),
        "percentile": calibration.width.percentile,
        CALIBRATION_SPLIT: _rate(val_flags, val.normal_rows),
        "normal": _rate(test_flags, test.normal_rows),
        "fault": _rate(test_flags, test.fault_rows),
    }


def calibration_summary(calibration: ValCalibration, tags: Sequence[str]) -> dict[str, Any]:
    """Return what was fitted on val, per sensor."""
    conformal = calibration.conformal
    return {
        "alpha": conformal.alpha,
        "quantiles": _per_sensor(tags, conformal.quantiles.tolist()),
        "n_calibration": int(conformal.n_calibration.min()),
        "ranks": sorted({int(k) for k in conformal.ranks}),
        "residual_scale": _per_sensor(tags, calibration.residual_scale.tolist()),
        "sigma_scale": _per_sensor(tags, calibration.sigma_scale.tolist()),
        "width_reference": _per_sensor(tags, calibration.width.reference.tolist()),
    }


def _instants(prediction: PartitionPrediction) -> dict[str, int]:
    """Return the instant counts of a partition."""
    return {
        "total": len(prediction.normal),
        "predicted": int(prediction.predicted.sum()),
        "normal": int(prediction.normal_rows.sum()),
        "fault": int(prediction.fault_rows.sum()),
    }


def calibration_document(
    val: PartitionPrediction,
    test: PartitionPrediction,
    tags: Sequence[str],
    alpha: float,
    mc_samples: int,
    digests: Mapping[str, str],
) -> dict[str, Any]:
    """Return the metrics JSON of criteria 1 to 3.

    Args:
        val: Prediccion de val (calibra).
        test: Prediccion de test (se evalua una vez).
        tags: Orden de sensores.
        alpha: Nivel del conformal.
        mc_samples: K del banco fijo.
        digests: sha256 de los ficheros leidos, por nombre.

    Returns:
        The document (sin reloj ni rutas).
    """
    calibration = calibrate(val, alpha)
    coverage = coverage_block(val, test, calibration, tags)
    ece = ece_block(val, test, calibration, tags)
    pearson = correlation_block(test, calibration, tags)
    return {
        "version": METRICS_VERSION,
        "calibration_split": CALIBRATION_SPLIT,
        "evaluation_split": EVALUATION_SPLIT,
        "mc_samples": mc_samples,
        "inputs": dict(sorted(digests.items())),
        "instants": {CALIBRATION_SPLIT: _instants(val), EVALUATION_SPLIT: _instants(test)},
        "calibration": calibration_summary(calibration, tags),
        "coverage": coverage,
        "ece": ece,
        "correlation": pearson,
        "uncertainty_flag": flag_block(val, test, calibration),
        "passed": bool(coverage["passed"] and ece["passed"] and pearson["passed"]),
    }


# ----------------------------------------------------------------------
# Stage
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationCheckOutcome:
    """Lo que deja una ejecucion de calibration_check.

    Attributes:
        document: Contenido del JSON escrito.
        metrics_path: JSON escrito.
        seconds: Tiempo de pared de prediccion y medidas (solo informativo).
    """

    document: Mapping[str, Any]
    metrics_path: Path
    seconds: float


def _read_partition(data_dir: Path, split: str, tags: Sequence[str]) -> pd.DataFrame:
    """Read the columns calibration_check needs from one partition."""
    path = data_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.as_posix()} not found: run the prepare_sim stage.")
    return pd.read_parquet(path, columns=partition_columns(tags))


def run_calibration_check(
    params_path: str | Path, params: BnnCalibrationParams, inputs: BnnPinnInputs
) -> CalibrationCheckOutcome:
    """Calibrate on val, evaluate test and write the metrics JSON.

    Args:
        params_path: Fichero de parametros (seccion simulation:).
        params: Seccion bnn: resuelta para calibration_check.
        inputs: pinn.data_dir y pinn.model_dir.

    Returns:
        The CalibrationCheckOutcome.

    Raises:
        FileNotFoundError: If a checkpoint, a partition or a table is missing.
        ValueError: If the sensor orders disagree, the BNN was not trained from this
            PINN, the metrics path nests with an input or the data are malformed.
    """
    check_calibration_apart(params, inputs)
    simulation = load_simulation_params(params_path)
    catalog = load_sensor_catalog(simulation.sensors_path)
    bnn_path = params.model_dir / MODEL_FILE
    pinn_path = inputs.model_dir / MODEL_FILE
    bnn = load_bnn_checkpoint(bnn_path)
    if not pinn_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {pinn_path}")
    pinn_sha = file_sha256(pinn_path)
    if bnn.pinn_sha256 != pinn_sha:
        raise ValueError(
            "calibration_check: the BNN was trained from another PINN checkpoint "
            f"({bnn.pinn_sha256[:12]}... != {pinn_sha[:12]}...): run the train_bnn stage."
        )
    pinn = load_checkpoint(pinn_path)
    check_tags(inputs.data_dir, bnn.stats.tags, catalog.tags)
    tags = bnn.stats.tags
    frames = {
        split: _read_partition(inputs.data_dir, split, tags)
        for split in (CALIBRATION_SPLIT, EVALUATION_SPLIT)
    }
    digests = {
        "bnn/model.pt": file_sha256(bnn_path),
        "pinn/model.pt": pinn_sha,
        ASSIGNMENT_NAME: file_sha256(inputs.data_dir / ASSIGNMENT_NAME),
        **{
            f"{split}.parquet": file_sha256(inputs.data_dir / f"{split}.parquet")
            for split in frames
        },
    }
    start = time.perf_counter()
    with torch_threads(params.num_threads):
        predictions = {
            split: partition_prediction(bnn, pinn, frame, catalog.roles)
            for split, frame in frames.items()
        }
    document = calibration_document(
        predictions[CALIBRATION_SPLIT],
        predictions[EVALUATION_SPLIT],
        tags,
        params.alpha,
        int(bnn.bank[0].shape[0]),
        digests,
    )
    seconds = time.perf_counter() - start
    metrics_path = write_json(document, params.calibration_metrics_path)
    _LOG.info(
        "Calibration check in %.1f s on %s: coverage %s (%s), ECE %s (%s), Pearson %s (%s)",
        seconds,
        EVALUATION_SPLIT,
        document["coverage"]["value"],
        "passed" if document["coverage"]["passed"] else "FAILED",
        document["ece"]["value"],
        "passed" if document["ece"]["passed"] else "FAILED",
        document["correlation"]["value"],
        "passed" if document["correlation"]["passed"] else "FAILED",
    )
    return CalibrationCheckOutcome(document=document, metrics_path=metrics_path, seconds=seconds)


def main(params_path: str | Path = DEFAULT_PARAMS_PATH) -> CalibrationCheckOutcome:
    """Run calibration_check end to end.

    Args:
        params_path: Fichero de parametros.

    Returns:
        The CalibrationCheckOutcome.
    """
    return run_calibration_check(
        params_path, load_bnn_calibration_params(params_path), load_bnn_pinn_inputs(params_path)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
