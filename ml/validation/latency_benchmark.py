"""Latencia de una prediccion de un instante de la PINN (F4-M7, T7.7; D4-15).

Criterio 3 de la Fase 4: p99 < 50 ms en CPU para el camino completo de UN instante t,
en proceso, tras calentamiento, con N >= 10.000 instantes de test medidos uno a uno.
El camino (decision del usuario al abrir F4-M7) es la fusion de F4-M6 entera:

1. `normalize`: contexto de x(t-1) (D4-2) y z-score de la entrada;
2. `forward`: la red;
3. `residual`: desnormalizar, residuo medicion - prediccion, residuo normalizado y
   agregado con el maximo, s_pinn;
4. `rules`: las 8 reglas del Rule Engine en el modo `safety_rule_mode` sobre la
   MEDICION de (t-1, t) con `evaluate_engine` (pandas, el coste real; D4-13: no se
   reimplementan), score fusionado y override.

Cada instante recibe una ventana de su run con t-2, t-1 y t (dos filas si t-1 es el
primero del run): el contexto de x(t-1) usa la potencia de t-2 y las derivadas de las
reglas la medicion de t-1, de modo que la salida coincide con el camino por lotes de
`safety_check` (se comprueba y se publica en `agreement`). La escala del residuo, tau
y el umbral se calibran en val exactamente como en safety_check. Cortar la ventana del
frame queda fuera del tiempo medido; el primer instante de cada run (sin prediccion)
no se mide.

Se mide con cada numero de hilos de `latency_threads`, `latency_repeats` veces, tras
`latency_warmup` llamadas descartadas; decide el PEOR p99 de las repeticiones con
`num_threads` hilos. Solo una medicion con entorno `local-cpu` cierra el criterio
(`Verify-Phase4.ps1`); la del contenedor es informativa. El JSON lleva tiempos,
versiones y carga del sistema: no es determinista y queda fuera de DVC. SHAP no esta
en el camino (D4-15; ver `ml/validation/explain.py`).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import logging
import os
import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray

from data.simulation.dataset_builder import file_sha256
from data.simulation.physics_constraints import ConstraintLimits
from data.simulation.plant_params import load_plant_params
from data.simulation.sensor_catalog import load_sensor_catalog
from data.simulation.simulation_params import load_simulation_params
from data.simulation.water_properties import WaterTable, load_water_table
from ml.models.fusion import (
    aggregate_residual,
    alerts,
    fused_score,
    pinn_score,
    residuals,
)
from ml.models.rules import any_violation, evaluate_engine
from ml.training.checkpoint import MODEL_FILE, LoadedModel, load_checkpoint, write_json
from ml.training.pinn_params import (
    DEFAULT_PARAMS_PATH,
    LATENCY_ENVIRONMENTS,
    PinnLatencyParams,
    PinnSafetyParams,
    load_pinn_latency_params,
)
from ml.training.sim_dataset import value_columns
from ml.validation.physics_check import (
    FRAME_COLUMNS,
    check_tags,
    denormalize,
    first_of_run,
    model_inputs,
    predict_next,
    torch_threads,
)
from ml.validation.safety_check import (
    CALIBRATION_SPLIT,
    EVALUATION_SPLIT,
    Calibration,
    PartitionSignals,
    calibrate,
    decide,
)

_LOG = logging.getLogger(__name__)

METRICS_VERSION = 1
"""Version del JSON de latencia."""

P99_THRESHOLD_MS = 50.0
"""Criterio 3 de la Fase 4: p99 estrictamente menor (D4-15)."""

DECIDING_ENVIRONMENT = "local-cpu"
"""Unico entorno cuya medicion cierra el criterio 3."""

STAGES: tuple[str, ...] = ("normalize", "forward", "residual", "rules")
"""Tramos del camino medido, en orden."""

WINDOW_ROWS = 3
"""Filas de la ventana de cada instante: t-2, t-1 y t."""

_NS_PER_MS = 1.0e6


Clock = Callable[[], int]
"""Reloj en nanosegundos (time.perf_counter_ns o uno falso en los tests)."""


# ----------------------------------------------------------------------
# Camino de un instante
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class InstantResult:
    """Salida de la fusion para un instante.

    Attributes:
        s_pinn: min(1, residuo / tau).
        rule_violated: Alguna regla evaluable violada en t (override).
        score: Score fusionado.
        alert: (score >= umbral) o override.
    """

    s_pinn: float
    rule_violated: bool
    score: float
    alert: bool


class InstantDetector:
    """La fusion de F4-M6 aplicada a un solo instante (camino de D4-15).

    Args:
        loaded: Checkpoint cargado (red en modo evaluacion).
        calibration: Escala, tau, umbral, peso y modo de reglas calibrados en val.
        roles: Rol -> tags.
        table: Tabla del agua.
        limits: Umbrales de las reglas.
    """

    def __init__(
        self,
        loaded: LoadedModel,
        calibration: Calibration,
        roles: Mapping[str, Sequence[str]],
        table: WaterTable,
        limits: ConstraintLimits,
    ) -> None:
        self.loaded = loaded
        self.calibration = calibration
        self.roles = roles
        self.table = table
        self.limits = limits
        self.tags = loaded.stats.tags
        self.columns = value_columns(self.tags)

    def step(
        self, window: pd.DataFrame, clock: Clock = time.perf_counter_ns
    ) -> tuple[InstantResult, tuple[int, ...]]:
        """Run the whole path for the LAST row of a window.

        Args:
            window: 2 o 3 filas consecutivas de un mismo run que acaban en t, con t-1
                en el run (`instant_windows`). No se valida: es el camino medido.
            clock: Reloj en nanosegundos.

        Returns:
            (result, stamps): stamps son las len(STAGES) + 1 lecturas del reloj en
            las fronteras de los tramos.
        """
        calibration = self.calibration
        start = clock()
        last = len(window) - 1
        inputs = model_inputs(self.loaded, window, self.roles, np.array([last], dtype=np.int64))
        normalized = clock()
        with torch.no_grad():
            z = self.loaded.model(inputs)
        forwarded = clock()
        measured = window[self.columns].to_numpy(dtype=np.float64)
        residual = residuals(measured[last:], denormalize(self.loaded, z))
        s_pinn = pinn_score(aggregate_residual(residual, calibration.scale), calibration.tau)
        scored = clock()
        evaluation = evaluate_engine(
            window.iloc[last - 1 :],
            measured[last - 1 :],
            self.tags,
            self.roles,
            self.table,
            self.limits,
            calibration.rule_mode,
        )
        violated = any_violation(evaluation)[-1:]
        score = fused_score(s_pinn, violated, calibration.weight)
        flags = alerts(score, violated, calibration.threshold.threshold)
        finished = clock()
        result = InstantResult(
            s_pinn=float(s_pinn[0]),
            rule_violated=bool(violated[0]),
            score=float(score[0]),
            alert=bool(flags[0]),
        )
        return result, (start, normalized, forwarded, scored, finished)


def instant_windows(frame: pd.DataFrame) -> list[tuple[int, int]]:
    """Return the (start, stop) row slice of the window of every predicted instant.

    Args:
        frame: Frame de la particion (instantes de cada run consecutivos y en orden).

    Returns:
        One slice per instant with t-1 in its run, in frame order: rows
        max(start of run, t - 2) .. t.
    """
    first = first_of_run(frame)
    run_start = np.maximum.accumulate(np.where(first, np.arange(len(frame)), 0))
    return [
        (int(max(run_start[t], t - (WINDOW_ROWS - 1))), int(t) + 1) for t in np.flatnonzero(~first)
    ]


def measure(
    detector: InstantDetector,
    frame: pd.DataFrame,
    windows: Sequence[tuple[int, int]],
    warmup: int,
    clock: Clock = time.perf_counter_ns,
) -> tuple[NDArray[np.int64], list[InstantResult]]:
    """Time the path instant by instant after some discarded calls.

    Args:
        detector: Camino de un instante.
        frame: Frame de la particion.
        windows: Ventanas medidas (`instant_windows`), en orden.
        warmup: Llamadas descartadas antes de medir (recorren `windows` en ciclo).
        clock: Reloj en nanosegundos.

    Returns:
        (durations, results): durations es (len(windows), len(STAGES)) en ns.

    Raises:
        ValueError: If there is no window.
    """
    if not windows:
        raise ValueError("latency: no instant to measure.")
    for call in range(warmup):
        start, stop = windows[call % len(windows)]
        detector.step(frame.iloc[start:stop], clock)
    gc.collect()
    durations = np.zeros((len(windows), len(STAGES)), dtype=np.int64)
    results: list[InstantResult] = []
    for position, (start, stop) in enumerate(windows):
        window = frame.iloc[start:stop]
        result, stamps = detector.step(window, clock)
        durations[position] = np.diff(np.asarray(stamps, dtype=np.int64))
        results.append(result)
    return durations, results


# ----------------------------------------------------------------------
# Resumen
# ----------------------------------------------------------------------


def _number(value: float) -> float:
    """Return value with 6 significant digits."""
    return float(f"{float(value):.6g}")


def percentiles_ms(durations_ns: NDArray[np.int64]) -> dict[str, float]:
    """Return p50, p95, p99, max and mean of durations in ns, in ms."""
    ms = durations_ns.astype(np.float64) / _NS_PER_MS
    p50, p95, p99 = np.percentile(ms, [50.0, 95.0, 99.0])
    return {
        "p50": _number(p50),
        "p95": _number(p95),
        "p99": _number(p99),
        "max": _number(float(ms.max())),
        "mean": _number(float(ms.mean())),
    }


def repeat_block(durations: NDArray[np.int64]) -> dict[str, Any]:
    """Return the total and per-stage summary of one measurement.

    `share` es la fraccion del tiempo medio total que se lleva cada tramo y
    `dominant` el tramo con mayor tiempo medio.
    """
    total = durations.sum(axis=1)
    means = durations.astype(np.float64).mean(axis=0)
    return {
        "total": percentiles_ms(total),
        "stages": {name: percentiles_ms(durations[:, i]) for i, name in enumerate(STAGES)},
        "share": {
            name: _number(means[i] / means.sum()) if means.sum() > 0 else None
            for i, name in enumerate(STAGES)
        },
        "dominant": STAGES[int(np.argmax(means))],
    }


def threads_block(measurements: Sequence[NDArray[np.int64]]) -> dict[str, Any]:
    """Return the repeats of one thread count and the spread of their p99."""
    repeats = [repeat_block(durations) for durations in measurements]
    p99 = [block["total"]["p99"] for block in repeats]
    return {
        "repeats": repeats,
        "p99_ms": max(p99),
        "p99_ms_range": [min(p99), max(p99)],
    }


def agreement_block(
    results: Sequence[InstantResult],
    reference_alert: NDArray[np.bool_],
    reference_score: NDArray[np.float64],
) -> dict[str, Any]:
    """Compare the per-instant path with the batch fusion of safety_check.

    Args:
        results: Salidas del camino de un instante, en el orden de las ventanas.
        reference_alert: Alerta del camino por lotes en los mismos instantes.
        reference_score: Score del camino por lotes en los mismos instantes.

    Returns:
        Instants, alerts, alert mismatches and the largest score difference.
    """
    alert = np.asarray([result.alert for result in results], dtype=np.bool_)
    score = np.asarray([result.score for result in results], dtype=np.float64)
    return {
        "n": len(results),
        "alerts": int(alert.sum()),
        "mismatches": int((alert != reference_alert).sum()),
        "max_score_difference": _number(float(np.abs(score - reference_score).max())),
    }


def environment_block() -> dict[str, Any]:
    """Return the software and hardware the measurement ran on (informative)."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpu_count": os.cpu_count(),
    }


def load_average() -> list[float] | None:
    """Return the 1, 5 and 15 minute load average (None where unavailable, e.g. Windows)."""
    getloadavg = getattr(os, "getloadavg", None)
    if getloadavg is None:
        return None
    return [_number(value) for value in getloadavg()]


def passes(p99_ms: float | None) -> bool:
    """Return whether a p99 meets criterion 3 (< 50 ms)."""
    return p99_ms is not None and p99_ms < P99_THRESHOLD_MS


# ----------------------------------------------------------------------
# Calibracion y referencia por lotes
# ----------------------------------------------------------------------


def partition_signals(
    loaded: LoadedModel,
    frame: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
    table: WaterTable,
    limits: ConstraintLimits,
    rule_mode: str,
) -> PartitionSignals:
    """Return the batch signals of a partition with the rules of ONE mode.

    Como `safety_check.partition_signals`, sin el modo que no decide (el por canal
    cuesta ~90 % de safety_check y aqui no se usa).
    """
    tags = loaded.stats.tags
    measured = frame[value_columns(tags)].to_numpy(dtype=np.float64)
    predicted = predict_next(loaded, frame, roles)
    evaluation = evaluate_engine(frame, measured, tags, roles, table, limits, rule_mode)
    return PartitionSignals(
        frame=frame, residual=residuals(measured, predicted), rules={rule_mode: evaluation}
    )


def batch_reference(
    signals: PartitionSignals, calibration: Calibration
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Return the batch alert and fused score of every instant of a partition."""
    decision = decide(signals, calibration, calibration.rule_mode)
    s_pinn = pinn_score(aggregate_residual(signals.residual, calibration.scale), calibration.tau)
    score = fused_score(s_pinn, decision.by_rules, calibration.weight)
    return decision.alert, score


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class LatencyOutcome:
    """Lo que deja una ejecucion del benchmark.

    Attributes:
        document: Contenido del JSON escrito.
        metrics_path: JSON escrito.
    """

    document: Mapping[str, Any]
    metrics_path: Path


def _read_partition(data_dir: Path, split: str, tags: Sequence[str]) -> pd.DataFrame:
    """Read the identity, the label flags and the measured values of one partition."""
    path = data_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.as_posix()} not found: run the prepare_sim stage.")
    columns = [*FRAME_COLUMNS, "severity", *value_columns(tags)]
    return pd.read_parquet(path, columns=columns)


def run_benchmark(
    params_path: str | Path, params: PinnLatencyParams, clock: Clock = time.perf_counter_ns
) -> LatencyOutcome:
    """Calibrate on val, time the per-instant path on test and write the JSON.

    Args:
        params_path: Fichero de parametros (secciones pinn: y simulation:).
        params: Vista de latencia de la seccion pinn:.
        clock: Reloj en nanosegundos.

    Returns:
        The LatencyOutcome.

    Raises:
        FileNotFoundError: If the checkpoint, a partition or a table is missing.
        ValueError: If test has fewer predicted instants than n_instants or the
            sensor orders disagree.
    """
    safety: PinnSafetyParams = params.safety
    simulation = load_simulation_params(params_path)
    catalog = load_sensor_catalog(simulation.sensors_path)
    table = load_water_table(simulation.water_table_path)
    limits = ConstraintLimits.from_plant(load_plant_params(simulation.plant_parameters_path))
    model_path = safety.model_dir / MODEL_FILE
    loaded = load_checkpoint(model_path)
    check_tags(safety.data_dir, loaded.stats.tags, catalog.tags)
    tags = loaded.stats.tags
    val = _read_partition(safety.data_dir, CALIBRATION_SPLIT, tags)
    test = _read_partition(safety.data_dir, EVALUATION_SPLIT, tags)
    windows = instant_windows(test)
    if len(windows) < params.n_instants:
        raise ValueError(
            f"latency: {EVALUATION_SPLIT} has {len(windows)} predicted instants, fewer than "
            f"latency_n_instants = {params.n_instants}."
        )
    windows = windows[: params.n_instants]
    mode = safety.safety_rule_mode
    with torch_threads(safety.num_threads):
        calibration = calibrate(
            partition_signals(loaded, val, catalog.roles, table, limits, mode), safety
        )
        test_signals = partition_signals(loaded, test, catalog.roles, table, limits, mode)
    reference_alert, reference_score = batch_reference(test_signals, calibration)
    targets = np.asarray([stop - 1 for _, stop in windows], dtype=np.int64)
    detector = InstantDetector(loaded, calibration, catalog.roles, table, limits)
    load_before = load_average()
    by_threads: dict[str, Any] = {}
    agreement: dict[str, Any] | None = None
    for threads in params.threads:
        measurements: list[NDArray[np.int64]] = []
        with torch_threads(threads):
            for _ in range(params.repeats):
                durations, results = measure(detector, test, windows, params.warmup, clock)
                measurements.append(durations)
                if agreement is None:
                    agreement = agreement_block(
                        results, reference_alert[targets], reference_score[targets]
                    )
        by_threads[str(threads)] = threads_block(measurements)
        _LOG.info(
            "%d thread(s): p99 %s ms over %d repeat(s) (range %s)",
            threads,
            by_threads[str(threads)]["p99_ms"],
            params.repeats,
            by_threads[str(threads)]["p99_ms_range"],
        )
    p99 = by_threads[str(safety.num_threads)]["p99_ms"]
    document = {
        "version": METRICS_VERSION,
        "environment": params.environment,
        "decides": params.environment == DECIDING_ENVIRONMENT,
        "criterion": {
            "p99_threshold_ms": P99_THRESHOLD_MS,
            "threads": safety.num_threads,
            "environment": DECIDING_ENVIRONMENT,
        },
        "path": list(STAGES),
        "rule_mode": mode,
        "split": EVALUATION_SPLIT,
        "n_instants": len(windows),
        "warmup": params.warmup,
        "repeats": params.repeats,
        "inputs": {
            MODEL_FILE: file_sha256(model_path),
            f"{CALIBRATION_SPLIT}.parquet": file_sha256(
                safety.data_dir / f"{CALIBRATION_SPLIT}.parquet"
            ),
            f"{EVALUATION_SPLIT}.parquet": file_sha256(
                safety.data_dir / f"{EVALUATION_SPLIT}.parquet"
            ),
        },
        "platform": environment_block(),
        "load_average_before": load_before,
        "load_average_after": load_average(),
        "agreement": agreement,
        "threads": by_threads,
        "p99_ms": p99,
        "passed": passes(p99),
    }
    metrics_path = write_json(document, params.metrics_path)
    _LOG.info(
        "Latency (%s, %d threads, N = %d): p99 %s ms -> %s%s",
        params.environment,
        safety.num_threads,
        len(windows),
        p99,
        "passed" if document["passed"] else "FAILED",
        "" if document["decides"] else " (informative: not local-cpu)",
    )
    return LatencyOutcome(document=document, metrics_path=metrics_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the overrides of the command line (environment, threads, output)."""
    parser = argparse.ArgumentParser(description="Latencia de la PINN por instante (D4-15).")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH), help="params.yaml")
    parser.add_argument(
        "--environment", choices=LATENCY_ENVIRONMENTS, help="pinn.latency_environment"
    )
    parser.add_argument("--threads", type=int, nargs="+", help="pinn.latency_threads")
    parser.add_argument("--output", help="pinn.latency_metrics_path")
    return parser.parse_args(argv)


def resolve_params(args: argparse.Namespace) -> PinnLatencyParams:
    """Load the latency view and apply the command-line overrides.

    Raises:
        ValueError: If the threads do not include num_threads or repeat a value.
    """
    params = load_pinn_latency_params(args.params)
    if args.environment is not None:
        params = dataclasses.replace(params, environment=args.environment)
    if args.threads is not None:
        threads = tuple(args.threads)
        if params.safety.num_threads not in threads or len(set(threads)) != len(threads):
            raise ValueError(
                f"latency: --threads {list(threads)} must be distinct and include "
                f"num_threads ({params.safety.num_threads})."
            )
        params = dataclasses.replace(params, threads=threads)
    if args.output is not None:
        params = dataclasses.replace(params, metrics_path=Path(args.output))
    return params


def main(argv: Sequence[str] | None = None) -> LatencyOutcome:
    """Run the latency benchmark end to end.

    Args:
        argv: Argumentos de linea de comandos (None = sys.argv).

    Returns:
        The LatencyOutcome.
    """
    args = parse_args(argv)
    return run_benchmark(args.params, resolve_params(args))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
