"""Explicaciones SHAP de la PINN: top-k entradas por prediccion (F4-M7, T7.6; D4-15).

Que se explica (decision del usuario al abrir F4-M7): para un instante t con
prediccion, la salida de la red del sensor con MAYOR residuo normalizado
|medicion - prediccion| / escala (la escala es la desviacion del residuo de cada
sensor en los normales de val, como en `safety_check`), frente a las 31 entradas de
la red: x(t-1) medido de los 27 sensores y las 4 de contexto (D4-2), en z-score. El
top-k son las entradas con mayor |valor SHAP|.

Metodo: `shap.GradientExplainer` (expected gradients) sobre un envoltorio que deja
solo la salida elegida, con un fondo de `explain_background` instantes normales de
train (t y t-1 sin etiqueta, como los pares de entrenamiento de D4-6). Es estocastico:
cada llamada muestrea `nsamples` puntos entre el fondo y la entrada. Las semillas de
cada llamada (`rseed` de shap) salen de un `numpy.random.Generator` sembrado desde
`pinn.seed`, igual que el fondo y las instancias; shap fija con ellas el estado
global de numpy (lo hace shap, no este modulo).

Que se mide, sobre `explain_instances` instantes CRITICAL de test:

- coste por instante explicado (p50/p95/max/media) para cada `explain_nsamples`,
  tras una llamada de calentamiento descartada;
- estabilidad del top-k frente a una referencia con `explain_reference_nsamples`
  (mismo conjunto, mismo orden, mismo primero, solape medio) y la de la referencia
  frente a si misma con otra semilla;
- que sensores son el objetivo, que entradas aparecen en el top-k de la referencia,
  con que frecuencia la entrada del propio sensor objetivo esta en su top-k y el
  error de completitud de la referencia (suma de los valores SHAP frente a
  f(x) - E[f(fondo)]).

SHAP queda FUERA del camino de 50 ms (D4-15): es la explicacion bajo demanda de
`/explain` (Fase 6). El JSON lleva tiempos y no es determinista: fuera de DVC.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
from numpy.typing import NDArray

from data.simulation.dataset_builder import file_sha256
from data.simulation.sensor_catalog import load_sensor_catalog
from data.simulation.simulation_params import load_simulation_params
from ml.models.fusion import fit_residual_scale, residuals
from ml.training.checkpoint import MODEL_FILE, LoadedModel, load_checkpoint, write_json
from ml.training.pinn_data import CONTEXT_NAMES
from ml.training.pinn_params import (
    DEFAULT_PARAMS_PATH,
    PinnExplainParams,
    load_pinn_explain_params,
)
from ml.training.sim_dataset import CRITICAL, value_columns
from ml.validation.latency_benchmark import environment_block
from ml.validation.physics_check import (
    FRAME_COLUMNS,
    check_tags,
    first_of_run,
    model_inputs,
    predict_next,
    torch_threads,
)

_LOG = logging.getLogger(__name__)

METRICS_VERSION = 1
"""Version del JSON de explicaciones."""

BACKGROUND_SPLIT = "train"
"""Particion del fondo de GradientExplainer."""

SCALE_SPLIT = "val"
"""Particion en la que se ajusta la escala del residuo (como safety_check)."""

INSTANCE_SPLIT = "test"
"""Particion de los instantes explicados."""

_SEED_HIGH = 2**31 - 1

GAP_TOLERANCE = 1.0e-6
"""|f(x) - E[f(fondo)]| (z-score) por debajo del cual la completitud no se evalua:
la red es float32 y una entrada igual al fondo no da un hueco exactamente 0."""
_MS = 1.0e3

Clock = Callable[[], float]
"""Reloj en segundos (time.perf_counter o uno falso en los tests)."""


def input_names(tags: Sequence[str]) -> tuple[str, ...]:
    """Return the names of the network inputs: the sensors at t-1, then the context."""
    return (*tags, *CONTEXT_NAMES)


class TargetOutput(nn.Module):
    """Envoltorio que deja una sola salida de la red (la del sensor explicado).

    Args:
        model: Red (batch, n_inputs) -> (batch, n_sensors).
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.index = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the column `index` of the network output, shape (batch, 1)."""
        out: torch.Tensor = self.model(x)[:, self.index : self.index + 1]
        return out


# ----------------------------------------------------------------------
# Seleccion de filas
# ----------------------------------------------------------------------


def _choose(
    candidates: NDArray[np.int64], n: int, rng: np.random.Generator, what: str
) -> NDArray[np.int64]:
    """Return n sorted positions drawn without replacement from the candidates."""
    if len(candidates) < n:
        raise ValueError(f"explain: {what} has {len(candidates)} candidates, fewer than {n}.")
    chosen: NDArray[np.int64] = np.sort(rng.choice(candidates, size=n, replace=False))
    return chosen


def background_positions(
    frame: pd.DataFrame, n: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    """Return n instants of a partition whose t and t-1 are both unlabelled.

    Args:
        frame: Frame de la particion (con `labelled`).
        n: Instantes.
        rng: Generador sembrado.

    Returns:
        Sorted positions t (the input is row t-1).

    Raises:
        ValueError: If there are fewer candidates than n.
    """
    labelled = frame["labelled"].to_numpy(dtype=np.bool_)
    pair = ~first_of_run(frame)
    pair[1:] &= ~labelled[1:] & ~labelled[:-1]
    return _choose(np.flatnonzero(pair), n, rng, "background")


def critical_positions(frame: pd.DataFrame, n: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Return n CRITICAL instants of a partition with t-1 in their run.

    Raises:
        ValueError: If there are fewer candidates than n.
    """
    severity = frame["severity"].astype("string").eq(CRITICAL).fillna(False)
    critical = severity.to_numpy(dtype=np.bool_) & ~first_of_run(frame)
    return _choose(np.flatnonzero(critical), n, rng, "critical instants")


def target_sensors(residual: NDArray[np.float64], scale: NDArray[np.float64]) -> NDArray[np.int64]:
    """Return, per row, the sensor with the largest |residual| / scale.

    Raises:
        ValueError: If a row has no finite residual.
    """
    normalized = np.abs(residual) / scale
    if not np.isfinite(normalized).any(axis=1).all():
        raise ValueError("explain: an instant has no finite residual.")
    out: NDArray[np.int64] = np.nanargmax(normalized, axis=1).astype(np.int64)
    return out


# ----------------------------------------------------------------------
# Explicacion de un instante
# ----------------------------------------------------------------------


def explain_instant(
    explainer: shap.GradientExplainer,
    wrapper: TargetOutput,
    inputs: torch.Tensor,
    target: int,
    nsamples: int,
    rseed: int,
) -> NDArray[np.float64]:
    """Return the SHAP values of one instant for one output.

    Args:
        explainer: GradientExplainer construido sobre `wrapper` y el fondo.
        wrapper: Envoltorio de la red; se le fija `index = target`.
        inputs: Tensor (1, n_inputs) en z-score.
        target: Sensor cuya prediccion se explica.
        nsamples: Muestras de expected gradients.
        rseed: Semilla de shap para esta llamada.

    Returns:
        Array (n_inputs,).
    """
    wrapper.index = int(target)
    values = explainer.shap_values(inputs, nsamples=nsamples, rseed=rseed)
    out: NDArray[np.float64] = np.asarray(values, dtype=np.float64).reshape(-1)
    return out


def top_k(values: NDArray[np.float64], k: int) -> tuple[int, ...]:
    """Return the k inputs with the largest |value|, largest first (ties by position)."""
    order = np.argsort(-np.abs(values), kind="stable")
    return tuple(int(i) for i in order[:k])


def agreement(
    tops: Sequence[tuple[int, ...]], references: Sequence[tuple[int, ...]]
) -> dict[str, Any]:
    """Return how often two lists of top-k explanations agree.

    Returns:
        Fractions of instants with the same set, the same order and the same first
        input, and the mean fraction of shared inputs.
    """
    n = len(tops)
    same_set = sum(set(a) == set(b) for a, b in zip(tops, references, strict=True))
    same_order = sum(a == b for a, b in zip(tops, references, strict=True))
    same_first = sum(a[:1] == b[:1] for a, b in zip(tops, references, strict=True))
    overlap = [len(set(a) & set(b)) / max(len(b), 1) for a, b in zip(tops, references, strict=True)]
    return {
        "n": n,
        "same_set": _number(same_set / n),
        "same_order": _number(same_order / n),
        "same_first": _number(same_first / n),
        "mean_overlap": _number(float(np.mean(overlap))),
    }


def _number(value: float) -> float:
    """Return value with 6 significant digits."""
    return float(f"{float(value):.6g}")


def cost_ms(seconds: Sequence[float]) -> dict[str, float]:
    """Return p50, p95, max and mean of per-instant costs in seconds, in ms."""
    ms = np.asarray(seconds, dtype=np.float64) * _MS
    p50, p95 = np.percentile(ms, [50.0, 95.0])
    return {
        "p50": _number(p50),
        "p95": _number(p95),
        "max": _number(float(ms.max())),
        "mean": _number(float(ms.mean())),
    }


# ----------------------------------------------------------------------
# Barrido
# ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Sweep:
    """Valores SHAP y costes del barrido.

    Attributes:
        values: nsamples -> matriz (n_instances, n_inputs).
        seconds: nsamples -> coste por instante.
        reference: Valores de la referencia.
        reference_seconds: Coste por instante de la referencia.
        repeat: Valores de la referencia repetida con otras semillas.
        warmup_seconds: Coste de la llamada de calentamiento descartada.
    """

    values: Mapping[int, NDArray[np.float64]]
    seconds: Mapping[int, list[float]]
    reference: NDArray[np.float64]
    reference_seconds: list[float]
    repeat: NDArray[np.float64]
    warmup_seconds: float


def run_sweep(
    explainer: shap.GradientExplainer,
    wrapper: TargetOutput,
    inputs: torch.Tensor,
    targets: NDArray[np.int64],
    nsamples: Sequence[int],
    reference_nsamples: int,
    rng: np.random.Generator,
    clock: Clock = time.perf_counter,
) -> Sweep:
    """Explain every instant with every nsamples, the reference and its repeat.

    Args:
        explainer: GradientExplainer sobre `wrapper`.
        wrapper: Envoltorio de la red.
        inputs: Tensor (n_instances, n_inputs).
        targets: Sensor explicado por instante.
        nsamples: Valores del barrido.
        reference_nsamples: nsamples de la referencia.
        rng: Generador de las semillas de cada llamada.
        clock: Reloj en segundos.

    Returns:
        The Sweep.
    """
    settings = [*nsamples, reference_nsamples, reference_nsamples]
    seeds = rng.integers(0, _SEED_HIGH, size=(len(targets), len(settings)))
    start = clock()
    explain_instant(explainer, wrapper, inputs[:1], int(targets[0]), nsamples[0], 0)
    warmup = clock() - start
    values = np.zeros((len(settings), len(targets), inputs.shape[1]), dtype=np.float64)
    seconds: list[list[float]] = [[] for _ in settings]
    for column, setting in enumerate(settings):
        for row, target in enumerate(targets):
            start = clock()
            values[column, row] = explain_instant(
                explainer,
                wrapper,
                inputs[row : row + 1],
                int(target),
                setting,
                int(seeds[row, column]),
            )
            seconds[column].append(clock() - start)
    n = len(nsamples)
    return Sweep(
        values={setting: values[i] for i, setting in enumerate(nsamples)},
        seconds={setting: seconds[i] for i, setting in enumerate(nsamples)},
        reference=values[n],
        reference_seconds=seconds[n],
        repeat=values[n + 1],
        warmup_seconds=warmup,
    )


def completeness_error(
    wrapper: TargetOutput,
    inputs: torch.Tensor,
    background: torch.Tensor,
    targets: NDArray[np.int64],
    values: NDArray[np.float64],
) -> dict[str, float | None]:
    """Return how far sum(SHAP) is from f(x) - E[f(background)] for each instant.

    Expected gradients la cumple en esperanza; el error relativo mide el ruido de
    muestreo de la referencia.

    Returns:
        Median and max of |sum - gap| / |gap| over the instants whose gap exceeds
        GAP_TOLERANCE (None if none does).
    """
    with torch.no_grad():
        output = wrapper.model(inputs).double().numpy()
        base = wrapper.model(background).double().numpy().mean(axis=0)
    rows = np.arange(len(targets))
    gap = output[rows, targets] - base[targets]
    error = np.abs(values.sum(axis=1) - gap)
    valid = np.abs(gap) > GAP_TOLERANCE
    if not valid.any():
        return {"median": None, "max": None}
    relative = error[valid] / np.abs(gap[valid])
    return {"median": _number(float(np.median(relative))), "max": _number(float(relative.max()))}


def explain_document(
    sweep: Sweep,
    frame: pd.DataFrame,
    positions: NDArray[np.int64],
    targets: NDArray[np.int64],
    names: Sequence[str],
    tags: Sequence[str],
    top: int,
    completeness: Mapping[str, float | None],
) -> dict[str, Any]:
    """Return the cost, stability and content summary of a sweep.

    Args:
        sweep: Resultado de `run_sweep`.
        frame: Frame de los instantes explicados.
        positions: Sus posiciones en frame.
        targets: Sensor explicado por instante.
        names: Nombres de las entradas.
        tags: Orden de sensores.
        top: k del top-k.
        completeness: Resultado de `completeness_error` sobre la referencia.

    Returns:
        The variable part of the JSON.
    """
    reference = [top_k(row, top) for row in sweep.reference]
    repeat = [top_k(row, top) for row in sweep.repeat]
    by_nsamples = {
        str(setting): {
            "cost_ms": cost_ms(sweep.seconds[setting]),
            "agreement": agreement([top_k(row, top) for row in values], reference),
        }
        for setting, values in sweep.values.items()
    }
    rows = frame.iloc[positions]
    inputs_in_top = Counter(names[i] for explanation in reference for i in explanation)
    self_in_top = sum(int(t) in e for t, e in zip(targets, reference, strict=True))
    return {
        "warmup_ms": _number(sweep.warmup_seconds * _MS),
        "nsamples": by_nsamples,
        "reference": {
            "cost_ms": cost_ms(sweep.reference_seconds),
            "repeat_agreement": agreement(repeat, reference),
            "completeness_relative_error": dict(completeness),
        },
        "instances_by_scenario": dict(sorted(Counter(rows["scenario"].astype(str)).items())),
        "targets": dict(sorted(Counter(tags[int(t)] for t in targets).items())),
        "top_inputs": dict(sorted(inputs_in_top.items())),
        "target_in_top_k": _number(self_in_top / len(targets)),
        "explanations": [
            {
                "run_id": str(run_id),
                "timestep": int(timestep),
                "scenario": str(scenario),
                "target": tags[int(target)],
                "top_k": [[names[i], _number(values[i])] for i in explanation],
            }
            for run_id, timestep, scenario, target, values, explanation in zip(
                rows["run_id"],
                rows["timestep"],
                rows["scenario"],
                targets,
                sweep.reference,
                reference,
                strict=True,
            )
        ],
    }


# ----------------------------------------------------------------------
# Ejecucion
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class ExplainOutcome:
    """Lo que deja una ejecucion de explain.

    Attributes:
        document: Contenido del JSON escrito.
        metrics_path: JSON escrito.
    """

    document: Mapping[str, Any]
    metrics_path: Path


def _read_partition(
    data_dir: Path, split: str, tags: Sequence[str], extra: Sequence[str] = ()
) -> pd.DataFrame:
    """Read the identity, the label flag, some labels and the values of one partition."""
    path = data_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.as_posix()} not found: run the prepare_sim stage.")
    return pd.read_parquet(path, columns=[*FRAME_COLUMNS, *extra, *value_columns(tags)])


def residual_scale(
    loaded: LoadedModel, frame: pd.DataFrame, roles: Mapping[str, Sequence[str]]
) -> NDArray[np.float64]:
    """Return the per-sensor residual scale on the normal predicted instants of a frame."""
    measured = frame[value_columns(loaded.stats.tags)].to_numpy(dtype=np.float64)
    residual = residuals(measured, predict_next(loaded, frame, roles))
    rows = ~frame["labelled"].to_numpy(dtype=np.bool_) & ~first_of_run(frame)
    return fit_residual_scale(residual, rows)


def run_explain(
    params_path: str | Path, params: PinnExplainParams, clock: Clock = time.perf_counter
) -> ExplainOutcome:
    """Explain CRITICAL test instants, measure cost and stability and write the JSON.

    Args:
        params_path: Fichero de parametros (secciones pinn: y simulation:).
        params: Vista de SHAP de la seccion pinn:.
        clock: Reloj en segundos.

    Returns:
        The ExplainOutcome.

    Raises:
        FileNotFoundError: If the checkpoint or a partition is missing.
        ValueError: If there are too few candidates, top_k exceeds the inputs or
            the sensor orders disagree.
    """
    simulation = load_simulation_params(params_path)
    catalog = load_sensor_catalog(simulation.sensors_path)
    model_path = params.model_dir / MODEL_FILE
    loaded = load_checkpoint(model_path)
    check_tags(params.data_dir, loaded.stats.tags, catalog.tags)
    tags = loaded.stats.tags
    names = input_names(tags)
    if params.top_k > len(names):
        raise ValueError(f"explain: top_k = {params.top_k} exceeds the {len(names)} inputs.")
    train = _read_partition(params.data_dir, BACKGROUND_SPLIT, tags)
    val = _read_partition(params.data_dir, SCALE_SPLIT, tags)
    test = _read_partition(params.data_dir, INSTANCE_SPLIT, tags, ("severity",))
    rng = np.random.default_rng(params.seed)
    background_rows = background_positions(train, params.background, rng)
    positions = critical_positions(test, params.instances, rng)
    roles = catalog.roles
    with torch_threads(params.num_threads):
        scale = residual_scale(loaded, val, roles)
        measured = test[value_columns(tags)].to_numpy(dtype=np.float64)
        residual = residuals(measured, predict_next(loaded, test, roles))
        targets = target_sensors(residual[positions], scale)
        background = model_inputs(loaded, train, roles, background_rows)
        inputs = model_inputs(loaded, test, roles, positions)
        wrapper = TargetOutput(loaded.model).eval()
        explainer = shap.GradientExplainer(wrapper, background)
        sweep = run_sweep(
            explainer,
            wrapper,
            inputs,
            targets,
            params.nsamples,
            params.reference_nsamples,
            rng,
            clock,
        )
        completeness = completeness_error(wrapper, inputs, background, targets, sweep.reference)
    document = {
        "version": METRICS_VERSION,
        "method": "shap.GradientExplainer",
        "shap": shap.__version__,
        "explained_output": "prediction of the sensor with the largest normalised residual",
        "inputs_explained": list(names),
        "seed": params.seed,
        "threads": params.num_threads,
        "top_k": params.top_k,
        "background": {"split": BACKGROUND_SPLIT, "n": params.background},
        "instances": {"split": INSTANCE_SPLIT, "severity": CRITICAL, "n": params.instances},
        "scale_split": SCALE_SPLIT,
        "reference_nsamples": params.reference_nsamples,
        "inputs": {
            MODEL_FILE: file_sha256(model_path),
            **{
                f"{split}.parquet": file_sha256(params.data_dir / f"{split}.parquet")
                for split in (BACKGROUND_SPLIT, SCALE_SPLIT, INSTANCE_SPLIT)
            },
        },
        "platform": environment_block(),
        **explain_document(
            sweep, test, positions, targets, names, tags, params.top_k, completeness
        ),
    }
    metrics_path = write_json(document, params.metrics_path)
    for setting, block in document["nsamples"].items():
        _LOG.info(
            "nsamples %s: p50 %s ms, same top-%d set %s, same order %s",
            setting,
            block["cost_ms"]["p50"],
            params.top_k,
            block["agreement"]["same_set"],
            block["agreement"]["same_order"],
        )
    return ExplainOutcome(document=document, metrics_path=metrics_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the overrides of the command line (threads, output)."""
    parser = argparse.ArgumentParser(description="Explicaciones SHAP de la PINN (top-k).")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS_PATH), help="params.yaml")
    parser.add_argument("--threads", type=int, help="pinn.num_threads")
    parser.add_argument("--output", help="pinn.explain_metrics_path")
    return parser.parse_args(argv)


def resolve_params(args: argparse.Namespace) -> PinnExplainParams:
    """Load the SHAP view and apply the command-line overrides.

    Raises:
        ValueError: If the threads are not positive.
    """
    params = load_pinn_explain_params(args.params)
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError(f"explain: --threads must be >= 1, got {args.threads}.")
        params = dataclasses.replace(params, num_threads=args.threads)
    if args.output is not None:
        params = dataclasses.replace(params, metrics_path=Path(args.output))
    return params


def main(argv: Sequence[str] | None = None) -> ExplainOutcome:
    """Run the SHAP explanations end to end.

    Args:
        argv: Argumentos de linea de comandos (None = sys.argv).

    Returns:
        The ExplainOutcome.
    """
    args = parse_args(argv)
    return run_explain(args.params, resolve_params(args))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
