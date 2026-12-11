"""Acceso tipado a la seccion bnn: de params.yaml (Fase 5).

Mismo patron que `ml/training/pinn_params.py`: todo lo que los stages de la BNN leen
de la seccion `bnn:` pasa por aqui, y un valor fuera de rango falla al cargar con un
mensaje que nombra la clave completa. La seccion es propia (convencion 2 del plan de
la Fase 5): no se anaden claves a `pinn:`, porque cambiarian las vistas y los stages
de la Fase 4.

`bnn:` no repite las rutas que la BNN comparte con la PINN (D5-2): las particiones de
`prepare_sim` y el checkpoint del que sale el z-score se leen de `pinn.data_dir` y
`pinn.model_dir` con los loaders de `pinn_params.py`, y el stage `train_bnn` declara
esas claves de `pinn:` como params.

Una vista de la seccion por stage, para que cada uno declare en `dvc.yaml`
exactamente las claves que lee:

- `BnnTrainParams` (F5-M1): red bayesiana (D5-1), prior y posterior de campo medio,
  peso del KL y su calentamiento, Adam, lote, epocas, parada temprana por el ELBO
  de val (D5-2), muestras de Monte Carlo del banco fijo (D5-10), alpha del conformal
  (D5-3), salidas y MLflow del stage `train_bnn`.
- `BnnPinnInputs` (F5-M2): las dos claves de `pinn:` que lee `train_bnn`
  (`pinn.data_dir` y `pinn.model_dir`), resueltas con los helpers de
  `pinn_params.py` (mismos mensajes `pinn.<clave>`), sin las demas claves de las
  vistas de la Fase 4: el stage declara exactamente esas dos.

Los hitos siguientes anaden su propia vista (conformal, fusion completa, latencia).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ml.training import pinn_params

DEFAULT_PARAMS_PATH = Path("params.yaml")
_SECTION = "bnn"

MLFLOW_URI_SCHEME = "sqlite:///"
"""Unico backend admitido (D4-14), el mismo store que la PINN."""


def _read_section(params_path: str | Path) -> dict[str, Any]:
    """Return the bnn: mapping of a params file.

    Raises:
        FileNotFoundError: If params_path does not exist.
        KeyError: If the bnn: section is missing.
        TypeError: If the section is not a mapping.
    """
    path = Path(params_path)
    if not path.exists():
        raise FileNotFoundError(f"Params file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        document = yaml.safe_load(fh) or {}
    if _SECTION not in document:
        raise KeyError(f"params.yaml: missing required section '{_SECTION}:'.")
    section = document[_SECTION]
    if not isinstance(section, dict):
        raise TypeError(f"params.yaml: '{_SECTION}:' must be a mapping.")
    return section


def _require(section: dict[str, Any], key: str) -> Any:
    """Return section[key], raising a descriptive error when absent.

    Args:
        section: The parsed bnn: mapping.
        key: Key that must be present.

    Returns:
        The raw value associated with key.

    Raises:
        KeyError: If key is missing from the section.
    """
    if key not in section:
        raise KeyError(f"params.yaml: missing required key '{_SECTION}.{key}'.")
    return section[key]


def _path(section: dict[str, Any], key: str) -> Path:
    """Return a non-empty relative or absolute path."""
    raw = _require(section, key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"params.yaml: '{_SECTION}.{key}' must be a non-empty path, got {raw!r}.")
    return Path(raw)


def _text(section: dict[str, Any], key: str) -> str:
    """Return a non-empty string."""
    raw = _require(section, key)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            f"params.yaml: '{_SECTION}.{key}' must be a non-empty string, got {raw!r}."
        )
    return raw


def _integer(section: dict[str, Any], key: str, *, minimum: int) -> int:
    """Return an integer >= minimum (a float with integral value is accepted; bool is not)."""
    raw = _require(section, key)
    message = f"params.yaml: '{_SECTION}.{key}' must be an integer >= {minimum}, got {raw!r}."
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(message)
    if not math.isfinite(raw) or raw < minimum or raw != int(raw):
        raise ValueError(message)
    return int(raw)


def _number(section: dict[str, Any], key: str) -> float:
    """Return a finite real number (bool rejected)."""
    raw = _require(section, key)
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"params.yaml: '{_SECTION}.{key}' must be a number, got {raw!r}.")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"params.yaml: '{_SECTION}.{key}' must be finite, got {raw!r}.")
    return value


def _positive(section: dict[str, Any], key: str) -> float:
    """Return a finite number > 0."""
    value = _number(section, key)
    if value <= 0.0:
        raise ValueError(f"params.yaml: '{_SECTION}.{key}' must be > 0, got {value}.")
    return value


def _non_negative(section: dict[str, Any], key: str) -> float:
    """Return a finite number >= 0."""
    value = _number(section, key)
    if value < 0.0:
        raise ValueError(f"params.yaml: '{_SECTION}.{key}' must be >= 0, got {value}.")
    return value


def _open_unit(section: dict[str, Any], key: str) -> float:
    """Return a number in the open interval (0, 1)."""
    value = _number(section, key)
    if not 0.0 < value < 1.0:
        raise ValueError(f"params.yaml: '{_SECTION}.{key}' must be in (0, 1), got {value}.")
    return value


def _check_not_nested(paths: dict[str, Path]) -> None:
    """Raise if one out path lies inside another (DVC outs cannot nest)."""
    for name, path in paths.items():
        for other_name, other in paths.items():
            if name != other_name and path.is_relative_to(other):
                raise ValueError(
                    f"params.yaml: '{_SECTION}.{name}' ({path.as_posix()}) lies inside "
                    f"'{_SECTION}.{other_name}' ({other.as_posix()}). Son outs distintos de DVC "
                    "y no pueden anidarse."
                )


# ----------------------------------------------------------------------
# Stage train_bnn (F5-M1)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BnnTrainParams:
    """Configuracion resuelta del stage train_bnn (seccion bnn:).

    Attributes:
        seed: Semilla de los Generators (inicializacion, barajado, ruido de las
            capas durante el entrenamiento y banco fijo de Monte Carlo, D5-10).
        num_threads: Hilos intra-op de torch.
        hidden: Anchura de las capas ocultas bayesianas.
        n_hidden: Capas ocultas.
        prior_sigma: Desviacion del prior gaussiano N(0, prior_sigma^2) de cada peso.
        posterior_rho_init: Valor inicial de rho en la posterior de campo medio
            (sigma = softplus(rho)); cualquier real finito.
        sigma_floor: Suelo de la sigma aleatoria de la salida heteroscedastica, en
            unidades del z-score (> 0).
        kl_weight: Peso del KL en el ELBO, que ademas se divide por el numero de
            pares de train (>= 0; 0 deja solo la verosimilitud).
        kl_warmup_epochs: Epocas de la rampa lineal 0 -> kl_weight (0 = sin rampa).
        learning_rate: Tasa de Adam.
        batch_size: Pares por lote.
        max_epochs: Tope de epocas.
        early_stopping_patience: Epocas sin mejora del ELBO de val, contadas tras el
            calentamiento, antes de parar.
        mc_samples: Muestras K del banco fijo de ruido (D5-10), en un solo lote.
        alpha: Nivel del split conformal (D5-3): intervalos de cobertura 1 - alpha.
        model_dir: Out de DVC con el checkpoint y la ficha de la BNN.
        train_metrics_path: JSON de metricas del stage.
        mlflow_tracking_uri: URI sqlite del store (fuera del hash de DVC).
        mlflow_experiment: Nombre del experimento de MLflow.
    """

    seed: int
    num_threads: int
    hidden: int
    n_hidden: int
    prior_sigma: float
    posterior_rho_init: float
    sigma_floor: float
    kl_weight: float
    kl_warmup_epochs: int
    learning_rate: float
    batch_size: int
    max_epochs: int
    early_stopping_patience: int
    mc_samples: int
    alpha: float
    model_dir: Path
    train_metrics_path: Path
    mlflow_tracking_uri: str
    mlflow_experiment: str


def load_bnn_train_params(params_path: str | Path = DEFAULT_PARAMS_PATH) -> BnnTrainParams:
    """Load and validate the keys of the bnn: section that the train_bnn stage reads.

    Args:
        params_path: Path to the params file. Defaults to params.yaml at the
            repository root.

    Returns:
        A fully resolved BnnTrainParams.

    Raises:
        FileNotFoundError: If params_path does not exist.
        KeyError: If the bnn: section or a required key is missing.
        TypeError: If the section is not a mapping.
        ValueError: If a value is out of range, the two outs nest or the MLflow
            URI is not a sqlite URI.
    """
    section = _read_section(params_path)
    model_dir = _path(section, "model_dir")
    train_metrics_path = _path(section, "train_metrics_path")
    _check_not_nested({"model_dir": model_dir, "train_metrics_path": train_metrics_path})
    uri = _text(section, "mlflow_tracking_uri")
    if not uri.startswith(MLFLOW_URI_SCHEME) or len(uri) == len(MLFLOW_URI_SCHEME):
        raise ValueError(
            f"params.yaml: '{_SECTION}.mlflow_tracking_uri' must be a {MLFLOW_URI_SCHEME}<path> "
            f"URI (D4-14), got {uri!r}."
        )
    return BnnTrainParams(
        seed=_integer(section, "seed", minimum=0),
        num_threads=_integer(section, "num_threads", minimum=1),
        hidden=_integer(section, "hidden", minimum=1),
        n_hidden=_integer(section, "n_hidden", minimum=1),
        prior_sigma=_positive(section, "prior_sigma"),
        posterior_rho_init=_number(section, "posterior_rho_init"),
        sigma_floor=_positive(section, "sigma_floor"),
        kl_weight=_non_negative(section, "kl_weight"),
        kl_warmup_epochs=_integer(section, "kl_warmup_epochs", minimum=0),
        learning_rate=_positive(section, "learning_rate"),
        batch_size=_integer(section, "batch_size", minimum=1),
        max_epochs=_integer(section, "max_epochs", minimum=1),
        early_stopping_patience=_integer(section, "early_stopping_patience", minimum=1),
        mc_samples=_integer(section, "mc_samples", minimum=2),
        alpha=_open_unit(section, "alpha"),
        model_dir=model_dir,
        train_metrics_path=train_metrics_path,
        mlflow_tracking_uri=uri,
        mlflow_experiment=_text(section, "mlflow_experiment"),
    )


# ----------------------------------------------------------------------
# Stage train_bnn (F5-M2): claves de pinn: que lee
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BnnPinnInputs:
    """Claves de la seccion pinn: que lee el stage train_bnn (D5-2).

    Attributes:
        data_dir: Particiones de `prepare_sim` (`pinn.data_dir`).
        model_dir: Checkpoint de la PINN del que sale el z-score (`pinn.model_dir`).
    """

    data_dir: Path
    model_dir: Path


def load_bnn_pinn_inputs(params_path: str | Path = DEFAULT_PARAMS_PATH) -> BnnPinnInputs:
    """Load and validate pinn.data_dir and pinn.model_dir, and nothing else of pinn:.

    Args:
        params_path: Path to the params file.

    Returns:
        The BnnPinnInputs.

    Raises:
        FileNotFoundError: If params_path does not exist.
        KeyError: If the pinn: section or one of the two keys is missing.
        TypeError: If the section is not a mapping.
        ValueError: If a path is empty or one lies inside the other.
    """
    section = pinn_params._read_section(params_path)
    data_dir = pinn_params._path(section, "data_dir")
    model_dir = pinn_params._path(section, "model_dir")
    pinn_params._check_not_nested({"data_dir": data_dir, "model_dir": model_dir})
    return BnnPinnInputs(data_dir=data_dir, model_dir=model_dir)


def check_outs_apart(train: BnnTrainParams, inputs: BnnPinnInputs) -> None:
    """Raise if an out of train_bnn nests with what it reads (DVC outs cannot nest).

    Args:
        train: Seccion bnn: del stage.
        inputs: Claves de pinn: que lee.

    Raises:
        ValueError: If bnn.model_dir or bnn.train_metrics_path lies inside (or
            contains) pinn.data_dir or pinn.model_dir.
    """
    outs = {"bnn.model_dir": train.model_dir, "bnn.train_metrics_path": train.train_metrics_path}
    reads = {"pinn.data_dir": inputs.data_dir, "pinn.model_dir": inputs.model_dir}
    for out_name, out in outs.items():
        for read_name, read in reads.items():
            if out.is_relative_to(read) or read.is_relative_to(out):
                raise ValueError(
                    f"params.yaml: '{out_name}' ({out.as_posix()}) and '{read_name}' "
                    f"({read.as_posix()}) nest. Son rutas distintas de DVC y no pueden anidarse."
                )


# ----------------------------------------------------------------------
# Stage evaluate_bnn: calibration_check (F5-M4)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BnnCalibrationParams:
    """Claves de la seccion bnn: que lee calibration_check (stage evaluate_bnn, F5-M4).

    Attributes:
        num_threads: Hilos intra-op de torch para la predictiva.
        alpha: Nivel del split conformal (D5-3).
        model_dir: Checkpoint de la BNN (out de train_bnn).
        calibration_metrics_path: JSON de los criterios 1 a 3 (D5-4 a D5-6).
    """

    num_threads: int
    alpha: float
    model_dir: Path
    calibration_metrics_path: Path


def load_bnn_calibration_params(
    params_path: str | Path = DEFAULT_PARAMS_PATH,
) -> BnnCalibrationParams:
    """Load and validate the keys of the bnn: section that calibration_check reads.

    Args:
        params_path: Path to the params file.

    Returns:
        A fully resolved BnnCalibrationParams.

    Raises:
        FileNotFoundError: If params_path does not exist.
        KeyError: If the bnn: section or a required key is missing.
        TypeError: If the section is not a mapping.
        ValueError: If a value is out of range or the metrics file would live
            inside the model directory.
    """
    section = _read_section(params_path)
    model_dir = _path(section, "model_dir")
    metrics_path = _path(section, "calibration_metrics_path")
    _check_not_nested({"model_dir": model_dir, "calibration_metrics_path": metrics_path})
    return BnnCalibrationParams(
        num_threads=_integer(section, "num_threads", minimum=1),
        alpha=_open_unit(section, "alpha"),
        model_dir=model_dir,
        calibration_metrics_path=metrics_path,
    )


def check_calibration_apart(params: BnnCalibrationParams, inputs: BnnPinnInputs) -> None:
    """Raise if the calibration metrics nest with what evaluate_bnn reads.

    Args:
        params: Seccion bnn: de calibration_check.
        inputs: Claves de pinn: que lee.

    Raises:
        ValueError: If bnn.calibration_metrics_path lies inside (or contains)
            pinn.data_dir or pinn.model_dir.
    """
    out = params.calibration_metrics_path
    reads = {"pinn.data_dir": inputs.data_dir, "pinn.model_dir": inputs.model_dir}
    for read_name, read in reads.items():
        if out.is_relative_to(read) or read.is_relative_to(out):
            raise ValueError(
                f"params.yaml: 'bnn.calibration_metrics_path' ({out.as_posix()}) and "
                f"'{read_name}' ({read.as_posix()}) nest. Son rutas distintas de DVC y no "
                "pueden anidarse."
            )
