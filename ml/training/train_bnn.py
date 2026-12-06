"""Stage train_bnn: entrenamiento de la BNN de la Fase 5 (F5-M2, T8.1).

Lee las particiones de `prepare_sim` (`pinn.data_dir`) y el checkpoint de la PINN
(`pinn.model_dir`), del que toma el orden de sensores y el z-score de train (D5-2):
la BNN ve exactamente las mismas entradas que la PINN. Entrena la red bayesiana de
`ml.models.bnn` (D5-1) sobre los pares sin etiqueta (D4-6), sin perdida fisica, y
escribe en `bnn.model_dir` el checkpoint (`model.pt`) y la ficha
(`model_card.json`), mas las metricas en `bnn.train_metrics_path`. Cada epoca se
registra en MLflow (experimento `bnn.mlflow_experiment`, D4-14).

Perdida por lote: el opuesto del ELBO por par (`ml.models.bnn.elbo_terms`), con una
muestra de ruido nueva por fila (reparametrizacion local) y el peso del KL subiendo
linealmente de 0 a `kl_weight` en `kl_warmup_epochs` epocas.

La cifra que vigilan la parada temprana y la eleccion de la mejor epoca es el
opuesto del ELBO de val con el peso del KL OBJETIVO (`val_loss`), con la NLL
esperada sobre el banco fijo de K muestras (D5-10): asi es comparable entre epocas
y no depende de un ruido nuevo. La paciencia solo cuenta epocas a partir del final
del calentamiento. Al terminar se restauran los pesos de la mejor epoca.

Aleatoriedad (convencion 3): inicializacion, barajado, ruido del entrenamiento y
banco de Monte Carlo salen de cuatro Generators derivados de `bnn.seed`; los
algoritmos deterministas y los hilos se fijan durante el entrenamiento y se
restauran al salir (`deterministic_torch` de la PINN).

Linea base (decision del usuario en F5-M2): la gaussiana del residuo de la PINN,
N(prediccion de la PINN, s^2) con s por sensor = raiz del residuo cuadratico medio
de la PINN en los pares de TRAIN, evaluada en val. Se compara con la NLL de la
predictiva de la BNN resumida por sus momentos.

Salidas sin reloj ni rutas absolutas (convencion 4): tiempos, host y versiones van
solo a MLflow.
"""

from __future__ import annotations

import json
import logging
import math
import platform
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import torch

from data.simulation.dataset_builder import file_sha256
from data.simulation.plant_params import load_plant_params
from data.simulation.sensor_catalog import load_sensor_catalog
from data.simulation.simulation_params import load_simulation_params
from ml.models.bnn import (
    BayesianMLP,
    check_bank,
    elbo_terms,
    gaussian_nll,
    make_noise_bank,
)
from ml.models.physics_loss import PhysicsConstants
from ml.models.physics_state import build_state_index
from ml.training.bnn_params import (
    DEFAULT_PARAMS_PATH,
    BnnPinnInputs,
    BnnTrainParams,
    check_outs_apart,
    load_bnn_pinn_inputs,
    load_bnn_train_params,
)
from ml.training.checkpoint import MODEL_FILE as PINN_MODEL_FILE
from ml.training.checkpoint import LoadedModel, load_checkpoint, write_json
from ml.training.pinn_data import CONTEXT_NAMES, NormalizationStats, PairSet, build_pairs
from ml.training.pinn_data import partition_columns as pair_columns
from ml.training.sim_dataset import ASSIGNMENT_NAME
from ml.training.train import (
    MLFLOW_ARTIFACTS_DIR,
    curriculum_factor,
    derived_seeds,
    deterministic_torch,
    mlflow_store_dir,
)

_LOG = logging.getLogger(__name__)

CONTRACT_VERSION = 1
"""Version del contenido del model.pt de la BNN; se sube si cambia cualquier clave."""

METRICS_VERSION = 1
"""Version del JSON de metricas del stage."""

MODEL_FILE = "model.pt"
"""Checkpoint dentro de `bnn.model_dir`."""

CARD_FILE = "model_card.json"
"""Ficha del modelo dentro de `bnn.model_dir`."""

FIT_SPLITS: tuple[str, ...] = ("train", "val")
"""Particiones que lee el entrenamiento; test queda para los hitos siguientes."""

EVAL_CHUNK = 1024
"""Filas por trozo al evaluar con el banco (K x filas x hidden en memoria)."""

N_SEEDS = 4
"""Generators derivados de bnn.seed: inicializacion, barajado, ruido, banco."""

_KEYS: frozenset[str] = frozenset(
    {
        "contract_version",
        "model_kwargs",
        "state_dict",
        "noise_bank",
        "sensor_tags",
        "context_names",
        "sensor_mean",
        "sensor_std",
        "context_mean",
        "context_std",
        "pinn_model_sha256",
    }
)


# ----------------------------------------------------------------------
# Datos
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BnnData:
    """Todo lo que el loop necesita, ya resuelto.

    Attributes:
        train: Pares de train (z-score de la PINN).
        val: Pares de validacion.
        stats: z-score y orden de sensores del checkpoint de la PINN.
        pinn: PINN cargada (linea base).
        digests: sha256 de los ficheros leidos (por nombre; el de la PINN como
            `pinn/model.pt`).
    """

    train: PairSet
    val: PairSet
    stats: NormalizationStats
    pinn: LoadedModel
    digests: Mapping[str, str]

    @property
    def pinn_sha256(self) -> str:
        """Return the sha256 of the PINN checkpoint the z-score comes from."""
        return self.digests[f"pinn/{PINN_MODEL_FILE}"]


def _read_tags(data_dir: Path) -> tuple[str, ...]:
    """Return the sensor order written by prepare_sim."""
    path = data_dir / ASSIGNMENT_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path.as_posix()} not found: run the prepare_sim stage.")
    document = json.loads(path.read_text(encoding="utf-8"))
    return tuple(str(tag) for tag in document["tags"])


def load_bnn_data(params_path: str | Path, inputs: BnnPinnInputs) -> BnnData:
    """Read train and val and build the pairs with the PINN z-score (D5-2).

    Args:
        params_path: Fichero de parametros (secciones pinn: y simulation:).
        inputs: pinn.data_dir y pinn.model_dir.

    Returns:
        The BnnData.

    Raises:
        FileNotFoundError: If a partition, the assignment, a table or the PINN
            checkpoint is missing.
        ValueError: If the sensor orders of data, catalog and checkpoint differ or
            a partition has no trainable pair.
    """
    simulation = load_simulation_params(params_path)
    catalog = load_sensor_catalog(simulation.sensors_path)
    pinn_path = inputs.model_dir / PINN_MODEL_FILE
    pinn = load_checkpoint(pinn_path)
    tags = _read_tags(inputs.data_dir)
    if tags != tuple(catalog.tags) or tags != pinn.stats.tags:
        raise ValueError(
            "train_bnn: the sensor order of prepare_sim, the catalog and the PINN checkpoint "
            "must match."
        )
    digests = {
        ASSIGNMENT_NAME: file_sha256(inputs.data_dir / ASSIGNMENT_NAME),
        f"pinn/{PINN_MODEL_FILE}": file_sha256(pinn_path),
    }
    roles = catalog.roles
    index = build_state_index(tags, roles)
    constants = PhysicsConstants.from_plant(load_plant_params(simulation.plant_parameters_path))
    pairs: dict[str, PairSet] = {}
    for split in FIT_SPLITS:
        path = inputs.data_dir / f"{split}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path.as_posix()} not found: run the prepare_sim stage.")
        frame = pd.read_parquet(path, columns=pair_columns(tags))
        digests[path.name] = file_sha256(path)
        pairs[split] = build_pairs(frame, pinn.stats, roles, index, constants)
    if len(pairs["train"]) == 0 or len(pairs["val"]) == 0:
        raise ValueError(
            f"train_bnn: needs trainable pairs in train and val, got {len(pairs['train'])} and "
            f"{len(pairs['val'])}."
        )
    return BnnData(
        train=pairs["train"], val=pairs["val"], stats=pinn.stats, pinn=pinn, digests=digests
    )


# ----------------------------------------------------------------------
# Evaluacion con el banco fijo
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BankEvaluation:
    """Cifras de una particion con el banco fijo de K muestras (sin gradiente).

    Attributes:
        nll_expected: Media sobre filas y muestras de la NLL sumada sobre sensores
            (el termino de verosimilitud del ELBO).
        nll_predictive: NLL por par de la gaussiana de momentos de la predictiva.
        nll_mixture: NLL por par de la mezcla de las K gaussianas.
        mse: Error cuadratico medio de la media predictiva (z-score).
        mean_std: Media de la desviacion predictiva total (z-score).
        mean_aleatoric_std: Media de la parte aleatoria.
        mean_epistemic_std: Media de la parte epistemica.
    """

    nll_expected: float
    nll_predictive: float
    nll_mixture: float
    mse: float
    mean_std: float
    mean_aleatoric_std: float
    mean_epistemic_std: float


def evaluate_with_bank(
    model: BayesianMLP, bank: Sequence[torch.Tensor], pairs: PairSet, chunk: int = EVAL_CHUNK
) -> BankEvaluation:
    """Return the BankEvaluation of a partition (eval mode, no grad).

    Args:
        model: Red.
        bank: Banco fijo de ruido.
        pairs: Pares de la particion (al menos uno).
        chunk: Filas por trozo.

    Returns:
        The BankEvaluation.

    Raises:
        ValueError: If pairs is empty or chunk < 1.
    """
    if len(pairs) == 0 or chunk < 1:
        raise ValueError(f"evaluate_with_bank: needs pairs and chunk >= 1, got {len(pairs)}.")
    samples = check_bank(model, bank)
    sums = dict.fromkeys(("expected", "predictive", "mixture", "sq", "std", "ale", "epi"), 0.0)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(pairs), chunk):
            x = pairs.inputs[start : start + chunk]
            y = pairs.targets[start : start + chunk]
            mu_k, sigma_k = model.sample_outputs(x, bank)
            row_nll = gaussian_nll(y.unsqueeze(0), mu_k, sigma_k).sum(dim=-1).double()
            sums["expected"] += float(row_nll.mean(dim=0).sum().item())
            log_mix = torch.logsumexp(-row_nll, dim=0) - math.log(samples)
            sums["mixture"] += float((-log_mix).sum().item())
            mean = mu_k.mean(dim=0)
            ale_var = (sigma_k * sigma_k).mean(dim=0)
            epi_var = ((mu_k - mean) ** 2).mean(dim=0)
            std = torch.sqrt(ale_var + epi_var)
            sums["predictive"] += float(gaussian_nll(y, mean, std).double().sum().item())
            sums["sq"] += float(((y - mean).double() ** 2).sum().item())
            sums["std"] += float(std.double().sum().item())
            sums["ale"] += float(torch.sqrt(ale_var).double().sum().item())
            sums["epi"] += float(torch.sqrt(epi_var).double().sum().item())
    model.train(was_training)
    n = len(pairs)
    cells = n * pairs.n_sensors
    return BankEvaluation(
        nll_expected=sums["expected"] / n,
        nll_predictive=sums["predictive"] / n,
        nll_mixture=sums["mixture"] / n,
        mse=sums["sq"] / cells,
        mean_std=sums["std"] / cells,
        mean_aleatoric_std=sums["ale"] / cells,
        mean_epistemic_std=sums["epi"] / cells,
    )


@dataclass(frozen=True)
class PinnGaussianBaseline:
    """Gaussiana del residuo de la PINN: N(prediccion, s^2), s por sensor en train.

    Attributes:
        train_rms: s de cada sensor (raiz del residuo cuadratico medio en train).
        val_nll: NLL por par en val (suma sobre sensores).
        val_mse: Error cuadratico medio de la PINN en val (z-score).
    """

    train_rms: tuple[float, ...]
    val_nll: float
    val_mse: float


def pinn_gaussian_baseline(pinn: LoadedModel, train: PairSet, val: PairSet) -> PinnGaussianBaseline:
    """Return the Gaussian baseline of the PINN residual (fitted on train, scored on val).

    Args:
        pinn: PINN cargada (modo evaluacion).
        train: Pares de train (ajustan s).
        val: Pares de val.

    Returns:
        The PinnGaussianBaseline.
    """
    with torch.no_grad():
        train_residual = (train.targets - pinn.model(train.inputs)).double()
        val_prediction = pinn.model(val.inputs).double()
    rms = torch.sqrt((train_residual**2).mean(dim=0))
    target = val.targets.double()
    nll = gaussian_nll(target, val_prediction, rms.unsqueeze(0)).sum(dim=1).mean()
    mse = ((target - val_prediction) ** 2).mean()
    return PinnGaussianBaseline(
        train_rms=tuple(float(v) for v in rms), val_nll=float(nll.item()), val_mse=float(mse.item())
    )


# ----------------------------------------------------------------------
# Loop
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class BnnEpochRecord:
    """Lo que se registra de una epoca.

    Attributes:
        epoch: Epoca (desde 0).
        kl_factor: Fraccion de kl_weight usada (calentamiento).
        train_nll: NLL por par de train (media de los lotes ponderada por filas).
        train_kl: KL de la red al final de la epoca.
        train_loss: Perdida de train con el peso del KL de la epoca.
        val: Evaluacion de val con el banco fijo.
        val_loss: NLL esperada de val + kl_weight KL / N_train (la que se vigila).
        seconds: Tiempo de pared de la epoca (solo MLflow).
    """

    epoch: int
    kl_factor: float
    train_nll: float
    train_kl: float
    train_loss: float
    val: BankEvaluation
    val_loss: float
    seconds: float

    def metrics(self) -> dict[str, float]:
        """Return the flat metric names logged to MLflow for this epoch."""
        return {
            "train_nll": self.train_nll,
            "train_kl": self.train_kl,
            "train_loss": self.train_loss,
            "kl_factor": self.kl_factor,
            "val_loss": self.val_loss,
            **{f"val_{k}": v for k, v in asdict(self.val).items()},
            "epoch_seconds": self.seconds,
        }


class BnnRunLogger(Protocol):
    """Destino del registro de un entrenamiento (MLflow en produccion)."""

    def log_params(self, params: Mapping[str, str]) -> None:
        """Record the parameters of the run."""

    def log_epoch(self, record: BnnEpochRecord) -> None:
        """Record the metrics of one epoch."""

    def log_summary(self, metrics: Mapping[str, float], tags: Mapping[str, str]) -> None:
        """Record the final metrics and tags of the run."""

    def log_artifacts(self, paths: Sequence[Path]) -> None:
        """Attach files to the run."""


class NullBnnRunLogger:
    """BnnRunLogger que no registra nada (tests y uso sin MLflow)."""

    def log_params(self, params: Mapping[str, str]) -> None:
        """Ignore the parameters."""

    def log_epoch(self, record: BnnEpochRecord) -> None:
        """Ignore the epoch."""

    def log_summary(self, metrics: Mapping[str, float], tags: Mapping[str, str]) -> None:
        """Ignore the summary."""

    def log_artifacts(self, paths: Sequence[Path]) -> None:
        """Ignore the artifacts."""


@dataclass
class BnnFitResult:
    """Resultado del loop.

    Attributes:
        history: Un BnnEpochRecord por epoca ejecutada.
        best_epoch: Epoca cuyos pesos se restauraron.
        stopped_early: Si paro por paciencia antes de max_epochs.
    """

    history: list[BnnEpochRecord] = field(default_factory=list)
    best_epoch: int = -1
    stopped_early: bool = False

    @property
    def epochs_run(self) -> int:
        """Return the number of epochs executed."""
        return len(self.history)

    @property
    def best(self) -> BnnEpochRecord:
        """Return the record of the best epoch."""
        return self.history[self.best_epoch]


@dataclass(frozen=True)
class _Generators:
    """Los Generators de un entrenamiento, derivados de bnn.seed."""

    init: torch.Generator
    shuffle: torch.Generator
    noise: torch.Generator
    bank: torch.Generator


def _generators(seed: int) -> _Generators:
    """Return the four seeded Generators of a training."""
    seeds = derived_seeds(seed, N_SEEDS)
    made = [torch.Generator().manual_seed(s) for s in seeds]
    return _Generators(init=made[0], shuffle=made[1], noise=made[2], bank=made[3])


def _train_epoch(
    model: BayesianMLP,
    optimizer: torch.optim.Optimizer,
    pairs: PairSet,
    kl_scale: float,
    batch_size: int,
    generators: _Generators,
) -> tuple[float, float]:
    """Run one epoch and return (row-weighted NLL per pair, row-weighted loss)."""
    model.train()
    order = torch.randperm(len(pairs), generator=generators.shuffle)
    nll_sum = loss_sum = 0.0
    for start in range(0, len(pairs), batch_size):
        batch = order[start : start + batch_size]
        noise = model.sample_noise((len(batch),), generators.noise)
        mu, sigma = model(pairs.inputs[batch], noise)
        terms = elbo_terms(mu, sigma, pairs.targets[batch], model.kl(), len(pairs), kl_scale)
        optimizer.zero_grad(set_to_none=True)
        torch.autograd.backward(terms.loss)
        optimizer.step()
        nll_sum += float(terms.nll.item()) * len(batch)
        loss_sum += float(terms.loss.item()) * len(batch)
    return nll_sum / len(pairs), loss_sum / len(pairs)


def fit(
    model: BayesianMLP,
    bank: Sequence[torch.Tensor],
    data: BnnData,
    params: BnnTrainParams,
    generators: _Generators,
    logger: BnnRunLogger,
) -> BnnFitResult:
    """Train the network and leave in it the weights of the best epoch.

    Args:
        model: Red ya inicializada.
        bank: Banco fijo de ruido (ELBO de val).
        data: Datos resueltos.
        params: Hiperparametros.
        generators: Generators sembrados (barajado y ruido).
        logger: Destino del registro por epoca.

    Returns:
        The BnnFitResult.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
    n_train = len(data.train)
    result = BnnFitResult()
    best_value = math.inf
    best_state: dict[str, torch.Tensor] = {}
    bad_epochs = 0
    for epoch in range(params.max_epochs):
        start = time.perf_counter()
        factor = curriculum_factor(epoch, params.kl_warmup_epochs)
        kl_scale = factor * params.kl_weight
        train_nll, train_loss = _train_epoch(
            model, optimizer, data.train, kl_scale, params.batch_size, generators
        )
        with torch.no_grad():
            kl = float(model.kl().item())
        val = evaluate_with_bank(model, bank, data.val)
        val_loss = val.nll_expected + params.kl_weight * kl / n_train
        record = BnnEpochRecord(
            epoch=epoch,
            kl_factor=factor,
            train_nll=train_nll,
            train_kl=kl,
            train_loss=train_loss,
            val=val,
            val_loss=val_loss,
            seconds=time.perf_counter() - start,
        )
        result.history.append(record)
        logger.log_epoch(record)
        if val_loss < best_value:
            best_value = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            result.best_epoch = epoch
            bad_epochs = 0
        elif epoch >= params.kl_warmup_epochs:
            bad_epochs += 1
        _LOG.debug("epoch %d: val_loss %.6g (best %d)", epoch, val_loss, result.best_epoch)
        if bad_epochs >= params.early_stopping_patience:
            result.stopped_early = epoch + 1 < params.max_epochs
            break
    model.load_state_dict(best_state)
    return result


# ----------------------------------------------------------------------
# Checkpoint
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class LoadedBnn:
    """BNN cargada de un checkpoint, en modo evaluacion.

    Attributes:
        model: La red con los pesos del checkpoint.
        bank: Banco fijo de ruido (D5-10).
        stats: Orden de sensores y z-score (los de la PINN).
        pinn_sha256: sha256 del checkpoint de la PINN del que sale el z-score.
    """

    model: BayesianMLP
    bank: tuple[torch.Tensor, ...]
    stats: NormalizationStats
    pinn_sha256: str


def checkpoint_document(
    model: BayesianMLP,
    bank: Sequence[torch.Tensor],
    stats: NormalizationStats,
    pinn_sha256: str,
) -> dict[str, Any]:
    """Return the BNN checkpoint dict (tensors and primitives only).

    Raises:
        ValueError: If the model width does not match the sensors and context or the
            bank does not fit the model.
    """
    if model.n_sensors != len(stats.tags) or model.n_context != len(CONTEXT_NAMES):
        raise ValueError(
            f"bnn checkpoint: model is {model.n_sensors}+{model.n_context}, stats describe "
            f"{len(stats.tags)}+{len(CONTEXT_NAMES)}."
        )
    check_bank(model, bank)
    return {
        "contract_version": CONTRACT_VERSION,
        "model_kwargs": dict(model.model_kwargs()),
        "state_dict": {
            k: v.detach().cpu().contiguous().clone() for k, v in model.state_dict().items()
        },
        "noise_bank": [eps.detach().cpu().contiguous().clone() for eps in bank],
        "sensor_tags": list(stats.tags),
        "context_names": list(CONTEXT_NAMES),
        "sensor_mean": list(stats.sensor_mean),
        "sensor_std": list(stats.sensor_std),
        "context_mean": list(stats.context_mean),
        "context_std": list(stats.context_std),
        "pinn_model_sha256": pinn_sha256,
    }


def save_bnn_checkpoint(
    path: str | Path,
    model: BayesianMLP,
    bank: Sequence[torch.Tensor],
    stats: NormalizationStats,
    pinn_sha256: str,
) -> Path:
    """Write the BNN model.pt and return its path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_document(model, bank, stats, pinn_sha256), target)
    return target


def _floats(document: Mapping[str, Any], key: str, size: int) -> tuple[float, ...]:
    """Return a list of floats of the given size, raising ValueError otherwise."""
    raw = document[key]
    if not isinstance(raw, list) or len(raw) != size:
        raise ValueError(f"bnn checkpoint: '{key}' must be a list of {size} numbers.")
    return tuple(float(v) for v in raw)


def load_bnn_checkpoint(path: str | Path) -> LoadedBnn:
    """Load the BNN model.pt with `weights_only=True` and rebuild the network.

    Raises:
        FileNotFoundError: If path does not exist.
        ValueError: If the document does not follow this contract.
    """
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    document = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(document, dict) or set(document) != _KEYS:
        raise ValueError(f"bnn checkpoint: {source.name} does not follow the BNN contract.")
    if document["contract_version"] != CONTRACT_VERSION:
        raise ValueError(
            f"bnn checkpoint: contract version {document['contract_version']!r}, expected "
            f"{CONTRACT_VERSION}."
        )
    if tuple(document["context_names"]) != CONTEXT_NAMES:
        raise ValueError(
            f"bnn checkpoint: context {document['context_names']!r} != {CONTEXT_NAMES}."
        )
    tags = tuple(str(tag) for tag in document["sensor_tags"])
    stats = NormalizationStats(
        tags=tags,
        sensor_mean=_floats(document, "sensor_mean", len(tags)),
        sensor_std=_floats(document, "sensor_std", len(tags)),
        context_mean=_floats(document, "context_mean", len(CONTEXT_NAMES)),
        context_std=_floats(document, "context_std", len(CONTEXT_NAMES)),
    )
    model = BayesianMLP(**document["model_kwargs"])
    model.load_state_dict(document["state_dict"])
    if model.n_sensors != len(tags):
        raise ValueError(f"bnn checkpoint: model has {model.n_sensors} sensors, tags {len(tags)}.")
    bank = tuple(document["noise_bank"])
    check_bank(model, bank)
    model.eval()
    return LoadedBnn(
        model=model, bank=bank, stats=stats, pinn_sha256=str(document["pinn_model_sha256"])
    )


# ----------------------------------------------------------------------
# MLflow
# ----------------------------------------------------------------------


class MlflowBnnRunLogger:
    """BnnRunLogger sobre un MlflowClient con URI explicita (D4-14).

    Mismo store que la PINN; crea el experimento si falta, con los artefactos en
    `<store>/artifacts`. No toca el estado global de `mlflow`.

    Args:
        tracking_uri: URI sqlite del store.
        experiment: Nombre del experimento.
        run_name: Nombre del run.
    """

    def __init__(self, tracking_uri: str, experiment: str, run_name: str) -> None:
        from mlflow.tracking import MlflowClient

        store = mlflow_store_dir(tracking_uri)
        store.mkdir(parents=True, exist_ok=True)
        self._client = MlflowClient(tracking_uri=tracking_uri)
        found = self._client.get_experiment_by_name(experiment)
        if found is None:
            artifacts = (store / MLFLOW_ARTIFACTS_DIR).resolve().as_uri()
            experiment_id = self._client.create_experiment(experiment, artifact_location=artifacts)
        else:
            experiment_id = found.experiment_id
        self.run_id: str = self._client.create_run(experiment_id, run_name=run_name).info.run_id

    def log_params(self, params: Mapping[str, str]) -> None:
        """Record the parameters of the run."""
        from mlflow.entities import Param

        # mlflow.entities.Param y RunTag no anotan __init__ (no-untyped-call).
        entries = [Param(k, v) for k, v in params.items()]  # type: ignore[no-untyped-call]
        self._client.log_batch(self.run_id, params=entries)

    def log_epoch(self, record: BnnEpochRecord) -> None:
        """Record the metrics of one epoch with step = epoch."""
        from mlflow.entities import Metric

        stamp = int(time.time() * 1000)
        metrics = [
            Metric(name, value, stamp, record.epoch) for name, value in record.metrics().items()
        ]
        self._client.log_batch(self.run_id, metrics=metrics)

    def log_summary(self, metrics: Mapping[str, float], tags: Mapping[str, str]) -> None:
        """Record the final metrics and tags of the run."""
        from mlflow.entities import Metric, RunTag

        stamp = int(time.time() * 1000)
        self._client.log_batch(
            self.run_id,
            metrics=[Metric(k, v, stamp, 0) for k, v in metrics.items()],
            tags=[RunTag(k, v) for k, v in tags.items()],  # type: ignore[no-untyped-call]
        )

    def log_artifacts(self, paths: Sequence[Path]) -> None:
        """Attach files to the run."""
        for path in paths:
            self._client.log_artifact(self.run_id, str(path))

    def finish(self, status: str) -> None:
        """Close the run with a terminal status (FINISHED or FAILED)."""
        self._client.set_terminated(self.run_id, status=status)


# ----------------------------------------------------------------------
# Salidas
# ----------------------------------------------------------------------


def _round(value: float) -> float:
    """Return a float with 12 significant digits (estable entre plataformas cercanas)."""
    return float(f"{value:.12g}")


def hyperparameters(params: BnnTrainParams, inputs: BnnPinnInputs) -> dict[str, Any]:
    """Return the training parameters as primitives, without MLflow or output paths."""
    raw = asdict(params)
    for key in ("mlflow_tracking_uri", "mlflow_experiment", "model_dir", "train_metrics_path"):
        raw.pop(key)
    raw["pinn_data_dir"] = inputs.data_dir.as_posix()
    raw["pinn_model_dir"] = inputs.model_dir.as_posix()
    return raw


def _evaluation(evaluation: BankEvaluation, prefix: str) -> dict[str, float]:
    """Return a BankEvaluation as rounded floats under a prefix."""
    return {f"{prefix}{k}": _round(v) for k, v in asdict(evaluation).items()}


def metrics_document(
    result: BnnFitResult,
    data: BnnData,
    params: BnnTrainParams,
    n_parameters: int,
    baseline: PinnGaussianBaseline,
) -> dict[str, Any]:
    """Return the metrics JSON of the stage (sin reloj ni rutas).

    Args:
        result: Resultado del loop.
        data: Datos.
        params: Hiperparametros.
        n_parameters: Parametros entrenables (medias y rho).
        baseline: Gaussiana del residuo de la PINN.

    Returns:
        The document written to `bnn.train_metrics_path`.
    """
    best = result.best
    return {
        "version": METRICS_VERSION,
        "pairs": {"train": len(data.train), "val": len(data.val)},
        "n_parameters": n_parameters,
        "mc_samples": params.mc_samples,
        "epochs_run": result.epochs_run,
        "best_epoch": best.epoch,
        "stopped_early": result.stopped_early,
        "best": {
            "train_nll": _round(best.train_nll),
            "train_kl": _round(best.train_kl),
            "train_kl_per_pair": _round(params.kl_weight * best.train_kl / len(data.train)),
            "val_loss": _round(best.val_loss),
            **_evaluation(best.val, "val_"),
        },
        "baselines": {
            "pinn_gaussian_val_nll": _round(baseline.val_nll),
            "pinn_val_mse": _round(baseline.val_mse),
            "val_nll_predictive_minus_pinn": _round(best.val.nll_predictive - baseline.val_nll),
            "pinn_train_rms": {
                tag: _round(v) for tag, v in zip(data.stats.tags, baseline.train_rms, strict=True)
            },
        },
    }


def model_card(
    model: BayesianMLP,
    result: BnnFitResult,
    data: BnnData,
    params: BnnTrainParams,
    inputs: BnnPinnInputs,
    model_sha256: str,
) -> dict[str, Any]:
    """Return model_card.json (sin reloj ni rutas absolutas)."""
    best = result.best
    return {
        "contract_version": CONTRACT_VERSION,
        "model": {
            "class": "ml.models.bnn.BayesianMLP",
            "kwargs": dict(model.model_kwargs()),
            "n_parameters": sum(p.numel() for p in model.parameters()),
            "mc_samples": params.mc_samples,
            "file": MODEL_FILE,
            "sha256": model_sha256,
        },
        "inputs": {"sensor_tags": list(data.stats.tags), "context_names": list(CONTEXT_NAMES)},
        "objective": "N(mu, sigma^2) del value medido de t+1 en z-score de la PINN (D5-1, D5-2)",
        "training": hyperparameters(params, inputs),
        "data": {
            "sha256": dict(sorted(data.digests.items())),
            "pairs": {"train": len(data.train), "val": len(data.val)},
        },
        "result": {
            "epochs_run": result.epochs_run,
            "best_epoch": best.epoch,
            "stopped_early": result.stopped_early,
            "val_loss": _round(best.val_loss),
            "val_nll_predictive": _round(best.val.nll_predictive),
        },
        "framework": {"torch": torch.__version__.split("+")[0]},
    }


@dataclass(frozen=True)
class TrainedBnn:
    """Una BNN entrenada en memoria, sin nada escrito en disco.

    Attributes:
        model: Red con los pesos de la mejor epoca, en modo evaluacion.
        bank: Banco fijo de ruido.
        result: Historia y mejor epoca.
        n_parameters: Parametros entrenables.
        seconds: Tiempo de pared del loop (solo informativo).
    """

    model: BayesianMLP
    bank: tuple[torch.Tensor, ...]
    result: BnnFitResult
    n_parameters: int
    seconds: float


def train_bnn_model(
    data: BnnData, params: BnnTrainParams, inputs: BnnPinnInputs, logger: BnnRunLogger
) -> TrainedBnn:
    """Build, initialise and train the BNN on resolved data (no file is written).

    Args:
        data: Datos resueltos (`load_bnn_data`).
        params: Hiperparametros.
        inputs: Claves de pinn: leidas (solo para el registro).
        logger: Destino del registro.

    Returns:
        The TrainedBnn.
    """
    generators = _generators(params.seed)
    with deterministic_torch(params.seed, params.num_threads):
        model = BayesianMLP(
            n_sensors=data.train.n_sensors,
            n_context=len(CONTEXT_NAMES),
            hidden=params.hidden,
            n_hidden=params.n_hidden,
            prior_sigma=params.prior_sigma,
            posterior_rho_init=params.posterior_rho_init,
            sigma_floor=params.sigma_floor,
        )
        model.reset_parameters(generators.init)
        bank = make_noise_bank(model, params.mc_samples, generators.bank)
        n_parameters = sum(p.numel() for p in model.parameters())
        logger.log_params(
            {
                **{k: str(v) for k, v in hyperparameters(params, inputs).items()},
                "n_parameters": str(n_parameters),
                "n_train_pairs": str(len(data.train)),
                "n_val_pairs": str(len(data.val)),
            }
        )
        start = time.perf_counter()
        result = fit(model, bank, data, params, generators, logger)
        seconds = time.perf_counter() - start
    model.eval()
    return TrainedBnn(
        model=model, bank=bank, result=result, n_parameters=n_parameters, seconds=seconds
    )


@dataclass(frozen=True)
class BnnTrainingOutcome:
    """Lo que deja una ejecucion del stage.

    Attributes:
        trained: Red, banco e historia.
        baseline: Gaussiana del residuo de la PINN.
        model_path: model.pt escrito.
        card_path: model_card.json escrito.
        metrics_path: JSON de metricas escrito.
    """

    trained: TrainedBnn
    baseline: PinnGaussianBaseline
    model_path: Path
    card_path: Path
    metrics_path: Path


def run_bnn_training(
    params_path: str | Path,
    params: BnnTrainParams,
    inputs: BnnPinnInputs,
    logger: BnnRunLogger,
) -> BnnTrainingOutcome:
    """Train the BNN and write the checkpoint, the card and the metrics.

    Args:
        params_path: Fichero de parametros (secciones pinn: y simulation:).
        params: Seccion bnn: resuelta.
        inputs: pinn.data_dir y pinn.model_dir.
        logger: Destino del registro.

    Returns:
        The BnnTrainingOutcome.
    """
    check_outs_apart(params, inputs)
    data = load_bnn_data(params_path, inputs)
    trained = train_bnn_model(data, params, inputs, logger)
    with deterministic_torch(params.seed, params.num_threads):
        baseline = pinn_gaussian_baseline(data.pinn, data.train, data.val)
    model_path = save_bnn_checkpoint(
        params.model_dir / MODEL_FILE, trained.model, trained.bank, data.stats, data.pinn_sha256
    )
    sha = file_sha256(model_path)
    card = model_card(trained.model, trained.result, data, params, inputs, sha)
    card_path = write_json(card, params.model_dir / CARD_FILE)
    metrics = metrics_document(trained.result, data, params, trained.n_parameters, baseline)
    metrics_path = write_json(metrics, params.train_metrics_path)

    best = trained.result.best
    logger.log_summary(
        {
            **{f"best_{k}": v for k, v in best.metrics().items()},
            "best_epoch": float(best.epoch),
            "epochs_run": float(trained.result.epochs_run),
            "train_seconds": trained.seconds,
            "pinn_gaussian_val_nll": baseline.val_nll,
            "pinn_val_mse": baseline.val_mse,
        },
        {
            "model_sha256": sha,
            "pinn_model_sha256": data.pinn_sha256,
            "stopped_early": str(trained.result.stopped_early),
            "torch_version": torch.__version__,
            "host": platform.node(),
            "platform": platform.platform(),
        },
    )
    logger.log_artifacts([card_path, metrics_path])
    _LOG.info(
        "Trained %d epochs in %.1f s (best %d%s): val NLL predictive %.4f (PINN gaussian %.4f), "
        "val MSE %.5f (PINN %.5f), mean std %.4f",
        trained.result.epochs_run,
        trained.seconds,
        best.epoch,
        ", stopped early" if trained.result.stopped_early else "",
        best.val.nll_predictive,
        baseline.val_nll,
        best.val.mse,
        baseline.val_mse,
        best.val.mean_std,
    )
    return BnnTrainingOutcome(
        trained=trained,
        baseline=baseline,
        model_path=model_path,
        card_path=card_path,
        metrics_path=metrics_path,
    )


def main(params_path: str | Path = DEFAULT_PARAMS_PATH) -> BnnTrainingOutcome:
    """Run the train_bnn stage end to end, logging to MLflow.

    Args:
        params_path: Fichero de parametros.

    Returns:
        The BnnTrainingOutcome.
    """
    params = load_bnn_train_params(params_path)
    inputs = load_bnn_pinn_inputs(params_path)
    logger = MlflowBnnRunLogger(params.mlflow_tracking_uri, params.mlflow_experiment, "train_bnn")
    try:
        outcome = run_bnn_training(params_path, params, inputs, logger)
    except BaseException:
        logger.finish("FAILED")
        raise
    logger.finish("FINISHED")
    return outcome


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
