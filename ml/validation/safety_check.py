"""Seguridad de la PINN: recall CRITICAL de la fusion con reglas (F4-M6, T7.5).

Criterio 2 de la Fase 4 (D4-10, D4-11): recall por INSTANTE de los instantes
CRITICAL de test (bloqueado, excursion y vacio; severidad estatica del TDD 2.2) con
el umbral y tau calibrados SOLO en val. CUMPLIDO si la estimacion puntual es mayor
que 99,9 %; la cota inferior de Clopper-Pearson al 95 % (unilateral) y el recall por
episodio se publican y no deciden.

Senales por instante (ver `ml/models/fusion.py` y `ml/models/rules.py`):

- residuo de la PINN = medicion(t) - prediccion(t) desde x(t-1) medido
  (`physics_check.predict_next`), normalizado por la desviacion del residuo de cada
  sensor en los normales de val y agregado con el maximo; s_pinn = min(1, residuo /
  tau) con tau = percentil `safety_tau_percentile` de los normales de val; en el
  primer instante de cada run s_pinn = 0 (solo reglas);
- reglas sobre la MEDICION (M4-1): las 7 de physics_constraints y la de senal
  congelada, en el modo `safety_rule_mode` (votadas por defecto); el otro modo se
  mide y no decide.

Alerta = (w s_pinn + (1 - w) r >= umbral) o r (override). Umbral (decision del
usuario en F4-M6): el mas alto con recall CRITICAL en val >= `safety_min_val_recall`
si sus falsos positivos en los normales de val no pasan de `safety_max_val_fpr`; si
ninguno cumple ambas cosas, el mas bajo dentro del tope de falsos positivos, y la
calibracion queda marcada como no factible. Todo es por instante; la persistencia de
k instantes se informa y no decide.

Normales = instantes sin etiqueta (incluidos los de runs con fallo fuera de sus
episodios). El JSON no lleva reloj ni rutas, con claves ordenadas: es estable en bytes.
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
from numpy.typing import NDArray
from scipy.stats import beta

from data.simulation.dataset_builder import file_sha256
from data.simulation.physics_constraints import ConstraintLimits, RuleEvaluation
from data.simulation.plant_params import load_plant_params
from data.simulation.scenario import FAULT_KINDS, FAULT_SEVERITY
from data.simulation.sensor_catalog import load_sensor_catalog
from data.simulation.simulation_params import load_simulation_params
from data.simulation.water_properties import WaterTable, load_water_table
from ml.models.fusion import (
    ThresholdCalibration,
    aggregate_residual,
    alerts,
    calibrate_threshold,
    fit_residual_scale,
    fit_tau,
    fused_score,
    pinn_score,
    residuals,
)
from ml.models.rules import ENGINE_RULE_NAMES, RULE_MODES, any_violation, evaluate_engine
from ml.training.checkpoint import MODEL_FILE, LoadedModel, load_checkpoint, write_json
from ml.training.pinn_params import (
    DEFAULT_PARAMS_PATH,
    PinnSafetyParams,
    load_pinn_safety_params,
)
from ml.training.sim_dataset import (
    ASSIGNMENT_NAME,
    CRITICAL,
    EPISODE_SEPARATOR,
    value_columns,
)
from ml.validation.physics_check import (
    FRAME_COLUMNS,
    check_tags,
    first_of_run,
    predict_next,
    torch_threads,
)

_LOG = logging.getLogger(__name__)

METRICS_VERSION = 1
"""Version del JSON de metricas de safety_check."""

CALIBRATION_SPLIT = "val"
"""Particion en la que se calibran la escala del residuo, tau y el umbral."""

EVALUATION_SPLIT = "test"
"""Particion evaluada una sola vez (criterio 2)."""

RECALL_THRESHOLD = 0.999
"""Criterio 2 de la Fase 4: recall CRITICAL por instante estrictamente mayor."""

CONFIDENCE = 0.95
"""Nivel de la cota inferior unilateral de Clopper-Pearson."""

PERSISTENCE_STEPS: tuple[int, ...] = (2, 3)
"""Instantes consecutivos en alerta de la medida informativa de persistencia."""

LABEL_COLUMNS: tuple[str, ...] = ("severity", "fault_level", "episode_ids")
"""Etiquetas de prepare_sim que usa safety_check ademas de las de physics_check."""


def partition_columns(tags: Sequence[str]) -> list[str]:
    """Return the parquet columns safety_check reads for a sensor order."""
    return [*FRAME_COLUMNS, *LABEL_COLUMNS, *value_columns(tags)]


# ----------------------------------------------------------------------
# Utilidades numericas
# ----------------------------------------------------------------------


def _number(value: float) -> float | None:
    """Return value with 12 significant digits (None if not finite)."""
    if not np.isfinite(value):
        return None
    return float(f"{float(value):.12g}")


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return numerator / denominator with 12 significant digits (None if 0/0)."""
    if denominator == 0:
        return None
    return _number(numerator / denominator)


def clopper_pearson_lower(successes: int, trials: int, confidence: float = CONFIDENCE) -> float:
    """Return the one-sided Clopper-Pearson lower bound of a proportion.

    Args:
        successes: Exitos (instantes detectados).
        trials: Ensayos (instantes CRITICAL), > 0.
        confidence: Nivel de confianza en (0, 1).

    Returns:
        The lower bound (0 when there is no success).

    Raises:
        ValueError: If the counts or the confidence are out of range.
    """
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError(f"clopper_pearson: need 0 <= {successes} <= {trials} and trials > 0.")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"clopper_pearson: confidence must be in (0, 1), got {confidence}.")
    if successes == 0:
        return 0.0
    return float(beta.ppf(1.0 - confidence, successes, trials - successes + 1))


def persistent(flags: NDArray[np.bool_], frame: pd.DataFrame, steps: int) -> NDArray[np.bool_]:
    """Return where the last `steps` instants of the run (this one included) are all flagged."""
    first = first_of_run(frame)
    streak = np.zeros(len(flags), dtype=np.int64)
    run = 0
    for position, flag in enumerate(flags):
        run = 0 if first[position] else run
        run = run + 1 if flag else 0
        streak[position] = run
    out: NDArray[np.bool_] = streak >= steps
    return out


# ----------------------------------------------------------------------
# Senales por particion
# ----------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PartitionSignals:
    """Senales de una particion antes de calibrar.

    Attributes:
        frame: Frame de la particion.
        residual: Matriz (n, n_sensors) medicion - prediccion (NaN en el primer
            instante de cada run).
        rules: Modo -> evaluacion del Rule Engine sobre la medicion.
    """

    frame: pd.DataFrame
    residual: NDArray[np.float64]
    rules: Mapping[str, RuleEvaluation]

    @property
    def critical(self) -> NDArray[np.bool_]:
        """Return the CRITICAL instants (D4-10)."""
        severity = self.frame["severity"].astype("string")
        flags: NDArray[np.bool_] = severity.eq(CRITICAL).fillna(False).to_numpy(dtype=np.bool_)
        return flags

    @property
    def normal(self) -> NDArray[np.bool_]:
        """Return the unlabelled instants."""
        flags: NDArray[np.bool_] = ~self.frame["labelled"].to_numpy(dtype=np.bool_)
        return flags

    @property
    def predicted(self) -> NDArray[np.bool_]:
        """Return the instants with a PINN prediction (not first of run)."""
        flags: NDArray[np.bool_] = ~first_of_run(self.frame)
        return flags


def partition_signals(
    loaded: LoadedModel,
    frame: pd.DataFrame,
    roles: Mapping[str, Sequence[str]],
    table: WaterTable,
    limits: ConstraintLimits,
) -> PartitionSignals:
    """Predict a partition and evaluate the engine on its measurement in both modes.

    Args:
        loaded: Checkpoint cargado.
        frame: Frame ancho de la particion (`partition_columns`).
        roles: Rol -> tags.
        table: Tabla del agua.
        limits: Umbrales de las reglas.

    Returns:
        The PartitionSignals.
    """
    tags = loaded.stats.tags
    measured = frame[value_columns(tags)].to_numpy(dtype=np.float64)
    predicted = predict_next(loaded, frame, roles)
    rules = {
        mode: evaluate_engine(frame, measured, tags, roles, table, limits, mode)
        for mode in RULE_MODES
    }
    return PartitionSignals(frame=frame, residual=residuals(measured, predicted), rules=rules)


@dataclass(frozen=True)
class Calibration:
    """Lo que se fija en val y se aplica tal cual a test.

    Attributes:
        scale: Desviacion del residuo por sensor en los normales de val.
        tau: Percentil del residuo agregado de los normales de val.
        threshold: Umbral de alerta calibrado.
        weight: Peso de s_pinn en la fusion.
        rule_mode: Modo de las reglas que decide la alerta.
    """

    scale: NDArray[np.float64]
    tau: float
    threshold: ThresholdCalibration
    weight: float
    rule_mode: str


def calibrate(signals: PartitionSignals, params: PinnSafetyParams) -> Calibration:
    """Fit the residual scale, tau and the alert threshold on the calibration partition.

    Args:
        signals: Senales de val.
        params: Parametros de safety_check.

    Returns:
        The Calibration.
    """
    rows = signals.normal & signals.predicted
    scale = fit_residual_scale(signals.residual, rows)
    aggregated = aggregate_residual(signals.residual, scale)
    tau = fit_tau(aggregated, rows, params.safety_tau_percentile)
    violated = any_violation(signals.rules[params.safety_rule_mode])
    score = fused_score(pinn_score(aggregated, tau), violated, params.safety_score_weight)
    threshold = calibrate_threshold(
        score,
        violated,
        signals.critical,
        signals.normal,
        params.safety_min_val_recall,
        params.safety_max_val_fpr,
    )
    return Calibration(
        scale=scale,
        tau=tau,
        threshold=threshold,
        weight=params.safety_score_weight,
        rule_mode=params.safety_rule_mode,
    )


@dataclass(frozen=True, eq=False)
class Decision:
    """Alertas de una particion con una calibracion y un modo de reglas.

    Attributes:
        alert: Alerta por instante.
        by_residual: Instantes cuyo score supera el umbral sin contar las reglas.
        by_rules: Instantes con alguna regla violada (override).
    """

    alert: NDArray[np.bool_]
    by_residual: NDArray[np.bool_]
    by_rules: NDArray[np.bool_]


def decide(signals: PartitionSignals, calibration: Calibration, rule_mode: str) -> Decision:
    """Apply a calibration to a partition with the rules of one mode."""
    aggregated = aggregate_residual(signals.residual, calibration.scale)
    s_pinn = pinn_score(aggregated, calibration.tau)
    violated = any_violation(signals.rules[rule_mode])
    score = fused_score(s_pinn, violated, calibration.weight)
    threshold = calibration.threshold.threshold
    no_rules = np.zeros_like(violated)
    by_residual = fused_score(s_pinn, no_rules, calibration.weight) >= threshold
    return Decision(
        alert=alerts(score, violated, threshold), by_residual=by_residual, by_rules=violated
    )


# ----------------------------------------------------------------------
# Resumen
# ----------------------------------------------------------------------


def _rate_block(flags: NDArray[np.bool_], scope: NDArray[np.bool_]) -> dict[str, Any]:
    """Return n, flagged and rate of a scope."""
    n, hits = int(scope.sum()), int((flags & scope).sum())
    return {"n": n, "detected": hits, "rate": _ratio(hits, n)}


def instant_block(decision: Decision, signals: PartitionSignals) -> dict[str, Any]:
    """Return the per-instant recall on CRITICAL and the false positives on normals."""
    critical, normal = signals.critical, signals.normal
    n_critical = int(critical.sum())
    detected = int((decision.alert & critical).sum())
    n_normal = int(normal.sum())
    false_alarms = int((decision.alert & normal).sum())
    lower = clopper_pearson_lower(detected, n_critical) if n_critical else None
    return {
        "critical": {
            "n": n_critical,
            "detected": detected,
            "missed": n_critical - detected,
            "recall": _ratio(detected, n_critical),
            "recall_lower_bound": None if lower is None else _number(lower),
        },
        "normal": {
            "n": n_normal,
            "alerts": false_alarms,
            "false_positive_rate": _ratio(false_alarms, n_normal),
        },
    }


def episode_block(decision: Decision, signals: PartitionSignals) -> dict[str, Any]:
    """Return the recall over CRITICAL episodes and the detection delay in instants.

    Un episodio CRITICAL son los instantes CRITICAL cuyo `episode_ids` lo nombra;
    se detecta si alguno esta en alerta. El retardo es la posicion del primer
    instante en alerta dentro del episodio (0 = su primer instante).
    """
    critical = signals.critical
    ids = signals.frame["episode_ids"].to_numpy(dtype=object)
    members: dict[str, list[int]] = {}
    for position in np.flatnonzero(critical):
        raw = ids[position]
        if raw is None or pd.isna(raw):
            continue
        for episode in str(raw).split(EPISODE_SEPARATOR):
            members.setdefault(episode, []).append(int(position))
    delays: list[int] = []
    for positions in members.values():
        hit = np.flatnonzero(decision.alert[np.asarray(positions)])
        if hit.size:
            delays.append(int(hit[0]))
    return {
        "n": len(members),
        "detected": len(delays),
        "recall": _ratio(len(delays), len(members)),
        "delay_instants": {
            "max": max(delays) if delays else None,
            "median": _number(float(np.median(delays))) if delays else None,
        },
    }


def kind_block(decision: Decision, signals: PartitionSignals) -> dict[str, Any]:
    """Return the detection rate of every fault kind present, total and per level."""
    frame = signals.frame
    labelled = ~signals.normal
    scenarios = frame["scenario"].astype(str).to_numpy()
    levels = frame["fault_level"].astype("string").fillna("none").to_numpy(dtype=object)
    out: dict[str, Any] = {}
    for kind in FAULT_KINDS:
        scope = labelled & (scenarios == kind.value)
        if not scope.any():
            continue
        out[kind.value] = {
            "severity": FAULT_SEVERITY[kind].value,
            "all": _rate_block(decision.alert, scope),
            "by_level": {
                str(level): _rate_block(decision.alert, scope & (levels == level))
                for level in sorted(set(levels[scope]))
            },
        }
    return out


def source_block(decision: Decision, signals: PartitionSignals, mode: str) -> dict[str, Any]:
    """Return which signal detects the CRITICAL instants and raises false positives."""
    critical, normal = signals.critical, signals.normal
    residual, rules = decision.by_residual, decision.by_rules
    evaluation = signals.rules[mode]
    violated = evaluation.violations.to_numpy(dtype=np.bool_) & evaluation.evaluable.to_numpy(
        dtype=np.bool_
    )
    return {
        "critical": {
            "only_residual": int((critical & residual & ~rules).sum()),
            "only_rules": int((critical & rules & ~residual).sum()),
            "both": int((critical & rules & residual).sum()),
            "neither": int((critical & ~rules & ~residual).sum()),
            "by_rule": {
                rule: int((critical & violated[:, i]).sum())
                for i, rule in enumerate(ENGINE_RULE_NAMES)
            },
        },
        "normal": {
            "residual": int((normal & residual).sum()),
            "rules": int((normal & rules).sum()),
            "by_rule": {
                rule: int((normal & violated[:, i]).sum())
                for i, rule in enumerate(ENGINE_RULE_NAMES)
            },
        },
    }


def persistence_block(decision: Decision, signals: PartitionSignals) -> dict[str, Any]:
    """Return recall and false positives when an alert must last k instants (informative)."""
    out: dict[str, Any] = {}
    for steps in PERSISTENCE_STEPS:
        flags = persistent(decision.alert, signals.frame, steps)
        critical, normal = signals.critical, signals.normal
        out[str(steps)] = {
            "recall": _ratio(int((flags & critical).sum()), int(critical.sum())),
            "false_positive_rate": _ratio(int((flags & normal).sum()), int(normal.sum())),
        }
    return out


def partition_block(
    signals: PartitionSignals, calibration: Calibration, digests: Mapping[str, str]
) -> dict[str, Any]:
    """Return the full summary of one partition with the calibrated decision."""
    decision = decide(signals, calibration, calibration.rule_mode)
    modes: dict[str, Any] = {}
    for mode in RULE_MODES:
        other = decide(signals, calibration, mode)
        modes[mode] = {
            "rules_only": {
                "critical": _rate_block(other.by_rules, signals.critical),
                "normal": _rate_block(other.by_rules, signals.normal),
            },
            "fused": instant_block(other, signals),
        }
    return {
        "inputs": dict(sorted(digests.items())),
        "instants": {
            "total": len(signals.frame),
            "predicted": int(signals.predicted.sum()),
            "runs": int(signals.frame["run_id"].nunique()),
        },
        "recall": instant_block(decision, signals),
        "episodes": episode_block(decision, signals),
        "by_kind": kind_block(decision, signals),
        "sources": source_block(decision, signals, calibration.rule_mode),
        "persistence": persistence_block(decision, signals),
        "rule_modes": modes,
    }


def passes(recall: float | None) -> bool:
    """Return whether the per-instant CRITICAL recall meets criterion 2 (> 99,9 %)."""
    return recall is not None and recall > RECALL_THRESHOLD


def safety_document(
    calibration_signals: PartitionSignals,
    evaluation_signals: PartitionSignals,
    tags: Sequence[str],
    params: PinnSafetyParams,
    digests: Mapping[str, Mapping[str, str]],
) -> dict[str, Any]:
    """Calibrate on val, evaluate val and test once, and return the metrics JSON.

    Args:
        calibration_signals: Senales de val.
        evaluation_signals: Senales de test.
        tags: Orden de sensores.
        params: Parametros de safety_check.
        digests: Particion -> sha256 de los ficheros leidos, por nombre.

    Returns:
        The document (sin reloj ni rutas).
    """
    calibration = calibrate(calibration_signals, params)
    threshold = calibration.threshold
    test = partition_block(evaluation_signals, calibration, digests[EVALUATION_SPLIT])
    recall = test["recall"]["critical"]["recall"]
    return {
        "version": METRICS_VERSION,
        "calibration_split": CALIBRATION_SPLIT,
        "evaluation_split": EVALUATION_SPLIT,
        "rule_mode": calibration.rule_mode,
        "rules": list(ENGINE_RULE_NAMES),
        "criterion": {"recall_threshold": RECALL_THRESHOLD, "confidence": CONFIDENCE},
        "calibration": {
            "score_weight": _number(calibration.weight),
            "tau_percentile": _number(params.safety_tau_percentile),
            "tau": _number(calibration.tau),
            "residual_scale": {
                tag: _number(float(value))
                for tag, value in zip(tags, calibration.scale, strict=True)
            },
            "min_val_recall": _number(params.safety_min_val_recall),
            "max_val_fpr": _number(params.safety_max_val_fpr),
            "threshold": _number(threshold.threshold),
            "feasible": threshold.feasible,
            "val_recall": _number(threshold.recall),
            "val_false_positive_rate": _number(threshold.false_positive_rate),
            "n_candidates": threshold.n_candidates,
        },
        CALIBRATION_SPLIT: partition_block(
            calibration_signals, calibration, digests[CALIBRATION_SPLIT]
        ),
        EVALUATION_SPLIT: test,
        "recall": recall,
        "passed": passes(recall),
    }


# ----------------------------------------------------------------------
# Stage
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyCheckOutcome:
    """Lo que deja una ejecucion de safety_check.

    Attributes:
        document: Contenido del JSON escrito.
        metrics_path: JSON escrito.
        seconds: Tiempo de pared de prediccion, reglas y resumen (solo informativo).
    """

    document: Mapping[str, Any]
    metrics_path: Path
    seconds: float


def _read_partition(data_dir: Path, split: str, tags: Sequence[str]) -> pd.DataFrame:
    """Read the columns safety_check needs from one partition."""
    path = data_dir / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.as_posix()} not found: run the prepare_sim stage.")
    return pd.read_parquet(path, columns=partition_columns(tags))


def run_safety_check(params_path: str | Path, params: PinnSafetyParams) -> SafetyCheckOutcome:
    """Calibrate on val, evaluate test and write the metrics JSON.

    Args:
        params_path: Fichero de parametros (secciones pinn: y simulation:).
        params: Seccion pinn: resuelta para safety_check.

    Returns:
        The SafetyCheckOutcome.

    Raises:
        FileNotFoundError: If the checkpoint, a partition or a table is missing.
        ValueError: If the sensor orders disagree or the data are malformed.
    """
    simulation = load_simulation_params(params_path)
    catalog = load_sensor_catalog(simulation.sensors_path)
    table = load_water_table(simulation.water_table_path)
    limits = ConstraintLimits.from_plant(load_plant_params(simulation.plant_parameters_path))
    model_path = params.model_dir / MODEL_FILE
    loaded = load_checkpoint(model_path)
    check_tags(params.data_dir, loaded.stats.tags, catalog.tags)
    tags = loaded.stats.tags
    frames = {
        split: _read_partition(params.data_dir, split, tags)
        for split in (CALIBRATION_SPLIT, EVALUATION_SPLIT)
    }
    common = {
        MODEL_FILE: file_sha256(model_path),
        ASSIGNMENT_NAME: file_sha256(params.data_dir / ASSIGNMENT_NAME),
    }
    digests = {
        split: {**common, f"{split}.parquet": file_sha256(params.data_dir / f"{split}.parquet")}
        for split in frames
    }
    start = time.perf_counter()
    with torch_threads(params.num_threads):
        signals = {
            split: partition_signals(loaded, frame, catalog.roles, table, limits)
            for split, frame in frames.items()
        }
    document = safety_document(
        signals[CALIBRATION_SPLIT], signals[EVALUATION_SPLIT], tags, params, digests
    )
    seconds = time.perf_counter() - start
    metrics_path = write_json(document, params.safety_metrics_path)
    calibration = document["calibration"]
    critical = document[EVALUATION_SPLIT]["recall"]["critical"]
    normal = document[EVALUATION_SPLIT]["recall"]["normal"]
    _LOG.info(
        "Safety check in %.1f s: threshold %s (%s on %s), tau %s; %s CRITICAL recall %d / %d "
        "(%s); false positives on normals %d / %d",
        seconds,
        calibration["threshold"],
        "feasible" if calibration["feasible"] else "NOT feasible",
        CALIBRATION_SPLIT,
        calibration["tau"],
        EVALUATION_SPLIT,
        critical["detected"],
        critical["n"],
        "passed" if document["passed"] else "FAILED",
        normal["alerts"],
        normal["n"],
    )
    return SafetyCheckOutcome(document=document, metrics_path=metrics_path, seconds=seconds)


def main(params_path: str | Path = DEFAULT_PARAMS_PATH) -> SafetyCheckOutcome:
    """Run safety_check end to end.

    Args:
        params_path: Fichero de parametros.

    Returns:
        The SafetyCheckOutcome.
    """
    return run_safety_check(params_path, load_pinn_safety_params(params_path))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
