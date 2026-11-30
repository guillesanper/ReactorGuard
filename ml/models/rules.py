"""Rule Engine de la PINN (F4-M6, T7.3; D4-13).

Adaptador sobre `data.simulation.physics_constraints`: no reimplementa las 7 reglas,
las aplica run a run (`physics_check.evaluate_by_run`) a una matriz de valores en
unidades de ingenieria, en dos modos:

- `voted` (defecto de D4-13): las reglas de relacion leen la MEDIANA de los canales
  de cada rol, como en Fase 3; un canal averiado queda enmascarado por sus
  redundantes.
- `per_channel`: ademas de la evaluacion votada, se repite la evaluacion con cada
  sensor de un rol redundante como UNICO canal de sus roles (`isolated_roles`, el
  mismo aislamiento que la matriz de la seccion 13.3 de Docs/physics_constraints.md);
  una regla se viola si se viola en alguna de las evaluaciones y es evaluable si lo
  es en alguna.

A las 7 reglas se anade una octava, `frozen_signal` (decision del usuario en F4-M6):
un sensor cuyo valor medido en t es EXACTAMENTE el de t-1 en el mismo run. Ningun
sensor del catalogo tiene ruido nulo, asi que en operacion normal dos lecturas
consecutivas no coinciden (0 de los normales de val y test, en los 27 sensores) y un
sensor bloqueado repite su valor (todos los instantes bloqueados de val y test). Es
un rasgo de la simulacion: un sensor real cuantizado puede repetir valor sin estar
bloqueado. No es evaluable en el primer instante de cada run y no depende del modo.

Las reglas se aplican sobre la MEDICION (M4-1): la prediccion de la PINN nunca
reproduce un estado de fallo.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from data.simulation.physics_constraints import (
    REQUIRED_ROLES,
    RULE_NAMES,
    ConstraintLimits,
    RuleEvaluation,
)
from data.simulation.water_properties import WaterTable
from ml.validation.physics_check import evaluate_by_run, first_of_run

VOTED = "voted"
"""Reglas sobre la mediana de los canales de cada rol."""

PER_CHANNEL = "per_channel"
"""Reglas votadas y, ademas, con cada canal redundante aislado."""

RULE_MODES: tuple[str, ...] = (VOTED, PER_CHANNEL)
"""Modos del Rule Engine (D4-13)."""

FROZEN_RULE = "frozen_signal"
"""Regla 8: algun sensor repite exactamente su valor del instante anterior."""

ENGINE_RULE_NAMES: tuple[str, ...] = (*RULE_NAMES, FROZEN_RULE)
"""Las 7 reglas de physics_constraints y la de senal congelada, en este orden."""


def isolated_roles(roles: Mapping[str, Sequence[str]], tag: str) -> dict[str, tuple[str, ...]]:
    """Return the roles with one sensor as the ONLY channel of the roles it plays.

    Args:
        roles: Rol -> tags del catalogo.
        tag: Sensor aislado.

    Returns:
        The roles; those that do not contain `tag` are unchanged.
    """
    return {name: ((tag,) if tag in members else tuple(members)) for name, members in roles.items()}


def redundant_tags(roles: Mapping[str, Sequence[str]]) -> tuple[str, ...]:
    """Return the sensors of the rule roles that have more than one channel.

    Args:
        roles: Rol -> tags del catalogo.

    Returns:
        The tags, in the order of REQUIRED_ROLES and of each role, without repeats.

    Raises:
        KeyError: If a role of REQUIRED_ROLES is missing.
    """
    out: list[str] = []
    for role in REQUIRED_ROLES:
        if role not in roles:
            raise KeyError(f"rules: role '{role}' is missing.")
        members = tuple(roles[role])
        if len(members) > 1:
            out.extend(tag for tag in members if tag not in out)
    return tuple(out)


def frozen_signal(
    frame: pd.DataFrame, values: NDArray[np.float64]
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return where some sensor repeats exactly its previous value in the run.

    Args:
        frame: Frame de la particion (instantes de cada run consecutivos y en orden).
        values: Matriz (len(frame), n_sensors) de valores medidos.

    Returns:
        (violated, evaluable), each of shape (len(frame),). Evaluable where the
        instant has t-1 in its run and at least one sensor is finite at t and t-1.
    """
    first = first_of_run(frame)
    violated = np.zeros(len(frame), dtype=np.bool_)
    evaluable = np.zeros(len(frame), dtype=np.bool_)
    if len(frame) < 2:
        return violated, evaluable
    current, previous = values[1:], values[:-1]
    finite = np.isfinite(current) & np.isfinite(previous)
    violated[1:] = (finite & (current == previous)).any(axis=1)
    evaluable[1:] = finite.any(axis=1)
    violated &= ~first
    evaluable &= ~first
    return violated, evaluable


def _relation_rules(
    frame: pd.DataFrame,
    values: NDArray[np.float64],
    tags: Sequence[str],
    roles: Mapping[str, Sequence[str]],
    table: WaterTable,
    limits: ConstraintLimits,
    mode: str,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return the (violations, evaluable) matrices of the 7 rules in a mode."""
    everything = np.ones(len(frame), dtype=np.bool_)
    variants: list[Mapping[str, Sequence[str]]] = [roles]
    if mode == PER_CHANNEL:
        variants.extend(isolated_roles(roles, tag) for tag in redundant_tags(roles))
    violations = np.zeros((len(frame), len(RULE_NAMES)), dtype=np.bool_)
    evaluable = np.zeros_like(violations)
    for variant in variants:
        result = evaluate_by_run(frame, values, everything, tags, variant, table, limits)
        is_evaluable = result.evaluable.to_numpy(dtype=np.bool_)
        violations |= result.violations.to_numpy(dtype=np.bool_) & is_evaluable
        evaluable |= is_evaluable
    return violations, evaluable


def evaluate_engine(
    frame: pd.DataFrame,
    values: NDArray[np.float64],
    tags: Sequence[str],
    roles: Mapping[str, Sequence[str]],
    table: WaterTable,
    limits: ConstraintLimits,
    mode: str = VOTED,
) -> RuleEvaluation:
    """Apply the 8 rules of the engine to every instant of a partition.

    Las 7 reglas de physics_constraints se evaluan run a run sobre el run entero
    (sus derivadas usan el valor medido de t-1); la de senal congelada compara cada
    instante con el anterior del mismo run.

    Args:
        frame: Frame de la particion (identidad de cada fila).
        values: Matriz (len(frame), n_sensors) en unidades de ingenieria.
        tags: Orden de las columnas de values.
        roles: Rol -> tags.
        table: Tabla del agua.
        limits: Umbrales de las reglas.
        mode: `voted` o `per_channel`.

    Returns:
        A RuleEvaluation indexed by row position, one column per ENGINE_RULE_NAMES;
        a violation is only reported where the rule is evaluable.

    Raises:
        ValueError: If mode is unknown.
    """
    if mode not in RULE_MODES:
        raise ValueError(f"rules: mode must be one of {list(RULE_MODES)}, got {mode!r}.")
    violations, evaluable = _relation_rules(frame, values, tags, roles, table, limits, mode)
    frozen, frozen_evaluable = frozen_signal(frame, values)
    index = pd.RangeIndex(len(frame))
    columns = list(ENGINE_RULE_NAMES)
    return RuleEvaluation(
        violations=pd.DataFrame(
            np.column_stack([violations, frozen]), index=index, columns=columns
        ),
        evaluable=pd.DataFrame(
            np.column_stack([evaluable, frozen_evaluable]), index=index, columns=columns
        ),
    )


def any_violation(evaluation: RuleEvaluation) -> NDArray[np.bool_]:
    """Return where at least one evaluable rule is violated.

    Args:
        evaluation: Resultado de `evaluate_engine`.

    Returns:
        Bool array, one entry per row.
    """
    violated = evaluation.violations.to_numpy(dtype=np.bool_)
    evaluable = evaluation.evaluable.to_numpy(dtype=np.bool_)
    flags: NDArray[np.bool_] = (violated & evaluable).any(axis=1)
    return flags
