"""Unit tests for ml.models.rules (Rule Engine de la PINN, F4-M6).

Las reglas se aplican a trazas fisicas del modelo de referencia
(`tests/support/sim_frames.py`): la medicion normal no viola ninguna regla, un
canal neutronico desviado solo se ve sin votacion y un sensor congelado dispara la
regla de senal congelada.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.simulation.physics_constraints import (
    REQUIRED_ROLES,
    RULE_NAMES,
    ConstraintLimits,
    RuleEvaluation,
)
from data.simulation.plant_params import load_plant_params
from ml.models.rules import (
    ENGINE_RULE_NAMES,
    FROZEN_RULE,
    PER_CHANNEL,
    RULE_MODES,
    VOTED,
    any_violation,
    evaluate_engine,
    frozen_signal,
    isolated_roles,
    redundant_tags,
)
from ml.training.pinn_params import SAFETY_RULE_MODES
from ml.training.sim_dataset import value_columns
from tests.support.sim_frames import CONFIGS, build_catalog, build_table, pinn_partitions

CATALOG = build_catalog()
ROLES = CATALOG.roles
TAGS = tuple(CATALOG.tags)
TABLE = build_table()
LIMITS = ConstraintLimits.from_plant(load_plant_params(CONFIGS / "plant_parameters.yaml"))


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """Return two normal runs of 24 instants (physical traces with noise)."""
    return pinn_partitions()["train"]


def _values(frame: pd.DataFrame) -> np.ndarray:
    return frame[value_columns(TAGS)].to_numpy(dtype=np.float64)


class TestNames:
    """Rule order and modes."""

    def test_engine_rules_are_the_seven_plus_frozen(self) -> None:
        """The 7 rules of physics_constraints keep their order; frozen goes last."""
        assert ENGINE_RULE_NAMES == (*RULE_NAMES, FROZEN_RULE)
        assert len(ENGINE_RULE_NAMES) == 8

    def test_modes_agree_with_the_params_loader(self) -> None:
        """The loader accepts exactly the engine modes."""
        assert RULE_MODES == (VOTED, PER_CHANNEL) == SAFETY_RULE_MODES


class TestIsolatedRoles:
    """One sensor as the only channel of its roles."""

    def test_isolates_every_role_of_the_tag(self) -> None:
        """FT-HL-1 is the only channel of flow and of flow_hot_leg."""
        roles = isolated_roles(ROLES, "FT-HL-1")
        assert roles["flow"] == ("FT-HL-1",)
        assert roles["flow_hot_leg"] == ("FT-HL-1",)
        assert roles["T_out"] == tuple(ROLES["T_out"])

    def test_tag_outside_the_roles_changes_nothing(self) -> None:
        """A sensor no rule reads leaves the roles as they are."""
        assert isolated_roles(ROLES, "ROD-POS-01") == {k: tuple(v) for k, v in ROLES.items()}


class TestRedundantTags:
    """Sensors of the rule roles with more than one channel."""

    def test_catalog_redundant_tags(self) -> None:
        """Thermocouples, flows, pressures and the three flux channels (13); P_th is single."""
        tags = redundant_tags(ROLES)
        assert len(tags) == len(set(tags)) == 13
        assert {"NI-FLUX-01", "NI-FLUX-02", "NI-FLUX-03", "TC-HL-1", "PT-PRZ-02"} <= set(tags)
        assert "PWR-TH-01" not in tags

    def test_order_follows_required_roles(self) -> None:
        """The first role of REQUIRED_ROLES gives the first tags."""
        assert redundant_tags(ROLES)[:2] == tuple(ROLES[REQUIRED_ROLES[0]])

    def test_missing_role_raises(self) -> None:
        """Every required role must be present."""
        roles = {k: v for k, v in ROLES.items() if k != "flux"}
        with pytest.raises(KeyError, match="flux"):
            redundant_tags(roles)


class TestFrozenSignal:
    """A sensor repeating exactly its previous value in the run."""

    def test_normal_noise_never_repeats(self, frame: pd.DataFrame) -> None:
        """Noisy measurements do not repeat; the first instant of each run is not evaluable."""
        violated, evaluable = frozen_signal(frame, _values(frame))
        assert not violated.any()
        first = (frame["timestep"] == 0).to_numpy()
        assert evaluable.sum() == len(frame) - first.sum()
        assert not evaluable[first].any()

    def test_repeated_value_is_flagged(self, frame: pd.DataFrame) -> None:
        """Freezing one sensor flags every repeated instant."""
        values = _values(frame)
        column = TAGS.index("ROD-POS-01")
        values[6:10, column] = values[5, column]
        violated, _ = frozen_signal(frame, values)
        assert np.flatnonzero(violated).tolist() == [6, 7, 8, 9]

    def test_does_not_cross_runs(self, frame: pd.DataFrame) -> None:
        """The first instant of a run is never compared with the previous run."""
        values = _values(frame)
        start = int(np.flatnonzero(frame["run_id"] != frame["run_id"].iloc[0])[0])
        values[start] = values[start - 1]
        violated, evaluable = frozen_signal(frame, values)
        assert not violated[start]
        assert not evaluable[start]

    def test_nan_is_not_evaluated(self, frame: pd.DataFrame) -> None:
        """NaN never equals NaN: an all-NaN instant is neither violated nor evaluable."""
        values = _values(frame)
        values[3:5] = np.nan
        violated, evaluable = frozen_signal(frame, values)
        assert not violated[3:6].any()
        assert not evaluable[3:6].any()

    def test_short_frames(self, frame: pd.DataFrame) -> None:
        """One instant (or none) has nothing to compare."""
        one = frame.iloc[:1]
        violated, evaluable = frozen_signal(one, _values(one))
        assert violated.tolist() == [False]
        assert evaluable.tolist() == [False]


class TestEvaluateEngine:
    """The 8 rules over a partition in both modes."""

    def test_normal_measurement_violates_nothing(self, frame: pd.DataFrame) -> None:
        """Voted and per channel, the noisy normal trace satisfies the 8 rules."""
        for mode in RULE_MODES:
            evaluation = evaluate_engine(frame, _values(frame), TAGS, ROLES, TABLE, LIMITS, mode)
            assert list(evaluation.violations.columns) == list(ENGINE_RULE_NAMES)
            assert evaluation.violations.index.equals(pd.RangeIndex(len(frame)))
            assert not any_violation(evaluation).any()
            assert evaluation.evaluable["energy_balance"].all()

    def test_one_flux_channel_is_hidden_by_the_vote(self, frame: pd.DataFrame) -> None:
        """A single flux channel 20 points high: the median hides it, per channel sees it."""
        values = _values(frame)
        values[:, TAGS.index("NI-FLUX-02")] += 20.0
        voted = evaluate_engine(frame, values, TAGS, ROLES, TABLE, LIMITS, VOTED)
        per_channel = evaluate_engine(frame, values, TAGS, ROLES, TABLE, LIMITS, PER_CHANNEL)
        assert not any_violation(voted).any()
        assert any_violation(per_channel).all()
        assert per_channel.violations["power_flux"].all()

    def test_shared_fault_is_seen_in_both_modes(self, frame: pd.DataFrame) -> None:
        """Every flux channel high: the median moves and both modes see it."""
        values = _values(frame)
        for tag in ROLES["flux"]:
            values[:, TAGS.index(tag)] += 20.0
        for mode in RULE_MODES:
            evaluation = evaluate_engine(frame, values, TAGS, ROLES, TABLE, LIMITS, mode)
            assert evaluation.violations["power_flux"].all()

    def test_frozen_rule_is_the_same_in_both_modes(self, frame: pd.DataFrame) -> None:
        """The frozen column does not depend on the mode."""
        values = _values(frame)
        column = TAGS.index("PT-SG-1")
        values[4:7, column] = values[3, column]
        frozen = [
            evaluate_engine(frame, values, TAGS, ROLES, TABLE, LIMITS, mode)
            .violations[FROZEN_RULE]
            .tolist()
            for mode in RULE_MODES
        ]
        assert frozen[0] == frozen[1]
        assert np.flatnonzero(frozen[0]).tolist() == [4, 5, 6]

    def test_unknown_mode_raises(self, frame: pd.DataFrame) -> None:
        """Only the two modes are accepted."""
        with pytest.raises(ValueError, match="mode"):
            evaluate_engine(frame, _values(frame), TAGS, ROLES, TABLE, LIMITS, "majority")

    def test_any_violation_needs_evaluable(self) -> None:
        """A violation where the rule is not evaluable does not count."""
        columns = list(ENGINE_RULE_NAMES)
        violations = pd.DataFrame(False, index=range(3), columns=columns)
        evaluable = pd.DataFrame(True, index=range(3), columns=columns)
        violations.loc[0, "boiling"] = True
        violations.loc[1, FROZEN_RULE] = True
        evaluable.loc[1, FROZEN_RULE] = False
        flags = any_violation(RuleEvaluation(violations=violations, evaluable=evaluable))
        assert flags.tolist() == [True, False, False]
