"""Unit tests for ml.validation.safety_check (stage evaluate, F4-M6).

Un modelo diminuto (16 neuronas, 6 epocas) se entrena una vez por modulo sobre las
particiones de `pinn_safety_partitions` (train normal; val y test con un bloqueado,
una excursion y un sesgo derivados de su primer run). Los resumenes se prueban
ademas sobre decisiones sinteticas para fijar los recuentos sin depender de la red.
"""

from __future__ import annotations

import dataclasses
import json
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from data.simulation.physics_constraints import RuleEvaluation
from ml.models.fusion import ThresholdCalibration
from ml.models.rules import ENGINE_RULE_NAMES, FROZEN_RULE, PER_CHANNEL, RULE_MODES, VOTED
from ml.training.pinn_params import load_pinn_safety_params, load_pinn_train_params
from ml.training.sim_dataset import value_columns
from ml.training.train import NullRunLogger, run_training
from ml.validation import safety_check
from ml.validation.safety_check import (
    CALIBRATION_SPLIT,
    EVALUATION_SPLIT,
    LABEL_COLUMNS,
    PERSISTENCE_STEPS,
    RECALL_THRESHOLD,
    Calibration,
    Decision,
    PartitionSignals,
    clopper_pearson_lower,
    decide,
    episode_block,
    instant_block,
    kind_block,
    main,
    partition_columns,
    passes,
    persistent,
    run_safety_check,
    safety_document,
    source_block,
)
from tests.support.sim_frames import (
    build_catalog,
    pinn_safety_partitions,
    write_pinn_partitions,
    write_pinn_train_params,
)

TAGS = tuple(build_catalog().tags)


@pytest.fixture(scope="module")
def partitions() -> dict[str, pd.DataFrame]:
    """Return the small partitions with fault runs (built once)."""
    return pinn_safety_partitions()


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory, partitions: dict[str, pd.DataFrame]) -> Path:
    """Write the partitions and train a tiny model once; return the params file."""
    work = tmp_path_factory.mktemp("work")
    data_dir = write_pinn_partitions(work / "sim_pinn", partitions)
    params_path = write_pinn_train_params(work, data_dir=str(data_dir))
    run_training(params_path, load_pinn_train_params(params_path), NullRunLogger())
    return params_path


@pytest.fixture(scope="module")
def outcome(trained: Path) -> safety_check.SafetyCheckOutcome:
    """Run safety_check once on the tiny model."""
    return run_safety_check(trained, load_pinn_safety_params(trained))


def _params_with(trained: Path, tmp_path: Path, **overrides: Any) -> Path:
    """Copy the module params with some pinn: keys replaced."""
    document = yaml.safe_load(trained.read_text(encoding="utf-8"))
    document["pinn"].update(overrides)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


# ----------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------


class TestColumns:
    """Columns read from each partition."""

    def test_partition_columns(self) -> None:
        """Identity, labelled, the three labels and the measured values."""
        columns = partition_columns(TAGS)
        assert columns[:5] == ["run_id", "scenario", "timestep", "timestamp", "labelled"]
        assert tuple(columns[5:8]) == LABEL_COLUMNS
        assert columns[8:] == value_columns(TAGS)


class TestClopperPearson:
    """One-sided lower bound of a binomial proportion."""

    def test_all_successes(self) -> None:
        """With k = n the bound is alpha ** (1 / n)."""
        assert clopper_pearson_lower(10, 10) == pytest.approx(0.05 ** (1 / 10))

    def test_known_value(self) -> None:
        """1810 / 1813 at 95 %: the bound is below the point estimate."""
        bound = clopper_pearson_lower(1810, 1813)
        assert 0.995 < bound < 1810 / 1813

    def test_no_success(self) -> None:
        """k = 0 gives 0."""
        assert clopper_pearson_lower(0, 5) == 0.0

    @pytest.mark.parametrize(("k", "n", "confidence"), [(1, 0, 0.95), (6, 5, 0.95), (-1, 5, 0.95)])
    def test_bad_counts(self, k: int, n: int, confidence: float) -> None:
        """0 <= k <= n and n > 0."""
        with pytest.raises(ValueError, match="clopper_pearson"):
            clopper_pearson_lower(k, n, confidence)

    @pytest.mark.parametrize("confidence", [0.0, 1.0])
    def test_bad_confidence(self, confidence: float) -> None:
        """The confidence is in (0, 1)."""
        with pytest.raises(ValueError, match="confidence"):
            clopper_pearson_lower(1, 2, confidence)


def _frame(runs: list[str], **columns: list[Any]) -> pd.DataFrame:
    """Return a minimal partition frame (consecutive instants per run)."""
    frame = pd.DataFrame({"run_id": runs})
    for name, values in columns.items():
        frame[name] = values
    return frame


class TestPersistent:
    """Alerts that last k instants, never across runs."""

    def test_streaks(self) -> None:
        """k = 2 needs this instant and the previous one of the same run."""
        frame = _frame(["a"] * 4 + ["b"] * 3)
        flags = np.array([True, True, True, False, True, True, False])
        assert persistent(flags, frame, 2).tolist() == [
            False,
            True,
            True,
            False,
            False,
            True,
            False,
        ]
        assert persistent(flags, frame, 1).tolist() == flags.tolist()

    def test_run_boundary_resets(self) -> None:
        """The last alert of a run does not carry into the next one."""
        frame = _frame(["a", "a", "b"])
        assert persistent(np.array([True, True, True]), frame, 2).tolist() == [False, True, False]


def _signals(
    severity: list[str | None],
    episodes: list[str | None],
    labelled: list[bool] | None = None,
    runs: list[str] | None = None,
) -> PartitionSignals:
    """Return signals over a synthetic frame (residual and rules not used)."""
    n = len(severity)
    frame = _frame(
        runs or ["a"] * n,
        severity=pd.array(severity, dtype="string"),
        episode_ids=pd.array(episodes, dtype="string"),
        labelled=labelled if labelled is not None else [s is not None for s in severity],
        scenario=["stuck"] * n,
        fault_level=pd.array(["high" if s else None for s in severity], dtype="string"),
    )
    columns = list(ENGINE_RULE_NAMES)
    empty = pd.DataFrame(False, index=range(n), columns=columns)
    evaluation = RuleEvaluation(violations=empty, evaluable=empty)
    return PartitionSignals(
        frame=frame,
        residual=np.zeros((n, 1)),
        rules={mode: evaluation for mode in RULE_MODES},
    )


def _decision(alert: list[bool], residual: list[bool], rules: list[bool]) -> Decision:
    return Decision(alert=np.array(alert), by_residual=np.array(residual), by_rules=np.array(rules))


class TestSummaries:
    """Counts of the summary blocks on synthetic decisions."""

    def test_instant_block(self) -> None:
        """Recall over CRITICAL, false positives over unlabelled; HIGH counts in neither."""
        signals = _signals(["CRITICAL", "CRITICAL", "HIGH", None, None], [None] * 5)
        decision = _decision([True, False, True, True, False], [False] * 5, [False] * 5)
        block = instant_block(decision, signals)
        assert block["critical"] == {
            "n": 2,
            "detected": 1,
            "missed": 1,
            "recall": 0.5,
            "recall_lower_bound": pytest.approx(clopper_pearson_lower(1, 2)),
        }
        assert block["normal"] == {"n": 2, "alerts": 1, "false_positive_rate": 0.5}

    def test_instant_block_without_critical(self) -> None:
        """No CRITICAL instant: recall and bound are None."""
        block = instant_block(_decision([False], [False], [False]), _signals([None], [None]))
        assert block["critical"]["recall"] is None
        assert block["critical"]["recall_lower_bound"] is None

    def test_episode_block(self) -> None:
        """Instants with two episodes count in both; the delay is in instants."""
        signals = _signals(
            ["CRITICAL"] * 5 + ["HIGH"],
            ["e1", "e1|e2", "e2", "e2", "e3", "e9"],
        )
        decision = _decision([False, False, False, True, False, True], [False] * 6, [False] * 6)
        block = episode_block(decision, signals)
        assert block == {
            "n": 3,
            "detected": 1,
            "recall": pytest.approx(1 / 3),
            "delay_instants": {"max": 2, "median": 2.0},
        }

    def test_episode_block_without_detection(self) -> None:
        """No detected episode: delays are None; a CRITICAL instant without id is skipped."""
        signals = _signals(["CRITICAL", "CRITICAL"], ["e1", None])
        block = episode_block(_decision([False, False], [False] * 2, [False] * 2), signals)
        assert block["n"] == 1
        assert block["delay_instants"] == {"max": None, "median": None}

    def test_source_block_partitions_the_critical(self) -> None:
        """only_residual + only_rules + both + neither = CRITICAL instants."""
        signals = _signals(["CRITICAL"] * 4 + [None], [None] * 5)
        decision = _decision(
            [True, True, True, False, True],
            [True, False, True, False, True],
            [False, True, True, False, False],
        )
        critical = source_block(decision, signals, VOTED)["critical"]
        assert (critical["only_residual"], critical["only_rules"], critical["both"]) == (1, 1, 1)
        assert critical["neither"] == 1
        assert set(critical["by_rule"]) == set(ENGINE_RULE_NAMES)
        normal = source_block(decision, signals, VOTED)["normal"]
        assert (normal["residual"], normal["rules"]) == (1, 0)

    def test_non_finite_numbers_become_none(self) -> None:
        """A NaN in the JSON would not be stable: it is written as null."""
        assert safety_check._number(float("nan")) is None
        assert safety_check._number(1 / 3) == 0.333333333333

    def test_passes(self) -> None:
        """Strictly above 99.9 %."""
        assert passes(0.9991)
        assert not passes(RECALL_THRESHOLD)
        assert not passes(None)


# ----------------------------------------------------------------------
# Stage
# ----------------------------------------------------------------------


class TestRunSafetyCheck:
    """End to end on the tiny model."""

    def test_writes_the_document(self, outcome: safety_check.SafetyCheckOutcome) -> None:
        """The JSON on disk is the returned document, without clock or paths."""
        on_disk = json.loads(outcome.metrics_path.read_text(encoding="utf-8"))
        assert on_disk == outcome.document
        text = outcome.metrics_path.read_text(encoding="utf-8")
        assert str(outcome.metrics_path.parent) not in text
        assert outcome.seconds > 0.0

    def test_top_level(self, outcome: safety_check.SafetyCheckOutcome) -> None:
        """Splits, mode, rules, criterion and the decision on test."""
        document = outcome.document
        assert document["calibration_split"] == CALIBRATION_SPLIT == "val"
        assert document["evaluation_split"] == EVALUATION_SPLIT == "test"
        assert document["rule_mode"] == VOTED
        assert document["rules"] == list(ENGINE_RULE_NAMES)
        assert document["criterion"] == {"recall_threshold": 0.999, "confidence": 0.95}
        assert document["recall"] == document["test"]["recall"]["critical"]["recall"]
        assert document["passed"] == passes(document["recall"])

    def test_calibration_block(self, outcome: safety_check.SafetyCheckOutcome) -> None:
        """tau, scale per sensor and a threshold in (0, 1]."""
        calibration = outcome.document["calibration"]
        assert calibration["tau"] > 0.0
        assert set(calibration["residual_scale"]) == set(TAGS)
        assert all(value > 0.0 for value in calibration["residual_scale"].values())
        assert 0.0 < calibration["threshold"] <= 1.0
        assert calibration["score_weight"] == 0.5
        assert isinstance(calibration["feasible"], bool)
        assert calibration["val_recall"] == outcome.document["val"]["recall"]["critical"]["recall"]

    def test_partition_counts(self, outcome: safety_check.SafetyCheckOutcome) -> None:
        """Each partition has 5 runs of 24 instants; 14 CRITICAL instants (6 + 8)."""
        for split in ("val", "test"):
            block = outcome.document[split]
            assert block["instants"] == {"total": 120, "predicted": 115, "runs": 5}
            assert block["recall"]["critical"]["n"] == 14
            assert block["episodes"]["n"] == 2
            assert set(block["inputs"]) == {"model.pt", "assignment.json", f"{split}.parquet"}

    def test_frozen_sensor_and_large_excursion_are_detected(
        self, outcome: safety_check.SafetyCheckOutcome
    ) -> None:
        """The stuck run trips the frozen rule; +8 C is far above the residual scale."""
        test = outcome.document["test"]
        assert test["by_kind"]["stuck"]["all"] == {"n": 6, "detected": 6, "rate": 1.0}
        assert test["by_kind"]["stuck"]["severity"] == "CRITICAL"
        assert test["by_kind"]["core_temp_excursion"]["all"]["rate"] == 1.0
        assert test["by_kind"]["bias"]["severity"] == "HIGH"
        assert set(test["by_kind"]["bias"]["by_level"]) == {"low"}
        assert test["sources"]["critical"]["by_rule"][FROZEN_RULE] == 6
        assert test["recall"]["critical"]["detected"] == 14
        assert test["episodes"]["detected"] == 2

    def test_sources_and_modes(self, outcome: safety_check.SafetyCheckOutcome) -> None:
        """The sources partition the CRITICAL; both modes and the persistence are measured."""
        test = outcome.document["test"]
        critical = test["sources"]["critical"]
        total = sum(critical[k] for k in ("only_residual", "only_rules", "both", "neither"))
        assert total == test["recall"]["critical"]["n"]
        assert set(test["rule_modes"]) == {VOTED, PER_CHANNEL}
        assert test["rule_modes"][VOTED]["fused"] == test["recall"]
        assert set(test["persistence"]) == {str(k) for k in PERSISTENCE_STEPS}

    def test_stable_bytes_and_threads(
        self, trained: Path, outcome: safety_check.SafetyCheckOutcome, tmp_path: Path
    ) -> None:
        """A second run with another thread count writes the same bytes."""
        first = outcome.metrics_path.read_bytes()
        path = _params_with(
            trained,
            tmp_path,
            num_threads=2,
            safety_metrics_path=str(tmp_path / "again.json"),
        )
        again = run_safety_check(path, load_pinn_safety_params(path))
        assert again.metrics_path.read_bytes() == first

    def test_calibration_ignores_test(
        self, trained: Path, outcome: safety_check.SafetyCheckOutcome
    ) -> None:
        """Perturbing test changes nothing in the calibration (fit on val only)."""
        params = load_pinn_safety_params(trained)
        loaded = safety_check.load_checkpoint(params.model_dir / safety_check.MODEL_FILE)
        catalog = build_catalog()
        table = safety_check.load_water_table(
            safety_check.load_simulation_params(trained).water_table_path
        )
        limits = safety_check.ConstraintLimits.from_plant(
            safety_check.load_plant_params(
                safety_check.load_simulation_params(trained).plant_parameters_path
            )
        )
        frames = {
            split: pd.read_parquet(
                params.data_dir / f"{split}.parquet", columns=partition_columns(TAGS)
            )
            for split in ("val", "test")
        }
        frames["test"][value_columns(TAGS)] += 50.0
        signals = {
            split: safety_check.partition_signals(loaded, frame, catalog.roles, table, limits)
            for split, frame in frames.items()
        }
        digests: dict[str, dict[str, str]] = {"val": {}, "test": {}}
        document = safety_document(signals["val"], signals["test"], TAGS, params, digests)
        assert document["calibration"] == outcome.document["calibration"]
        assert document["test"]["recall"] != outcome.document["test"]["recall"]

    def test_per_channel_mode_decides_when_chosen(self, trained: Path, tmp_path: Path) -> None:
        """safety_rule_mode = per_channel is written and used for the decision."""
        path = _params_with(
            trained,
            tmp_path,
            safety_rule_mode=PER_CHANNEL,
            safety_metrics_path=str(tmp_path / "per_channel.json"),
        )
        document = run_safety_check(path, load_pinn_safety_params(path)).document
        assert document["rule_mode"] == PER_CHANNEL
        assert document["test"]["recall"] == document["test"]["rule_modes"][PER_CHANNEL]["fused"]

    def test_missing_partition(self, trained: Path, tmp_path: Path) -> None:
        """Without val.parquet the stage asks for prepare_sim."""
        params = load_pinn_safety_params(trained)
        data_dir = tmp_path / "sim_pinn"
        data_dir.mkdir()
        for name in ("assignment.json", "test.parquet"):
            (data_dir / name).write_bytes((params.data_dir / name).read_bytes())
        path = _params_with(trained, tmp_path, data_dir=str(data_dir))
        with pytest.raises(FileNotFoundError, match="prepare_sim"):
            run_safety_check(path, load_pinn_safety_params(path))

    def test_sensor_order_must_agree(self, trained: Path, tmp_path: Path) -> None:
        """An assignment with another sensor order is rejected."""
        params = load_pinn_safety_params(trained)
        data_dir = tmp_path / "sim_pinn"
        data_dir.mkdir()
        for name in ("val.parquet", "test.parquet"):
            (data_dir / name).write_bytes((params.data_dir / name).read_bytes())
        assignment = json.loads((params.data_dir / "assignment.json").read_text("utf-8"))
        assignment["tags"] = list(reversed(assignment["tags"]))
        (data_dir / "assignment.json").write_text(json.dumps(assignment), encoding="utf-8")
        path = _params_with(trained, tmp_path, data_dir=str(data_dir))
        with pytest.raises(ValueError, match="sensor order"):
            run_safety_check(path, load_pinn_safety_params(path))


class TestDecide:
    """The calibrated decision on synthetic signals."""

    def test_rules_override_a_low_score(self) -> None:
        """A rule violation alerts even with zero residual; residual alone uses the threshold."""
        signals = _signals(["CRITICAL", "CRITICAL", None], [None] * 3)
        violations = pd.DataFrame(False, index=range(3), columns=list(ENGINE_RULE_NAMES))
        violations.loc[0, FROZEN_RULE] = True
        evaluable = pd.DataFrame(True, index=range(3), columns=list(ENGINE_RULE_NAMES))
        evaluation = RuleEvaluation(violations=violations, evaluable=evaluable)
        signals = dataclasses.replace(
            signals,
            residual=np.array([[0.0], [5.0], [0.5]]),
            rules={mode: evaluation for mode in RULE_MODES},
        )
        calibration = Calibration(
            scale=np.array([1.0]),
            tau=2.0,
            threshold=ThresholdCalibration(0.4, True, 1.0, 0.0, 3),
            weight=0.5,
            rule_mode=VOTED,
        )
        decision = decide(signals, calibration, VOTED)
        assert decision.alert.tolist() == [True, True, False]
        assert decision.by_rules.tolist() == [True, False, False]
        assert decision.by_residual.tolist() == [False, True, False]
        assert kind_block(decision, signals)["stuck"]["all"]["detected"] == 2


class TestEntryPoints:
    """main() and the script guard."""

    def test_main_reads_the_params_file(self, trained: Path, tmp_path: Path) -> None:
        """main() loads the safety view and writes the metrics."""
        path = _params_with(trained, tmp_path, safety_metrics_path=str(tmp_path / "m.json"))
        assert main(path).metrics_path == tmp_path / "m.json"

    def test_script_entry_point(
        self, trained: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Running the module as a script calls main() on ./params.yaml."""
        monkeypatch.chdir(tmp_path)
        path = _params_with(trained, tmp_path, safety_metrics_path=str(tmp_path / "s.json"))
        assert path == tmp_path / "params.yaml"
        monkeypatch.setattr("logging.basicConfig", lambda **_: None)
        runpy.run_path(safety_check.__file__, run_name="__main__")
        assert (tmp_path / "s.json").exists()
