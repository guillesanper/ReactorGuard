"""Unit tests for ml.validation.latency_benchmark (F4-M7, T7.7; D4-15).

Un modelo diminuto se entrena una vez por modulo sobre `pinn_safety_partitions`. El
camino de un instante se compara con la fusion por lotes de safety_check en todos los
instantes de test; los tiempos se prueban con un reloj falso para fijar los
percentiles sin depender de la maquina.
"""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from data.simulation.physics_constraints import ConstraintLimits
from data.simulation.plant_params import load_plant_params
from data.simulation.simulation_params import load_simulation_params
from ml.training.checkpoint import MODEL_FILE, load_checkpoint
from ml.training.pinn_params import load_pinn_latency_params, load_pinn_train_params
from ml.training.train import NullRunLogger, run_training
from ml.validation import latency_benchmark
from ml.validation.latency_benchmark import (
    P99_THRESHOLD_MS,
    STAGES,
    InstantDetector,
    InstantResult,
    agreement_block,
    batch_reference,
    environment_block,
    instant_windows,
    load_average,
    main,
    measure,
    parse_args,
    partition_signals,
    passes,
    percentiles_ms,
    repeat_block,
    resolve_params,
    run_benchmark,
    threads_block,
)
from ml.validation.safety_check import calibrate
from tests.support.sim_frames import (
    build_catalog,
    build_table,
    pinn_safety_partitions,
    write_pinn_partitions,
    write_pinn_train_params,
)


class FakeClock:
    """Reloj en ns que avanza `step` en cada lectura."""

    def __init__(self, step: int = 1_000_000) -> None:
        self.now = 0
        self.step = step
        self.calls = 0

    def __call__(self) -> int:
        self.calls += 1
        self.now += self.step
        return self.now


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
def detector(trained: Path, partitions: dict[str, pd.DataFrame]) -> InstantDetector:
    """Return the per-instant path calibrated on val like the benchmark does."""
    params = load_pinn_latency_params(trained)
    safety = params.safety
    simulation = load_simulation_params(trained)
    limits = ConstraintLimits.from_plant(load_plant_params(simulation.plant_parameters_path))
    loaded = load_checkpoint(safety.model_dir / MODEL_FILE)
    roles = build_catalog().roles
    signals = partition_signals(
        loaded, partitions["val"], roles, build_table(), limits, safety.safety_rule_mode
    )
    return InstantDetector(loaded, calibrate(signals, safety), roles, build_table(), limits)


@pytest.fixture(scope="module")
def outcome(trained: Path) -> latency_benchmark.LatencyOutcome:
    """Run the benchmark once on the tiny model."""
    return run_benchmark(trained, load_pinn_latency_params(trained))


def _params_with(trained: Path, tmp_path: Path, **overrides: Any) -> Path:
    """Copy the module params with some pinn: keys replaced."""
    document = yaml.safe_load(trained.read_text(encoding="utf-8"))
    document["pinn"].update(overrides)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _two_runs() -> pd.DataFrame:
    """Return a frame with a run of 5 instants and one of 3."""
    return pd.DataFrame({"run_id": ["a"] * 5 + ["b"] * 3, "timestep": [0, 1, 2, 3, 4, 0, 1, 2]})


# ----------------------------------------------------------------------
# Camino de un instante
# ----------------------------------------------------------------------


class TestInstantWindows:
    """Each predicted instant gets t-2, t-1 and t inside its run."""

    def test_windows(self) -> None:
        """The first instant of each run is skipped; windows never cross runs."""
        assert instant_windows(_two_runs()) == [(0, 2), (0, 3), (1, 4), (2, 5), (5, 7), (5, 8)]

    def test_single_row_runs(self) -> None:
        """A run of one instant has nothing to predict."""
        assert instant_windows(pd.DataFrame({"run_id": ["a", "b"]})) == []


class TestStep:
    """The per-instant path reproduces the batch fusion of safety_check."""

    def test_matches_the_batch_path(
        self, detector: InstantDetector, partitions: dict[str, pd.DataFrame]
    ) -> None:
        """Same alert and score on every predicted test instant (faults included)."""
        test = partitions["test"]
        windows = instant_windows(test)
        mode = detector.calibration.rule_mode
        signals = partition_signals(
            detector.loaded, test, detector.roles, detector.table, detector.limits, mode
        )
        alert, score = batch_reference(signals, detector.calibration)
        targets = np.asarray([stop - 1 for _, stop in windows])
        results = [detector.step(test.iloc[start:stop])[0] for start, stop in windows]
        block = agreement_block(results, alert[targets], score[targets])
        assert block["mismatches"] == 0
        assert block["max_score_difference"] < 1e-6
        assert 0 < block["alerts"] < len(windows)
        assert any(result.rule_violated for result in results)

    def test_stamps(self, detector: InstantDetector, partitions: dict[str, pd.DataFrame]) -> None:
        """One clock reading per stage boundary."""
        clock = FakeClock()
        result, stamps = detector.step(partitions["test"].iloc[0:3], clock)
        assert isinstance(result, InstantResult)
        assert len(stamps) == len(STAGES) + 1 == clock.calls
        assert list(stamps) == sorted(stamps)


class TestMeasure:
    """Warm-up calls are discarded and every stage is timed."""

    def test_fake_clock(
        self, detector: InstantDetector, partitions: dict[str, pd.DataFrame]
    ) -> None:
        """With a clock that advances 1 ms per reading every stage lasts 1 ms."""
        test = partitions["test"]
        windows = instant_windows(test)[:4]
        clock = FakeClock()
        durations, results = measure(detector, test, windows, warmup=5, clock=clock)
        assert durations.shape == (4, len(STAGES))
        assert (durations == 1_000_000).all()
        assert len(results) == 4
        assert clock.calls == (5 + 4) * (len(STAGES) + 1)

    def test_no_window(
        self, detector: InstantDetector, partitions: dict[str, pd.DataFrame]
    ) -> None:
        """Nothing to measure is an error."""
        with pytest.raises(ValueError, match="no instant"):
            measure(detector, partitions["test"], [], warmup=0)


# ----------------------------------------------------------------------
# Resumen
# ----------------------------------------------------------------------


class TestSummaries:
    """Percentiles, shares, repeats and agreement."""

    def test_percentiles(self) -> None:
        """Linear percentiles in ms."""
        block = percentiles_ms(np.arange(1, 101, dtype=np.int64) * 1_000_000)
        assert block == {"p50": 50.5, "p95": 95.05, "p99": 99.01, "max": 100.0, "mean": 50.5}

    def test_repeat_block(self) -> None:
        """Shares add up to 1 and the dominant stage has the largest mean."""
        durations = np.tile(np.array([[1, 2, 1, 6]], dtype=np.int64), (10, 1)) * 1_000_000
        block = repeat_block(durations)
        assert block["total"]["p99"] == 10.0
        assert block["stages"]["rules"]["p50"] == 6.0
        assert block["share"] == {"normalize": 0.1, "forward": 0.2, "residual": 0.1, "rules": 0.6}
        assert block["dominant"] == "rules"

    def test_repeat_block_zero(self) -> None:
        """A zero total leaves the shares undefined."""
        block = repeat_block(np.zeros((3, len(STAGES)), dtype=np.int64))
        assert set(block["share"].values()) == {None}

    def test_threads_block(self) -> None:
        """The worst p99 decides and the range shows the spread."""
        fast = np.full((10, len(STAGES)), 1_000_000, dtype=np.int64)
        block = threads_block([fast, fast * 2])
        assert block["p99_ms"] == 8.0
        assert block["p99_ms_range"] == [4.0, 8.0]
        assert len(block["repeats"]) == 2

    def test_agreement(self) -> None:
        """Mismatched alerts and the largest score gap are counted."""
        results = [
            InstantResult(s_pinn=0.1, rule_violated=False, score=0.05, alert=False),
            InstantResult(s_pinn=1.0, rule_violated=True, score=1.0, alert=True),
        ]
        block = agreement_block(results, np.array([True, True]), np.array([0.05, 0.75]))
        assert block == {"n": 2, "alerts": 1, "mismatches": 1, "max_score_difference": 0.25}

    def test_passes(self) -> None:
        """Strictly below 50 ms."""
        assert P99_THRESHOLD_MS == 50.0
        assert passes(49.9)
        assert not passes(50.0)
        assert not passes(None)

    def test_environment(self) -> None:
        """Versions and hardware are reported."""
        block = environment_block()
        assert {"python", "torch", "numpy", "pandas", "system", "machine", "cpu_count"} <= set(
            block
        )

    def test_load_average(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Three values where available, None where not (Windows)."""
        monkeypatch.setattr("os.getloadavg", lambda: (0.5, 0.25, 0.125), raising=False)
        assert load_average() == [0.5, 0.25, 0.125]
        monkeypatch.delattr("os.getloadavg", raising=False)
        assert load_average() is None


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------


class TestRunBenchmark:
    """End to end on the tiny model."""

    def test_document(self, outcome: latency_benchmark.LatencyOutcome) -> None:
        """The JSON carries N, environment, threads, repeats, agreement and the verdict."""
        document = json.loads(outcome.metrics_path.read_text(encoding="utf-8"))
        assert document == json.loads(json.dumps(outcome.document))
        assert document["n_instants"] == 20
        assert (document["warmup"], document["repeats"]) == (2, 2)
        assert document["environment"] == "container"
        assert document["decides"] is False
        assert document["criterion"] == {
            "p99_threshold_ms": 50.0,
            "threads": 1,
            "environment": "local-cpu",
        }
        assert document["path"] == list(STAGES)
        assert document["agreement"]["mismatches"] == 0
        assert list(document["threads"]) == ["1"]
        assert len(document["threads"]["1"]["repeats"]) == 2
        assert document["p99_ms"] == document["threads"]["1"]["p99_ms"]
        assert document["passed"] is passes(document["p99_ms"])
        assert set(document["inputs"]) == {"model.pt", "val.parquet", "test.parquet"}

    def test_too_few_instants(self, trained: Path, tmp_path: Path) -> None:
        """N above the predicted test instants is an error."""
        path = _params_with(trained, tmp_path, latency_n_instants=10_000)
        with pytest.raises(ValueError, match="fewer than"):
            run_benchmark(path, load_pinn_latency_params(path))

    def test_missing_partition(self, trained: Path, tmp_path: Path) -> None:
        """A missing partition names the stage that writes it."""
        data_dir = tmp_path / "sim_pinn"
        data_dir.mkdir()
        source = Path(yaml.safe_load(trained.read_text(encoding="utf-8"))["pinn"]["data_dir"])
        (data_dir / "assignment.json").write_bytes((source / "assignment.json").read_bytes())
        path = _params_with(trained, tmp_path, data_dir=str(data_dir))
        with pytest.raises(FileNotFoundError, match="prepare_sim"):
            run_benchmark(path, load_pinn_latency_params(path))


class TestEntryPoints:
    """Command line overrides, main() and the script guard."""

    def test_overrides(self, trained: Path, tmp_path: Path) -> None:
        """Environment, threads and output replace the params values."""
        args = parse_args(
            [
                "--params",
                str(trained),
                "--environment",
                "local-cpu",
                "--threads",
                "1",
                "2",
                "--output",
                str(tmp_path / "x.json"),
            ]
        )
        params = resolve_params(args)
        assert params.environment == "local-cpu"
        assert params.threads == (1, 2)
        assert params.metrics_path == tmp_path / "x.json"

    def test_defaults(self, trained: Path) -> None:
        """Without overrides the params file decides."""
        params = resolve_params(parse_args(["--params", str(trained)]))
        assert params == load_pinn_latency_params(trained)

    @pytest.mark.parametrize("threads", [["2"], ["1", "1"]])
    def test_threads_must_include_num_threads(self, trained: Path, threads: list[str]) -> None:
        """The deciding thread count cannot be dropped or repeated."""
        args = parse_args(["--params", str(trained), "--threads", *threads])
        with pytest.raises(ValueError, match="include num_threads"):
            resolve_params(args)

    def test_main(self, trained: Path, tmp_path: Path) -> None:
        """main() runs the benchmark with the overrides."""
        output = tmp_path / "m.json"
        path = _params_with(trained, tmp_path, latency_n_instants=2, latency_repeats=1)
        outcome = main(["--params", str(path), "--output", str(output)])
        assert outcome.metrics_path == output
        assert output.exists()

    def test_script_entry_point(
        self, trained: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Running the module as a script calls main() on ./params.yaml."""
        monkeypatch.chdir(tmp_path)
        _params_with(
            trained,
            tmp_path,
            latency_n_instants=2,
            latency_repeats=1,
            latency_metrics_path=str(tmp_path / "s.json"),
        )
        monkeypatch.setattr(sys, "argv", ["latency_benchmark.py"])
        monkeypatch.setattr("logging.basicConfig", lambda **_: None)
        runpy.run_path(latency_benchmark.__file__, run_name="__main__")
        assert (tmp_path / "s.json").exists()
