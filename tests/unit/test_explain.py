"""Unit tests for ml.validation.explain (F4-M7, T7.6; D4-15).

Las piezas de SHAP se fijan con una red LINEAL y un fondo constante: expected
gradients da entonces exactamente w_k * (x - b) para la salida k, sin ruido de
muestreo. El recorrido completo se prueba con el modelo diminuto de
`pinn_safety_partitions`, entrenado una vez por modulo.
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
import shap
import torch
import torch.nn as nn
import yaml

from ml.training.pinn_data import CONTEXT_NAMES
from ml.training.pinn_params import load_pinn_explain_params, load_pinn_train_params
from ml.training.train import NullRunLogger, run_training
from ml.validation import explain
from ml.validation.explain import (
    TargetOutput,
    agreement,
    background_positions,
    completeness_error,
    cost_ms,
    critical_positions,
    explain_instant,
    input_names,
    main,
    parse_args,
    resolve_params,
    run_explain,
    run_sweep,
    target_sensors,
    top_k,
)
from tests.support.sim_frames import (
    build_catalog,
    pinn_safety_partitions,
    write_pinn_partitions,
    write_pinn_train_params,
)

TAGS = tuple(build_catalog().tags)


class FakeClock:
    """Reloj en segundos que avanza `step` en cada lectura."""

    def __init__(self, step: float = 0.001) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the small partitions with faults and train a tiny model once."""
    work = tmp_path_factory.mktemp("work")
    data_dir = write_pinn_partitions(work / "sim_pinn", pinn_safety_partitions())
    params_path = write_pinn_train_params(work, data_dir=str(data_dir))
    run_training(params_path, load_pinn_train_params(params_path), NullRunLogger())
    return params_path


@pytest.fixture(scope="module")
def outcome(trained: Path) -> explain.ExplainOutcome:
    """Run explain once on the tiny model."""
    return run_explain(trained, load_pinn_explain_params(trained))


@pytest.fixture()
def linear() -> tuple[TargetOutput, torch.Tensor, torch.Tensor]:
    """Return a linear 5 -> 3 network wrapper, a constant background and two inputs."""
    torch.manual_seed(0)
    model = nn.Linear(5, 3).eval()
    background = torch.ones(8, 5)
    inputs = torch.tensor([[2.0, 0.0, 1.0, -1.0, 3.0], [1.0, 1.0, 1.0, 1.0, 0.0]])
    return TargetOutput(model).eval(), background, inputs


def _params_with(trained: Path, tmp_path: Path, **overrides: Any) -> Path:
    """Copy the module params with some pinn: keys replaced."""
    document = yaml.safe_load(trained.read_text(encoding="utf-8"))
    document["pinn"].update(overrides)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _labelled_frame() -> pd.DataFrame:
    """Two runs of 4 instants; run a has its instant 2 labelled CRITICAL."""
    return pd.DataFrame(
        {
            "run_id": ["a"] * 4 + ["b"] * 4,
            "labelled": [False, False, True, False, False, False, False, False],
            "severity": pd.array(
                [None, None, "CRITICAL", None, None, "HIGH", None, None], dtype="string"
            ),
        }
    )


# ----------------------------------------------------------------------
# Piezas
# ----------------------------------------------------------------------


class TestInputs:
    """Input names and the output wrapper."""

    def test_names(self) -> None:
        """The sensors at t-1, then the four context inputs."""
        names = input_names(TAGS)
        assert names[: len(TAGS)] == TAGS
        assert names[len(TAGS) :] == CONTEXT_NAMES

    def test_wrapper_keeps_one_output(
        self, linear: tuple[TargetOutput, torch.Tensor, torch.Tensor]
    ) -> None:
        """The column `index` of the network output, as (batch, 1)."""
        wrapper, _, inputs = linear
        wrapper.index = 2
        with torch.no_grad():
            assert torch.equal(wrapper(inputs), wrapper.model(inputs)[:, 2:3])


class TestPositions:
    """Background and instances drawn without replacement with a seeded generator."""

    def test_background_skips_labelled_pairs(self) -> None:
        """t and t-1 unlabelled and t not first of run."""
        frame = _labelled_frame()
        chosen = background_positions(frame, 4, np.random.default_rng(0))
        assert chosen.tolist() == [1, 5, 6, 7]

    def test_critical(self) -> None:
        """Only CRITICAL instants with t-1 in their run."""
        chosen = critical_positions(_labelled_frame(), 1, np.random.default_rng(0))
        assert chosen.tolist() == [2]

    def test_seeded(self) -> None:
        """The same seed draws the same rows."""
        frame = pd.DataFrame({"run_id": ["a"] * 50, "labelled": [False] * 50})
        first = background_positions(frame, 10, np.random.default_rng(3))
        again = background_positions(frame, 10, np.random.default_rng(3))
        assert first.tolist() == again.tolist() == sorted(first.tolist())

    def test_too_few(self) -> None:
        """Asking for more rows than candidates is an error."""
        with pytest.raises(ValueError, match="background has 4 candidates, fewer than 5"):
            background_positions(_labelled_frame(), 5, np.random.default_rng(0))
        with pytest.raises(ValueError, match="critical instants has 1 candidates"):
            critical_positions(_labelled_frame(), 2, np.random.default_rng(0))


class TestTargets:
    """The explained sensor is the one with the largest normalised residual."""

    def test_normalised_maximum(self) -> None:
        """A large raw residual on a noisy sensor loses to a small one on a quiet sensor."""
        residual = np.array([[10.0, 1.0, np.nan], [-1.0, 0.1, 5.0]])
        scale = np.array([100.0, 1.0, 1.0])
        assert target_sensors(residual, scale).tolist() == [1, 2]

    def test_no_finite_residual(self) -> None:
        """An instant without residual cannot be explained."""
        with pytest.raises(ValueError, match="no finite residual"):
            target_sensors(np.array([[np.nan, np.nan]]), np.array([1.0, 1.0]))


class TestExplainInstant:
    """GradientExplainer on one output."""

    def test_linear_is_exact(self, linear: tuple[TargetOutput, torch.Tensor, torch.Tensor]) -> None:
        """For a linear output and a constant background: w_k * (x - b)."""
        wrapper, background, inputs = linear
        explainer = shap.GradientExplainer(wrapper, background)
        values = explain_instant(explainer, wrapper, inputs[:1], 1, nsamples=20, rseed=7)
        weights = wrapper.model.weight.detach().double().numpy()[1]
        expected = weights * (inputs[0].double().numpy() - 1.0)
        assert values.shape == (5,)
        np.testing.assert_allclose(values, expected, rtol=1e-5, atol=1e-6)
        assert wrapper.index == 1

    def test_top_k(self) -> None:
        """Largest |value| first; ties keep the input order."""
        assert top_k(np.array([0.1, -3.0, 2.0, 2.0, 0.0]), 3) == (1, 2, 3)

    def test_agreement(self) -> None:
        """Same set, same order, same first input and mean overlap."""
        tops = [(0, 1, 2), (1, 0, 2), (3, 4, 5), (0, 1, 9)]
        references = [(0, 1, 2)] * 4
        assert agreement(tops, references) == {
            "n": 4,
            "same_set": 0.5,
            "same_order": 0.25,
            "same_first": 0.5,
            "mean_overlap": 0.666667,
        }

    def test_cost(self) -> None:
        """Seconds become ms."""
        assert cost_ms([0.001, 0.002, 0.003]) == {
            "p50": 2.0,
            "p95": 2.9,
            "max": 3.0,
            "mean": 2.0,
        }


class TestSweep:
    """Every instant with every nsamples, the reference and its repeat."""

    def test_linear_sweep(self, linear: tuple[TargetOutput, torch.Tensor, torch.Tensor]) -> None:
        """Exact attributions agree everywhere; each call is timed once."""
        wrapper, background, inputs = linear
        explainer = shap.GradientExplainer(wrapper, background)
        targets = np.array([0, 2])
        sweep = run_sweep(
            explainer, wrapper, inputs, targets, (4, 8), 16, np.random.default_rng(1), FakeClock()
        )
        assert sorted(sweep.values) == [4, 8]
        assert sweep.values[4].shape == (2, 5)
        np.testing.assert_allclose(sweep.values[4], sweep.reference, atol=1e-6)
        np.testing.assert_allclose(sweep.repeat, sweep.reference, atol=1e-6)
        assert sweep.seconds[8] == pytest.approx([0.001, 0.001])
        assert sweep.reference_seconds == pytest.approx([0.001, 0.001])
        assert sweep.warmup_seconds == pytest.approx(0.001)
        error = completeness_error(wrapper, inputs, background, targets, sweep.reference)
        assert error["max"] is not None
        assert error["max"] < 1e-5

    def test_completeness_without_gap(
        self, linear: tuple[TargetOutput, torch.Tensor, torch.Tensor]
    ) -> None:
        """An input equal to the background has nothing to explain."""
        wrapper, background, _ = linear
        error = completeness_error(
            wrapper, background[:1], background, np.array([0]), np.zeros((1, 5))
        )
        assert error == {"median": None, "max": None}


# ----------------------------------------------------------------------
# Recorrido completo
# ----------------------------------------------------------------------


class TestRunExplain:
    """End to end on the tiny model."""

    def test_document(self, outcome: explain.ExplainOutcome) -> None:
        """Costs and agreement per nsamples, the reference and the explanations."""
        document = json.loads(outcome.metrics_path.read_text(encoding="utf-8"))
        assert document == json.loads(json.dumps(outcome.document))
        assert document["method"] == "shap.GradientExplainer"
        assert document["inputs_explained"] == list(input_names(TAGS))
        assert document["background"] == {"split": "train", "n": 8}
        assert document["instances"] == {"split": "test", "severity": "CRITICAL", "n": 4}
        assert list(document["nsamples"]) == ["4", "8"]
        for block in document["nsamples"].values():
            assert set(block["cost_ms"]) == {"p50", "p95", "max", "mean"}
            assert block["agreement"]["n"] == 4
        assert document["reference_nsamples"] == 16
        assert document["reference"]["repeat_agreement"]["n"] == 4
        assert sum(document["targets"].values()) == 4
        assert sum(document["instances_by_scenario"].values()) == 4
        assert sum(document["top_inputs"].values()) == 4 * 3
        assert 0.0 <= document["target_in_top_k"] <= 1.0
        explanation = document["explanations"][0]
        assert explanation["target"] in TAGS
        assert len(explanation["top_k"]) == 3
        assert set(document["inputs"]) == {
            "model.pt",
            "train.parquet",
            "val.parquet",
            "test.parquet",
        }

    def test_seeded_attributions(self, trained: Path, tmp_path: Path) -> None:
        """The same seed gives the same explanations (shap seeded through rseed)."""
        path = _params_with(trained, tmp_path, explain_metrics_path=str(tmp_path / "a.json"))
        first = run_explain(path, load_pinn_explain_params(path)).document
        second = run_explain(path, load_pinn_explain_params(path)).document
        assert first["explanations"] == second["explanations"]

    def test_too_many_instances(self, trained: Path, tmp_path: Path) -> None:
        """More instances than CRITICAL test instants is an error."""
        path = _params_with(trained, tmp_path, explain_instances=1000)
        with pytest.raises(ValueError, match="critical instants"):
            run_explain(path, load_pinn_explain_params(path))

    def test_top_k_above_inputs(self, trained: Path, tmp_path: Path) -> None:
        """top_k cannot exceed the 31 inputs."""
        path = _params_with(trained, tmp_path, explain_top_k=32)
        with pytest.raises(ValueError, match="exceeds the 31 inputs"):
            run_explain(path, load_pinn_explain_params(path))

    def test_missing_partition(self, trained: Path, tmp_path: Path) -> None:
        """A missing partition names the stage that writes it."""
        data_dir = tmp_path / "sim_pinn"
        data_dir.mkdir()
        source = Path(yaml.safe_load(trained.read_text(encoding="utf-8"))["pinn"]["data_dir"])
        (data_dir / "assignment.json").write_bytes((source / "assignment.json").read_bytes())
        path = _params_with(trained, tmp_path, data_dir=str(data_dir))
        with pytest.raises(FileNotFoundError, match="prepare_sim"):
            run_explain(path, load_pinn_explain_params(path))


class TestEntryPoints:
    """Command line overrides, main() and the script guard."""

    def test_overrides(self, trained: Path, tmp_path: Path) -> None:
        """Threads and output replace the params values."""
        args = parse_args(
            ["--params", str(trained), "--threads", "2", "--output", str(tmp_path / "x.json")]
        )
        params = resolve_params(args)
        assert params.num_threads == 2
        assert params.metrics_path == tmp_path / "x.json"
        assert resolve_params(parse_args(["--params", str(trained)])) == (
            load_pinn_explain_params(trained)
        )

    def test_bad_threads(self, trained: Path) -> None:
        """Threads must be positive."""
        with pytest.raises(ValueError, match="--threads"):
            resolve_params(parse_args(["--params", str(trained), "--threads", "0"]))

    def test_main(self, trained: Path, tmp_path: Path) -> None:
        """main() runs explain with the overrides."""
        output = tmp_path / "m.json"
        assert main(["--params", str(trained), "--output", str(output)]).metrics_path == output
        assert output.exists()

    def test_script_entry_point(
        self, trained: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """Running the module as a script calls main() on ./params.yaml."""
        monkeypatch.chdir(tmp_path)
        _params_with(trained, tmp_path, explain_metrics_path=str(tmp_path / "s.json"))
        monkeypatch.setattr(sys, "argv", ["explain.py"])
        monkeypatch.setattr("logging.basicConfig", lambda **_: None)
        runpy.run_path(explain.__file__, run_name="__main__")
        assert (tmp_path / "s.json").exists()
