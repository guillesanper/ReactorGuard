"""Unit tests for ml.validation.calibration_check (stage evaluate_bnn, F5-M4).

Una PINN diminuta (16 neuronas, pocas epocas) y una BNN de 8 neuronas con K = 4 se
entrenan una vez por modulo sobre `pinn_safety_partitions` (val y test con un
bloqueado, una excursion y un sesgo). Las medidas se prueban ademas sobre errores
sinteticos para fijar los valores sin depender de las redes.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from ml.training.bnn_params import (
    BnnCalibrationParams,
    BnnPinnInputs,
    check_calibration_apart,
    load_bnn_calibration_params,
    load_bnn_pinn_inputs,
    load_bnn_train_params,
)
from ml.training.checkpoint import load_checkpoint
from ml.training.pinn_params import load_pinn_train_params
from ml.training.train import NullRunLogger, run_training
from ml.training.train_bnn import NullBnnRunLogger, load_bnn_checkpoint, run_bnn_training
from ml.validation import calibration_check
from ml.validation.calibration_check import (
    CALIBRATION_SPLIT,
    COVERAGE_THRESHOLD,
    ECE_LEVELS,
    ECE_THRESHOLD,
    EVALUATION_SPLIT,
    PEARSON_THRESHOLD,
    PartitionPrediction,
    bnn_inputs,
    calibrate,
    calibration_document,
    central_ece,
    correlation,
    fit_sigma_scale,
    main,
    partition_prediction,
    predict_bnn,
    regression_ece,
    run_calibration_check,
    standardized,
)
from ml.validation.physics_check import first_of_run, model_inputs, partition_columns
from tests.support.import_graph import repo_imports
from tests.support.sim_frames import (
    REPO_ROOT,
    build_catalog,
    pinn_safety_partitions,
    write_pinn_partitions,
    write_pinn_train_params,
)

TAGS = tuple(build_catalog().tags)


def bnn_section(work_dir: Path, **overrides: Any) -> dict[str, Any]:
    """Return a bnn: section for a tiny BNN under work_dir."""
    section: dict[str, Any] = {
        "seed": 42,
        "num_threads": 1,
        "hidden": 8,
        "n_hidden": 2,
        "prior_sigma": 1.0,
        "posterior_rho_init": -5.0,
        "sigma_floor": 1.0e-3,
        "kl_weight": 1.0,
        "kl_warmup_epochs": 2,
        "learning_rate": 1.0e-2,
        "batch_size": 16,
        "max_epochs": 6,
        "early_stopping_patience": 2,
        "mc_samples": 4,
        "alpha": 0.05,
        "model_dir": str(work_dir / "models" / "bnn" / "candidate"),
        "train_metrics_path": str(work_dir / "metrics" / "bnn_train_metrics.json"),
        "calibration_metrics_path": str(work_dir / "metrics" / "bnn_calibration_metrics.json"),
        "mlflow_tracking_uri": f"sqlite:///{(work_dir / 'mlruns' / 'mlflow.db').as_posix()}",
        "mlflow_experiment": "test-bnn",
    }
    section.update(overrides)
    return section


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train the tiny PINN and BNN once; return the params file."""
    work = tmp_path_factory.mktemp("work")
    data_dir = write_pinn_partitions(work / "sim_pinn", pinn_safety_partitions())
    params_path = write_pinn_train_params(work, data_dir=str(data_dir))
    run_training(params_path, load_pinn_train_params(params_path), NullRunLogger())
    document = yaml.safe_load(params_path.read_text(encoding="utf-8"))
    document["bnn"] = bnn_section(work)
    params_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    run_bnn_training(
        params_path,
        load_bnn_train_params(params_path),
        load_bnn_pinn_inputs(params_path),
        NullBnnRunLogger(),
    )
    return params_path


@pytest.fixture(scope="module")
def outcome(trained: Path) -> calibration_check.CalibrationCheckOutcome:
    """Run calibration_check once on the tiny models."""
    return run_calibration_check(
        trained, load_bnn_calibration_params(trained), load_bnn_pinn_inputs(trained)
    )


def _params_with(trained: Path, tmp_path: Path, section: str, **overrides: Any) -> Path:
    """Copy the module params with some keys of a section replaced."""
    document = yaml.safe_load(trained.read_text(encoding="utf-8"))
    document[section].update(overrides)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _prediction(
    measured: np.ndarray, mu: np.ndarray, sigma: np.ndarray, normal: np.ndarray | None = None
) -> PartitionPrediction:
    """Return a synthetic PartitionPrediction (every row predicted)."""
    n = measured.shape[0]
    return PartitionPrediction(
        measured=measured,
        mu=mu,
        sigma=sigma,
        pinn_residual=measured - mu,
        normal=np.ones(n, dtype=np.bool_) if normal is None else normal,
        predicted=np.ones(n, dtype=np.bool_),
    )


def _gaussian(n: int, n_sensors: int, seed: int, spread: float = 1.0) -> PartitionPrediction:
    """Return y ~ N(mu, sigma^2) with log-normal sigma (exactly calibrated predictive)."""
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=(n, n_sensors))
    sigma = np.exp(spread * rng.normal(size=(n, n_sensors)))
    return _prediction(mu + sigma * rng.normal(size=(n, n_sensors)), mu, sigma)


# ----------------------------------------------------------------------
# Medidas
# ----------------------------------------------------------------------


class TestRegressionEce:
    """One-sided PIT ECE over the 19 levels."""

    def test_levels(self) -> None:
        """0.05..0.95 in steps of 0.05."""
        assert len(ECE_LEVELS) == 19
        assert ECE_LEVELS[0] == pytest.approx(0.05)
        assert ECE_LEVELS[-1] == pytest.approx(0.95)

    def test_calibrated_gaussian_is_small(self) -> None:
        """Standard normal errors give an ECE near 0."""
        z = np.random.default_rng(0).normal(size=200_000)
        assert regression_ece(z) < 0.005

    def test_overdispersed_errors_are_penalised(self) -> None:
        """Errors twice as wide as sigma give a large ECE."""
        z = 2.0 * np.random.default_rng(0).normal(size=200_000)
        assert regression_ece(z) > 0.1

    def test_constant_zero_known_value(self) -> None:
        """PIT 0.5 everywhere: sum_{p<0.5} p + sum_{p>=0.5} (1 - p) over 19 levels = 5 / 19."""
        assert regression_ece(np.zeros(10)) == pytest.approx(5.0 / 19.0)

    def test_ignores_nan_and_flattens(self) -> None:
        """NaN cells are dropped; any shape is accepted."""
        z = np.array([[0.0, np.nan], [0.0, 0.0]])
        assert regression_ece(z) == pytest.approx(5.0 / 19.0)

    def test_no_finite_cell(self) -> None:
        """At least one finite value is needed."""
        with pytest.raises(ValueError, match="ECE"):
            regression_ece(np.array([np.nan]))


class TestCentralEce:
    """ECE of the central intervals (informative)."""

    def test_calibrated_gaussian_is_small(self) -> None:
        """Standard normal errors give an ECE near 0."""
        z = np.random.default_rng(1).normal(size=200_000)
        assert central_ece(z) < 0.005

    def test_zero_errors_cover_everything(self) -> None:
        """|z| = 0 is inside every interval: mean of 1 - p = 0.5."""
        assert central_ece(np.zeros(5)) == pytest.approx(0.5)

    def test_no_finite_cell(self) -> None:
        """At least one finite value is needed."""
        with pytest.raises(ValueError, match="ECE"):
            central_ece(np.array([np.inf]))


class TestCorrelation:
    """Pearson and Spearman over the finite cells of some rows."""

    def test_perfect_linear(self) -> None:
        """A linear relation gives 1 for both."""
        width = np.arange(10.0).reshape(5, 2)
        result = correlation(width, 3.0 * width + 1.0, np.ones(5, dtype=np.bool_))
        assert result == {"pearson": 1.0, "spearman": 1.0, "n_cells": 10}

    def test_rows_and_nan_are_filtered(self) -> None:
        """Only the chosen rows and finite pairs count."""
        width = np.array([[1.0], [2.0], [np.nan], [4.0]])
        error = np.array([[2.0], [1.0], [5.0], [0.0]])
        rows = np.array([True, True, True, False])
        result = correlation(width, error, rows)
        assert result["n_cells"] == 2
        assert result["pearson"] == pytest.approx(-1.0)

    def test_constant_is_undefined(self) -> None:
        """A constant input has no correlation."""
        result = correlation(np.ones((4, 1)), np.arange(4.0).reshape(4, 1), np.ones(4, bool))
        assert result["pearson"] is None
        assert result["spearman"] is None

    def test_fewer_than_two_cells(self) -> None:
        """One cell has no correlation."""
        result = correlation(np.ones((1, 1)), np.ones((1, 1)), np.ones(1, bool))
        assert result == {"pearson": None, "spearman": None, "n_cells": 1}


class TestNumber:
    """Rounding of the published numbers."""

    def test_non_finite_is_none(self) -> None:
        """NaN and infinities are published as null."""
        assert calibration_check._number(float("nan")) is None
        assert calibration_check._number(float("inf")) is None

    def test_twelve_significant_digits(self) -> None:
        """Finite values keep 12 significant digits."""
        assert calibration_check._number(1.0 / 3.0) == 0.333333333333


class TestPrediction:
    """PartitionPrediction views and the standardisation."""

    def test_rows(self) -> None:
        """Normal and fault rows are restricted to the predicted instants."""
        prediction = PartitionPrediction(
            measured=np.zeros((4, 1)),
            mu=np.zeros((4, 1)),
            sigma=np.ones((4, 1)),
            pinn_residual=np.zeros((4, 1)),
            normal=np.array([True, True, False, False]),
            predicted=np.array([False, True, False, True]),
        )
        assert prediction.normal_rows.tolist() == [False, True, False, False]
        assert prediction.fault_rows.tolist() == [False, False, False, True]

    def test_error_and_standardized(self) -> None:
        """|y - mu| and (y - mu) / (sigma * scale)."""
        prediction = _prediction(
            np.array([[3.0, -1.0]]), np.array([[1.0, 1.0]]), np.ones((1, 2)) * 2
        )
        assert prediction.error.tolist() == [[2.0, 2.0]]
        assert standardized(prediction).tolist() == [[1.0, -1.0]]
        assert standardized(prediction, np.array([0.5, 2.0])).tolist() == [[2.0, -0.5]]

    def test_fit_sigma_scale(self) -> None:
        """Errors twice sigma give a factor near 2 per sensor."""
        base = _gaussian(50_000, 2, seed=3)
        doubled = _prediction(2.0 * (base.measured - base.mu) + base.mu, base.mu, base.sigma)
        scale = fit_sigma_scale(doubled, doubled.normal_rows)
        assert scale == pytest.approx([2.0, 2.0], rel=0.03)

    def test_fit_sigma_scale_needs_rows(self) -> None:
        """No row selected raises."""
        prediction = _gaussian(5, 2, seed=0)
        with pytest.raises(ValueError, match="scale"):
            fit_sigma_scale(prediction, np.zeros(5, dtype=np.bool_))


@pytest.fixture(scope="module")
def document() -> dict[str, Any]:
    """Calibrate on one gaussian sample and evaluate another."""
    val = _gaussian(4000, 3, seed=10, spread=1.5)
    test = _gaussian(4000, 3, seed=11, spread=1.5)
    normal = np.ones(4000, dtype=np.bool_)
    normal[:500] = False
    test = PartitionPrediction(
        measured=test.measured,
        mu=test.mu,
        sigma=test.sigma,
        pinn_residual=test.pinn_residual,
        normal=normal,
        predicted=test.predicted,
    )
    return calibration_document(val, test, ("A", "B", "C"), 0.05, 4, {"x": "y"})


class TestDocument:
    """calibration_document on synthetic, exactly calibrated predictions."""

    def test_criteria_follow_their_thresholds(self, document: dict[str, Any]) -> None:
        """passed of each block is value against its threshold; global = all three."""
        coverage, ece, pearson = document["coverage"], document["ece"], document["correlation"]
        assert coverage["passed"] == (coverage["value"] >= COVERAGE_THRESHOLD)
        assert ece["passed"] == (ece["value"] < ECE_THRESHOLD)
        assert pearson["passed"] == (pearson["value"] > PEARSON_THRESHOLD)
        assert document["passed"] == (coverage["passed"] and ece["passed"] and pearson["passed"])

    def test_calibrated_gaussian_values(self, document: dict[str, Any]) -> None:
        """Exact gaussian predictive: coverage near 95 %, tiny ECE, positive Pearson."""
        assert document["coverage"]["value"] == pytest.approx(0.95, abs=0.01)
        assert document["ece"]["value"] < ECE_THRESHOLD
        assert document["ece"]["passed"]
        assert document["correlation"]["value"] > 0.3
        assert document["calibration"]["sigma_scale"]["A"] == pytest.approx(1.0, abs=0.05)

    def test_structure(self, document: dict[str, Any]) -> None:
        """Counts, splits, per-sensor maps and the informative blocks."""
        assert document["calibration_split"] == CALIBRATION_SPLIT
        assert document["evaluation_split"] == EVALUATION_SPLIT
        assert document["mc_samples"] == 4
        assert document["inputs"] == {"x": "y"}
        assert document["instants"][EVALUATION_SPLIT] == {
            "total": 4000,
            "predicted": 4000,
            "normal": 3500,
            "fault": 500,
        }
        coverage = document["coverage"]
        assert coverage["normal"]["n_cells"] == 3500 * 3
        assert coverage["fault"]["n_rows"] == 500
        assert coverage["all"]["n_rows"] == 4000
        assert set(coverage["normal"]["per_sensor"]) == {"A", "B", "C"}
        assert document["calibration"]["n_calibration"] == 4000
        assert document["calibration"]["ranks"] == [int(np.ceil(4001 * 0.95))]
        assert coverage[CALIBRATION_SPLIT]["overall"] == pytest.approx(3801 / 4000)
        assert document["correlation"]["all"]["n_cells"] == 4000 * 3
        assert set(document["correlation"]["per_sensor"]) == {"A", "B", "C"}
        flag = document["uncertainty_flag"]
        assert flag[CALIBRATION_SPLIT] == pytest.approx(0.05, abs=0.002)
        assert flag["percentile"] == 95.0


class TestCalibrate:
    """What is fitted on val."""

    def test_uses_only_normal_predicted_rows(self) -> None:
        """Labelled rows do not move the conformal quantile."""
        base = _gaussian(400, 2, seed=5)
        normal = np.ones(400, dtype=np.bool_)
        normal[:40] = False
        wild = base.measured.copy()
        wild[:40] += 1.0e6
        val = PartitionPrediction(
            measured=wild,
            mu=base.mu,
            sigma=base.sigma,
            pinn_residual=base.pinn_residual,
            normal=normal,
            predicted=base.predicted,
        )
        clean = PartitionPrediction(
            measured=base.measured[40:],
            mu=base.mu[40:],
            sigma=base.sigma[40:],
            pinn_residual=base.pinn_residual[40:],
            normal=normal[40:],
            predicted=base.predicted[40:],
        )
        assert calibrate(val, 0.05).conformal.quantiles == pytest.approx(
            calibrate(clean, 0.05).conformal.quantiles
        )


# ----------------------------------------------------------------------
# Prediccion con las redes diminutas
# ----------------------------------------------------------------------


class TestNetworks:
    """Inputs and predictive of the tiny BNN."""

    def test_inputs_match_the_pinn_inputs(self, trained: Path) -> None:
        """Same concatenation and z-score as physics_check.model_inputs."""
        inputs = load_bnn_pinn_inputs(trained)
        bnn = load_bnn_checkpoint(load_bnn_calibration_params(trained).model_dir / "model.pt")
        pinn = load_checkpoint(inputs.model_dir / "model.pt")
        frame = pd.read_parquet(inputs.data_dir / "test.parquet", columns=partition_columns(TAGS))
        target = np.flatnonzero(~first_of_run(frame))
        roles = build_catalog().roles
        assert torch.equal(
            bnn_inputs(bnn, frame, roles, target), model_inputs(pinn, frame, roles, target)
        )

    def test_predictive_shape_and_chunks(
        self, trained: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """NaN on the first instant of each run; the chunk size does not change the output."""
        inputs = load_bnn_pinn_inputs(trained)
        bnn = load_bnn_checkpoint(load_bnn_calibration_params(trained).model_dir / "model.pt")
        frame = pd.read_parquet(inputs.data_dir / "val.parquet", columns=partition_columns(TAGS))
        roles = build_catalog().roles
        mu, sigma = predict_bnn(bnn, frame, roles)
        first = first_of_run(frame)
        assert np.isnan(mu[first]).all() and np.isnan(sigma[first]).all()
        assert np.isfinite(mu[~first]).all() and (sigma[~first] > 0).all()
        monkeypatch.setattr(calibration_check, "PREDICT_CHUNK", 7)
        mu_small, sigma_small = predict_bnn(bnn, frame, roles)
        np.testing.assert_allclose(mu_small, mu, rtol=0, atol=1e-5)
        np.testing.assert_allclose(sigma_small, sigma, rtol=0, atol=1e-5)

    def test_no_predicted_instant(self, trained: Path) -> None:
        """A frame of first instants only gives NaN everywhere."""
        inputs = load_bnn_pinn_inputs(trained)
        bnn = load_bnn_checkpoint(load_bnn_calibration_params(trained).model_dir / "model.pt")
        pinn = load_checkpoint(inputs.model_dir / "model.pt")
        frame = pd.read_parquet(inputs.data_dir / "val.parquet", columns=partition_columns(TAGS))
        firsts = frame[first_of_run(frame)].reset_index(drop=True)
        prediction = partition_prediction(bnn, pinn, firsts, build_catalog().roles)
        assert np.isnan(prediction.mu).all()
        assert not prediction.predicted.any()


# ----------------------------------------------------------------------
# Stage
# ----------------------------------------------------------------------


class TestStage:
    """run_calibration_check on the tiny models."""

    def test_writes_the_document(self, outcome: calibration_check.CalibrationCheckOutcome) -> None:
        """The JSON on disk is the returned document; inputs carry the sha256 of each file."""
        on_disk = json.loads(outcome.metrics_path.read_text(encoding="utf-8"))
        assert on_disk == json.loads(json.dumps(outcome.document))
        assert set(on_disk["inputs"]) == {
            "bnn/model.pt",
            "pinn/model.pt",
            "assignment.json",
            "val.parquet",
            "test.parquet",
        }
        assert on_disk["mc_samples"] == 4
        assert on_disk["instants"][EVALUATION_SPLIT]["fault"] == 21
        assert on_disk["instants"][CALIBRATION_SPLIT]["normal"] == 94
        assert on_disk["calibration"]["n_calibration"] == 94

    def test_no_clock_nor_paths(self, outcome: calibration_check.CalibrationCheckOutcome) -> None:
        """No absolute path and no timing in the JSON."""
        text = outcome.metrics_path.read_text(encoding="utf-8")
        assert str(outcome.metrics_path.parent.parent) not in text
        assert "seconds" not in text

    def test_byte_stable_across_runs_and_threads(
        self, trained: Path, outcome: calibration_check.CalibrationCheckOutcome, tmp_path: Path
    ) -> None:
        """A second run with 2 threads writes the same bytes."""
        first = outcome.metrics_path.read_bytes()
        target = tmp_path / "again.json"
        params_path = _params_with(
            trained, tmp_path, "bnn", num_threads=2, calibration_metrics_path=str(target)
        )
        run_calibration_check(
            params_path, load_bnn_calibration_params(params_path), load_bnn_pinn_inputs(params_path)
        )
        assert target.read_bytes() == first

    def test_rejects_a_bnn_from_another_pinn(self, trained: Path, tmp_path: Path) -> None:
        """The BNN must carry the sha256 of the PINN it reads."""
        inputs = load_bnn_pinn_inputs(trained)
        other = tmp_path / "pinn"
        other.mkdir()
        content = (inputs.model_dir / "model.pt").read_bytes()
        (other / "model.pt").write_bytes(content + b"\0")
        params_path = _params_with(trained, tmp_path, "pinn", model_dir=str(other))
        with pytest.raises(ValueError, match="another PINN"):
            main(params_path)

    def test_missing_pinn_checkpoint(self, trained: Path, tmp_path: Path) -> None:
        """A missing PINN checkpoint is reported before hashing it."""
        params_path = _params_with(trained, tmp_path, "pinn", model_dir=str(tmp_path / "none"))
        with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
            main(params_path)

    def test_rejects_nested_metrics(self, trained: Path, tmp_path: Path) -> None:
        """The metrics file cannot live inside what the stage reads."""
        inputs = load_bnn_pinn_inputs(trained)
        params_path = _params_with(
            trained,
            tmp_path,
            "bnn",
            calibration_metrics_path=str(inputs.data_dir / "metrics.json"),
        )
        with pytest.raises(ValueError, match="nest"):
            main(params_path)

    def test_missing_partition(self, trained: Path, tmp_path: Path) -> None:
        """A missing test partition is reported."""
        inputs = load_bnn_pinn_inputs(trained)
        data_dir = tmp_path / "sim_pinn"
        data_dir.mkdir()
        for name in ("assignment.json", "val.parquet"):
            (data_dir / name).write_bytes((inputs.data_dir / name).read_bytes())
        params_path = _params_with(trained, tmp_path, "pinn", data_dir=str(data_dir))
        with pytest.raises(FileNotFoundError, match="test.parquet"):
            main(params_path)

    def test_script_entry_point(
        self, trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Running the module as a script reads params.yaml from the working directory."""
        target = tmp_path / "out.json"
        _params_with(trained, tmp_path, "bnn", calibration_metrics_path=str(target))
        monkeypatch.chdir(tmp_path)
        runpy.run_path(str(REPO_ROOT / "ml/validation/calibration_check.py"), run_name="__main__")
        assert json.loads(target.read_text(encoding="utf-8"))["version"] == 1


# ----------------------------------------------------------------------
# Contrato con params.yaml y dvc.yaml
# ----------------------------------------------------------------------


def _stage(name: str) -> dict[str, Any]:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage: dict[str, Any] = stages[name]
    return stage


class TestRepository:
    """The evaluate_bnn stage of dvc.yaml against the code."""

    def test_repository_params(self) -> None:
        """The calibration JSON lives next to the other metrics, apart from the inputs."""
        params = load_bnn_calibration_params(REPO_ROOT / "params.yaml")
        inputs = load_bnn_pinn_inputs(REPO_ROOT / "params.yaml")
        assert params.calibration_metrics_path == Path("metrics/bnn_calibration_metrics.json")
        assert params.model_dir == Path("models/bnn/candidate")
        assert params.alpha == pytest.approx(0.05)
        assert params.num_threads == 4
        train = load_bnn_train_params(REPO_ROOT / "params.yaml")
        assert params.calibration_metrics_path != train.train_metrics_path
        check_calibration_apart(params, inputs)

    def test_declares_every_key_it_reads(self) -> None:
        """bnn.* = the calibration view; pinn.* = the two inputs; the catalog path."""
        declared = set(_stage("evaluate_bnn")["params"])
        bnn = {p.split(".", 1)[1] for p in declared if p.startswith("bnn.")}
        assert bnn == set(BnnCalibrationParams.__dataclass_fields__)
        pinn = {p.split(".", 1)[1] for p in declared if p.startswith("pinn.")}
        assert pinn == set(BnnPinnInputs.__dataclass_fields__)
        assert {p for p in declared if p.startswith("simulation.")} == {"simulation.sensors_path"}

    def test_cmd_metrics_and_deps(self) -> None:
        """Script, metrics without cache and every imported module of ml/ as a dep."""
        stage = _stage("evaluate_bnn")
        params = load_bnn_calibration_params(REPO_ROOT / "params.yaml")
        inputs = load_bnn_pinn_inputs(REPO_ROOT / "params.yaml")
        assert stage["cmd"] == "python ml/validation/calibration_check.py"
        assert stage["metrics"] == [{params.calibration_metrics_path.as_posix(): {"cache": False}}]
        assert "outs" not in stage
        reached = repo_imports(REPO_ROOT, ["ml/validation/calibration_check.py"])
        code = {
            p
            for p in reached
            if p.startswith(("ml/training/", "ml/validation/")) and not p.endswith("__init__.py")
        }
        assert code <= set(stage["deps"])
        assert {
            "data/simulation",
            "configs/sim_sensors.yaml",
            params.model_dir.as_posix(),
            inputs.model_dir.as_posix(),
            inputs.data_dir.as_posix(),
        } <= set(stage["deps"])

    def test_ml_models_deps_are_exactly_the_imported_modules(self) -> None:
        """D5-12: one dep per ml/models file the stage reaches by import."""
        stage = _stage("evaluate_bnn")
        reached = repo_imports(REPO_ROOT, ["ml/validation/calibration_check.py"])
        imported = {
            path
            for path in reached
            if path.startswith("ml/models/") and not path.endswith("__init__.py")
        }
        declared = {dep for dep in stage["deps"] if dep.startswith("ml/models")}
        assert declared == imported
        assert {"ml/models/bnn.py", "ml/models/conformal.py", "ml/models/fusion.py"} <= declared

    def test_phase4_stages_do_not_reach_the_calibration(self) -> None:
        """train and evaluate do not depend on the Phase 5 modules."""
        for name in ("train", "evaluate"):
            deps = _stage(name)["deps"]
            assert not any(
                "bnn" in dep or "conformal" in dep or "calibration" in dep for dep in deps
            )
