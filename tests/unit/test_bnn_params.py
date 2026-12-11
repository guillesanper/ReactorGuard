"""Unit tests for ml.training.bnn_params.

Cubren que la seccion bnn: real de params.yaml se resuelva con los valores
aprobados en F5-M1, que falte lo que falte el error nombre la clave completa, que
cada valor fuera de rango falle al cargar y que la seccion no toque pinn: (D5-12).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from ml.training.bnn_params import (
    DEFAULT_PARAMS_PATH,
    MLFLOW_URI_SCHEME,
    BnnCalibrationParams,
    BnnPinnInputs,
    BnnTrainParams,
    check_calibration_apart,
    load_bnn_calibration_params,
    load_bnn_train_params,
)
from ml.training.pinn_params import load_pinn_train_params
from tests.support.sim_frames import REPO_ROOT


def _train_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid bnn: section with some keys replaced."""
    section: dict[str, Any] = {
        "seed": 7,
        "num_threads": 2,
        "hidden": 16,
        "n_hidden": 2,
        "prior_sigma": 1.0,
        "posterior_rho_init": -5.0,
        "sigma_floor": 1.0e-3,
        "kl_weight": 1.0,
        "kl_warmup_epochs": 3,
        "learning_rate": 1.0e-3,
        "batch_size": 32,
        "max_epochs": 5,
        "early_stopping_patience": 2,
        "mc_samples": 8,
        "alpha": 0.1,
        "model_dir": "models/bnn/candidate",
        "train_metrics_path": "metrics/bnn_train_metrics.json",
        "mlflow_tracking_uri": "sqlite:///mlruns/mlflow.db",
        "mlflow_experiment": "reactorguard-bnn",
    }
    section.update(overrides)
    return section


def _write(path: Path, document: Any) -> Path:
    """Write a params file holding the given document."""
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _load(tmp_path: Path, **overrides: Any) -> BnnTrainParams:
    """Load a bnn: section with some keys replaced."""
    return load_bnn_train_params(_write(tmp_path / "p.yaml", {"bnn": _train_section(**overrides)}))


class TestLoadValidParams:
    """A well-formed section resolves to typed values."""

    def test_typed_values(self, tmp_path: Path) -> None:
        params = _load(tmp_path)
        assert params == BnnTrainParams(
            seed=7,
            num_threads=2,
            hidden=16,
            n_hidden=2,
            prior_sigma=1.0,
            posterior_rho_init=-5.0,
            sigma_floor=1.0e-3,
            kl_weight=1.0,
            kl_warmup_epochs=3,
            learning_rate=1.0e-3,
            batch_size=32,
            max_epochs=5,
            early_stopping_patience=2,
            mc_samples=8,
            alpha=0.1,
            model_dir=Path("models/bnn/candidate"),
            train_metrics_path=Path("metrics/bnn_train_metrics.json"),
            mlflow_tracking_uri="sqlite:///mlruns/mlflow.db",
            mlflow_experiment="reactorguard-bnn",
        )
        assert isinstance(params.seed, int)
        assert isinstance(params.prior_sigma, float)

    def test_params_are_frozen(self, tmp_path: Path) -> None:
        params = _load(tmp_path)
        with pytest.raises(AttributeError):
            params.seed = 1  # type: ignore[misc]

    def test_integral_float_is_accepted_for_integers(self, tmp_path: Path) -> None:
        assert _load(tmp_path, hidden=16.0).hidden == 16

    def test_integer_is_accepted_for_reals(self, tmp_path: Path) -> None:
        params = _load(tmp_path, prior_sigma=2, posterior_rho_init=0)
        assert params.prior_sigma == 2.0
        assert params.posterior_rho_init == 0.0

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("seed", 0),
            ("kl_weight", 0.0),
            ("kl_warmup_epochs", 0),
            ("mc_samples", 2),
            ("posterior_rho_init", 3.0),
        ],
    )
    def test_boundary_values_are_accepted(self, tmp_path: Path, key: str, value: Any) -> None:
        assert getattr(_load(tmp_path, **{key: value}), key) == value

    def test_unrelated_sections_and_keys_are_ignored(self, tmp_path: Path) -> None:
        document = {"pinn": {"seed": "no"}, "bnn": _train_section(future_key=[1, 2])}
        params = load_bnn_train_params(_write(tmp_path / "p.yaml", document))
        assert params.seed == 7


class TestMissingInput:
    """Missing files, sections and keys fail with a message that names them."""

    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Params file not found"):
            load_bnn_train_params(tmp_path / "absent.yaml")

    def test_missing_section(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "p.yaml", {"pinn": {}})
        with pytest.raises(KeyError, match="missing required section 'bnn:'"):
            load_bnn_train_params(path)

    def test_empty_file(self, tmp_path: Path) -> None:
        path = tmp_path / "p.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(KeyError, match="'bnn:'"):
            load_bnn_train_params(path)

    def test_section_must_be_a_mapping(self, tmp_path: Path) -> None:
        path = _write(tmp_path / "p.yaml", {"bnn": [1, 2]})
        with pytest.raises(TypeError, match="'bnn:' must be a mapping"):
            load_bnn_train_params(path)

    @pytest.mark.parametrize("key", sorted(_train_section()))
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        section = _train_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"bnn": section})
        with pytest.raises(KeyError, match=f"'bnn.{key}'"):
            load_bnn_train_params(path)


class TestValueRanges:
    """Every out-of-range value fails at load time naming its key."""

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("seed", -1, "integer >= 0"),
            ("seed", 1.5, "integer >= 0"),
            ("seed", True, "integer >= 0"),
            ("seed", "42", "integer >= 0"),
            ("num_threads", 0, "integer >= 1"),
            ("hidden", 0, "integer >= 1"),
            ("hidden", float("inf"), "integer >= 1"),
            ("n_hidden", 0, "integer >= 1"),
            ("kl_warmup_epochs", -1, "integer >= 0"),
            ("batch_size", 0, "integer >= 1"),
            ("max_epochs", 0, "integer >= 1"),
            ("early_stopping_patience", 0, "integer >= 1"),
            ("mc_samples", 1, "integer >= 2"),
            ("mc_samples", None, "integer >= 2"),
            ("prior_sigma", 0.0, "must be > 0"),
            ("prior_sigma", -1.0, "must be > 0"),
            ("prior_sigma", "1", "must be a number"),
            ("posterior_rho_init", float("nan"), "must be finite"),
            ("posterior_rho_init", False, "must be a number"),
            ("sigma_floor", 0.0, "must be > 0"),
            ("kl_weight", -0.5, "must be >= 0"),
            ("kl_weight", float("inf"), "must be finite"),
            ("learning_rate", 0.0, "must be > 0"),
            ("alpha", 0.0, r"must be in \(0, 1\)"),
            ("alpha", 1.0, r"must be in \(0, 1\)"),
            ("alpha", -0.05, r"must be in \(0, 1\)"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        with pytest.raises(ValueError, match=rf"'bnn\.{key}' .*{message}"):
            _load(tmp_path, **{key: value})

    @pytest.mark.parametrize("key", ["model_dir", "train_metrics_path"])
    @pytest.mark.parametrize("value", ["", "   ", 3, None])
    def test_paths_must_be_non_empty_strings(self, tmp_path: Path, key: str, value: Any) -> None:
        with pytest.raises(ValueError, match=f"'bnn.{key}' must be a non-empty path"):
            _load(tmp_path, **{key: value})

    @pytest.mark.parametrize("value", ["", 5])
    def test_experiment_must_be_a_non_empty_string(self, tmp_path: Path, value: Any) -> None:
        with pytest.raises(ValueError, match="'bnn.mlflow_experiment' must be a non-empty"):
            _load(tmp_path, mlflow_experiment=value)

    @pytest.mark.parametrize(
        "uri", ["file:./mlruns", "mlruns/mlflow.db", MLFLOW_URI_SCHEME, "sqlite://mlflow.db"]
    )
    def test_mlflow_uri_must_be_sqlite(self, tmp_path: Path, uri: str) -> None:
        with pytest.raises(ValueError, match="'bnn.mlflow_tracking_uri' must be a sqlite"):
            _load(tmp_path, mlflow_tracking_uri=uri)

    def test_metrics_cannot_live_inside_the_model_dir(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="'bnn.train_metrics_path'.*lies inside"):
            _load(tmp_path, train_metrics_path="models/bnn/candidate/metrics.json")

    def test_model_dir_cannot_live_inside_the_metrics_path(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="'bnn.model_dir'.*lies inside"):
            _load(tmp_path, model_dir="metrics/bnn_train_metrics.json/model")

    def test_sibling_paths_with_common_prefix_are_not_nested(self, tmp_path: Path) -> None:
        params = _load(tmp_path, train_metrics_path="models/bnn/candidate_metrics.json")
        assert params.train_metrics_path == Path("models/bnn/candidate_metrics.json")


class TestRepositoryParams:
    """The real params.yaml carries the values approved in F5-M1."""

    def test_default_path_is_the_repository_file(self) -> None:
        assert DEFAULT_PARAMS_PATH == Path("params.yaml")

    def test_repository_section_resolves_to_the_approved_values(self) -> None:
        params = load_bnn_train_params(REPO_ROOT / "params.yaml")
        assert (params.hidden, params.n_hidden) == (128, 2)
        assert params.mc_samples == 32
        assert params.alpha == pytest.approx(0.05)
        assert params.model_dir == Path("models/bnn/candidate")
        assert params.train_metrics_path == Path("metrics/bnn_train_metrics.json")
        assert params.mlflow_experiment == "reactorguard-bnn"

    def test_shares_the_store_but_not_the_experiment_with_the_pinn(self) -> None:
        bnn = load_bnn_train_params(REPO_ROOT / "params.yaml")
        pinn = load_pinn_train_params(REPO_ROOT / "params.yaml")
        assert bnn.mlflow_tracking_uri == pinn.mlflow_tracking_uri
        assert bnn.mlflow_experiment != pinn.mlflow_experiment
        assert bnn.model_dir != pinn.model_dir
        assert not bnn.model_dir.is_relative_to(pinn.model_dir)
        assert not pinn.model_dir.is_relative_to(bnn.model_dir)

    def test_bnn_section_does_not_repeat_the_shared_paths(self) -> None:
        """D5-2: data and the PINN checkpoint are read from pinn:, not duplicated."""
        document = yaml.safe_load((REPO_ROOT / "params.yaml").read_text(encoding="utf-8"))
        assert "data_dir" not in document["bnn"]
        assert "pinn_model_dir" not in document["bnn"]
        # F5-M4: la seccion es la union de las vistas de los stages que la leen.
        assert set(document["bnn"]) == set(BnnTrainParams.__dataclass_fields__) | set(
            BnnCalibrationParams.__dataclass_fields__
        )


# ----------------------------------------------------------------------
# Vista de calibration_check (F5-M4)
# ----------------------------------------------------------------------


def _calibration_section(**overrides: Any) -> dict[str, Any]:
    """Return a bnn: section with the calibration key added and some keys replaced."""
    section = _train_section(calibration_metrics_path="metrics/bnn_calibration_metrics.json")
    section.update(overrides)
    return section


def _load_calibration(tmp_path: Path, **overrides: Any) -> BnnCalibrationParams:
    """Load the calibration view of a bnn: section with some keys replaced."""
    path = _write(tmp_path / "p.yaml", {"bnn": _calibration_section(**overrides)})
    return load_bnn_calibration_params(path)


class TestCalibrationParams:
    """The keys of bnn: that calibration_check reads (stage evaluate_bnn)."""

    def test_typed_values(self, tmp_path: Path) -> None:
        assert _load_calibration(tmp_path) == BnnCalibrationParams(
            num_threads=2,
            alpha=0.1,
            model_dir=Path("models/bnn/candidate"),
            calibration_metrics_path=Path("metrics/bnn_calibration_metrics.json"),
        )

    def test_reads_only_its_keys(self, tmp_path: Path) -> None:
        """The training keys may be absent: the view does not read them."""
        section = {
            "num_threads": 1,
            "alpha": 0.05,
            "model_dir": "m",
            "calibration_metrics_path": "c.json",
        }
        params = load_bnn_calibration_params(_write(tmp_path / "p.yaml", {"bnn": section}))
        assert params.alpha == pytest.approx(0.05)

    @pytest.mark.parametrize(
        "key", ["num_threads", "alpha", "model_dir", "calibration_metrics_path"]
    )
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        section = _calibration_section()
        del section[key]
        with pytest.raises(KeyError, match=f"bnn.{key}"):
            load_bnn_calibration_params(_write(tmp_path / "p.yaml", {"bnn": section}))

    @pytest.mark.parametrize(("key", "value"), [("num_threads", 0), ("alpha", 0.0), ("alpha", 1.0)])
    def test_out_of_range(self, tmp_path: Path, key: str, value: Any) -> None:
        with pytest.raises(ValueError, match=key):
            _load_calibration(tmp_path, **{key: value})

    def test_metrics_cannot_live_inside_the_model_dir(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="lies inside"):
            _load_calibration(tmp_path, calibration_metrics_path="models/bnn/candidate/c.json")

    @pytest.mark.parametrize("read", ["data_dir", "model_dir"])
    def test_metrics_cannot_nest_with_what_it_reads(self, read: str) -> None:
        params = BnnCalibrationParams(
            num_threads=1,
            alpha=0.05,
            model_dir=Path("models/bnn/candidate"),
            calibration_metrics_path=Path("shared/c.json"),
        )
        paths = {"data_dir": Path("data/sim"), "model_dir": Path("models/pinn")}
        paths[read] = Path("shared")
        with pytest.raises(ValueError, match=f"pinn.{read}"):
            check_calibration_apart(params, BnnPinnInputs(**paths))

    def test_apart_paths_pass(self) -> None:
        params = BnnCalibrationParams(
            num_threads=1,
            alpha=0.05,
            model_dir=Path("models/bnn/candidate"),
            calibration_metrics_path=Path("metrics/c.json"),
        )
        check_calibration_apart(
            params, BnnPinnInputs(data_dir=Path("data/sim"), model_dir=Path("models/pinn"))
        )
