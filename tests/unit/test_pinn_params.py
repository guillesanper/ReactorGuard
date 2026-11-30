"""Unit tests for ml.training.pinn_params.

Este modulo es lo que hace efectivos los `params:` de pinn: en dvc.yaml. Los tests
cubren que la seccion real de params.yaml se resuelva, que cada clave que el stage
prepare_sim declara exista y la lea el loader, y que cada valor fuera de rango falle
al cargar con un mensaje que nombre la clave.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from ml.training.pinn_params import (
    DEFAULT_PARAMS_PATH,
    LATENCY_ENVIRONMENTS,
    SAFETY_RULE_MODES,
    PinnExplainParams,
    PinnGridParams,
    PinnLatencyParams,
    PinnParams,
    PinnPhysicsParams,
    PinnSafetyParams,
    PinnTrainParams,
    load_pinn_explain_params,
    load_pinn_grid_params,
    load_pinn_latency_params,
    load_pinn_params,
    load_pinn_physics_params,
    load_pinn_safety_params,
    load_pinn_train_params,
)
from tests.support.sim_frames import REPO_ROOT, pinn_train_section


def pinn_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid pinn: section with some keys replaced."""
    section: dict[str, Any] = {
        "data_dir": "data/processed/sim_pinn",
        "metrics_path": "metrics/sim_pinn_metrics.json",
        "val_runs_per_scenario": 1,
        "test_runs_per_scenario": 1,
    }
    section.update(overrides)
    return section


def _write(path: Path, document: Any) -> Path:
    """Write a params file holding the given document."""
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _load(tmp_path: Path, **overrides: Any) -> PinnParams:
    """Load a pinn: section with some keys replaced."""
    return load_pinn_params(_write(tmp_path / "p.yaml", {"pinn": pinn_section(**overrides)}))


class TestLoadValidParams:
    """A valid section resolves to typed values."""

    def test_returns_typed_params(self, tmp_path: Path) -> None:
        """Paths become Path and counts int."""
        params = _load(tmp_path)
        assert params == PinnParams(
            data_dir=Path("data/processed/sim_pinn"),
            metrics_path=Path("metrics/sim_pinn_metrics.json"),
            val_runs_per_scenario=1,
            test_runs_per_scenario=1,
        )

    def test_integral_float_is_accepted(self, tmp_path: Path) -> None:
        """A YAML 2.0 is the integer 2."""
        params = _load(tmp_path, val_runs_per_scenario=2.0)
        assert params.val_runs_per_scenario == 2
        assert isinstance(params.val_runs_per_scenario, int)

    def test_min_runs_per_scenario_keeps_one_train_run(self, tmp_path: Path) -> None:
        """A scenario needs val + test + 1 runs."""
        params = _load(tmp_path, val_runs_per_scenario=2, test_runs_per_scenario=3)
        assert params.min_runs_per_scenario == 6

    def test_unrelated_sections_are_ignored(self, tmp_path: Path) -> None:
        """Only pinn: is read."""
        path = _write(tmp_path / "p.yaml", {"pinn": pinn_section(), "training": {"seed": 1}})
        assert load_pinn_params(path).test_runs_per_scenario == 1


class TestMissingInput:
    """Missing files, sections and keys fail loudly."""

    def test_missing_file(self, tmp_path: Path) -> None:
        """A missing params file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Params file not found"):
            load_pinn_params(tmp_path / "absent.yaml")

    def test_missing_section(self, tmp_path: Path) -> None:
        """A file without pinn: names the section."""
        path = _write(tmp_path / "p.yaml", {"training": {"seed": 42}})
        with pytest.raises(KeyError, match="'pinn:'"):
            load_pinn_params(path)

    def test_empty_file(self, tmp_path: Path) -> None:
        """An empty file is a missing section."""
        path = tmp_path / "p.yaml"
        path.write_text("", encoding="utf-8")
        with pytest.raises(KeyError, match="'pinn:'"):
            load_pinn_params(path)

    def test_section_must_be_a_mapping(self, tmp_path: Path) -> None:
        """A scalar section is rejected."""
        path = _write(tmp_path / "p.yaml", {"pinn": "data"})
        with pytest.raises(TypeError, match="must be a mapping"):
            load_pinn_params(path)

    @pytest.mark.parametrize(
        "key", ["data_dir", "metrics_path", "val_runs_per_scenario", "test_runs_per_scenario"]
    )
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """The error carries the full key."""
        section = pinn_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_params(path)


class TestValueRanges:
    """Out-of-range values fail at load time naming the key."""

    @pytest.mark.parametrize("value", [0, -1, 1.5, "two", None, True, float("inf"), [1]])
    @pytest.mark.parametrize("key", ["val_runs_per_scenario", "test_runs_per_scenario"])
    def test_counts_must_be_positive_integers(self, tmp_path: Path, key: str, value: Any) -> None:
        """Zero, negatives, fractions, booleans and non-numbers are rejected."""
        with pytest.raises(ValueError, match=f"'pinn.{key}' must be a positive integer"):
            _load(tmp_path, **{key: value})

    @pytest.mark.parametrize("value", ["", "   ", 3, None])
    @pytest.mark.parametrize("key", ["data_dir", "metrics_path"])
    def test_paths_must_be_non_empty_strings(self, tmp_path: Path, key: str, value: Any) -> None:
        """An empty or non-string path is rejected."""
        with pytest.raises(ValueError, match=f"'pinn.{key}' must be a non-empty path"):
            _load(tmp_path, **{key: value})

    def test_metrics_cannot_live_inside_the_data_dir(self, tmp_path: Path) -> None:
        """Two DVC outs cannot nest."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load(tmp_path, metrics_path="data/processed/sim_pinn/metrics.json")

    def test_sibling_directory_with_common_prefix_is_not_nested(self, tmp_path: Path) -> None:
        """sim_pinn_metrics is a sibling of sim_pinn, not a child."""
        params = _load(tmp_path, metrics_path="data/processed/sim_pinn_metrics.json")
        assert params.metrics_path == Path("data/processed/sim_pinn_metrics.json")


class TestRepositoryParams:
    """The versioned params.yaml and dvc.yaml agree with the loader."""

    def test_repository_section_resolves(self) -> None:
        """params.yaml carries every key the loader requires (D4-7: 1 val + 1 test run)."""
        params = load_pinn_params(REPO_ROOT / DEFAULT_PARAMS_PATH)
        assert params.data_dir == Path("data/processed/sim_pinn")
        assert params.metrics_path == Path("metrics/sim_pinn_metrics.json")
        assert (params.val_runs_per_scenario, params.test_runs_per_scenario) == (1, 1)

    def test_prepare_sim_declares_exactly_the_keys_it_reads(self) -> None:
        """Every pinn.* param of the stage is a loader field and vice versa."""
        stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
        stage = stages["prepare_sim"]
        declared = {p.split(".", 1)[1] for p in stage["params"] if p.startswith("pinn.")}
        assert declared == set(PinnParams.__dataclass_fields__)

    def test_prepare_sim_outs_match_the_params(self) -> None:
        """The stage writes where params.yaml says."""
        stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
        stage = stages["prepare_sim"]
        params = load_pinn_params(REPO_ROOT / DEFAULT_PARAMS_PATH)
        assert stage["outs"] == [params.data_dir.as_posix()]
        assert [next(iter(m)) for m in stage["metrics"]] == [params.metrics_path.as_posix()]


# ----------------------------------------------------------------------
# Stage train (F4-M3): load_pinn_train_params
# ----------------------------------------------------------------------


def _train_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid pinn: section for the train stage with relative paths."""
    section = pinn_train_section(Path("work"))
    section.update(
        data_dir="data/processed/sim_pinn",
        model_dir="models/pinn/candidate",
        train_metrics_path="metrics/pinn_train_metrics.json",
        mlflow_tracking_uri="sqlite:///mlruns/mlflow.db",
    )
    section.update(overrides)
    return section


def _load_train(tmp_path: Path, **overrides: Any) -> PinnTrainParams:
    path = _write(tmp_path / "p.yaml", {"pinn": _train_section(**overrides)})
    return load_pinn_train_params(path)


class TestTrainParams:
    """The keys of the train stage resolve and fail naming the key."""

    def test_typed_values(self, tmp_path: Path) -> None:
        """Paths are Path, counts int, rates float, the URI a string."""
        params = _load_train(tmp_path, seed=0, curriculum_epochs=0, lr_patience=0.0)
        assert params.data_dir == Path("data/processed/sim_pinn")
        assert params.model_dir == Path("models/pinn/candidate")
        assert (params.seed, params.curriculum_epochs, params.lr_patience) == (0, 0, 0)
        assert isinstance(params.lr_patience, int)
        assert params.learning_rate == 1.0e-2
        assert params.mlflow_tracking_uri == "sqlite:///mlruns/mlflow.db"

    def test_prepare_sim_loader_ignores_the_train_keys(self, tmp_path: Path) -> None:
        """Both views read the same section without interfering."""
        path = _write(tmp_path / "p.yaml", {"pinn": _train_section()})
        assert load_pinn_params(path).val_runs_per_scenario == 1

    @pytest.mark.parametrize("key", sorted(PinnTrainParams.__dataclass_fields__))
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """Every field is required."""
        section = _train_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_train_params(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("num_threads", 0, "positive integer"),
            ("hidden", 2.5, "positive integer"),
            ("batch_size", True, "positive integer"),
            ("seed", -1, "non-negative integer"),
            ("curriculum_epochs", 1.5, "non-negative integer"),
            ("lr_patience", "two", "non-negative integer"),
            ("seed", float("inf"), "non-negative integer"),
            ("dropout", 1.0, r"in \[0, 1\)"),
            ("dropout", -0.1, r"in \[0, 1\)"),
            ("lr_factor", 0.0, r"in \(0, 1\)"),
            ("lr_factor", 1.0, r"in \(0, 1\)"),
            ("learning_rate", 0.0, "> 0"),
            ("min_lr", -1.0e-6, "> 0"),
            ("weight_decay", -0.1, ">= 0"),
            ("lambda_energy", -1.0, ">= 0"),
            ("lambda_mass", float("nan"), "finite"),
            ("learning_rate", "fast", "a number"),
            ("learning_rate", True, "a number"),
            ("mlflow_experiment", "", "non-empty string"),
            ("mlflow_tracking_uri", 3, "non-empty string"),
            ("mlflow_tracking_uri", "mlruns", "sqlite"),
            ("mlflow_tracking_uri", "sqlite:///", "sqlite"),
            ("model_dir", "", "non-empty path"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        """Each invalid value is rejected naming the key."""
        with pytest.raises(ValueError, match=f"'pinn.{key}'.*{message}"):
            _load_train(tmp_path, **{key: value})

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("model_dir", "data/processed/sim_pinn/model"),
            ("train_metrics_path", "models/pinn/candidate/metrics.json"),
        ],
    )
    def test_outs_cannot_nest(self, tmp_path: Path, key: str, value: str) -> None:
        """model_dir, train_metrics_path and data_dir are distinct DVC outs."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load_train(tmp_path, **{key: value})


# ----------------------------------------------------------------------
# Stage evaluate (F4-M4): load_pinn_physics_params
# ----------------------------------------------------------------------


def _physics_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid pinn: section for physics_check with relative paths."""
    section = _train_section(physics_metrics_path="metrics/pinn_physics_metrics.json")
    section.update(overrides)
    return section


def _load_physics(tmp_path: Path, **overrides: Any) -> PinnPhysicsParams:
    path = _write(tmp_path / "p.yaml", {"pinn": _physics_section(**overrides)})
    return load_pinn_physics_params(path)


class TestPhysicsParams:
    """The keys of physics_check resolve and fail naming the key."""

    def test_typed_values(self, tmp_path: Path) -> None:
        """Paths are Path and the thread count int."""
        assert _load_physics(tmp_path, num_threads=2.0) == PinnPhysicsParams(
            data_dir=Path("data/processed/sim_pinn"),
            model_dir=Path("models/pinn/candidate"),
            num_threads=2,
            physics_metrics_path=Path("metrics/pinn_physics_metrics.json"),
        )

    def test_other_views_ignore_the_physics_key(self, tmp_path: Path) -> None:
        """prepare_sim and train read the same section without interfering."""
        path = _write(tmp_path / "p.yaml", {"pinn": _physics_section()})
        assert load_pinn_params(path).test_runs_per_scenario == 1
        assert load_pinn_train_params(path).hidden == 16

    @pytest.mark.parametrize("key", sorted(PinnPhysicsParams.__dataclass_fields__))
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """Every field is required."""
        section = _physics_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_physics_params(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("num_threads", 0, "positive integer"),
            ("num_threads", 1.5, "positive integer"),
            ("physics_metrics_path", "", "non-empty path"),
            ("model_dir", 3, "non-empty path"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        """Each invalid value is rejected naming the key."""
        with pytest.raises(ValueError, match=f"'pinn.{key}'.*{message}"):
            _load_physics(tmp_path, **{key: value})

    @pytest.mark.parametrize(
        "value", ["models/pinn/candidate/physics.json", "data/processed/sim_pinn/physics.json"]
    )
    def test_metrics_cannot_nest(self, tmp_path: Path, value: str) -> None:
        """The metrics file lives outside the model and the data outs."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load_physics(tmp_path, physics_metrics_path=value)


# ----------------------------------------------------------------------
# Rejilla de lambdas (F4-M5): load_pinn_grid_params
# ----------------------------------------------------------------------


def _grid_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid pinn: section for the grid with relative paths."""
    section = _train_section(grid_metrics_path="metrics/pinn_grid.json")
    section.update(overrides)
    return section


def _load_grid(tmp_path: Path, **overrides: Any) -> PinnGridParams:
    path = _write(tmp_path / "p.yaml", {"pinn": _grid_section(**overrides)})
    return load_pinn_grid_params(path)


GRID_KEYS = (
    "grid_lambda_energy",
    "grid_lambda_mass",
    "grid_min_val_satisfaction",
    "grid_seed_repeats",
    "grid_metrics_path",
)


class TestGridParams:
    """The grid keys resolve on top of the train view and fail naming the key."""

    def test_typed_values(self, tmp_path: Path) -> None:
        """Lambdas become float tuples, the train view is embedded."""
        params = _load_grid(tmp_path, grid_lambda_energy=[0, 1000], grid_seed_repeats=3.0)
        assert params.lambda_energy == (0.0, 1000.0)
        assert params.lambda_mass == (0.0, 1.0)
        assert params.min_val_satisfaction == 0.99
        assert params.seed_repeats == 3
        assert params.metrics_path == Path("metrics/pinn_grid.json")
        assert params.train == _load_train(tmp_path)

    def test_real_params_resolve(self) -> None:
        """The section of the repository describes the grid decided in F4-M5."""
        params = load_pinn_grid_params(REPO_ROOT / DEFAULT_PARAMS_PATH)
        assert params.lambda_energy == (0.0, 1.0e3, 1.0e4, 1.0e5)
        assert params.lambda_mass == (0.0, 1.0e3, 1.0e4, 1.0e5)
        assert params.seed_repeats == 3
        assert params.metrics_path == Path("metrics/pinn_grid.json")

    def test_no_stage_declares_the_grid_keys(self) -> None:
        """The grid is outside DVC: no stage depends on its keys."""
        stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
        declared = {str(entry) for stage in stages.values() for entry in stage.get("params", [])}
        assert not {f"pinn.{key}" for key in GRID_KEYS} & declared

    @pytest.mark.parametrize("key", GRID_KEYS)
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """Every grid key is required."""
        section = _grid_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_grid_params(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("grid_lambda_energy", [], "non-empty list"),
            ("grid_lambda_energy", 1.0, "non-empty list"),
            ("grid_lambda_mass", [0.0, -1.0], "non-empty list"),
            ("grid_lambda_mass", [1.0, 1.0], "distinct"),
            ("grid_lambda_mass", [True], "non-empty list"),
            ("grid_lambda_mass", ["1"], "non-empty list"),
            ("grid_lambda_mass", [float("inf")], "non-empty list"),
            ("grid_min_val_satisfaction", 0.0, r"\(0, 1\]"),
            ("grid_min_val_satisfaction", 1.5, r"\(0, 1\]"),
            ("grid_min_val_satisfaction", "x", "number"),
            ("grid_seed_repeats", 0, "positive integer"),
            ("grid_metrics_path", "", "non-empty path"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        """Each invalid value is rejected naming the key."""
        with pytest.raises(ValueError, match=f"'pinn.{key}'.*{message}"):
            _load_grid(tmp_path, **{key: value})

    def test_manifest_cannot_nest_in_the_data(self, tmp_path: Path) -> None:
        """The manifest lives outside the data out."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load_grid(tmp_path, grid_metrics_path="data/processed/sim_pinn/grid.json")

    def test_other_views_ignore_the_grid_keys(self, tmp_path: Path) -> None:
        """prepare_sim, train and physics_check read the same section unaffected."""
        path = _write(tmp_path / "p.yaml", {"pinn": _grid_section()})
        assert load_pinn_params(path).test_runs_per_scenario == 1
        assert load_pinn_train_params(path).hidden == 16
        assert load_pinn_physics_params(path).num_threads == 1


# ----------------------------------------------------------------------
# Stage evaluate (F4-M6): load_pinn_safety_params
# ----------------------------------------------------------------------


def _safety_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid pinn: section for safety_check with relative paths."""
    section = _physics_section(
        safety_tau_percentile=99.9,
        safety_min_val_recall=0.999,
        safety_max_val_fpr=0.05,
        safety_score_weight=0.5,
        safety_rule_mode="voted",
        safety_metrics_path="metrics/pinn_safety_metrics.json",
    )
    section.update(overrides)
    return section


def _load_safety(tmp_path: Path, **overrides: Any) -> PinnSafetyParams:
    path = _write(tmp_path / "p.yaml", {"pinn": _safety_section(**overrides)})
    return load_pinn_safety_params(path)


class TestSafetyParams:
    """The keys of safety_check resolve and fail naming the key."""

    def test_typed_values(self, tmp_path: Path) -> None:
        """Paths are Path, numbers float and the thread count int."""
        assert _load_safety(tmp_path, safety_tau_percentile=100, safety_max_val_fpr=0) == (
            PinnSafetyParams(
                data_dir=Path("data/processed/sim_pinn"),
                model_dir=Path("models/pinn/candidate"),
                num_threads=1,
                safety_tau_percentile=100.0,
                safety_min_val_recall=0.999,
                safety_max_val_fpr=0.0,
                safety_score_weight=0.5,
                safety_rule_mode="voted",
                safety_metrics_path=Path("metrics/pinn_safety_metrics.json"),
            )
        )

    def test_modes(self, tmp_path: Path) -> None:
        """Both modes are accepted."""
        assert SAFETY_RULE_MODES == ("voted", "per_channel")
        assert _load_safety(tmp_path, safety_rule_mode="per_channel").safety_rule_mode == (
            "per_channel"
        )

    def test_repository_values(self) -> None:
        """The versioned params.yaml carries the values decided in F4-M6."""
        assert load_pinn_safety_params(REPO_ROOT / "params.yaml") == PinnSafetyParams(
            data_dir=Path("data/processed/sim_pinn"),
            model_dir=Path("models/pinn/candidate"),
            num_threads=4,
            safety_tau_percentile=99.9,
            safety_min_val_recall=0.999,
            safety_max_val_fpr=0.05,
            safety_score_weight=0.5,
            safety_rule_mode="voted",
            safety_metrics_path=Path("metrics/pinn_safety_metrics.json"),
        )

    def test_fixture_section_resolves(self, tmp_path: Path) -> None:
        """tests/support carries the safety keys too."""
        path = _write(tmp_path / "p.yaml", {"pinn": pinn_train_section(tmp_path)})
        assert load_pinn_safety_params(path).safety_rule_mode == "voted"

    @pytest.mark.parametrize("key", sorted(PinnSafetyParams.__dataclass_fields__))
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """Every field is required."""
        section = _safety_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_safety_params(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("safety_tau_percentile", 0, r"in \(0, 100\]"),
            ("safety_tau_percentile", 100.5, r"in \(0, 100\]"),
            ("safety_min_val_recall", 0.0, r"in \(0, 1\]"),
            ("safety_min_val_recall", 1.01, r"in \(0, 1\]"),
            ("safety_max_val_fpr", -0.01, r"in \[0, 1\]"),
            ("safety_max_val_fpr", 1.5, r"in \[0, 1\]"),
            ("safety_score_weight", 0.0, r"in \(0, 1\)"),
            ("safety_score_weight", 1.0, r"in \(0, 1\)"),
            ("safety_score_weight", "half", "number"),
            ("safety_rule_mode", "majority", "one of"),
            ("safety_metrics_path", "", "non-empty path"),
            ("num_threads", 0, "positive integer"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        """Each invalid value is rejected naming the key."""
        with pytest.raises(ValueError, match=f"'pinn.{key}'.*{message}"):
            _load_safety(tmp_path, **{key: value})

    @pytest.mark.parametrize(
        "value", ["models/pinn/candidate/safety.json", "data/processed/sim_pinn/safety.json"]
    )
    def test_metrics_cannot_nest(self, tmp_path: Path, value: str) -> None:
        """The metrics file lives outside the model and the data outs."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load_safety(tmp_path, safety_metrics_path=value)

    def test_other_views_ignore_the_safety_keys(self, tmp_path: Path) -> None:
        """prepare_sim, train and physics_check read the same section unaffected."""
        path = _write(tmp_path / "p.yaml", {"pinn": _safety_section()})
        assert load_pinn_params(path).test_runs_per_scenario == 1
        assert load_pinn_train_params(path).hidden == 16
        assert load_pinn_physics_params(path).num_threads == 1


# ----------------------------------------------------------------------
# SHAP y latencia (F4-M7): load_pinn_explain_params y load_pinn_latency_params
# ----------------------------------------------------------------------

EXPLAIN_KEYS = (
    "explain_background",
    "explain_instances",
    "explain_nsamples",
    "explain_reference_nsamples",
    "explain_top_k",
    "explain_metrics_path",
)
LATENCY_KEYS = (
    "latency_n_instants",
    "latency_warmup",
    "latency_repeats",
    "latency_threads",
    "latency_environment",
    "latency_metrics_path",
)


def _m7_section(**overrides: Any) -> dict[str, Any]:
    """Return a valid pinn: section for explain and the latency benchmark."""
    section = _safety_section(
        num_threads=4,
        explain_background=100,
        explain_instances=50,
        explain_nsamples=[50, 100, 200, 500],
        explain_reference_nsamples=2000,
        explain_top_k=3,
        explain_metrics_path="metrics/pinn_explain.json",
        latency_n_instants=10000,
        latency_warmup=500,
        latency_repeats=3,
        latency_threads=[1, 4],
        latency_environment="local-cpu",
        latency_metrics_path="metrics/pinn_latency.json",
    )
    section.update(overrides)
    return section


def _load_explain(tmp_path: Path, **overrides: Any) -> PinnExplainParams:
    path = _write(tmp_path / "p.yaml", {"pinn": _m7_section(**overrides)})
    return load_pinn_explain_params(path)


def _load_latency(tmp_path: Path, **overrides: Any) -> PinnLatencyParams:
    path = _write(tmp_path / "p.yaml", {"pinn": _m7_section(**overrides)})
    return load_pinn_latency_params(path)


class TestExplainParams:
    """The explain_* keys resolve and fail naming the key."""

    def test_typed_values(self, tmp_path: Path) -> None:
        """Integers, an increasing tuple and paths."""
        assert _load_explain(tmp_path) == PinnExplainParams(
            data_dir=Path("data/processed/sim_pinn"),
            model_dir=Path("models/pinn/candidate"),
            num_threads=4,
            seed=42,
            background=100,
            instances=50,
            nsamples=(50, 100, 200, 500),
            reference_nsamples=2000,
            top_k=3,
            metrics_path=Path("metrics/pinn_explain.json"),
        )

    def test_repository_values(self) -> None:
        """The versioned params.yaml carries the values decided in F4-M7."""
        assert load_pinn_explain_params(REPO_ROOT / "params.yaml") == _load_explain_repo()

    def test_fixture_section_resolves(self, tmp_path: Path) -> None:
        """tests/support carries the explain keys too."""
        path = _write(tmp_path / "p.yaml", {"pinn": pinn_train_section(tmp_path)})
        assert load_pinn_explain_params(path).top_k == 3

    @pytest.mark.parametrize("key", EXPLAIN_KEYS)
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """Every explain key is required."""
        section = _m7_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_explain_params(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("explain_background", 0, "positive integer"),
            ("explain_instances", -1, "positive integer"),
            ("explain_nsamples", [], "non-empty list"),
            ("explain_nsamples", 50, "non-empty list"),
            ("explain_nsamples", [50, 50], "distinct"),
            ("explain_nsamples", [0, 50], "positive"),
            ("explain_nsamples", [50.0], "integers"),
            ("explain_nsamples", [True], "integers"),
            ("explain_nsamples", [200, 100], "increasing"),
            ("explain_reference_nsamples", 500, "greater than"),
            ("explain_top_k", 0, "positive integer"),
            ("explain_metrics_path", "", "non-empty path"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        """Each invalid value is rejected naming the key."""
        with pytest.raises(ValueError, match=f"'pinn.{key}'.*{message}"):
            _load_explain(tmp_path, **{key: value})

    def test_metrics_cannot_nest(self, tmp_path: Path) -> None:
        """The metrics file lives outside the model out."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load_explain(tmp_path, explain_metrics_path="models/pinn/candidate/x.json")


def _load_explain_repo() -> PinnExplainParams:
    """Return the explain view the repository must resolve to."""
    return PinnExplainParams(
        data_dir=Path("data/processed/sim_pinn"),
        model_dir=Path("models/pinn/candidate"),
        num_threads=4,
        seed=42,
        background=100,
        instances=50,
        nsamples=(50, 100, 200, 500),
        reference_nsamples=2000,
        top_k=3,
        metrics_path=Path("metrics/pinn_explain.json"),
    )


class TestLatencyParams:
    """The latency_* keys resolve on top of the safety view and fail naming the key."""

    def test_typed_values(self, tmp_path: Path) -> None:
        """The safety view is embedded; threads are a tuple."""
        params = _load_latency(tmp_path, latency_warmup=0)
        assert params.safety == load_pinn_safety_params(tmp_path / "p.yaml")
        assert (params.n_instants, params.warmup, params.repeats) == (10000, 0, 3)
        assert params.threads == (1, 4)
        assert params.environment == "local-cpu"
        assert params.metrics_path == Path("metrics/pinn_latency.json")

    def test_environments(self, tmp_path: Path) -> None:
        """Only local-cpu decides; the container label is accepted."""
        assert LATENCY_ENVIRONMENTS == ("local-cpu", "container")
        assert _load_latency(tmp_path, latency_environment="container").environment == (
            "container"
        )

    def test_repository_values(self) -> None:
        """The versioned params.yaml carries the values decided in F4-M7."""
        params = load_pinn_latency_params(REPO_ROOT / "params.yaml")
        assert params.safety == load_pinn_safety_params(REPO_ROOT / "params.yaml")
        assert (params.n_instants, params.warmup, params.repeats) == (10000, 500, 3)
        assert params.threads == (1, 4)
        assert params.environment == "local-cpu"
        assert params.metrics_path == Path("metrics/pinn_latency.json")

    def test_fixture_section_resolves(self, tmp_path: Path) -> None:
        """tests/support carries the latency keys too."""
        path = _write(tmp_path / "p.yaml", {"pinn": pinn_train_section(tmp_path)})
        assert load_pinn_latency_params(path).threads == (1,)

    def test_no_stage_declares_the_m7_keys(self) -> None:
        """SHAP and latency are outside DVC: no stage depends on their keys."""
        stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
        declared = {str(entry) for stage in stages.values() for entry in stage.get("params", [])}
        assert not {f"pinn.{key}" for key in (*EXPLAIN_KEYS, *LATENCY_KEYS)} & declared

    @pytest.mark.parametrize("key", LATENCY_KEYS)
    def test_missing_key_names_the_key(self, tmp_path: Path, key: str) -> None:
        """Every latency key is required."""
        section = _m7_section()
        del section[key]
        path = _write(tmp_path / "p.yaml", {"pinn": section})
        with pytest.raises(KeyError, match=f"'pinn.{key}'"):
            load_pinn_latency_params(path)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("latency_n_instants", 0, "positive integer"),
            ("latency_warmup", -1, "non-negative integer"),
            ("latency_repeats", 0, "positive integer"),
            ("latency_threads", [1], "must include num_threads"),
            ("latency_threads", [4, 4], "distinct"),
            ("latency_threads", "4", "non-empty list"),
            ("latency_environment", "cluster", "one of"),
            ("latency_environment", "", "non-empty string"),
            ("latency_metrics_path", "", "non-empty path"),
        ],
    )
    def test_out_of_range_values(self, tmp_path: Path, key: str, value: Any, message: str) -> None:
        """Each invalid value is rejected naming the key."""
        with pytest.raises(ValueError, match=f"'pinn.{key}'.*{message}"):
            _load_latency(tmp_path, **{key: value})

    def test_metrics_cannot_nest(self, tmp_path: Path) -> None:
        """The metrics file lives outside the data out."""
        with pytest.raises(ValueError, match="no pueden anidarse"):
            _load_latency(tmp_path, latency_metrics_path="data/processed/sim_pinn/l.json")

    def test_other_views_ignore_the_m7_keys(self, tmp_path: Path) -> None:
        """The DVC views read the same section unaffected."""
        path = _write(tmp_path / "p.yaml", {"pinn": _m7_section()})
        assert load_pinn_params(path).test_runs_per_scenario == 1
        assert load_pinn_physics_params(path).num_threads == 4
        assert load_pinn_safety_params(path).safety_rule_mode == "voted"
