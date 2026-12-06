"""Unit tests for ml.training.train_bnn (stage train_bnn, F5-M2).

Los entrenamientos corren sobre las particiones pequenas de
`tests/support/sim_frames.py` (6 runs de 24 instantes) con una BNN de 8 neuronas y
K = 4: cada uno tarda decimas de segundo. La PINN de la que sale el z-score (D5-2) es
una red sin entrenar guardada con el contrato de la Fase 4, pero con un z-score
desplazado a proposito para comprobar que la BNN usa el del checkpoint y no lo
reajusta. MLflow usa un store sqlite temporal compartido por el modulo.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import runpy
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from ml.models.bnn import BayesianMLP, make_noise_bank
from ml.models.pinn import ReactorPINN
from ml.training import train_bnn as module
from ml.training.bnn_params import (
    BnnPinnInputs,
    BnnTrainParams,
    check_outs_apart,
    load_bnn_pinn_inputs,
    load_bnn_train_params,
)
from ml.training.checkpoint import save_checkpoint
from ml.training.pinn_data import CONTEXT_NAMES, NormalizationStats, fit_normalization
from ml.training.train_bnn import (
    CARD_FILE,
    MODEL_FILE,
    BankEvaluation,
    BnnEpochRecord,
    BnnFitResult,
    MlflowBnnRunLogger,
    NullBnnRunLogger,
    checkpoint_document,
    evaluate_with_bank,
    load_bnn_checkpoint,
    load_bnn_data,
    main,
    pinn_gaussian_baseline,
    run_bnn_training,
    save_bnn_checkpoint,
)
from tests.support.import_graph import repo_imports
from tests.support.sim_frames import (
    REPO_ROOT,
    build_catalog,
    pinn_partitions,
    sim_section,
    write_pinn_partitions,
)

PINN_SHIFT = 0.25
"""Desplazamiento de la media del z-score guardado en la PINN de prueba."""


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the small partitions once per module."""
    return write_pinn_partitions(tmp_path_factory.mktemp("data") / "sim_pinn", pinn_partitions())


@pytest.fixture(scope="module")
def pinn_dir(tmp_path_factory: pytest.TempPathFactory, data_dir: Path) -> Path:
    """Save an untrained PINN whose z-score is the train fit shifted by PINN_SHIFT."""
    import pandas as pd

    frame = pd.read_parquet(data_dir / "train.parquet")
    catalog = build_catalog()
    fitted = fit_normalization(frame, catalog.tags, catalog.roles)
    stats = dataclasses.replace(
        fitted,
        sensor_mean=tuple(
            m + PINN_SHIFT * s for m, s in zip(fitted.sensor_mean, fitted.sensor_std, strict=True)
        ),
    )
    torch.manual_seed(0)
    pinn = ReactorPINN(n_sensors=len(catalog.tags), hidden=8, n_hidden=1, dropout=0.0)
    model_dir = tmp_path_factory.mktemp("pinn") / "candidate"
    save_checkpoint(model_dir / "model.pt", pinn, stats)
    return model_dir


@pytest.fixture(scope="module")
def mlflow_uri(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Return a sqlite store shared by the MLflow tests of the module."""
    store = tmp_path_factory.mktemp("mlflow") / "mlruns" / "mlflow.db"
    return f"sqlite:///{store.as_posix()}"


def bnn_section(work_dir: Path, **overrides: Any) -> dict[str, Any]:
    """Return a bnn: section for a tiny training under work_dir."""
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
        "mlflow_tracking_uri": f"sqlite:///{(work_dir / 'mlruns' / 'mlflow.db').as_posix()}",
        "mlflow_experiment": "test-bnn",
    }
    section.update(overrides)
    return section


def write_params(work_dir: Path, data_dir: Path, pinn_dir: Path, **overrides: Any) -> Path:
    """Write params.yaml with simulation:, the two pinn: keys and a tiny bnn: section."""
    work_dir.mkdir(parents=True, exist_ok=True)
    document = {
        "simulation": sim_section(work_dir),
        "pinn": {"data_dir": str(data_dir), "model_dir": str(pinn_dir)},
        "bnn": bnn_section(work_dir, **overrides),
    }
    path = work_dir / "params.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path


def _setup(
    work_dir: Path, data_dir: Path, pinn_dir: Path, **overrides: Any
) -> tuple[Path, BnnTrainParams, BnnPinnInputs]:
    path = write_params(work_dir, data_dir, pinn_dir, **overrides)
    return path, load_bnn_train_params(path), load_bnn_pinn_inputs(path)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RecordingLogger:
    """BnnRunLogger that keeps everything it receives."""

    def __init__(self) -> None:
        self.params: dict[str, str] = {}
        self.epochs: list[BnnEpochRecord] = []
        self.summary: dict[str, float] = {}
        self.tags: dict[str, str] = {}
        self.artifacts: list[Path] = []

    def log_params(self, params: Mapping[str, str]) -> None:
        self.params.update(params)

    def log_epoch(self, record: BnnEpochRecord) -> None:
        self.epochs.append(record)

    def log_summary(self, metrics: Mapping[str, float], tags: Mapping[str, str]) -> None:
        self.summary.update(metrics)
        self.tags.update(tags)

    def log_artifacts(self, paths: Sequence[Path]) -> None:
        self.artifacts.extend(paths)


# ----------------------------------------------------------------------
# Parametros y datos
# ----------------------------------------------------------------------


class TestInputs:
    """pinn.data_dir and pinn.model_dir, and nothing else of pinn:."""

    def test_reads_only_the_two_keys(self, tmp_path: Path) -> None:
        """Other pinn: keys may be absent or invalid."""
        path = tmp_path / "p.yaml"
        path.write_text(
            yaml.safe_dump({"pinn": {"data_dir": "d", "model_dir": "m", "seed": "no"}}),
            encoding="utf-8",
        )
        assert load_bnn_pinn_inputs(path) == BnnPinnInputs(Path("d"), Path("m"))

    def test_missing_key_and_nesting(self, tmp_path: Path) -> None:
        """pinn.<key> messages from pinn_params."""
        path = tmp_path / "p.yaml"
        path.write_text(yaml.safe_dump({"pinn": {"data_dir": "d"}}), encoding="utf-8")
        with pytest.raises(KeyError, match="pinn.model_dir"):
            load_bnn_pinn_inputs(path)
        path.write_text(
            yaml.safe_dump({"pinn": {"data_dir": "d", "model_dir": "d/m"}}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="pinn.model_dir"):
            load_bnn_pinn_inputs(path)
        path.write_text(
            yaml.safe_dump({"pinn": {"data_dir": "", "model_dir": "m"}}), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="pinn.data_dir"):
            load_bnn_pinn_inputs(path)

    @pytest.mark.parametrize(
        ("key", "value"),
        [("model_dir", "data/sim/bnn"), ("train_metrics_path", "models/pinn/m.json")],
    )
    def test_outs_apart_from_what_it_reads(self, tmp_path: Path, key: str, value: str) -> None:
        """BNN outs cannot nest with pinn.data_dir or pinn.model_dir."""
        params = load_bnn_train_params(
            write_params(tmp_path, Path("data/sim"), Path("models/pinn"), **{key: value})
        )
        with pytest.raises(ValueError, match="nest"):
            check_outs_apart(params, BnnPinnInputs(Path("data/sim"), Path("models/pinn")))


class TestData:
    """Pairs with the PINN z-score (D5-2)."""

    def test_uses_the_checkpoint_zscore(
        self, tmp_path: Path, data_dir: Path, pinn_dir: Path
    ) -> None:
        """The shifted checkpoint stats are used, not a fresh fit."""
        path, _, inputs = _setup(tmp_path, data_dir, pinn_dir)
        data = load_bnn_data(path, inputs)
        assert len(data.train) > 0 and len(data.val) > 0
        assert data.stats == data.pinn.stats
        assert data.train.inputs.shape[1] == len(data.stats.tags) + len(CONTEXT_NAMES)
        # Con la media desplazada PINN_SHIFT desviaciones, el z-score medio de los
        # sensores de train ronda -PINN_SHIFT (un ajuste nuevo daria ~0).
        mean = float(data.train.targets.mean())
        assert mean == pytest.approx(-PINN_SHIFT, abs=0.1)
        assert set(data.digests) == {
            "assignment.json",
            "pinn/model.pt",
            "train.parquet",
            "val.parquet",
        }
        assert data.pinn_sha256 == _digest(pinn_dir / "model.pt")

    def test_tag_mismatch(self, tmp_path: Path, data_dir: Path, pinn_dir: Path) -> None:
        """Checkpoint, catalog and assignment must share the sensor order."""
        other = tmp_path / "pinn2"
        loaded = module.load_checkpoint(pinn_dir / "model.pt")
        stats = dataclasses.replace(loaded.stats, tags=tuple(reversed(loaded.stats.tags)))
        save_checkpoint(other / "model.pt", loaded.model, stats)
        path, _, inputs = _setup(tmp_path, data_dir, other)
        with pytest.raises(ValueError, match="sensor order"):
            load_bnn_data(path, inputs)

    def test_missing_files(self, tmp_path: Path, data_dir: Path, pinn_dir: Path) -> None:
        """Missing assignment, partition or checkpoint."""
        empty = tmp_path / "empty"
        empty.mkdir()
        path, _, inputs = _setup(tmp_path / "a", empty, pinn_dir)
        with pytest.raises(FileNotFoundError, match="prepare_sim"):
            load_bnn_data(path, inputs)
        partial = tmp_path / "partial"
        partial.mkdir()
        (partial / "assignment.json").write_bytes((data_dir / "assignment.json").read_bytes())
        (partial / "train.parquet").write_bytes((data_dir / "train.parquet").read_bytes())
        path, _, inputs = _setup(tmp_path / "b", partial, pinn_dir)
        with pytest.raises(FileNotFoundError, match="val.parquet"):
            load_bnn_data(path, inputs)
        path, _, inputs = _setup(tmp_path / "c", data_dir, tmp_path / "nopinn")
        with pytest.raises(FileNotFoundError, match="Checkpoint"):
            load_bnn_data(path, inputs)

    def test_no_trainable_pairs(self, tmp_path: Path, data_dir: Path, pinn_dir: Path) -> None:
        """A partition without trainable pairs is rejected."""
        import pandas as pd

        copy = tmp_path / "copy"
        copy.mkdir()
        for name in ("assignment.json", "train.parquet"):
            (copy / name).write_bytes((data_dir / name).read_bytes())
        val = pd.read_parquet(data_dir / "val.parquet")
        val["trainable_pair"] = False
        val.to_parquet(copy / "val.parquet", index=False)
        path, _, inputs = _setup(tmp_path, copy, pinn_dir)
        with pytest.raises(ValueError, match="trainable pairs"):
            load_bnn_data(path, inputs)


# ----------------------------------------------------------------------
# Evaluacion y linea base
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded(tmp_path_factory: pytest.TempPathFactory, data_dir: Path, pinn_dir: Path) -> Any:
    work = tmp_path_factory.mktemp("loaded")
    path, _, inputs = _setup(work, data_dir, pinn_dir)
    return load_bnn_data(path, inputs)


def _small_bnn(n_sensors: int, samples: int = 4) -> tuple[BayesianMLP, tuple[torch.Tensor, ...]]:
    model = BayesianMLP(n_sensors=n_sensors, hidden=8, n_hidden=2, posterior_rho_init=-2.0)
    model.reset_parameters(torch.Generator().manual_seed(0))
    return model, make_noise_bank(model, samples, torch.Generator().manual_seed(1))


class TestEvaluation:
    """Bank evaluation of a partition."""

    def test_chunks_do_not_change_the_result(self, loaded: Any) -> None:
        """Same figures with tiny and whole chunks; mixture NLL <= expected NLL."""
        model, bank = _small_bnn(loaded.val.n_sensors)
        whole = evaluate_with_bank(model, bank, loaded.val)
        pieces = evaluate_with_bank(model, bank, loaded.val, chunk=5)
        for key, value in dataclasses.asdict(whole).items():
            assert getattr(pieces, key) == pytest.approx(value, rel=1e-6)
        assert whole.nll_mixture <= whole.nll_expected + 1e-9
        assert whole.mean_aleatoric_std <= whole.mean_std
        assert whole.mean_std <= whole.mean_aleatoric_std + whole.mean_epistemic_std
        assert model.training

    def test_matches_a_direct_computation(self, loaded: Any) -> None:
        """Predictive NLL and MSE from model.predictive."""
        model, bank = _small_bnn(loaded.val.n_sensors)
        model.eval()
        result = evaluate_with_bank(model, bank, loaded.val)
        with torch.no_grad():
            pred = model.predictive(loaded.val.inputs, bank)
            y = loaded.val.targets
            nll = module.gaussian_nll(y, pred.mean, pred.std).sum(1).mean()
        assert result.nll_predictive == pytest.approx(float(nll), rel=1e-5)
        assert result.mse == pytest.approx(float(((y - pred.mean) ** 2).mean()), rel=1e-5)
        assert result.mean_std == pytest.approx(float(pred.std.mean()), rel=1e-5)
        assert not model.training

    def test_rejects_empty_and_bad_chunk(self, loaded: Any) -> None:
        """At least one pair and chunk >= 1."""
        model, bank = _small_bnn(loaded.val.n_sensors)
        with pytest.raises(ValueError, match="chunk"):
            evaluate_with_bank(model, bank, loaded.val, chunk=0)
        empty = dataclasses.replace(
            loaded.val,
            inputs=loaded.val.inputs[:0],
            targets=loaded.val.targets[:0],
        )
        with pytest.raises(ValueError, match="needs pairs"):
            evaluate_with_bank(model, bank, empty)

    def test_pinn_gaussian_baseline(self, loaded: Any) -> None:
        """s = RMS of the train residual per sensor; NLL and MSE on val."""
        baseline = pinn_gaussian_baseline(loaded.pinn, loaded.train, loaded.val)
        with torch.no_grad():
            residual = (loaded.train.targets - loaded.pinn.model(loaded.train.inputs)).double()
            prediction = loaded.pinn.model(loaded.val.inputs).double()
        rms = residual.pow(2).mean(0).sqrt()
        assert baseline.train_rms == pytest.approx(tuple(float(v) for v in rms))
        z = (loaded.val.targets.double() - prediction) / rms
        nll = (0.5 * torch.log(2 * torch.pi * rms**2) + 0.5 * z**2).sum(1).mean()
        assert baseline.val_nll == pytest.approx(float(nll))
        assert baseline.val_mse > 0.0


# ----------------------------------------------------------------------
# Loop con evaluacion guionizada
# ----------------------------------------------------------------------


def _scripted(values: Sequence[float]) -> Iterator[BankEvaluation]:
    for value in values:
        yield BankEvaluation(value, value, value, value, 1.0, 1.0, 0.0)


class TestScriptedLoop:
    """Early stopping, warm-up and restoration with a scripted val NLL."""

    def _fit(
        self,
        tmp_path: Path,
        data_dir: Path,
        pinn_dir: Path,
        monkeypatch: pytest.MonkeyPatch,
        values: Sequence[float],
        **overrides: Any,
    ) -> tuple[BnnFitResult, BayesianMLP, list[dict[str, torch.Tensor]]]:
        path, params, inputs = _setup(tmp_path, data_dir, pinn_dir, **overrides)
        data = load_bnn_data(path, inputs)
        script = _scripted(values)
        states: list[dict[str, torch.Tensor]] = []

        def fake(model: BayesianMLP, bank: Any, pairs: Any, chunk: int = 0) -> BankEvaluation:
            states.append({k: v.detach().clone() for k, v in model.state_dict().items()})
            return next(script)

        monkeypatch.setattr(module, "evaluate_with_bank", fake)
        model = BayesianMLP(n_sensors=data.train.n_sensors, hidden=8, n_hidden=1)
        model.reset_parameters(torch.Generator().manual_seed(0))
        bank = make_noise_bank(model, 2, torch.Generator().manual_seed(1))
        result = module.fit(
            model, bank, data, params, module._generators(params.seed), NullBnnRunLogger()
        )
        return result, model, states

    def test_patience_counts_after_warmup_and_best_is_restored(
        self, tmp_path: Path, data_dir: Path, pinn_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Worse epochs during warm-up do not count; the best weights come back."""
        values = [5.0, 9.0, 9.0, 4.0, 6.0, 7.0, 1.0]
        result, model, states = self._fit(
            tmp_path,
            data_dir,
            pinn_dir,
            monkeypatch,
            values,
            kl_warmup_epochs=3,
            early_stopping_patience=2,
            max_epochs=7,
            kl_weight=0.0,
        )
        assert result.epochs_run == 6
        assert result.best_epoch == 3
        assert result.stopped_early
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, states[3][key])
        assert [r.kl_factor for r in result.history[:4]] == pytest.approx([0.0, 1 / 3, 2 / 3, 1.0])
        assert result.best.val_loss == 4.0

    def test_val_loss_adds_the_target_kl(
        self, tmp_path: Path, data_dir: Path, pinn_dir: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """val_loss = expected NLL + kl_weight KL / N_train, also during warm-up."""
        result, _, _ = self._fit(
            tmp_path, data_dir, pinn_dir, monkeypatch, [1.0, 1.0], max_epochs=2, kl_weight=2.0
        )
        path, _, inputs = _setup(tmp_path, data_dir, pinn_dir)
        n_train = len(load_bnn_data(path, inputs).train)
        first = result.history[0]
        assert first.kl_factor == 0.0
        assert first.train_kl > 0.0
        assert first.val_loss == pytest.approx(1.0 + 2.0 * first.train_kl / n_train)
        assert not result.stopped_early

    def test_metrics_names(self) -> None:
        """Flat MLflow names of an epoch."""
        record = BnnEpochRecord(0, 0.5, 1.0, 2.0, 3.0, next(_scripted([1.0])), 4.0, 0.1)
        assert set(record.metrics()) == {
            "train_nll",
            "train_kl",
            "train_loss",
            "kl_factor",
            "val_loss",
            "val_nll_expected",
            "val_nll_predictive",
            "val_nll_mixture",
            "val_mse",
            "val_mean_std",
            "val_mean_aleatoric_std",
            "val_mean_epistemic_std",
            "epoch_seconds",
        }


# ----------------------------------------------------------------------
# Stage completo
# ----------------------------------------------------------------------


class TestRunTraining:
    """Checkpoint, card and metrics of the stage."""

    def test_outputs(self, tmp_path: Path, data_dir: Path, pinn_dir: Path) -> None:
        """Files written; checkpoint reloads with the same predictive; no paths or clock."""
        path, params, inputs = _setup(tmp_path, data_dir, pinn_dir)
        logger = RecordingLogger()
        outcome = run_bnn_training(path, params, inputs, logger)
        assert outcome.model_path == params.model_dir / MODEL_FILE
        assert {p.name for p in params.model_dir.iterdir()} == {MODEL_FILE, CARD_FILE}

        loaded = load_bnn_checkpoint(outcome.model_path)
        assert loaded.pinn_sha256 == _digest(pinn_dir / "model.pt")
        assert (
            loaded.stats.sensor_mean
            == module.load_checkpoint(pinn_dir / "model.pt").stats.sensor_mean
        )
        x = torch.zeros(3, loaded.model.n_inputs)
        a = loaded.model.predictive(x, loaded.bank)
        b = outcome.trained.model.predictive(x, outcome.trained.bank)
        assert torch.equal(a.mean, b.mean) and torch.equal(a.std, b.std)
        assert len(loaded.bank) == 3 and loaded.bank[0].shape[0] == params.mc_samples

        metrics = json.loads(params.train_metrics_path.read_text(encoding="utf-8"))
        assert metrics["version"] == 1
        assert metrics["mc_samples"] == 4
        assert metrics["best_epoch"] == outcome.trained.result.best_epoch
        assert set(metrics["baselines"]) == {
            "pinn_gaussian_val_nll",
            "pinn_val_mse",
            "val_nll_predictive_minus_pinn",
            "pinn_train_rms",
        }
        assert len(metrics["baselines"]["pinn_train_rms"]) == len(loaded.stats.tags)
        card = json.loads(outcome.card_path.read_text(encoding="utf-8"))
        assert card["model"]["sha256"] == _digest(outcome.model_path)
        assert card["training"]["pinn_model_dir"] == pinn_dir.as_posix()
        text = outcome.card_path.read_text(encoding="utf-8") + json.dumps(metrics)
        assert str(tmp_path) not in text.replace(str(data_dir), "").replace(str(pinn_dir), "")

        assert logger.params["hidden"] == "8"
        assert "mlflow_tracking_uri" not in logger.params
        assert len(logger.epochs) == outcome.trained.result.epochs_run
        assert logger.tags["pinn_model_sha256"] == loaded.pinn_sha256
        assert [p.name for p in logger.artifacts] == [CARD_FILE, "bnn_train_metrics.json"]

    def test_bytes_identical_between_runs_and_threads(
        self, tmp_path: Path, data_dir: Path, pinn_dir: Path
    ) -> None:
        """Same checkpoint and JSON bytes twice and with 1 or 2 threads."""
        digests = []
        for name, threads in (("a", 1), ("b", 1), ("c", 2)):
            path, params, inputs = _setup(tmp_path / name, data_dir, pinn_dir, num_threads=threads)
            run_bnn_training(path, params, inputs, NullBnnRunLogger())
            digests.append(
                (
                    _digest(params.model_dir / MODEL_FILE),
                    params.train_metrics_path.read_text(encoding="utf-8"),
                )
            )
        assert digests[0] == digests[1] == digests[2]

    def test_global_state_is_restored(self, tmp_path: Path, data_dir: Path, pinn_dir: Path) -> None:
        """Threads and deterministic mode come back after the stage."""
        threads = torch.get_num_threads()
        path, params, inputs = _setup(tmp_path, data_dir, pinn_dir, max_epochs=1, num_threads=2)
        run_bnn_training(path, params, inputs, NullBnnRunLogger())
        assert torch.get_num_threads() == threads
        assert not torch.are_deterministic_algorithms_enabled()


class TestCheckpoint:
    """Contract of the BNN model.pt."""

    def _parts(self) -> tuple[BayesianMLP, tuple[torch.Tensor, ...], NormalizationStats]:
        tags = tuple(f"s{i}" for i in range(3))
        stats = NormalizationStats(tags, (0.0,) * 3, (1.0,) * 3, (0.0,) * 4, (1.0,) * 4)
        model, bank = _small_bnn(3)
        return model, bank, stats

    def test_round_trip(self, tmp_path: Path) -> None:
        """Save and load keep weights, bank and stats."""
        model, bank, stats = self._parts()
        path = save_bnn_checkpoint(tmp_path / "m" / MODEL_FILE, model, bank, stats, "abc")
        loaded = load_bnn_checkpoint(path)
        assert loaded.stats == stats and loaded.pinn_sha256 == "abc"
        assert all(torch.equal(a, b) for a, b in zip(loaded.bank, bank, strict=True))
        assert not loaded.model.training

    def test_rejects_mismatched_model(self) -> None:
        """Model width must match the stats."""
        model, bank, stats = self._parts()
        short = dataclasses.replace(stats, tags=("a",), sensor_mean=(0.0,), sensor_std=(1.0,))
        with pytest.raises(ValueError, match="stats describe"):
            checkpoint_document(model, bank, short, "x")

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            ({"extra": 1}, "contract"),
            ({"contract_version": 99}, "contract version"),
            ({"context_names": ["a", "b", "c", "d"]}, "context"),
            ({"sensor_mean": [0.0]}, "sensor_mean"),
            (
                {"sensor_tags": ["s0", "s1"], "sensor_mean": [0.0] * 2, "sensor_std": [1.0] * 2},
                "sensors",
            ),
        ],
    )
    def test_rejects_bad_documents(
        self, tmp_path: Path, change: dict[str, Any], match: str
    ) -> None:
        """Keys, version, context, sizes and tags are checked."""
        model, bank, stats = self._parts()
        document = checkpoint_document(model, bank, stats, "x")
        document.update(change)
        path = tmp_path / MODEL_FILE
        torch.save(document, path)
        with pytest.raises(ValueError, match=match):
            load_bnn_checkpoint(path)

    def test_missing(self, tmp_path: Path) -> None:
        """A missing checkpoint raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_bnn_checkpoint(tmp_path / "absent.pt")


# ----------------------------------------------------------------------
# MLflow y punto de entrada
# ----------------------------------------------------------------------


class TestMlflow:
    """Runs in the sqlite store of the module."""

    def test_main_logs_one_finished_run(
        self,
        tmp_path: Path,
        data_dir: Path,
        pinn_dir: Path,
        mlflow_uri: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Params, one metric point per epoch and artifacts, status FINISHED."""
        from mlflow.tracking import MlflowClient

        path = write_params(tmp_path, data_dir, pinn_dir, mlflow_tracking_uri=mlflow_uri)
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        outcome = main(path)
        assert list(cwd.iterdir()) == []
        client = MlflowClient(tracking_uri=mlflow_uri)
        experiment = client.get_experiment_by_name("test-bnn")
        assert experiment is not None
        assert experiment.artifact_location.endswith("/mlruns/artifacts")
        run = client.search_runs([experiment.experiment_id], order_by=["start_time DESC"])[0]
        assert run.info.status == "FINISHED"
        assert run.data.params["mc_samples"] == "4"
        history = client.get_metric_history(run.info.run_id, "val_nll_predictive")
        assert [m.step for m in history] == list(range(outcome.trained.result.epochs_run))
        names = {a.path for a in client.list_artifacts(run.info.run_id)}
        assert names == {CARD_FILE, "bnn_train_metrics.json"}

    def test_second_logger_reuses_the_experiment(self, mlflow_uri: str) -> None:
        """Two runs in one experiment."""
        from mlflow.tracking import MlflowClient

        MlflowBnnRunLogger(mlflow_uri, "test-bnn-reuse", "a").finish("FINISHED")
        MlflowBnnRunLogger(mlflow_uri, "test-bnn-reuse", "b").finish("FINISHED")
        client = MlflowClient(tracking_uri=mlflow_uri)
        experiment = client.get_experiment_by_name("test-bnn-reuse")
        assert experiment is not None
        assert len(client.search_runs([experiment.experiment_id])) == 2

    def test_failed_training_marks_the_run_failed(
        self, tmp_path: Path, pinn_dir: Path, mlflow_uri: str
    ) -> None:
        """An exception closes the run as FAILED and propagates."""
        from mlflow.tracking import MlflowClient

        path = write_params(
            tmp_path,
            tmp_path / "missing",
            pinn_dir,
            mlflow_tracking_uri=mlflow_uri,
            mlflow_experiment="bnn-f",
        )
        with pytest.raises(FileNotFoundError):
            main(path)
        client = MlflowClient(tracking_uri=mlflow_uri)
        experiment = client.get_experiment_by_name("bnn-f")
        assert experiment is not None
        statuses = [r.info.status for r in client.search_runs([experiment.experiment_id])]
        assert statuses == ["FAILED"]

    def test_runs_as_a_script(
        self,
        tmp_path: Path,
        data_dir: Path,
        pinn_dir: Path,
        mlflow_uri: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """`python ml/training/train_bnn.py` reads params.yaml from the working directory."""
        write_params(tmp_path, data_dir, pinn_dir, mlflow_tracking_uri=mlflow_uri, max_epochs=1)
        monkeypatch.chdir(tmp_path)
        runpy.run_path(str(REPO_ROOT / "ml" / "training" / "train_bnn.py"), run_name="__main__")
        assert (tmp_path / "models" / "bnn" / "candidate" / MODEL_FILE).exists()
        assert not (tmp_path / "mlflow.db").exists()


# ----------------------------------------------------------------------
# Contrato con params.yaml y dvc.yaml
# ----------------------------------------------------------------------


def _stage(name: str) -> dict[str, Any]:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text(encoding="utf-8"))["stages"]
    stage: dict[str, Any] = stages[name]
    return stage


class TestRepository:
    """The train_bnn stage of dvc.yaml against the code."""

    def test_declares_every_key_it_reads_but_the_uri(self) -> None:
        """bnn.* = loader fields minus the URI; pinn.* = the two inputs; two simulation keys."""
        stage = _stage("train_bnn")
        declared = set(stage["params"])
        bnn = {p.split(".", 1)[1] for p in declared if p.startswith("bnn.")}
        assert bnn == set(BnnTrainParams.__dataclass_fields__) - {"mlflow_tracking_uri"}
        pinn = {p.split(".", 1)[1] for p in declared if p.startswith("pinn.")}
        assert pinn == set(BnnPinnInputs.__dataclass_fields__)
        assert {p for p in declared if p.startswith("simulation.")} == {
            "simulation.sensors_path",
            "simulation.plant_parameters_path",
        }

    def test_outs_and_deps(self) -> None:
        """Outs where params.yaml says; reads the PINN checkpoint and the partitions."""
        stage = _stage("train_bnn")
        params = load_bnn_train_params(REPO_ROOT / "params.yaml")
        inputs = load_bnn_pinn_inputs(REPO_ROOT / "params.yaml")
        assert stage["cmd"] == "python ml/training/train_bnn.py"
        assert stage["outs"] == [params.model_dir.as_posix()]
        assert stage["metrics"] == [{params.train_metrics_path.as_posix(): {"cache": False}}]
        reached = repo_imports(REPO_ROOT, ["ml/training/train_bnn.py"])
        training = {
            p for p in reached if p.startswith("ml/training/") and not p.endswith("__init__.py")
        }
        assert training <= set(stage["deps"])
        assert {"data/simulation", inputs.data_dir.as_posix(), inputs.model_dir.as_posix()} <= set(
            stage["deps"]
        )
        check_outs_apart(params, inputs)

    def test_ml_models_deps_are_exactly_the_imported_modules(self) -> None:
        """D5-12: one dep per ml/models file the stage reaches by import."""
        stage = _stage("train_bnn")
        reached = repo_imports(REPO_ROOT, ["ml/training/train_bnn.py"])
        imported = {
            path
            for path in reached
            if path.startswith("ml/models/") and not path.endswith("__init__.py")
        }
        declared = {dep for dep in stage["deps"] if dep.startswith("ml/models")}
        assert declared == imported
        assert "ml/models/bnn.py" in declared

    def test_phase4_stages_do_not_reach_the_bnn(self) -> None:
        """train and evaluate do not depend on the Phase 5 modules."""
        for name in ("train", "evaluate"):
            assert not any("bnn" in dep for dep in _stage(name)["deps"])
