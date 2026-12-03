"""Verify-Phase4.ps1 (F4-M8): estados, codigos de salida y su contrato.

El script decide si la Fase 4 esta cerrada, asi que se prueba como Verify-Phase3.ps1:
ejecutando PowerShell 7 sobre artefactos sinteticos con el formato de los JSON que
escriben `physics_check`, `safety_check`, `latency_benchmark`, `explain` y
`grid_search`, un store sqlite de MLflow y los ficheros de DVC, sin mocks de su logica.

Cinco grupos:

- Contrato estatico (sin pwsh): lo que el script lee (rutas, umbrales, store,
  experimento, tags, etapas, nsamples) coincide con lo que el codigo de la fase
  declara, y los documentos sinteticos tienen los campos de los reales.
- Lector del store (sin pwsh): el Python embebido en el script, ejecutado tal cual
  sobre un store creado por MLflow.
- Decisiones (capa 2): cada regla de estado de los cinco criterios con su caso
  borde, incluido el FALLADO ACEPTADO del criterio 2.
- Servicio (capa 3): `dvc status` y la reproduccion desde cero con `git` y `dvc`
  falsos (no se ejecuta ninguna etapa).
- Orquestacion: el script completo sobre un proyecto sintetico.

Los tests de PowerShell se saltan si `pwsh` no esta instalado (CI Linux ya lo trae).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

from ml.training import grid_search, train
from ml.training.pinn_params import (
    load_pinn_explain_params,
    load_pinn_grid_params,
    load_pinn_latency_params,
    load_pinn_physics_params,
    load_pinn_safety_params,
    load_pinn_train_params,
)
from ml.validation import latency_benchmark, physics_check, safety_check

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "infra" / "scripts" / "Verify-Phase4.ps1"
PHASE2_SCRIPT = REPO_ROOT / "infra" / "scripts" / "Verify-Phase2.ps1"
PHASE3_SCRIPT = REPO_ROOT / "infra" / "scripts" / "Verify-Phase3.ps1"
PARAMS = REPO_ROOT / "params.yaml"

PWSH = shutil.which("pwsh")
requires_pwsh = pytest.mark.skipif(PWSH is None, reason="PowerShell 7 no esta instalado")

MET = "CUMPLIDO"
FAILED = "FALLADO"
NOT_MEASURED = "NO MEDIDO"
ACCEPTED = "FALLADO ACEPTADO"

MODEL_SHA = "d" * 64
OTHER_SHA = "e" * 64
EXPERIMENT = "reactorguard-pinn"
GRID_IDS = ("a" * 32, "b" * 32, "c" * 32)
TRAIN_ID = "f" * 32

# Cada script de prueba se ejecuta dot-sourced: el guard del punto de entrada evita que
# el script corra, y las funciones y variables quedan disponibles.
_HARNESS = r"""
$ErrorActionPreference = "Stop"
. "__SCRIPT__" -ProjectRoot "__ROOT__" -PythonPath "__PYTHON__" __SWITCHES__
function Case($name, $v) { Write-Output ("CASE=$name|" + $v.state + "|" + $v.detail) }
function Warn($name, $v) {
    Write-Output ("WARN=$name|" + $v.warnings.Count + "|" + ($v.warnings -join " / "))
}
__BODY__
"""

_FAKE_DVC_CLEAN = r"""
function dvc { $global:LASTEXITCODE = 0; "{}" }
"""

_STAGES_YAML = (
    "stages:\n"
    "  simulate:\n"
    "    cmd: python data/generators/reactor_simulator.py --workers 0\n"
    "  prepare_sim:\n"
    "    cmd: python ml/training/prepare_sim.py\n"
    "  train:\n"
    "    cmd: python ml/training/train.py\n"
    "  evaluate:\n"
    "    cmd:\n"
    "      - python ml/validation/physics_check.py\n"
    "      - python ml/validation/safety_check.py\n"
)
_STAGES_LOCK = (
    "schema: '2.0'\n"
    "stages:\n"
    "  simulate:\n"
    "    cmd: python data/generators/reactor_simulator.py --workers 0\n"
    "    outs:\n"
    "    - path: data/raw/simulation\n"
    "      hash: md5\n"
    "      md5: 0000.dir\n"
    "  prepare_sim:\n"
    "    cmd: python ml/training/prepare_sim.py\n"
    "    deps:\n"
    "    - path: data/raw/simulation\n"
    "      hash: md5\n"
    "      md5: 0000.dir\n"
    "    outs:\n"
    "    - path: data/processed/sim_pinn\n"
    "      hash: md5\n"
    "      md5: aaaa.dir\n"
    "    - path: metrics/sim_pinn_metrics.json\n"
    "      hash: md5\n"
    "      md5: bbbb\n"
    "  train:\n"
    "    cmd: python ml/training/train.py\n"
    "    outs:\n"
    "    - path: metrics/pinn_train_metrics.json\n"
    "      hash: md5\n"
    "      md5: cccc\n"
    "    - path: models/pinn/candidate\n"
    "      hash: md5\n"
    "      md5: dddd.dir\n"
    "  evaluate:\n"
    "    cmd:\n"
    "    - python ml/validation/physics_check.py\n"
    "    - python ml/validation/safety_check.py\n"
    "    outs:\n"
    "    - path: metrics/pinn_physics_metrics.json\n"
    "      hash: md5\n"
    "      md5: eeee\n"
    "    - path: metrics/pinn_safety_metrics.json\n"
    "      hash: md5\n"
    "      md5: ffff\n"
)
_PARAMS = (
    "pinn:\n  grid_lambda_energy: [0.0, 1.0e+3]\n  lambda_energy: 1.0e+3\n  lambda_mass: 1.0e+5\n"
)


def _read(path: Path) -> str:
    """Return the UTF-8 text of a repository file."""
    return path.read_text(encoding="utf-8")


def _run(
    tmp_path: Path,
    body: str,
    *,
    root: Path | None = None,
    switches: str = "",
    timeout: int = 180,
) -> dict[str, list[str]]:
    """Run a PowerShell body after dot-sourcing the script; return its KEY=value lines.

    Args:
        tmp_path: Scratch directory for the harness file.
        body: PowerShell code to run once the script's functions are loaded.
        root: Value of -ProjectRoot; defaults to tmp_path.
        switches: Extra switches for the dot-sourced script.
        timeout: Seconds before the run is abandoned.

    Returns:
        Every `KEY=value` line of stdout, grouped by key and in output order.
    """
    harness = tmp_path / "harness.ps1"
    harness.write_text(
        _HARNESS.replace("__SCRIPT__", str(SCRIPT))
        .replace("__ROOT__", str(root or tmp_path))
        .replace("__PYTHON__", sys.executable)
        .replace("__SWITCHES__", switches)
        .replace("__BODY__", body),
        encoding="utf-8",
    )
    # pytest-cov instrumenta los subprocesos de Python a traves de estas variables; aqui
    # solo anadiria ficheros .coverage sueltos por el lector del store.
    env = {k: v for k, v in os.environ.items() if not k.startswith("COV_CORE")}
    result = subprocess.run(  # noqa: S603  (pwsh resuelto con shutil.which, script propio)
        [str(PWSH), "-NoProfile", "-File", str(harness)],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
        env=env,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    lines: dict[str, list[str]] = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and re.fullmatch(r"[A-Z_]+", key):
            lines.setdefault(key, []).append(value)
    return lines


def _cases(output: dict[str, list[str]], key: str = "CASE") -> dict[str, tuple[str, str]]:
    """Parse `name|state|extra` lines into {name: (state, extra)}."""
    parsed: dict[str, tuple[str, str]] = {}
    for line in output[key]:
        name, state, extra = line.split("|", 2)
        parsed[name] = (state, extra)
    return parsed


def _script_variable(name: str) -> str:
    """Return the first quoted or numeric value assigned to a script variable."""
    pattern = rf'^\s*(?:\[\w+\])?\${name}\s*=\s*"?([^"\s#,]+)"?'
    match = re.search(pattern, _read(SCRIPT), re.MULTILINE)
    assert match, f"Verify-Phase4.ps1 no declara ${name}"
    return match.group(1)


def _script_array(name: str, script: Path = SCRIPT) -> list[str]:
    """Return the quoted strings of a `$name = @(...)` assignment."""
    match = re.search(rf"^\${name}\s*=\s*@\(([^)]*)\)", _read(script), re.MULTILINE)
    assert match, f"{script.name} no declara ${name}"
    return re.findall(r'"([^"]+)"', match.group(1))


def _probe_source() -> str:
    """Return the Python program that Get-MlflowRuns writes and runs."""
    match = re.search(r"function Get-MlflowRuns.*?@'\r?\n(.*?)\r?\n'@", _read(SCRIPT), re.DOTALL)
    assert match, "Verify-Phase4.ps1 no embebe el lector del store"
    return match.group(1)


def _write(path: Path, document: dict[str, Any]) -> Path:
    """Write a JSON document (creating its directory) and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _mutated(document: dict[str, Any], mutate: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    """Return a deep copy of document after mutate."""
    changed = copy.deepcopy(document)
    mutate(changed)
    return changed


# ---------------------------------------------------------------------------
# Synthetic documents (the shape of the real ones, see TestSyntheticDocuments)
# ---------------------------------------------------------------------------


def _summary(satisfied: int, evaluated: int, instants: int) -> dict[str, Any]:
    """Return a physics summary block (summarize of physics_check)."""
    return {
        "n_instants": instants,
        "n_evaluated": evaluated,
        "n_not_evaluable": {"first_of_run": instants - evaluated, "no_rule": 0},
        "n_satisfied": satisfied,
        "n_violating": evaluated - satisfied,
        "satisfaction": satisfied / evaluated if evaluated else None,
        "rules": {},
    }


def _physics(satisfied: int = 13491, evaluated: int = 13491) -> dict[str, Any]:
    """Return a pinn_physics_metrics.json document."""
    satisfaction = satisfied / evaluated if evaluated else None
    return {
        "version": 1,
        "split": "test",
        "rule_mode": "voted",
        "rules": ["power_flux", "energy"],
        "threshold": 0.99,
        "inputs": {"assignment.json": "1" * 64, "model.pt": MODEL_SHA, "test.parquet": "2" * 64},
        "instants": {"total": 13500, "predicted": 13491, "runs": 9},
        "prediction": {
            "all": _summary(satisfied, evaluated, 13500),
            "normal": _summary(7837, 7837, 7846),
            "by_scenario": {},
        },
        "measurement": {"all": _summary(11885, 13491, 13500), "normal": _summary(7837, 7837, 7846)},
        "satisfaction": satisfaction,
        "passed": satisfaction is not None and satisfaction > 0.99,
    }


def _safety(detected: int = 1810, total: int = 1813) -> dict[str, Any]:
    """Return a pinn_safety_metrics.json document."""
    recall = detected / total if total else None
    partition = {
        "inputs": {"assignment.json": "1" * 64, "model.pt": MODEL_SHA, "test.parquet": "2" * 64},
        "instants": {"total": 13500, "predicted": 13491, "runs": 9},
        "recall": {
            "critical": {
                "n": total,
                "detected": detected,
                "missed": total - detected,
                "recall": recall,
                "recall_lower_bound": 0.99572890413,
            },
            "normal": {"n": 7846, "alerts": 431, "false_positive_rate": 431 / 7846},
        },
        "episodes": {
            "n": 8,
            "detected": 8,
            "recall": 1.0,
            "delay_instants": {"max": 1, "median": 0.0},
        },
        "by_kind": {},
        "sources": {},
        "persistence": {},
        "rule_modes": {},
    }
    return {
        "version": 1,
        "calibration_split": "val",
        "evaluation_split": "test",
        "rule_mode": "voted",
        "rules": ["power_flux", "frozen_signal"],
        "criterion": {"recall_threshold": 0.999, "confidence": 0.95},
        "calibration": {"threshold": 0.135729741335, "feasible": False, "tau": 11.36},
        "val": copy.deepcopy(partition),
        "test": partition,
        "recall": recall,
        "passed": recall is not None and recall > 0.999,
    }


def _latency(
    p99s: tuple[float, ...] = (21.4, 23.6, 23.4),
    *,
    environment: str = "local-cpu",
    n_instants: int = 10000,
    mismatches: int = 0,
    sha: str = MODEL_SHA,
) -> dict[str, Any]:
    """Return a pinn_latency.json document with the given p99 per repeat (4 threads)."""

    def repeat(p99: float) -> dict[str, Any]:
        total = {"p50": 11.5, "p95": 17.0, "p99": p99, "max": 60.0, "mean": 12.0}
        return {"total": total, "stages": {}, "share": {}, "dominant": "rules"}

    def block(values: tuple[float, ...]) -> dict[str, Any]:
        return {
            "repeats": [repeat(v) for v in values],
            "p99_ms": max(values),
            "p99_ms_range": [min(values), max(values)],
        }

    return {
        "version": 1,
        "environment": environment,
        "decides": environment == "local-cpu",
        "criterion": {"p99_threshold_ms": 50.0, "threads": 4, "environment": "local-cpu"},
        "path": ["normalize", "forward", "residual", "rules"],
        "rule_mode": "voted",
        "split": "test",
        "n_instants": n_instants,
        "warmup": 500,
        "repeats": len(p99s),
        "inputs": {"model.pt": sha, "test.parquet": "2" * 64, "val.parquet": "3" * 64},
        "platform": {},
        "load_average_before": None,
        "load_average_after": None,
        "agreement": {
            "n": n_instants,
            "alerts": 3886,
            "mismatches": mismatches,
            "max_score_difference": 5.3e-7,
        },
        "threads": {"1": block((18.7, 19.1, 18.9)), "4": block(p99s)},
        "p99_ms": max(p99s),
        "passed": max(p99s) < 50.0,
    }


def _grid(
    run_ids: tuple[str | None, ...] = GRID_IDS, winner: tuple[float, float] = (1e3, 1e5)
) -> dict[str, Any]:
    """Return a pinn_grid.json manifest whose runs carry run_ids."""
    runs = [
        {"point": f"p{i}", "lambda_energy": 0.0, "lambda_mass": 0.0, "seed": 42, "run_id": rid}
        for i, rid in enumerate(run_ids)
    ]
    return {
        "version": 1,
        "grid": {"name": "pinn-lambda"},
        "runs": runs,
        "n_runs": len(runs),
        "selection": {
            "n_admissible": len(runs),
            "winner": {
                "point": "e1000_m100000",
                "lambda_energy": winner[0],
                "lambda_mass": winner[1],
                "run_id": run_ids[0],
            },
        },
    }


def _explain(instances: int = 2) -> dict[str, Any]:
    """Return a pinn_explain.json document."""
    sweep = {
        str(n): {
            "cost_ms": {"p50": n / 20, "p95": n / 15, "max": n / 10, "mean": n / 20},
            "agreement": {"n": instances, "same_set": 0.9, "same_order": 0.8, "same_first": 0.9},
        }
        for n in (50, 100, 200, 500)
    }
    explanation = {
        "run_id": "sim_run_000",
        "timestep": 3,
        "scenario": "stuck",
        "target": "ROD-POS-01",
        "top_k": [["NI-FLUX-01", 0.1], ["NI-FLUX-02", 0.05], ["power_level", 0.01]],
    }
    return {
        "version": 1,
        "top_k": 3,
        "instances": {"split": "test", "severity": "CRITICAL", "n": instances},
        "inputs": {"model.pt": MODEL_SHA, "test.parquet": "2" * 64},
        "warmup_ms": 6.0,
        "nsamples": sweep,
        "reference": {"cost_ms": {"p50": 98.0}},
        "explanations": [explanation] * instances,
    }


def _store(path: Path, runs: list[dict[str, Any]], experiment: str = EXPERIMENT) -> Path:
    """Write a minimal sqlite store with the tables and columns the probe reads.

    Args:
        path: Destination (`mlruns/mlflow.db`).
        runs: Dicts with run_id, name, status, lifecycle_stage and tags.
        experiment: Name of the only experiment.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.executescript(
            "CREATE TABLE experiments (experiment_id INTEGER, name TEXT);"
            "CREATE TABLE runs (run_uuid TEXT, name TEXT, status TEXT, lifecycle_stage TEXT,"
            " experiment_id INTEGER, start_time INTEGER);"
            "CREATE TABLE tags (key TEXT, value TEXT, run_uuid TEXT);"
        )
        connection.execute("INSERT INTO experiments VALUES (1, ?)", (experiment,))
        for position, run in enumerate(runs):
            connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, 1, ?)",
                (run["run_id"], run["name"], run["status"], run["lifecycle_stage"], position),
            )
            for key, value in {**run["tags"], "host": "laptop"}.items():
                connection.execute("INSERT INTO tags VALUES (?, ?, ?)", (key, value, run["run_id"]))
        connection.commit()
    finally:
        connection.close()
    return path


def _run_entry(
    run_id: str,
    name: str,
    tags: dict[str, str],
    status: str = "FINISHED",
    lifecycle_stage: str = "active",
) -> dict[str, Any]:
    """Return one run for _store."""
    return {
        "run_id": run_id,
        "name": name,
        "status": status,
        "lifecycle_stage": lifecycle_stage,
        "tags": tags,
    }


def _good_runs() -> list[dict[str, Any]]:
    """Return the store contents that satisfy criterion 4 for _grid() and MODEL_SHA."""
    grid = [
        _run_entry(rid, f"grid-p{i}-s42", {"grid": "pinn-lambda"}) for i, rid in enumerate(GRID_IDS)
    ]
    return [*grid, _run_entry(TRAIN_ID, "train", {"model_sha256": MODEL_SHA})]


def _probe(store: Path, experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Run the embedded store reader with Python and return its JSON."""
    script = store.parent / "probe.py"
    script.write_text(_probe_source(), encoding="utf-8")
    result = subprocess.run(  # noqa: S603  (interprete actual, programa del propio script)
        [sys.executable, str(script), str(store), experiment, "grid,model_sha256"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    document: dict[str, Any] = json.loads(result.stdout.strip().splitlines()[-1])
    return document


# ---------------------------------------------------------------------------
# Static contract
# ---------------------------------------------------------------------------


class TestScriptContract:
    """What the script reads is what the Phase 4 code produces and declares."""

    def test_follows_the_script_conventions(self) -> None:
        """PowerShell 7, cuatro capas, solo ASCII, sin GCP y sin el alias R."""
        text = _read(SCRIPT)
        assert text.startswith("#Requires -Version 7.0")
        for layer in ("CAPA 1", "CAPA 2", "CAPA 3", "CAPA 4"):
            assert layer in text, f"Falta la {layer}"
        assert text.isascii()
        assert "kubectl" not in text
        assert "ProjectId" not in text
        # En PowerShell `R` es alias de Invoke-History (plan, seccion 13).
        assert not re.search(r"^function R\b", text, re.MULTILINE)

    def test_documents_the_four_exit_codes(self) -> None:
        """La cabecera explica 0, 1, 2 y 3, y las variables llevan esos valores."""
        text = _read(SCRIPT)
        for code in ("0  todos", "1  algun", "2  ninguno", "3  error interno"):
            assert code in text
        names = ("ExitMet", "ExitFailed", "ExitNotMeasured", "ExitError")
        assert [int(_script_variable(n)) for n in names] == [0, 1, 2, 3]

    def test_states_are_the_ones_of_phases_2_and_3_plus_the_accepted_one(self) -> None:
        """Los tres estados se escriben igual que en Fase 2 y 3; el cuarto es nuevo."""

        def states(text: str) -> list[str]:
            names = ("StateMet", "StateFailed", "StateNotMeasured")
            found = [re.search(rf'^\${n}\s*=\s*"([^"]+)"', text, re.MULTILINE) for n in names]
            return [match.group(1) if match else "" for match in found]

        expected = [MET, FAILED, NOT_MEASURED]
        assert states(_read(SCRIPT)) == states(_read(PHASE2_SCRIPT)) == expected
        assert states(_read(PHASE3_SCRIPT)) == expected
        match = re.search(r'^\$StateAcceptedFailed\s*=\s*"([^"]+)"', _read(SCRIPT), re.MULTILINE)
        assert match and match.group(1) == ACCEPTED

    def test_thresholds_are_the_ones_the_code_declares(self) -> None:
        """Umbrales de los criterios 1-3 iguales a las constantes de los modulos."""
        assert float(_script_variable("PhysicsThreshold")) == physics_check.SATISFACTION_THRESHOLD
        assert float(_script_variable("RecallThreshold")) == safety_check.RECALL_THRESHOLD
        assert float(_script_variable("LatencyThresholdMs")) == latency_benchmark.P99_THRESHOLD_MS
        assert _script_variable("LatencyEnvironment") == latency_benchmark.DECIDING_ENVIRONMENT
        assert _script_variable("EvaluationSplit") == physics_check.SPLIT
        assert _script_variable("EvaluationSplit") == safety_check.EVALUATION_SPLIT
        latency = load_pinn_latency_params(PARAMS)
        assert int(_script_variable("LatencyMinInstants")) == latency.n_instants == 10_000
        assert int(_script_variable("LatencyThreads")) == latency.safety.num_threads

    def test_accepted_measurement_is_the_test_partition_of_prepare_sim(self) -> None:
        """Los CRITICAL aceptados son los de test (sim_pinn_metrics.json) y 3 sin detectar."""
        prepared = json.loads(_read(REPO_ROOT / "metrics" / "sim_pinn_metrics.json"))
        critical = prepared["splits"]["test"]["critical_instants"]
        assert int(_script_variable("AcceptedCriticalTotal")) == critical == 1813
        missed = int(_script_variable("AcceptedCriticalMissed"))
        assert missed == 3
        # La medicion aceptada esta por debajo del umbral (si no, no haria falta aceptarla).
        assert (critical - missed) / critical <= safety_check.RECALL_THRESHOLD

    def test_evidence_paths_are_the_ones_of_params_yaml(self) -> None:
        """Metricas, manifiesto, store y experimento son los que escriben los modulos."""
        assert _script_variable("PhysicsMetricsFile") == (
            load_pinn_physics_params(PARAMS).physics_metrics_path.as_posix()
        )
        assert _script_variable("SafetyMetricsFile") == (
            load_pinn_safety_params(PARAMS).safety_metrics_path.as_posix()
        )
        assert _script_variable("LatencyMetricsFile") == (
            load_pinn_latency_params(PARAMS).metrics_path.as_posix()
        )
        assert _script_variable("ExplainMetricsFile") == (
            load_pinn_explain_params(PARAMS).metrics_path.as_posix()
        )
        assert _script_variable("GridManifestFile") == (
            load_pinn_grid_params(PARAMS).metrics_path.as_posix()
        )
        training = load_pinn_train_params(PARAMS)
        assert training.mlflow_tracking_uri == f"sqlite:///{_script_variable('MlflowStore')}"
        assert _script_variable("MlflowExperiment") == training.mlflow_experiment == EXPERIMENT
        assert _script_variable("ModelFileName") == physics_check.MODEL_FILE

    def test_mlflow_identifiers_are_the_ones_the_trainers_write(self) -> None:
        """Tag y valor de la rejilla, nombre del run de train y tag del modelo."""
        assert _script_variable("GridTagKey") == grid_search.GRID_TAG
        assert _script_variable("GridTagValue") == grid_search.GRID_NAME
        source = _read(REPO_ROOT / "ml" / "training" / "train.py")
        name = _script_variable("TrainRunName")
        assert f'params.mlflow_experiment, "{name}")' in source
        assert f'"{_script_variable("ModelShaTagKey")}": sha,' in source
        assert train.MlflowRunLogger.__name__ in source

    def test_the_stages_are_declared_in_dvc_with_their_metrics(self) -> None:
        """Las tres etapas existen y evaluate escribe las dos metricas que se leen."""
        stages = _script_array("PinnStages")
        assert stages == ["prepare_sim", "train", "evaluate"]
        declared = yaml.safe_load(_read(REPO_ROOT / "dvc.yaml"))["stages"]
        assert set(stages) <= set(declared)
        metrics = {name for entry in declared["evaluate"]["metrics"] for name in entry}
        assert metrics == {
            _script_variable("PhysicsMetricsFile"),
            _script_variable("SafetyMetricsFile"),
        }

    def test_explain_settings_are_the_ones_of_params_yaml(self) -> None:
        """nsamples barridos y top-k del entregable SHAP."""
        explain = load_pinn_explain_params(PARAMS)
        assert _script_array("ExplainNsamples") == [str(n) for n in explain.nsamples]
        assert int(_script_variable("ExplainTopK")) == explain.top_k

    def test_deliverables_point_at_real_artifacts(self) -> None:
        """Los informes de Fase 2 y 3, sus criterios y los documentos existen con ese nombre."""
        for relative in _script_array("RequiredDocs"):
            assert (REPO_ROOT / relative).is_file(), f"No existe {relative}"
        for variable, script in (
            ("Phase2ReportFile", PHASE2_SCRIPT),
            ("Phase3ReportFile", PHASE3_SCRIPT),
        ):
            assert re.search(
                rf'^\$ReportFile\s*=\s*"{_script_variable(variable)}"', _read(script), re.MULTILINE
            )
        assert _script_array("Phase2GuardCriteria") == _script_array(
            "Phase2GuardCriteria", PHASE3_SCRIPT
        )
        phase3 = re.findall(r'Invoke-Guarded -Id "(\d)"', _read(PHASE3_SCRIPT))
        assert _script_array("Phase3GuardCriteria") == phase3 == ["1", "2", "3", "4"]
        assert _script_variable("ResultsDir") == "tests/results"
        assert _script_variable("ReportFile") == "phase4_verification.json"


# ---------------------------------------------------------------------------
# Synthetic documents against the real ones
# ---------------------------------------------------------------------------

# Rutas de campos que el script lee de cada JSON ("*" = primer elemento de una lista).
_READ_PATHS: dict[str, list[str]] = {
    "PhysicsMetricsFile": [
        "split",
        "threshold",
        "passed",
        "inputs/model.pt",
        "prediction/all/n_evaluated",
        "prediction/all/n_satisfied",
        "prediction/all/n_not_evaluable/first_of_run",
        "prediction/normal/n_evaluated",
        "prediction/normal/n_satisfied",
        "measurement/all/satisfaction",
    ],
    "SafetyMetricsFile": [
        "evaluation_split",
        "passed",
        "criterion/recall_threshold",
        "criterion/confidence",
        "calibration/feasible",
        "test/inputs/model.pt",
        "test/recall/critical/n",
        "test/recall/critical/detected",
        "test/recall/critical/recall_lower_bound",
        "test/recall/normal/n",
        "test/recall/normal/alerts",
        "test/episodes/n",
        "test/episodes/detected",
    ],
    "LatencyMetricsFile": [
        "environment",
        "n_instants",
        "p99_ms",
        "passed",
        "inputs/model.pt",
        "agreement/mismatches",
        "threads/4/repeats/*/total/p99",
    ],
    "GridManifestFile": [
        "n_runs",
        "runs/*/run_id",
        "selection/winner/lambda_energy",
        "selection/winner/lambda_mass",
    ],
    "ExplainMetricsFile": [
        "top_k",
        "instances/n",
        "explanations",
        "inputs/model.pt",
        "nsamples/50/cost_ms/p50",
        "nsamples/500/agreement/same_set",
    ],
}

_SYNTHETIC: dict[str, Callable[[], dict[str, Any]]] = {
    "PhysicsMetricsFile": _physics,
    "SafetyMetricsFile": _safety,
    "LatencyMetricsFile": _latency,
    "GridManifestFile": _grid,
    "ExplainMetricsFile": _explain,
}


def _has_path(document: Any, path: str) -> bool:
    """Return whether a slash-separated path resolves in a JSON document."""
    node = document
    for part in path.split("/"):
        if part == "*":
            if not isinstance(node, list) or not node:
                return False
            node = node[0]
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return False
    return True


class TestSyntheticDocuments:
    """The documents the PowerShell tests use carry the fields the real ones carry."""

    @pytest.mark.parametrize("variable", sorted(_READ_PATHS))
    def test_synthetic_documents_carry_every_field_the_script_reads(self, variable: str) -> None:
        """Cada campo leido esta en el sintetico y su ultima clave se nombra en el script."""
        document = _SYNTHETIC[variable]()
        text = _read(SCRIPT)
        for path in _READ_PATHS[variable]:
            assert _has_path(document, path), f"{variable}: falta {path}"
            last = path.split("/")[-1]
            assert f'"{last}"' in text or last in ("model.pt", "4", "50", "500"), last

    @pytest.mark.parametrize("variable", sorted(_READ_PATHS))
    def test_real_documents_carry_every_field_the_script_reads(self, variable: str) -> None:
        """Sobre el JSON real si existe (se genera en Windows; en el contenedor no)."""
        path = REPO_ROOT / _script_variable(variable)
        if not path.is_file():
            pytest.skip(f"{path.name} no esta generado")
        document = json.loads(_read(path))
        for field in _READ_PATHS[variable]:
            if variable == "LatencyMetricsFile" and field.startswith("threads/4"):
                field = field.replace("/4/", f"/{document['criterion']['threads']}/")
            assert _has_path(document, field), f"{path.name}: falta {field}"


# ---------------------------------------------------------------------------
# Store reader (the embedded Python, run without PowerShell)
# ---------------------------------------------------------------------------


class TestMlflowProbe:
    """Get-MlflowRuns lee runs y tags del store sin escribir en el."""

    def test_reads_a_store_written_by_mlflow(self, tmp_path: Path) -> None:
        """Runs de la rejilla, del train y abiertos, con solo los tags pedidos."""
        pytest.importorskip("mlflow")
        store = tmp_path / "mlruns" / "mlflow.db"
        uri = f"sqlite:///{store.as_posix()}"
        grid_run = train.MlflowRunLogger(uri, EXPERIMENT, "grid-e0_m0-s42")
        grid_run.log_summary({}, {grid_search.GRID_TAG: grid_search.GRID_NAME, "grid_role": "grid"})
        grid_run.finish("FINISHED")
        train_run = train.MlflowRunLogger(uri, EXPERIMENT, "train")
        train_run.log_summary({}, {"model_sha256": MODEL_SHA, "host": "laptop"})
        train_run.finish("FINISHED")
        open_run = train.MlflowRunLogger(uri, EXPERIMENT, "train")
        other = train.MlflowRunLogger(uri, "otro-experimento", "train")
        other.finish("FINISHED")
        before = hashlib.sha256(store.read_bytes()).hexdigest()

        document = _probe(store)

        assert hashlib.sha256(store.read_bytes()).hexdigest() == before
        assert document["store"] is True
        assert document["experiment"] is True
        runs = {run["run_id"]: run for run in document["runs"]}
        assert set(runs) == {grid_run.run_id, train_run.run_id, open_run.run_id}
        assert runs[grid_run.run_id] == {
            "run_id": grid_run.run_id,
            "name": "grid-e0_m0-s42",
            "status": "FINISHED",
            "lifecycle_stage": "active",
            "tags": {"grid": "pinn-lambda"},
        }
        assert runs[train_run.run_id]["tags"] == {"model_sha256": MODEL_SHA}
        assert runs[open_run.run_id]["status"] == "RUNNING"

    def test_absent_store_and_absent_experiment(self, tmp_path: Path) -> None:
        """Sin store no crea nada; sin el experimento no lista runs."""
        absent = tmp_path / "mlruns" / "mlflow.db"
        absent.parent.mkdir()
        assert _probe(absent) == {"store": False, "experiment": False, "runs": []}
        assert not absent.exists()
        store = _store(tmp_path / "other" / "mlflow.db", _good_runs())
        assert _probe(store, "otro") == {"store": True, "experiment": False, "runs": []}

    def test_the_minimal_store_of_these_tests_reads_like_a_real_one(self, tmp_path: Path) -> None:
        """_store produce lo que el lector espera (lo usan los tests de PowerShell)."""
        document = _probe(_store(tmp_path / "mlruns" / "mlflow.db", _good_runs()))
        assert [run["run_id"] for run in document["runs"]] == [*GRID_IDS, TRAIN_ID]
        assert document["runs"][-1]["tags"] == {"model_sha256": MODEL_SHA}


# ---------------------------------------------------------------------------
# Criteria 1-3: the metric files
# ---------------------------------------------------------------------------


def _verdict_lines(function: str, scenarios: dict[str, Path], extra: str = "") -> str:
    """Return the PowerShell lines that evaluate one resolver over several JSON files."""
    return "\n".join(
        f'$v = {function} -Metrics (Read-JsonFile -Path "{path}"){extra}\n'
        f'Case "{name}" $v\nWarn "{name}" $v'
        for name, path in scenarios.items()
    )


@requires_pwsh
class TestPhysicsCriterion:
    """Satisfaccion recalculada; el `passed` del informe no decide."""

    def test_each_rule_of_the_state_table(self, tmp_path: Path) -> None:
        """Medicion de F4-M5, borde, por debajo, mentira, particion, rota y ausente."""

        def lying(doc: dict[str, Any]) -> None:
            doc.update(passed=True, threshold=0.5)

        def other_split(doc: dict[str, Any]) -> None:
            doc["split"] = "val"

        def broken(doc: dict[str, Any]) -> None:
            del doc["prediction"]["all"]["n_satisfied"]

        def incoherent(doc: dict[str, Any]) -> None:
            doc["prediction"]["all"]["n_satisfied"] = 20000

        scenarios = {
            "measured": _write(tmp_path / "a.json", _physics()),
            # "> 99 %": exactamente el 99 % no basta.
            "exactly_99": _write(tmp_path / "b.json", _physics(9900, 10000)),
            "just_above": _write(tmp_path / "c.json", _physics(9901, 10000)),
            "report_approves_itself": _write(
                tmp_path / "d.json", _mutated(_physics(9000, 10000), lying)
            ),
            "other_split": _write(tmp_path / "e.json", _mutated(_physics(), other_split)),
            "broken": _write(tmp_path / "f.json", _mutated(_physics(), broken)),
            "incoherent": _write(tmp_path / "g.json", _mutated(_physics(), incoherent)),
            "zero_evaluated": _write(tmp_path / "h.json", _physics(0, 0)),
            "absent": tmp_path / "absent.json",
        }
        output = _run(tmp_path, _verdict_lines("Resolve-PhysicsVerdict", scenarios))
        cases = _cases(output)
        warnings = _cases(output, "WARN")

        expected = {
            "measured": MET,
            "exactly_99": FAILED,
            "just_above": MET,
            "report_approves_itself": FAILED,
            "other_split": NOT_MEASURED,
            "broken": NOT_MEASURED,
            "incoherent": NOT_MEASURED,
            "zero_evaluated": NOT_MEASURED,
            "absent": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
        assert cases["measured"][1] == (
            "13491/13491 instantes de test satisfacen las reglas (100.00 %, umbral > 99 %); "
            "normales 7837/7837; la medicion 88.10 % (informativo)"
        )
        assert warnings["measured"][0] == "0"
        assert "passed=True" in warnings["report_approves_itself"][1]
        assert "umbral 0.5" in warnings["report_approves_itself"][1]
        assert "'val'" in cases["other_split"][1]


@requires_pwsh
class TestSafetyCriterion:
    """Recall recalculado y el FALLADO ACEPTADO limitado a la medicion aceptada."""

    def test_each_rule_of_the_state_table(self, tmp_path: Path) -> None:
        """Cumplido, aceptado, peor, otro test, mentira, particion, rota y ausente."""

        def lying(doc: dict[str, Any]) -> None:
            doc["passed"] = True

        def no_test(doc: dict[str, Any]) -> None:
            doc["evaluation_split"] = "val"

        def broken(doc: dict[str, Any]) -> None:
            del doc["test"]["recall"]["critical"]["detected"]

        def other_model(doc: dict[str, Any]) -> None:
            doc["test"]["inputs"]["model.pt"] = OTHER_SHA

        def lost_episode(doc: dict[str, Any]) -> None:
            doc["test"]["episodes"]["detected"] = 7

        scenarios = {
            "one_miss": _write(tmp_path / "a.json", _safety(1812)),
            # 1.811 / 1.813 = 99,89 %: por debajo del umbral pero mejor que lo aceptado.
            "two_misses": _write(tmp_path / "b.json", _safety(1811)),
            "accepted": _write(tmp_path / "c.json", _safety(1810)),
            "worse": _write(tmp_path / "d.json", _safety(1809)),
            "other_test": _write(tmp_path / "e.json", _safety(997, 1000)),
            "report_approves_itself": _write(tmp_path / "f.json", _mutated(_safety(1800), lying)),
            "not_test": _write(tmp_path / "g.json", _mutated(_safety(), no_test)),
            "broken": _write(tmp_path / "h.json", _mutated(_safety(), broken)),
            "incoherent": _write(tmp_path / "i.json", _safety(1900)),
            "other_model": _write(tmp_path / "j.json", _mutated(_safety(1812), other_model)),
            "lost_episode": _write(tmp_path / "k.json", _mutated(_safety(1812), lost_episode)),
            "absent": tmp_path / "absent.json",
        }
        extra = f' -PhysicsModelSha "{MODEL_SHA}"'
        output = _run(tmp_path, _verdict_lines("Resolve-SafetyVerdict", scenarios, extra))
        cases = _cases(output)
        warnings = _cases(output, "WARN")

        expected = {
            "one_miss": MET,
            "two_misses": ACCEPTED,
            "accepted": ACCEPTED,
            "worse": FAILED,
            "other_test": FAILED,
            "report_approves_itself": FAILED,
            "not_test": NOT_MEASURED,
            "broken": NOT_MEASURED,
            "incoherent": NOT_MEASURED,
            "other_model": MET,
            "lost_episode": MET,
            "absent": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
        assert cases["accepted"][1].startswith(
            "1810/1813 CRITICAL de test detectados (99.83 %, umbral > 99.9 %); "
            "cota de Clopper-Pearson al 95 % 99.57 %; episodios 8/8; "
            "falsos positivos en normales 431/7846 (5.49 %). Aceptado (M6-4"
        )
        assert "No es la medicion aceptada" in cases["worse"][1]
        assert warnings["accepted"][0] == "0"
        assert "passed=True" in warnings["report_approves_itself"][1]
        assert "otro model.pt" in warnings["other_model"][1]
        assert "1 episodios CRITICAL de 8" in warnings["lost_episode"][1]

    def test_acceptance_is_published_in_the_evidence(self, tmp_path: Path) -> None:
        """La evidencia lleva recall, cota, episodios y la regla de aceptacion aplicada."""
        path = _write(tmp_path / "a.json", _safety(1810))
        body = (
            f'$v = Resolve-SafetyVerdict -Metrics (Read-JsonFile -Path "{path}")\n'
            'Write-Output ("EVIDENCE=" + ($v.evidence | ConvertTo-Json -Compress -Depth 4))'
        )
        evidence = json.loads(_run(tmp_path, body)["EVIDENCE"][0])
        assert evidence["missed"] == 3
        assert evidence["recall_lower_bound"] == pytest.approx(0.99572890413)
        assert evidence["episodes_detected"] == 8
        assert evidence["calibration_feasible"] is False
        assert evidence["acceptance"]["applies"] is True
        assert evidence["acceptance"]["critical"] == 1813


@requires_pwsh
class TestLatencyCriterion:
    """Solo local-cpu con N >= 10.000 decide; el peor p99 con 4 hilos, recalculado."""

    def test_each_rule_of_the_state_table(self, tmp_path: Path) -> None:
        """Cumplido, borde, lento, discrepante, entorno, N, modelo, hilos y ausente."""

        def lying(doc: dict[str, Any]) -> None:
            doc.update(p99_ms=12.0, passed=True)

        def no_four_threads(doc: dict[str, Any]) -> None:
            del doc["threads"]["4"]

        def no_agreement(doc: dict[str, Any]) -> None:
            del doc["agreement"]

        scenarios = {
            "measured": _write(tmp_path / "a.json", _latency()),
            # "< 50 ms": exactamente 50 no basta.
            "exactly_50": _write(tmp_path / "b.json", _latency((40.0, 50.0))),
            "slow": _write(tmp_path / "c.json", _latency((48.0, 61.2))),
            "report_hides_the_worst": _write(
                tmp_path / "d.json", _mutated(_latency((12.0, 55.0)), lying)
            ),
            "mismatches": _write(tmp_path / "e.json", _latency(mismatches=2)),
            "container": _write(tmp_path / "f.json", _latency(environment="container")),
            "few_instants": _write(tmp_path / "g.json", _latency(n_instants=9999)),
            "other_model": _write(tmp_path / "h.json", _latency(sha=OTHER_SHA)),
            "no_four_threads": _write(tmp_path / "i.json", _mutated(_latency(), no_four_threads)),
            "no_agreement": _write(tmp_path / "j.json", _mutated(_latency(), no_agreement)),
            "absent": tmp_path / "absent.json",
        }
        extra = f' -PhysicsModelSha "{MODEL_SHA}"'
        output = _run(tmp_path, _verdict_lines("Resolve-LatencyVerdict", scenarios, extra))
        cases = _cases(output)
        warnings = _cases(output, "WARN")

        expected = {
            "measured": MET,
            "exactly_50": FAILED,
            "slow": FAILED,
            "report_hides_the_worst": FAILED,
            "mismatches": FAILED,
            "container": NOT_MEASURED,
            "few_instants": NOT_MEASURED,
            "other_model": NOT_MEASURED,
            "no_four_threads": NOT_MEASURED,
            "no_agreement": NOT_MEASURED,
            "absent": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
        assert cases["measured"][1] == (
            "p99 23.6 ms con 4 hilos (peor de 3 repeticiones, N = 10,000, umbral < 50 ms); "
            "0 discrepancias con la fusion por lotes"
        )
        assert "'container' (p99 23.6 ms, informativo)" in cases["container"][1]
        assert "9999 instantes" in cases["few_instants"][1]
        assert "2 alertas" in cases["mismatches"][1]
        assert "p99_ms 12" in warnings["report_hides_the_worst"][1]
        assert warnings["measured"][0] == "0"


# ---------------------------------------------------------------------------
# Criterion 4: MLflow
# ---------------------------------------------------------------------------


@requires_pwsh
class TestMlflowCriterion:
    """Cada run del manifiesto y el del train, en el store local."""

    def test_each_rule_of_the_state_table(self, tmp_path: Path) -> None:
        """Store completo y cada forma de que falte o sobre algo."""
        good = _good_runs()

        def replace(run_id: str, **changes: Any) -> list[dict[str, Any]]:
            return [{**run, **changes} if run["run_id"] == run_id else run for run in good]

        stores = {
            "all_good": good,
            "grid_run_absent": [run for run in good if run["run_id"] != GRID_IDS[1]],
            "grid_run_failed": replace(GRID_IDS[0], status="FAILED"),
            "grid_run_deleted": replace(GRID_IDS[0], lifecycle_stage="deleted"),
            "grid_run_untagged": replace(GRID_IDS[2], tags={}),
            "train_absent": good[:-1],
            "train_of_other_model": replace(TRAIN_ID, tags={"model_sha256": OTHER_SHA}),
            "train_running": replace(TRAIN_ID, status="RUNNING"),
        }
        manifest = _write(tmp_path / "grid.json", _grid())
        lines = []
        for name, runs in stores.items():
            store = _store(tmp_path / name / "mlflow.db", runs)
            lines.append(
                f'$p = Get-MlflowRuns -StorePath "{store}" -Experiment $MlflowExperiment '
                f'-Python "{sys.executable}" -TagKeys @($GridTagKey, $ModelShaTagKey)\n'
                f'$v = Resolve-MlflowVerdict -Manifest (Read-JsonFile -Path "{manifest}") '
                f'-PhysicsModelSha "{MODEL_SHA}" -Probe $p.Probe -ProbeProblem $p.Problem '
                "-Lambdas @{ lambda_energy = 1000.0; lambda_mass = 100000.0 }\n"
                f'Case "{name}" $v\nWarn "{name}" $v'
            )
        unregistered = _write(tmp_path / "unregistered.json", _grid((GRID_IDS[0], None)))
        other_winner = _write(tmp_path / "winner.json", _grid(winner=(0.0, 1e5)))
        good_store = tmp_path / "all_good" / "mlflow.db"
        absent_store = tmp_path / "nothing" / "mlflow.db"
        extra = {
            "null_run_id": (unregistered, good_store, MODEL_SHA, EXPERIMENT),
            "other_winner": (other_winner, good_store, MODEL_SHA, EXPERIMENT),
            "no_manifest": (tmp_path / "absent.json", good_store, MODEL_SHA, EXPERIMENT),
            "no_store": (manifest, absent_store, MODEL_SHA, EXPERIMENT),
            "no_experiment": (manifest, good_store, MODEL_SHA, "otro"),
            "no_physics": (manifest, good_store, "", EXPERIMENT),
        }
        for name, (grid, store, sha, experiment) in extra.items():
            lines.append(
                f'$p = Get-MlflowRuns -StorePath "{store}" -Experiment "{experiment}" '
                f'-Python "{sys.executable}" -TagKeys @($GridTagKey, $ModelShaTagKey)\n'
                f'$v = Resolve-MlflowVerdict -Manifest (Read-JsonFile -Path "{grid}") '
                f'-PhysicsModelSha "{sha}" -Probe $p.Probe -ProbeProblem $p.Problem '
                "-Lambdas @{ lambda_energy = 1000.0; lambda_mass = 100000.0 }\n"
                f'Case "{name}" $v\nWarn "{name}" $v'
            )
        lines.append(
            'Case "probe_failed" (Resolve-MlflowVerdict '
            f'-Manifest (Read-JsonFile -Path "{manifest}") '
            f'-PhysicsModelSha "{MODEL_SHA}" -Probe $null -ProbeProblem "sin python")'
        )
        output = _run(tmp_path, "\n".join(lines))
        cases = _cases(output)
        warnings = _cases(output, "WARN")

        expected = {
            "all_good": MET,
            "grid_run_absent": FAILED,
            "grid_run_failed": FAILED,
            "grid_run_deleted": FAILED,
            "grid_run_untagged": FAILED,
            "train_absent": FAILED,
            "train_of_other_model": FAILED,
            "train_running": FAILED,
            "null_run_id": FAILED,
            "other_winner": MET,
            "no_manifest": NOT_MEASURED,
            "no_store": NOT_MEASURED,
            "no_experiment": FAILED,
            "no_physics": NOT_MEASURED,
            "probe_failed": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
        assert cases["all_good"][1] == (
            "3/3 runs de la rejilla FINISHED con grid=pinn-lambda y 1 run 'train' del modelo "
            "evaluado en mlruns/mlflow.db"
        )
        assert GRID_IDS[1] in cases["grid_run_absent"][1]
        assert "1 runs del manifiesto sin run_id" in cases["null_run_id"][1]
        assert "model_sha256 dddddddddddd" in cases["train_absent"][1]
        assert warnings["all_good"][0] == "0"
        assert "no es el lambda de params.yaml" in warnings["other_winner"][1]
        assert "sin python" in cases["probe_failed"][1]

    def test_params_lambdas_are_read_from_the_pinn_section(self, tmp_path: Path) -> None:
        """Get-ParamsLambdas: params.yaml real, sintetico y sin las claves."""
        synthetic = _PARAMS.replace("\n", "`n")
        body = rf"""
$real = Get-ParamsLambdas -Text (Get-Content -LiteralPath "{PARAMS}" -Raw)
Write-Output ("REAL=" + $real["lambda_energy"] + "," + $real["lambda_mass"])
$synthetic = Get-ParamsLambdas -Text "{synthetic}"
Write-Output ("SYNTHETIC=" + $synthetic["lambda_energy"] + "," + $synthetic["lambda_mass"])
Write-Output ("NONE=" + ($null -eq (Get-ParamsLambdas -Text "pinn:`n  seed: 42`n")))
"""
        output = _run(tmp_path, body)
        training = load_pinn_train_params(PARAMS)
        energy, mass = (float(v) for v in output["REAL"][0].split(","))
        assert (energy, mass) == (training.lambda_energy, training.lambda_mass)
        assert output["SYNTHETIC"] == ["1000,100000"]
        assert output["NONE"] == ["True"]


# ---------------------------------------------------------------------------
# Criterion repro: DVC
# ---------------------------------------------------------------------------


@requires_pwsh
class TestReproducibilityCriterion:
    """dvc status de las tres etapas, lock completo y, si se pide, desde cero."""

    def test_the_parsers_agree_with_the_real_dvc_files(self, tmp_path: Path) -> None:
        """Las etapas estan declaradas y los hashes leidos son los del lock real."""
        body = rf"""
$yaml = Get-Content -LiteralPath "{REPO_ROOT / "dvc.yaml"}" -Raw
$lock = Get-Content -LiteralPath "{REPO_ROOT / "dvc.lock"}" -Raw
$declared = @(Get-StageNames -Text $yaml)
Write-Output ("MISSING=" + (@($PinnStages | Where-Object {{ $_ -notin $declared }}) -join ","))
$hashes = Select-StageHashes -Hashes (Get-LockOutputHashes -Text $lock) -Stages $PinnStages
foreach ($key in $hashes.Keys) {{ Write-Output ("HASH=" + $key + "=" + $hashes[$key]) }}
"""
        output = _run(tmp_path, body)

        assert output["MISSING"] == [""]
        lock = yaml.safe_load(_read(REPO_ROOT / "dvc.lock"))["stages"]
        expected = {
            f"{stage}:{out['path']}": out["md5"]
            for stage in ("prepare_sim", "train", "evaluate")
            if stage in lock
            for out in lock[stage].get("outs", [])
        }
        assert dict(entry.rsplit("=", 1) for entry in output.get("HASH", [])) == expected
        assert "prepare_sim:data/processed/sim_pinn" in expected

    def test_each_rule_of_the_state_table(self, tmp_path: Path) -> None:
        """Etapas sin declarar o sin lock, status sucio o roto y los cuatro desenlaces."""
        body = r"""
function Status($json) { Get-DvcStatusSummary -Status ($json | ConvertFrom-Json -AsHashtable) }
function Scratch($state, $detail) { [pscustomobject]@{ Status = $state; Detail = $detail } }
function Repro([string[]]$d, [string[]]$l, $s, $p = "", $x = $null) {
    Resolve-ReproducibilityVerdict -NotDeclared $d -NotLocked $l -StatusSummary $s `
        -StatusProblem $p -Scratch $x
}
$clean = Status '{}'
$deps = Status '{"train": [{"changed deps": {"params.yaml": "modified"}}]}'
$deleted = Status '{"evaluate": [{"changed outs": {"metrics/x.json": "deleted"}}]}'
$modified = Status '{"train": [{"changed outs": {"models/pinn/candidate": "modified"}}]}'
Case "clean" (Repro @() @() $clean)
Case "not_declared" (Repro @("evaluate") @("evaluate") $null)
Case "not_locked" (Repro @() @("train", "evaluate") $null)
Case "changed_deps" (Repro @() @() $deps)
Case "out_deleted" (Repro @() @() $deleted)
Case "out_modified" (Repro @() @() $modified)
Case "status_unavailable" (Repro @() @() $null "sin dvc")
Case "scratch_matched" (Repro @() @() $clean "" (Scratch "matched" "6 salidas"))
Case "scratch_mismatch" (Repro @() @() $clean "" (Scratch "mismatch" "a:b"))
Case "scratch_failed" (Repro @() @() $clean "" (Scratch "failed" "boom"))
Case "scratch_unavailable" (Repro @() @() $clean "" (Scratch "unavailable" "sin git"))
"""
        cases = _cases(_run(tmp_path, body))
        expected = {
            "clean": MET,
            "not_declared": FAILED,
            "not_locked": FAILED,
            "changed_deps": NOT_MEASURED,
            "out_deleted": NOT_MEASURED,
            "out_modified": FAILED,
            "status_unavailable": NOT_MEASURED,
            "scratch_matched": MET,
            "scratch_mismatch": FAILED,
            "scratch_failed": FAILED,
            # Si se pidio la prueba fuerte y no se pudo completar, no se da por cumplida.
            "scratch_unavailable": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
        assert "sin -FromScratch" in cases["clean"][1]
        assert "train, evaluate" in cases["not_locked"][1]
        assert "bit a bit" in cases["scratch_matched"][1]

    def test_get_dvc_status_asks_for_the_three_stages(self, tmp_path: Path) -> None:
        """`dvc status prepare_sim train evaluate --json`, y sus fallos."""
        body = r"""
function dvc {
    $global:LASTEXITCODE = 0
    Write-Output ($args -join " ") | Out-File -LiteralPath "__ARGS__" -Encoding utf8
    if ($env:FAKE_DVC -eq "error") { $global:LASTEXITCODE = 255; "ERROR: unexpected" }
    elseif ($env:FAKE_DVC -eq "garbage") { "not json" }
    else { "{}" }
}
foreach ($mode in @("clean", "garbage", "error")) {
    $env:FAKE_DVC = $mode
    $r = Get-DvcStatus -Root "__ROOT__" -Stages $PinnStages
    Write-Output ("CASE=$mode|" + ($null -ne $r.Summary) + "|" + $r.Problem)
}
""".replace("__ARGS__", str(tmp_path / "args.txt")).replace("__ROOT__", str(tmp_path))
        cases = _cases(_run(tmp_path, body))

        assert _read(tmp_path / "args.txt").strip() == "status prepare_sim train evaluate --json"
        assert cases["clean"] == ("True", "")
        assert "no devolvio JSON" in cases["garbage"][1]
        assert "255" in cases["error"][1]

    def test_from_scratch_rebuilds_the_stages_in_a_copy(self, tmp_path: Path) -> None:
        """Copia sin dvc.lock, repro de las etapas, comparacion de SUS hashes y limpieza."""
        root = tmp_path / "project"
        (root / "configs").mkdir(parents=True)
        (root / "dvc.yaml").write_text(_STAGES_YAML, encoding="utf-8")
        (root / "dvc.lock").write_text(_STAGES_LOCK, encoding="utf-8")
        (root / "configs" / "x.yaml").write_text("a: 1\n", encoding="utf-8")
        record = tmp_path / "record.txt"
        # simulate con otro hash en la copia no cuenta (es de la Fase 3): solo las tres.
        same = _STAGES_LOCK.replace("0000.dir", "9999.dir")
        different = _STAGES_LOCK.replace("dddd.dir", "1111.dir")
        body = r"""
function git { $global:LASTEXITCODE = 0; "dvc.yaml"; "dvc.lock"; ".dvc/config"; "configs/x.yaml" }
function dvc {
    $global:LASTEXITCODE = 0
    if ($args[0] -eq "repro") {
        $line = "cwd=" + (Get-Location).Path + " lock=" + (Test-Path "dvc.lock") +
            " config=" + (Test-Path "configs/x.yaml") + " args=" + ($args -join " ")
        Add-Content -LiteralPath "__RECORD__" -Value $line
        if ($env:FAKE_REPRO -eq "fail") { $global:LASTEXITCODE = 1; "ERROR: failed to reproduce" }
        elseif ($env:FAKE_REPRO -eq "same") { Set-Content -LiteralPath "dvc.lock" $env:SAME_LOCK }
        else { Set-Content -LiteralPath "dvc.lock" -Value $env:DIFFERENT_LOCK }
    }
}
foreach ($mode in @("same", "different", "fail")) {
    $env:FAKE_REPRO = $mode
    $s = Invoke-FromScratch -Root "__ROOT__" -Stages $PinnStages
    Write-Output ("CASE=$mode|" + $s.Status + "|" + $s.Detail)
}
""".replace("__RECORD__", str(record)).replace("__ROOT__", str(root))
        env_body = (
            f"$env:SAME_LOCK = @'\n{same}'@\n$env:DIFFERENT_LOCK = @'\n{different}'@\n" + body
        )
        cases = _cases(_run(tmp_path, env_body))

        assert cases["same"] == (
            "matched",
            "6 salidas de prepare_sim, train, evaluate con el mismo hash.",
        )
        assert cases["different"][0] == "mismatch"
        difference = cases["different"][1]
        assert "train:models/pinn/candidate (esperado dddd.dir, obtenido 1111.dir)" in difference
        assert "simulate" not in difference
        assert cases["fail"] == ("failed", "ERROR: failed to reproduce")
        runs = _read(record).splitlines()
        assert len(runs) == 3
        for line in runs:
            assert (
                "lock=False config=True args=repro --no-run-cache prepare_sim train evaluate"
                in line
            )
            copy_dir = Path(line.split("cwd=", 1)[1].split(" lock=", 1)[0])
            assert copy_dir.name.startswith("rg-")
            assert not copy_dir.exists(), "la copia temporal debe borrarse"
        assert _read(root / "dvc.lock") == _STAGES_LOCK
        assert sorted(p.name for p in root.iterdir()) == ["configs", "dvc.lock", "dvc.yaml"]


# ---------------------------------------------------------------------------
# Deliverables
# ---------------------------------------------------------------------------


def _guard_report(path: Path, states: dict[str, str], commit: str = "a8bb24f") -> Path:
    """Write a report with the shape New-ReportDocument of Verify-Phase2/3.ps1 produces."""
    criteria = [{"id": cid, "state": state} for cid, state in states.items()]
    return _write(path, {"commit": commit, "exit_code": 0, "criteria": criteria})


@requires_pwsh
class TestDeliverables:
    """Guardias de Fase 2 y 3, SHAP y documentos: sin bloquear."""

    def test_phase_guards(self, tmp_path: Path) -> None:
        """2 y 4 de Fase 2; 1-4 de Fase 3; fallado, sin medir, otro commit, ausente."""
        phase2 = {"1": NOT_MEASURED, "2": MET, "3": NOT_MEASURED, "4": MET}
        phase3 = {"1": MET, "2": MET, "3": MET, "4": MET}
        reports = {
            "p2_guarded": (2, _guard_report(tmp_path / "a.json", phase2)),
            "p2_dvc_failed": (2, _guard_report(tmp_path / "b.json", {**phase2, "4": FAILED})),
            "p3_closed": (3, _guard_report(tmp_path / "c.json", phase3)),
            "p3_volume_failed": (3, _guard_report(tmp_path / "d.json", {**phase3, "3": FAILED})),
            "p3_repro_unmeasured": (
                3,
                _guard_report(tmp_path / "e.json", {**phase3, "4": NOT_MEASURED}),
            ),
            "p3_other_commit": (3, _guard_report(tmp_path / "f.json", phase3, commit="d04b1f6")),
            "p3_absent": (3, tmp_path / "absent.json"),
        }
        lines = []
        for name, (phase, path) in reports.items():
            criteria = "$Phase2GuardCriteria" if phase == 2 else "$Phase3GuardCriteria"
            lines.append(
                f'$v = Resolve-GuardVerdict -Id "fase{phase}" -Phase {phase} -Criteria {criteria} '
                f'-HowTo "rehaz" -Report (Read-JsonFile -Path "{path}") '
                '-HeadCommit "a8bb24f-dirty"\n'
                f'Case "{name}" $v\nWarn "{name}" $v\n'
                f'Write-Output ("BLOCKING={name}|" + $v.blocking + "|" + $v.id)'
            )
        output = _run(tmp_path, "\n".join(lines))
        cases = _cases(output)
        warnings = _cases(output, "WARN")
        blocking = _cases(output, "BLOCKING")

        expected = {
            "p2_guarded": MET,
            "p2_dvc_failed": FAILED,
            "p3_closed": MET,
            "p3_volume_failed": FAILED,
            "p3_repro_unmeasured": NOT_MEASURED,
            "p3_other_commit": MET,
            "p3_absent": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
            assert blocking[name][0] == "False"
        assert cases["p2_guarded"][1] == "Verify-Phase2.ps1 da CUMPLIDO en los criterios 2, 4."
        assert warnings["p3_closed"][0] == "0"
        assert warnings["p3_other_commit"][0] == "1"
        assert blocking["p3_closed"][1] == "fase3"

    def test_explain(self, tmp_path: Path) -> None:
        """Completo, sin un nsamples, top-k distinto, explicaciones cortas y ausente."""

        def drop_setting(doc: dict[str, Any]) -> None:
            del doc["nsamples"]["500"]

        def other_top(doc: dict[str, Any]) -> None:
            doc["top_k"] = 5

        def short(doc: dict[str, Any]) -> None:
            doc["explanations"] = doc["explanations"][:1]

        def other_model(doc: dict[str, Any]) -> None:
            doc["inputs"]["model.pt"] = OTHER_SHA

        scenarios = {
            "complete": _write(tmp_path / "a.json", _explain()),
            "missing_setting": _write(tmp_path / "b.json", _mutated(_explain(), drop_setting)),
            "other_top_k": _write(tmp_path / "c.json", _mutated(_explain(), other_top)),
            "short": _write(tmp_path / "d.json", _mutated(_explain(), short)),
            "other_model": _write(tmp_path / "e.json", _mutated(_explain(), other_model)),
            "absent": tmp_path / "absent.json",
        }
        extra = f' -PhysicsModelSha "{MODEL_SHA}"'
        output = _run(tmp_path, _verdict_lines("Resolve-ExplainVerdict", scenarios, extra))
        cases = _cases(output)
        warnings = _cases(output, "WARN")

        expected = {
            "complete": MET,
            "missing_setting": FAILED,
            "other_top_k": FAILED,
            "short": FAILED,
            "other_model": MET,
            "absent": NOT_MEASURED,
        }
        for name, state in expected.items():
            assert cases[name][0] == state, f"{name}: {cases[name]}"
        assert cases["complete"][1] == (
            "2 explicaciones top-3; coste p50 2.5 ms (50), 5.0 ms (100), 10.0 ms (200), "
            "25.0 ms (500)"
        )
        assert "otro model.pt" in warnings["other_model"][1]

    def test_docs(self, tmp_path: Path) -> None:
        """Presentes, ausentes y vacios."""
        body = r"""
Case "present" (Resolve-DocsVerdict -Sizes ([ordered]@{ "a.md" = 10; "b.md" = 3 }))
Case "absent" (Resolve-DocsVerdict -Sizes ([ordered]@{ "a.md" = 10; "b.md" = -1 }))
Case "empty" (Resolve-DocsVerdict -Sizes ([ordered]@{ "a.md" = 0; "b.md" = 3 }))
"""
        cases = _cases(_run(tmp_path, body))
        assert cases["present"] == (MET, "Presentes: a.md, b.md.")
        assert cases["absent"] == (FAILED, "Documentos ausentes: b.md.")
        assert cases["empty"] == (FAILED, "Documentos vacios: a.md.")


# ---------------------------------------------------------------------------
# Exit codes and the whole script
# ---------------------------------------------------------------------------


def _project(tmp_path: Path, *, detected: int = 1812) -> Path:
    """Create a synthetic repository with every artifact Verify-Phase4.ps1 reads."""
    root = tmp_path / "project"
    _write(root / "metrics" / "pinn_physics_metrics.json", _physics())
    _write(root / "metrics" / "pinn_safety_metrics.json", _safety(detected))
    _write(root / "metrics" / "pinn_latency.json", _latency())
    _write(root / "metrics" / "pinn_explain.json", _explain())
    _write(root / "metrics" / "pinn_grid.json", _grid())
    _store(root / "mlruns" / "mlflow.db", _good_runs())
    (root / "params.yaml").write_text(_PARAMS, encoding="utf-8")
    (root / "dvc.yaml").write_text(_STAGES_YAML, encoding="utf-8")
    (root / "dvc.lock").write_text(_STAGES_LOCK, encoding="utf-8")
    for relative in ("Docs/ReactorGuard_Fase4_Plan.md", "Docs/ReactorGuard_Fase4_PINN.md"):
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text("# doc\n", encoding="utf-8")
    return root


_RUN_ALL = _FAKE_DVC_CLEAN + '$code = Invoke-VerifyPhase4\nWrite-Output ("EXIT=" + $code)'


def _report(root: Path) -> dict[str, Any]:
    """Return the verification report the script wrote."""
    document: dict[str, Any] = json.loads(
        _read(root / "tests" / "results" / "phase4_verification.json")
    )
    return document


def _states(report: dict[str, Any], key: str = "criteria") -> dict[str, str]:
    """Return {id: state} from a verification report."""
    return {item["id"]: item["state"] for item in report[key]}


@requires_pwsh
class TestExitCodes:
    """0 cumplidos (o aceptado), 1 algun fallado, 2 alguno sin medir, 3 error interno."""

    def test_exit_code_function(self, tmp_path: Path) -> None:
        """Get-ExitCode: FALLADO gana; el aceptado no bloquea; los entregables no cuentan."""
        body = r"""
function V($state, $blocking) {
    New-Verdict -Id "i" -Name "n" -Blocking $blocking -State $state -Detail "d"
}
Write-Output ("EXIT=" + (Get-ExitCode -Verdicts @((V "CUMPLIDO" $true), (V "CUMPLIDO" $true))))
$accepted = V "FALLADO ACEPTADO" $true
Write-Output ("EXIT=" + (Get-ExitCode -Verdicts @((V "CUMPLIDO" $true), $accepted)))
Write-Output ("EXIT=" + (Get-ExitCode -Verdicts @($accepted, (V "NO MEDIDO" $true))))
Write-Output ("EXIT=" + (Get-ExitCode -Verdicts @((V "FALLADO" $true), (V "NO MEDIDO" $true))))
Write-Output ("EXIT=" + (Get-ExitCode -Verdicts @((V "CUMPLIDO" $true), (V "FALLADO" $false))))
try { V "OTRO" $true | Out-Null; Write-Output "EXIT=no-throw" } catch { Write-Output "EXIT=throw" }
"""
        assert _run(tmp_path, body)["EXIT"] == ["0", "0", "2", "1", "0", "throw"]

    def test_everything_met_exits_zero(self, tmp_path: Path) -> None:
        """Metricas, store y DVC coherentes: los cinco criterios cierran."""
        root = _project(tmp_path)
        output = _run(tmp_path, _RUN_ALL, root=root)

        assert output["EXIT"] == ["0"]
        report = _report(root)
        assert _states(report) == {"1": MET, "2": MET, "3": MET, "4": MET, "repro": MET}
        assert report["exit_code"] == 0
        assert report["phase"] == 4
        assert report["from_scratch"] is False
        deliverables = _states(report, "deliverables")
        assert deliverables["explain"] == MET
        assert deliverables["docs"] == MET
        # Sin informes de Fase 2 y 3 los guardias quedan sin medir y no cambian la salida.
        assert deliverables["fase2"] == NOT_MEASURED
        assert deliverables["fase3"] == NOT_MEASURED
        assert not any(item["blocking"] for item in report["deliverables"])

    def test_the_accepted_measurement_exits_zero(self, tmp_path: Path) -> None:
        """1.810 / 1.813: FALLADO ACEPTADO, contado aparte, y salida 0."""
        root = _project(tmp_path, detected=1810)
        output = _run(tmp_path, _RUN_ALL, root=root)

        assert output["EXIT"] == ["0"]
        report = _report(root)
        assert _states(report)["2"] == ACCEPTED
        assert report["summary"]["criteria"] == {
            MET: 4,
            FAILED: 0,
            NOT_MEASURED: 0,
            ACCEPTED: 1,
        }

    def test_a_worse_recall_exits_one(self, tmp_path: Path) -> None:
        """1.809 / 1.813 no es lo aceptado: FALLADO y salida 1."""
        root = _project(tmp_path, detected=1809)
        output = _run(tmp_path, _RUN_ALL, root=root)

        assert output["EXIT"] == ["1"]
        assert _states(_report(root))["2"] == FAILED

    def test_latency_not_measured_on_windows_exits_two(self, tmp_path: Path) -> None:
        """Sin pinn_latency.json (o solo la del contenedor) el criterio 3 queda sin medir."""
        root = _project(tmp_path)
        _write(root / "metrics" / "pinn_latency.json", _latency(environment="container"))
        output = _run(tmp_path, _RUN_ALL, root=root)

        assert output["EXIT"] == ["2"]
        assert _states(_report(root))["3"] == NOT_MEASURED

    def test_missing_store_is_not_a_failure(self, tmp_path: Path) -> None:
        """Sin mlruns/ el criterio 4 queda sin medir y no se crea nada."""
        root = _project(tmp_path)
        shutil.rmtree(root / "mlruns")
        output = _run(tmp_path, _RUN_ALL, root=root)

        assert output["EXIT"] == ["2"]
        assert _states(_report(root))["4"] == NOT_MEASURED
        assert not (root / "mlruns").exists()

    def test_a_crash_while_measuring_one_criterion_does_not_stop_the_others(
        self, tmp_path: Path
    ) -> None:
        """Invoke-Guarded convierte la excepcion de un criterio en NO MEDIDO."""
        root = _project(tmp_path)
        (root / "dvc.yaml").unlink()
        output = _run(tmp_path, _RUN_ALL, root=root)

        assert output["EXIT"] == ["2"]
        report = _report(root)
        assert _states(report) == {
            "1": MET,
            "2": MET,
            "3": MET,
            "4": MET,
            "repro": NOT_MEASURED,
        }
        assert "Error al medir" in report["criteria"][4]["detail"]

    def test_an_internal_error_exits_three(self, tmp_path: Path) -> None:
        """Un fallo del propio verificador no se disfraza de veredicto sobre la fase."""
        root = _project(tmp_path)
        blocker = tmp_path / "not-a-directory"
        blocker.write_text("un fichero donde deberia haber un directorio", encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("COV_CORE")}
        result = subprocess.run(  # noqa: S603  (pwsh resuelto con shutil.which, script propio)
            [
                str(PWSH),
                "-NoProfile",
                "-File",
                str(SCRIPT),
                "-ProjectRoot",
                str(root),
                "-PythonPath",
                sys.executable,
                "-ResultsDir",
                str(blocker / "results"),
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
            env=env,
        )
        assert result.returncode == 3, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        assert "ERROR del verificador" in result.stdout
