# ReactorGuard — Registro de Progreso
**Nuclear Reactor Anomaly Detection Platform**
*Actualizado: 2026-12-07 — Fase 2 verificada contra el commit `d35f802`; **Fase 3 cerrada en local** (F3-M7: `Verify-Phase3.ps1 -FromScratch` con los 4 criterios CUMPLIDOS); F3-M1 a F3-M7 commiteados (rama `feat/stage-simulate`, `afa5e85`); **Fase 4: plan aprobado; F4-M1 (stage `prepare_sim`), F4-M2 (modelo y perdidas fisicas) y F4-M3 (loop, MLflow y stage `train`) hechos** (en `main`, 2026-11-24); **F4-M4 a F4-M7 hechos** (en `main`, 2026-11-30; criterio 2 FALLADO en el contenedor, 99,83 %, aceptado como limite); **F4-M8 hecho** (2026-12-03: `Verify-Phase4.ps1` y referencia de la fase; veredicto pendiente de las mediciones de Windows); **Fase 5: plan aprobado (F5-M0, 2026-12-04); F5-M1 hecho (2026-12-05: seccion `bnn:`, deps `ml/models` de `train` y `evaluate` estrechadas, `mapie>=1.4,<2`); F5-M2 hecho (2026-12-06: BNN, `train_bnn.py` y stage `train_bnn`; senales tempranas de que D5-4 y D5-6 no se alcanzan); F5-M3 hecho (2026-12-07: el usuario revisa D5-4 y D5-6 a su version agregada; `conformal.py`; el D5-6 revisado tampoco se alcanza, 0,29, pendiente de decision); F5-M4 hecho (2026-12-11: el usuario mantiene D5-6 en > 0,6; `calibration_check.py` y stage `evaluate_bnn`: cobertura 95,08 % y ECE 0,017 CUMPLIDOS, Pearson 0,291 FALLADO)***

Este documento distingue tres cosas que antes se confundian: **codigo escrito**, **verificado en local**
y **criterio medido en el entorno real**. Una tarea puede estar completada como codigo y aun asi no
tener su criterio de exito medido.

---

## Estado General

| Fase | Nombre | Semanas | Estado |
|------|--------|---------|--------|
| 1 | Foundation – GKE + Kafka | 1–2 | Codigo completo, **sin desplegar**; criterios sin medir |
| 2 | Data Pipeline + Sensor Validator | 3–4 | **Codigo completo y verificado en local**; criterios 2 y 4 CUMPLIDOS, 1 y 3 NO MEDIDOS hasta medir en el cluster |
| 3 | Simulation Layer (OpenMC + PyDy) | 5 | **Cerrada en local (F3-M7)**: los 4 criterios CUMPLIDOS con `Verify-Phase3.ps1 -FromScratch` (salida 0): 8/8 tipos y 144/144 modos, conservacion 100 % y matriz esperada, 1.377.000 lecturas con verdad-terreno (168.958 con fallo, opcion B de D11), stage `simulate` reproducible bit a bit. F3-M8 (OpenMC) opcional y pendiente. Referencia en `ReactorGuard_Fase3_Simulacion.md`; plan en `ReactorGuard_Fase3_Plan.md` |
| 4 | ML Core – PINN Training | 6–7 | **Codigo completo (F4-M1 a F4-M8); veredicto pendiente de Windows**: criterio 1 CUMPLIDO en el contenedor (100 %); criterio 2 FALLADO ACEPTADO (99,83 %, M6-4); criterios 3 (latencia `local-cpu`), 4 (MLflow) y repro pendientes de generar en Windows las metricas, el manifiesto de la rejilla y `dvc.lock`. `Verify-Phase4.ps1` decide (salida 0 = cerrada). Referencia en `ReactorGuard_Fase4_PINN.md`; plan en `ReactorGuard_Fase4_Plan.md` |
| 5 | Uncertainty – BNN + Conformal Prediction | 8 | **Plan aprobado (F5-M0, 2026-12-04)**: D5-1 a D5-14 en `ReactorGuard_Fase5_Plan.md` (Bayes by Backprop heteroscedastico, conformal normalizado por sensor, fusion 0,35/0,35/0,30 fija, recall de la fusion completa en lugar de "score > 0,8", K = 32 con banco de ruido fijo, criterios de calidad estrictos). **F5-M1 hecho** (parametros `bnn:` y deps de DVC); **F5-M2 hecho** (BNN y stage `train_bnn`); **F5-M3 hecho** (conformal y umbral de anchura; D5-4 y D5-6 revisados a su version agregada); **F5-M4 hecho** (calibration check y stage `evaluate_bnn`: criterios 1 y 2 CUMPLIDOS, criterio 3 FALLADO) |
| 6 | API + K8s Serving | 9–10 | No iniciada (solo andamiaje, 2 de 4 endpoints devuelven 501) |
| 7 | CI/CD + Security Gates | 11 | Solo esqueleto (`ci.yaml`, `terraform.yaml`, `dependabot.yml`) |
| 8 | Observability Stack | 12 | No iniciada; `observability/` solo contiene el dashboard `data-pipeline` (T4.6, adelantado desde Fase 2) |

### Linea base medida (2026-10-11, cierre de M9)

```
pytest tests/unit tests/safety --cov --cov-fail-under=70
  1836 passed, 3 skipped       cobertura TOTAL 99,41%   (3747 sentencias, 22 sin cubrir)   458 s
ruff check .                   All checks passed
mypy ml/ api/ data/            no issues found in 66 source files
dvc status                     Data and pipelines are up to date

dvc.yaml                       download_tep -> explore_tep -> adapt_tep -> featurize -> {feast_source, split}

data/processed/tep             22 particiones   550.160 lecturas
data/processed/features        22 particiones   550.160 filas x 31 columnas
data/processed/feast_source    22 runs          550.160 filas (linea temporal sintetica)
data/processed/splits          train 385.112 / val 82.524 / test 82.524
```

Evolucion de la suite: 585 passed al abrir la Fase 2 (M0) -> 1803 al cerrar M8 -> 1836 con los 32 tests de
`Verify-Phase2.ps1` y el contraste de `$ProjectId`. Los 3 omitidos de abajo no han cambiado.

Los 3 tests omitidos son la suite de `tests/safety/test_safety_constraints.py`, marcada `skip`
a proposito hasta la Fase 3 (depende de `reactor_simulator.py`, roto contra el schema canonico).

### Linea base al cierre de F3-M1 (2026-10-11, commit `b343fb7`)

```
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2053 passed, 4 skipped       cobertura TOTAL 99,47%   (4507 sentencias, 24 sin cubrir)   525 s
ruff check .                   All checks passed
mypy ml/ api/ data/            no issues found in 72 source files
dvc status                     Data and pipelines are up to date
```

El omitido nuevo es `test_nodes_match_iapws` (`importorskip("iapws")`): `iapws` es dependencia de
desarrollo y no esta en el venv. Cobertura por modulo nuevo de `data/simulation`: `thermal_model` 100 %,
`water_properties` 100 %, `plant_params` 100 %, `sensor_catalog` 100 %, `build_water_table` 98 % (solo el
guard `__main__`).

### Linea base al cierre de F3-M2 (2026-10-11, sin commitear)

```
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2184 passed, 4 skipped       cobertura TOTAL 99,50%   (4755 sentencias, 24 sin cubrir)   457 s
ruff check .                   All checks passed
mypy ml/ api/ data/            no issues found in 73 source files
dvc status                     Data and pipelines are up to date
```

Cobertura del modulo nuevo: `physics_constraints` 100 %; `plant_params` sigue en 100 % con sus 6 claves
nuevas. Los 24 sin cubrir son los mismos que al cierre de F3-M1 (el guard `__main__` de
`build_water_table` y codigo de Fase 2).

### Linea base al cierre de F3-M3 (2026-10-11, sin commitear)

```
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2399 passed, 3 failed, 4 skipped   cobertura TOTAL 99,48%   (5625 sentencias, 29 sin cubrir)
ruff check .                   All checks passed
mypy ml/ api/ data/            no issues found in 78 source files
dvc status                     Data and pipelines are up to date
```

**Los 3 fallos son `TestRepositoryParams` de `tests/unit/test_simulation_params.py`**: leen la seccion
`simulation:` del `params.yaml` del repo, que **todavia es la antigua**. La edicion quedo pendiente
(el diff esta en el informe del hito). Con la
seccion nueva aplicada son 2402 passed. El tiempo de la suite (2043 s) NO es comparable con los 457-477 s de
las lineas base anteriores: Kernel-Power registro suspensiones (eventos 506/507 a las 20:04, 20:06 y 20:32)
dentro de ese intervalo; la misma suite tardo 477 s en la corrida anterior. Las mediciones del informe de
F3-M3 (19:35-19:41) no tienen eventos de suspension en su intervalo.

Cobertura de los modulos nuevos: `simulation_params` 100 %, `scenario` 100 %, `dataset_builder` 100 %,
`physics_constraints` 100 % (con `rule_margins`), `reactor_simulator` 99 %, `simulation_study` 99 %,
`derive_sim_spans` 97 % (los tres con el guard `__main__` sin cubrir). `reactor_simulator.py` salio del `omit`
de cobertura y del override de mypy. Omitidos: los mismos 4 (3 de `tests/safety` hasta F3-M6 y el contraste
con `iapws`).

Mediciones de F3-M3 (detalle en `Docs/physics_constraints.md`, seccion 11): sigma de lazo 0,15 K (con 0,30 K
la regla de energia daba 22 violaciones en 51.000 instantes normales; con 0,15 K, 0), peor residuo de energia
3,92 % y de masa 4,41 %; cadencia 1/10/60/180 s: 0 violaciones sobre valores verdaderos, max abs(dT/dt) del
estado 0,22 C/s; regla de masa evaluable en 15,0 / 94,9 / 99,7 / 99,2 % de las muestras medidas; validador
de Fase 2 a 180 s: 90 alertas por 1000 lecturas, todas `kalman_anomaly` en los 5 canales de caudal;
determinismo identico entre dos construcciones y entre procesos; 414 pasos/s extremo a extremo, dataset
completo (1.377.000 lecturas) en 146 s y 75,2 MB.

### Linea base al cierre de F3-M5 (2026-10-17, codigo en `967ccb7`, mediciones y documentos sin commitear)

```
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2804 passed, 4 skipped       cobertura TOTAL 99,58%   (7340 sentencias, 31 sin cubrir)
ruff check .                   All checks passed
mypy ml/ api/ data/            no issues found in 82 source files
dvc status                     Data and pipelines are up to date
```

**No se cita la duracion de la suite**: pytest marco 74.551 s (20 h 42 min) porque Windows se suspendio
durante la corrida (Kernel-Power 506/507). La corrida anterior de M5, con la suite a medias de editar, dio 2585
passed y 3 failed; los 3 fallos eran de editar `simulation_study.py` mientras los subprocesos de los tests lo
importaban (confirmado: sin editar durante la corrida, 0 fallos). Los 4 omitidos son los de siempre (3 de
`tests/safety` hasta F3-M6 y el contraste con `iapws`); los 10 avisos son de `prometheus_client` en
`test_validation_consumer.py` (Fase 2). `ruff format --check` marca 85 ficheros del repo: es anterior a Fase 3 y
no es una puerta del proyecto.

Cobertura de los modulos nuevos: `instrument_faults`, `scenario_planner`, `coverage`, `scenario`,
`dataset_builder`, `plant_params` 100 %; `reactor_simulator` 99 % y `simulation_study` 99 % (guard
`__main__`).

Mediciones de F3-M5 (detalle en `Docs/physics_constraints.md`, seccion 13): matriz de 15 celdas de instrumento x
14 sensores x 2 sentidos, votada y por canal (0 violaciones fuera de los roles); validador de Fase 2: deriva baja
y sesgo bajo invisibles (0/10), pico 3/100, 68/100 y 100/100 por nivel; **D11 inalcanzable**: 397 runs
necesarios frente a 32, tasa maxima 1,44 % con CRITICAL 0,43 % con los pesos de D11; plan factible (tasa 0,12,
pesos 0,55/0,38/0,06/0,01) generado entero: 12,27 % etiquetado, plan == frame en 34/34 runs, 8/8 tipos, 144/144
modos, 75,6 MB, vacio 838/457/834 s por run.

### Compatibilidad con pandas 3 (2026-11-05, rama `feat/compat-pandas-3`)

`pandas 3` no se puede instalar con el proyecto: **feast 0.67 (la ultima) declara `pandas<3`**. El codigo ya es
compatible: con pandas 3 la resolucion implicita de fechas (us) corrompia `injected_at` de los fallos de
instrumento (fechas de 1970, sin error); se fijo `TIME_UNIT = "ns"` en `dataset_builder`, sin cambiar un solo
byte con pandas 2. Medido en Linux:

```
pandas 2.3.3 (lo que resuelve pip)   2769 passed, 66 skipped, cobertura 99,55 %   (falta torch: test_pinn_forward)
pandas 3.0.5 (forzado, con feast)    2704 passed sin feast; los 211 de feast y features tambien pasan forzando pandas 3
                                     -W error::FutureWarning: 0 avisos de deprecacion de pandas
```

El job `unit-tests-pandas3` de CI repite la segunda corrida en cada push.

### Linea base al cierre de F3-M6 (2026-11-05, rama `feat/stage-simulate`, contenedor Linux)

```
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2397 passed, 28 skipped, 1 failed (corregido despues), 13 errores de recogida
                               (modulos que importan torch, feast, kafka o pwsh, ausentes)
ruff check .                   All checks passed
```

Medida en un contenedor Linux (Python 3.13, `pandas 2.3.3`, sin `torch`, `feast` ni Docker): los modulos de
test que importan esas dependencias no se recogen y la cifra total NO es comparable con las de Windows. **Hay
que repetir la linea base en Windows** (`Verify-Phase2.ps1 -SkipCluster`, que ademas debe seguir saliendo con 2:
hasta generar la entrada `simulate` de `dvc.lock` con `Invoke-Pipeline.ps1 -Stage simulate`, el criterio 4
saldra FALLADO por "dvc.lock no registra las etapas: simulate"). `mypy` en este contenedor da los mismos 132
errores con y sin los cambios de F3-M6 (stubs de `numpy`/dependencias ausentes); ninguno en los ficheros
tocados.

El fallo era `test_repository_section_resolves`, que asertaba el 0,40 antiguo; se actualizo a la opcion B y
pasa. La cobertura TOTAL de esa corrida (90 %) no es comparable por los modulos no recogidos; con los tests
propios, `reactor_simulator` 97 % (las 2 lineas que solo corren en los procesos `spawn` y el guard `__main__`),
`dataset_builder` 99 % y `coverage` 100 %. La suite de seguridad tarda ~25 s (dos construcciones).

Mediciones de F3-M6 (detalle en `Docs/physics_constraints.md`, seccion 14): dataset entero de 34 runs,
1.377.000 lecturas, **168.958 etiquetadas (12,27 %)**, CRITICAL 6,61 %, plan == frame en 34/34, 8/8 tipos y
144/144 modos (val 38,2 %, test 40,3 %), conservacion 3,87e-12, 0 violaciones del estado verdadero fuera de la
matriz y 0 fuera de ventana; 75,6 MB; 2 min 9 s con 4 procesos (7 min 23 s de CPU) en Linux frente a los ~43
min presupuestados con las cifras de Windows de F3-M5: **por medir en Windows**.

### Linea base al cierre de F3-M7 (2026-11-10, Windows, sobre `a8bb24f` con F3-M7 sin commitear)

```
ruff check .                   All checks passed
mypy ml/ api/ data/            2 errores no-untyped-call en data/storage/parquet_codec.py (entorno, ver abajo)
pytest tests/unit tests/safety --cov --cov-fail-under=70
  apertura: 2837 passed, 1 skipped, TOTAL 99,55 % (7576 sentencias, 34 sin cubrir)
  cierre  : 2867 passed (+30 de test_verify_phase3_script.py), 1 skipped, TOTAL 99,55 %, 33 min 15 s sin suspensiones
Verify-Phase3.ps1 -FromScratch salida 0: criterios 1-4 CUMPLIDOS (10 min 54 s, sin suspensiones)
Verify-Phase2.ps1 -SkipCluster salida 2: criterios 2 y 4 CUMPLIDOS, 1 y 3 NO MEDIDOS (sin cambios)
```

La duracion de la suite de apertura no se cita: hubo suspensiones de Windows (Kernel-Power 506/507) en
su intervalo. Los 2 errores de `mypy` son del venv local, no del codigo: tiene `mypy 2.3.0` (el extra `dev`
fija 2.4.1) y `pyarrow 24.0.0`, sin tipos; CI instala un `pyarrow` tipado. **No actualizar `pyarrow` en el
venv**: su version va en los bytes del parquet e invalidaria la entrada `simulate` de `dvc.lock` (M7-4).

Mediciones de F3-M7 (detalle en `Docs/physics_constraints.md`, seccion 15): stage `simulate` 10 min 46 s con
8 procesos en Windows; vacio alto 120 s y medio 335 s por run en un proceso (F3-M5 midio 834 y 838 s: no se
reproduce). La suite completa sobre `tests/` (con integracion) da 28 fallos de metricas por orden de
ejecucion: `feast` define `PROMETHEUS_MULTIPROC_DIR` al importarse (M7-5, deuda de Fase 2).

### Linea base de apertura de Fase 4 (F4-M0, 2026-11-10, Windows, rama `feat/fase4-plan` sobre `afa5e85`)

```
ruff check .                   All checks passed   (venv: ruff 0.15.22; el extra dev fija 0.17.3)
mypy ml/ api/ data/            los mismos 2 errores de entorno en data/storage/parquet_codec.py
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2867 passed, 1 skipped, TOTAL 99,55 % (7576 sentencias, 34 sin cubrir), 817 s sin suspensiones
dvc status                     Data and pipelines are up to date
Verify-Phase2.ps1 -SkipCluster salida 2 (2 y 4 CUMPLIDOS)      Verify-Phase3.ps1 salida 0 (4/4)
```

La suite tardo 817 s frente a los 33 min 15 s de F3-M7; la diferencia no se investigo. Preflight de Fase 4 (sondas
fuera del repo, detalle en `ReactorGuard_Fase4_Plan.md`, seccion 2): MLP del TDD 0,47 s por epoca y 0,11 ms p99 por
muestra en CPU, LSTM del andamiaje 73-210 s por epoca; entrenamiento del MLP determinista entre procesos; el Rule
Engine existente detecta 1.727 de 4.733 instantes CRITICAL (36,5 %; excursion 0/1.653) con 0 falsos positivos en
32.161 normales; 108 de 144 modos tienen un solo episodio; `predictor.py` no importa con `mapie 1.4.1`; MLflow 3.14
rechaza el backend de ficheros y por defecto crea `mlflow.db` sin ignorar; SHAP `GradientExplainer` 787 ms por
muestra.

### Linea base al cierre de F4-M1 (2026-11-10, Windows, rama `feat/fase4-plan` sobre `82ea0fa`, sin commitear)

```
ruff check .                   All checks passed
mypy ml/ api/ data/            los mismos 2 errores de entorno en data/storage/parquet_codec.py
pytest tests/unit tests/safety --cov --cov-fail-under=70
  2976 passed, 1 skipped, TOTAL 99,57 % (7928 sentencias, 34 sin cubrir), 812 s sin suspensiones
  ml/training: pinn_params 100 %, sim_dataset 100 %, prepare_sim 100 % (train.py en omit hasta M3)
dvc status                     Data and pipelines are up to date (prepare_sim en dvc.lock, generado en Windows)
Verify-Phase2.ps1 -SkipCluster salida 2 (2 y 4 CUMPLIDOS)      Verify-Phase3.ps1 salida 0 (4/4)
```

---

## Fase 1 — Foundation: GKE + Kafka
**Semanas 1–2** · Codigo completo y validado; **nunca desplegado**

El historial de commits lo declara asi: "a comprobar despliegue con terraform". Todo lo siguiente esta
escrito y pasa `terraform validate` y los tests de manifiestos
(`tests/unit/test_k8s_manifests.py`), pero **ningun recurso se ha creado en GCP**.

### Semana 1 — Infraestructura GCP con Terraform

| ID | Tarea | Codigo | Desplegado | Notas |
|----|-------|--------|------------|-------|
| T1.1 | Estructura del repositorio y configuracion inicial | Completado | n/a | Arbol de dirs, pyproject.toml, .gitignore, README |
| T1.2 | Terraform: backend de estado y proyecto GCP | Completado | No | `backend.tf` espera el bucket `reactorguard-terraform-state`, que debe existir antes del primer `init` |
| T1.3 | Terraform: VPC y networking | Completado | No | VPC, subnet, Cloud NAT, firewall |
| T1.4 | Terraform: GKE cluster | Completado | No | Cluster privado, node pools `platform` y `ml-serving` con taints |
| T1.5 | Terraform: GCS buckets | Completado | No | 4 buckets (raw, processed, models, mlflow), lifecycle, versionado |
| T1.6 | Terraform: IAM y Workload Identity | Completado | No | 4 SAs con minimo privilegio |
| T1.7 | Terraform: Secret Manager y KMS | Completado | No | 4 secretos placeholder, CMEK con rotacion 90 d |
| T1.8 | Terraform: Cloud Armor + LB + IAP | Completado | No | `armor.tf`, `lb.tf`, `iap.tf` |
| T1.9 | Scripts de verificacion y destruccion | Completado | No | `Verify-Infra.ps1`, `Remove-DevInfra.ps1` (confirmacion `DESTROY-DEV`) |

### Semana 2 — Plataforma Base, Seguridad y Kafka

| ID | Tarea | Codigo | Desplegado | Notas |
|----|-------|--------|------------|-------|
| T2.1 | Namespaces K8s y NetworkPolicies | Completado | No | 4 namespaces + NetworkPolicies deny-all + allow por namespace |
| T2.2 | Workload Identity en Kubernetes (KSAs) | Completado | No | Project ID corregido a `sentinel-platform-485714` (antes `reactorguard-platform`, que no existe) |
| T2.3 | Strimzi Kafka Operator v0.39.0 | Completado | No | KafkaCluster 3 brokers + 3 zookeepers; 3 topics (raw / validated / alerts); `Install-Kafka.ps1` |
| T2.4 | Verificacion de Kafka: latencia y throughput | Completado | No | `test_kafka_connectivity.py`, `benchmark_kafka.py`, `Invoke-KafkaTests.ps1` |
| T2.5 | Skeleton CI/CD con GitHub Actions | Completado | n/a | `ci.yaml`, `terraform.yaml`, `api/Dockerfile` multi-stage no-root, `dependabot.yml` |

### Endurecimiento de seguridad (commit `98cd321`, auditoria)

Aplicado tras una auditoria: ajustes en IAM (modulos `iam`), `gke`, `security/kms.tf`, `security/lb.tf`,
Kafka (nuevo `k8s/base/kafka/kafka-users.yaml` con usuarios y ACLs), NetworkPolicies, Dockerfile y
`ci.yaml`. Todo sin desplegar.

### Criterios de Exito Fase 1

| Metrica | Umbral | Estado |
|---------|--------|--------|
| Kafka produce/consume latency p99 | < 10 ms en red interna | **No medido** (requiere clúster) |
| GKE cluster status | RUNNING, todos los nodos Ready | **No medido** |
| `terraform validate` en CI | 0 errores | Cumplido en local; no verificado en GitHub Actions |
| Trivy scan imagenes base | 0 vulnerabilidades CRITICAL | **No medido** |

### Deuda conocida de Fase 1

- ~~`k8s/base/kustomization.yaml` no incluye `kafka/`~~ **Resuelto en M6**: ahora incluye el cluster, los topics,
  los usuarios y el ConfigMap `kafka-metrics` que `kafka-cluster.yaml` referenciaba y no existia. Un test
  (`test_k8s_manifests.py`) lo mantiene. Sigue sin desplegarse.
- **Region**: Terraform y `bootstrap.ps1` usan `europe-southwest1`. Este documento decia `europe-west1`
  hasta hoy; el valor correcto es `europe-southwest1`.
- **Project ID**: el ID real es `sentinel-platform-485714`. `reactorguard-platform` es solo el nombre del
  proyecto y no existe como ID de GCP.

---

## Fase 2 — Data Pipeline + Sensor Validator
**Semanas 3–4** · Codigo completo y verificado en local; sin desplegar. Criterios 1 y 3 pendientes del cluster

### SEMANA 3 — TEP Dataset + Sensor Validator

| ID | Tarea | Estado | Notas |
|----|-------|--------|-------|
| T3.1 | Schema Pydantic de sensor reading | Completado | `data/schemas/sensor_reading.py`, cobertura 100%. Serializacion `to_kafka_bytes` / `from_kafka_bytes` |
| T3.2 | Descarga y exploracion del TEP | Completado | `tep_downloader`, `tep_explorer`, `tep_loader`, `tep_adapter`, `adapt_tep`. 22 ficheros, 550.160 lecturas. `reading_id` determinista (uuid5) |
| T3.3 | `tep_streamer.py`: parquet/GCS -> productor Kafka | Completado (local) | `data/generators/tep_streamer.py` + `tep_streamer_service.py`. Clave `sensor_id`, cabecera `run-id`, modos `fast` y `realtime` (plazos absolutos, sin deriva). Local, modo fast: 550.160 mensajes en 70 s (~7,9 mil msg/s, 0 errores, un proceso; informativo). Sin desplegar |
| T3.4 | `sensor_validator.py`: 5 detectores | Completado | stuck, rate-of-change, range, cross-correlation, Kalman. Cobertura 99%. Spans por sensor con dos rangos (`configs/sensor_spans.yaml`) |
| T3.5 | Consumidor Kafka: validacion -> `sensor-validated` | Completado (local) | `validation_consumer.py`, `validation_service.py`, `alert_event.py`. At-least-once (flush y despues commit), veneno saltado con commit, reset de estado por `run-id`, retroceso de reloj y rebalanceo. 15 metricas `reactorguard_*` en `:9090`. Local: ~2,2 mil lecturas/s. Con los 22 runs emite **100.934 alertas (18,3 %)**, no las ~19.700 estimadas (ver hallazgo 9). Sin desplegar |
| T3.6 | Tests del validador con datos TEP reales | Completado | `test_validator_on_tep.py` (15 tests). Inyeccion sintetica con semilla fija sobre d00 y validacion cruzada con el unico positivo real (XMV-04 en d21) |

### SEMANA 4 — Feature Engineering + Feast + DVC

| ID | Tarea | Estado | Notas |
|----|-------|--------|-------|
| T4.1 | `kalman.py`: filtro Kalman online por sensor | Completado | `OnlineKalmanFilter`, `KalmanFilterBank`, cobertura 100% |
| T4.2 | `features/pipeline.py` + `batch_featurizer.py` | Completado | 7 grupos de features del TDD 5.5, ventanas en muestras (`[10, 20, 60]`), salida larga con `sensor_id` |
| T4.3 | Feast feature store | Completado (local) | `ml/features/store/`: vista `sensor_features` con campos generados desde `FeaturePipeline.feature_names()`, stage DVC `feast_source`, offline parquet, online SQLite en local y Redis en cluster (sin BigQuery). TTL = 3 intervalos = **540 s**. El TTL de Feast **no caduca** nada en lectura online (medido en 0.64): la frescura la aplica `FeastClient` y Redis lleva `key_ttl_seconds` (hallazgo 7). Sin desplegar |
| T4.4 | DVC: `download_tep -> explore_tep -> adapt_tep -> featurize -> {feast_source, split}` | Completado | 6 stages, reproducible desde cero (bit a bit, ver criterio 4); la segunda ejecucion las salta todas. No incluye `simulate` (Fase 3). Usar siempre `Invoke-Pipeline.ps1`, no `dvc repro` a pelo |
| T4.5 | Particionamiento GCS (`GCSStorageClient` + `LocalCache`) | Completado (local) | `data/storage/`: layout hive `plant=/year=/month=/day=/hour=`, parquet con esquema Arrow, partes con nombre determinista y escritura `if_generation_match=0` (412 = ya escrito: `ingestion-sa` solo tiene `objectCreator`). Nada del pipeline lo llama todavia: desbloquea la fuente del streamer en el cluster y el archivo futuro. Sin desplegar |
| T4.6 | Dashboard Grafana del pipeline de datos | Completado (local) | `observability/grafana/dashboards/data-pipeline.json`: 18 paneles, variable `rate_window` (defecto 15m), 158 tests que contrastan cada metrica y etiqueta con `StreamMetrics`. Validado **sin inspeccion visual** (sin renderizador). Sin paneles de latencia de features ni de GCS (no hay metrica que los alimente). **No desplegado: no hay Grafana ni Prometheus en el cluster** |
| T4.7 | `Verify-Phase2.ps1` | Completado | `infra/scripts/Verify-Phase2.ps1`: cuatro capas, tres estados (CUMPLIDO / FALLADO / NO MEDIDO), salidas 0/1/2 (3 = error interno), informe `tests/results/phase2_verification.json`. 32 tests ejecutan PowerShell sobre artefactos sinteticos. Distingue `passed` de `skipped` con JUnit y exige `environment: cluster` en los criterios 1 y 3 |

### Criterios de Exito Fase 2

Estado dado por `.\infra\scripts\Verify-Phase2.ps1` (informe en `tests/results/phase2_verification.json`).
Un criterio solo es CUMPLIDO con evidencia del entorno que exige; una medicion local es informativa.

| Metrica | Umbral | Estado | Evidencia |
|---------|--------|--------|-----------|
| 1. Throughput Kafka pipeline | > 50.000 readings/s sostenidos | **NO MEDIDO** (exige cluster) | Local, informativo: **13.993 msg/s** (280.800 mensajes en 20,07 s, un proceso Python, un broker de un nodo, ventanas de 9.270 a 17.465 msg/s). Medido en `a428e71-dirty` |
| 2. Stuck sensor precision | > 95% | **CUMPLIDO** | **1,0000**; 27 tests ejecutados y 0 saltados (T3.6 + invariantes de streaming), 473 de 480 pares de XMV-04/d21 detectados tambien por el camino de streaming con 1, 2 y 3 consumidores |
| 3. Feature pipeline latency | < 100 ms por ventana bajo carga | **NO MEDIDO** (exige cluster) | Local, informativo: **p99 82,1 ms** (p50 48,0, p95 69,9, max 89,9; 441 llamadas, 60 muestras x 52 sensores, con 4 procesos de validacion en paralelo). La cifra anterior de 98,8 ms era previa a la vectorizacion de `transform` |
| 4. `dvc repro` reproducible desde cero | Sin errores | **CUMPLIDO** | `dvc status` limpio, `dvc.lock` registra las 6 etapas y la reproduccion desde cero en una copia temporal (con descarga) dio las **8 salidas con el mismo hash** (`-FromScratch`, 80 s) |

Los criterios 1 y 3 **no se pueden cerrar sin el cluster**. Para el 1 hay ademas una limitacion conocida: el
techo medido de un proceso de kafka-python (12.000 a 17.000 msg/s) esta por debajo de 50.000, de modo que
la medicion en el cluster podria exigir fragmentar sensores entre procesos productores (cada sensor siempre
en uno solo). No se ha anticipado: se decide con esa medicion.

### Metricas del validador sobre TEP (medidas, d00 con inyeccion sintetica)

| Detector | Precision | Recall | Tasa de falsos positivos |
|----------|-----------|--------|--------------------------|
| stuck | 1,0000 | 0,8141 | 0,0000 |
| bias_out_of_range | 1,0000 | 1,0000 | 0,0000 |
| noise_spike | 1,0000 | 0,7778 | 0,0000 |
| sensor_drift | 0,9926 | 0,9302 | 0,0001 |

Latencia del validador por par: media 0,078 ms, p50 0,066 ms, p99 0,230 ms (maquina de desarrollo, sin carga).
Validacion cruzada sobre el unico positivo real de stuck (XMV-04, d21): 473 de 480 pares detectados, 0 falsos
positivos en otros sensores.

### Hallazgos medidos que condicionan lo que queda

1. **La cadencia del TEP es de 180 s, no 1 s.** Ha invalidado tres defaults heredados del TDD:
   `process_noise` del Kalman (0,1 -> 1e-6), umbral de deriva (1,0 -> 11,0 anchos de sobre por hora; con 1,0
   disparaba en el 48% de la operacion normal) y ventanas de features en segundos (ahora en muestras).
   **Cualquier umbral, ventana, TTL o timeout nuevo se calibra a 180 s y se mide.**
2. **Deriva lenta de instrumento: no detectable** con este mecanismo a esta cadencia. Banda util de solo
   10–18 anchos de sobre/hora. Documentado en `DRIFT_DETECTION_FLOOR_NOTE`. Haria falta un estimador de linea
   base larga.
3. **Falsos positivos del residual de Kalman: 3,59%** sobre sensores intactos de d00 (colas pesadas). Por eso
   `kalman_anomaly` es senal de apoyo, sin gate. **El dimensionado de `anomaly-alerts` con ~19.700 alertas
   quedo superado por la medicion con los 22 runs: 100.934 (ver hallazgo 9).**
4. **Positivos reales de fallo de instrumento en el TEP: casi inexistentes** (solo XMV-04 en d21, 0,087%).
   El plan original que daba d14/d15 como positivos de stuck era incorrecto.
5. **Estado en memoria por sensor.** Los detectores acumulan estado: sin particionar por `sensor_id`, el
   sensor congelado deja de detectarse en silencio. Un rebalanceo de Kafka pierde ese estado (unos 24 min a
   cadencia TEP para volver a detectar). Persistirlo seria un rediseno: decision pendiente.
6. **El split es temporal dentro de cada `fault_type`.** `temporal_order_holds` es true por clase; en
   agregado no se cumple ni puede (d00 tiene 500 timesteps y el resto 480).
7. **El TTL de Feast no caduca nada en lectura online** (medido en Feast 0.64). El calculo del 83 % de
   `Despliegue_GCP.md` sigue siendo el motivo de que el TTL sea de 3 intervalos (540 s) y no de 30 s, pero la
   caducidad la aplica `FeastClient` con el `event_timestamp` y, en el cluster, Redis con
   `key_ttl_seconds` = 540 s. El 83 % es aritmetico (150 s de 180 s sin valor vigente con un TTL de 30 s),
   no una medicion.
8. **`rate(...[1m])` con cadencia de 180 s y scrape de 15 s no devuelve vacio: devuelve un valor
   enganoso.** Medido en M8: da 0 en el 80 % de las evaluaciones y picos de 1,16 msg/s frente a una media
   real de 0,29; con `[5m]` da 0 en el 44 %. Solo queda vacio con scrape >= 60 s. Por eso el dashboard usa
   `rate_window` (defecto 15m) y `increase()`. Corrige la redaccion previa ("a 180 s una consulta
   `rate(...[1m])` devuelve vacio").
9. **El validador emite 100.934 alertas (18,3 %) sobre los 22 runs**, no ~19.700 (3,59 %, medido solo en
   operacion normal sobre sensores intactos). Por tipo: `bias_out_of_range` 70.225, `stuck` 15.765,
   `kalman_anomaly` 11.518, `sensor_drift` 1.920, `noise_spike` 1.506. Por `quality`: good 462.478,
   suspect 55.905, bad 31.777. **Causa no investigada**: probable excursion de proceso en los 21 runs con
   fallo; `stuck` merece revision, porque d21 solo tiene 480 positivos reales. Es una cifra medida, no un
   defecto diagnosticado.
10. **Con 52 claves el particionador deja vacias 2 de las 12 particiones** (la 5 y la 9; la mas cargada
    recibe 8 sensores): el paralelismo util del validador son 10 consumidores, no 12.
11. **El camino en linea de features no existe**: `FeaturePipeline.transform()` es por lotes sobre una
    ventana contigua. El criterio 3 se mide sobre `transform()` de una ventana y T3.5 no calcula features.

---

## Fase 3 — Simulation Layer: OpenMC + PyDy
**Semana 5** · En curso. Plan aprobado por hitos en [ReactorGuard_Fase3_Plan.md](ReactorGuard_Fase3_Plan.md)
(decisiones D1-D13 y registro de progreso en su seccion 15). F3-M0 (preflight), F3-M1, F3-M2, F3-M3, F3-M4, F3-M5 y F3-M6 hechos.

`data/generators/reactor_simulator.py` estaba roto contra el schema canonico; **F3-M3 lo reescribio** y ya cuenta en mypy y en la cobertura.

**F3-M1 (modelo fisico, tabla de agua y catalogo)** aporta `data/simulation/` (`thermal_model`,
`water_properties`, `build_water_table`, `plant_params`, `sensor_catalog`) y cuatro YAML en `configs/`.
Medido: equilibrio nominal exacto (n = 1 tras 24 h, max |dy/dt| relativo 5,9e-17), cierre de energia 2,0e-15
sobre 2000 pasos de rampa, 4,2 a 6,7 ms por paso de 180 s, LSODA frente a Radau 6,5e-8, tabla frente a
IAPWS 0,16 % (liquido, rejilla completa) y 0,43 % (region de operacion), misma traza byte a byte entre procesos.
El motor es scipy/sympy: PyDy se descarto (D4). Los coeficientes neutronicos son
`LITERATURE_PLACEHOLDER` hasta F3-M8.

**F3-M2 (constraints fisicos)** aporta `data/simulation/physics_constraints.py` (las 6 reglas de TDD 5.4 mas la
ley de masa de App. B, `evaluate_rules` por roles del catalogo, `RuleReport`, `ConservationReport` y
`min_observable_rate`), `Docs/physics_constraints.md` (ecuaciones, limites, inconsistencias del TDD y matriz de
violaciones esperadas) y seis claves nuevas en `limits:`. Medido: el estado verdadero del modelo (equilibrio y
rampas de 0,5 a 10 %/min) viola 0 de las 7 reglas y conserva la energia (instantaneo 1,9e-20, por intervalo
1,8e-15). Con el ruido inicial del catalogo la regla de energia tiene sigma ~1,2 % a plena carga: 4,2 sigma
frente al 5 % del TDD, y 0,11 % de falsos positivos a 70 % de carga (decision para F3-M3). A 180 s la regla
dT/dt exige un salto de 1800 K entre muestras (C5): no es un detector a esa cadencia.

**F3-M3 (simulador en operacion normal, spans y estudio de cadencia)** aporta `data/simulation/{simulation_params,scenario,dataset_builder}.py`, la reescritura de `data/generators/reactor_simulator.py`, `data/generators/derive_sim_spans.py` + `configs/sim_sensor_spans.yaml` (27 sensores, 5 runs normales, semilla propia) y `data/generators/simulation_study.py` (cadencia, ruido, determinismo y rendimiento, repetible en F3-M8). Genera 34 runs normales como frame largo con las 11 columnas de `readings_from_frame` mas la verdad-terreno del TDD 2.2, validables offline con el mismo codigo del TEP. **Decision cerrada con datos**: sigma de los termopares de lazo 0,15 K (la regla de energia a baja carga). **Hallazgo para Fase 2**: el detector Kalman del validador usa `observation_noise = 1,0` fija en unidades de ingenieria y alerta en ~49 % de las lecturas normales de los canales de caudal (deuda, no se toca). La seccion `simulation:` de `params.yaml` se aplico en F3-M4.

**F3-M4 (fallos de proceso)** aporta `data/simulation/process_faults.py` (excursion de temperatura del nucleo, reduccion de caudal y vacio como perturbaciones de las ECUACIONES via `ModelInputs`, con niveles bajo/medio/alto en `fault_tiers:` de `configs/plant_parameters.yaml`, cada uno definido por un objetivo medible y comprobado por un test), `ProcessFaultSpec`/`RunPlan.process_fault` en `scenario.py`, etiquetas de proceso en `dataset_builder.py` (todos los sensores de la ventana, `corrupted = False`, severidad de la tabla TDD) y el subcomando `faults` de `simulation_study.py`. **Matriz medida** (`Docs/physics_constraints.md`, seccion 12): la excursion y la reduccion de caudal no violan ninguna de las 7 reglas en ningun nivel (0/453 y 0/423) porque la energia se conserva y a 180 s todo es cuasi-estatico; el vacio viola la energia y la potencia/flujo en el 80-85 % de la ventana (a las 10-13 muestras), la ebullicion en el 39-81 % y no viola la de dT/dt (inobservable, aunque la derivada verdadera llega a 283 C/s). **Hallazgo**: el modelo necesito un limitador de presion (60-170 bar, el rango de la tabla) porque un vacio con recuperacion abortaba al salir de la tabla; no cambia los bytes de los runs normales. El ciclo del vacio sale entero de `alpha_void` (provisional hasta F3-M8).

**F3-M5 (fallos de instrumento, planificador y cobertura)** aporta `data/simulation/instrument_faults.py` (deriva, bloqueado, pico, sesgo e intermitente como funciones puras sobre la serie MEDIDA tras el ruido, con `true_value` preservado, `quality = good` y 3 niveles cada uno en `instrument_faults:` de `configs/plant_parameters.yaml`), `data/simulation/scenario_planner.py` (presupuesto por tasa y severidad de D11, con topes de densidad en `scenario_planner:`; falla con `ValueError` y cifras si la cuota no cabe), `data/simulation/coverage.py` (rejilla de 144 modos y particiones 70/15/15), las etiquetas `injected_at_step` y `fault_level` en el frame, y los subcomandos `instrument` y `plan` de `simulation_study.py`. **Hallazgo principal: el 40 % de etiquetado de D11 es inalcanzable** con los topes (397 runs necesarios frente a 32; con los pesos de D11 la tasa maxima es 1,44 % y CRITICAL 0,43 %); lo limitan el pico y el intermitente, no la ventana de proceso. `params.yaml` no se toco: la decision de tasa y pesos es tuya antes de F3-M6 (opciones en `Docs/physics_constraints.md`, 13.7). Con tasa 0,12 y pesos 0,55/0,38/0,06/0,01 el plan generado entero da 12,27 % etiquetado, plan == frame en 34/34 runs y 144/144 modos, pero val y test ven solo el 38-40 % de la rejilla. **Coste**: el vacio con la ventana planificada tarda 838 / 457 / 834 s por run (~43 min el dataset). **Matriz**: votada, el flujo neutronico queda oculto y los termopares llegan a la mitad; por canal se ven (verdad-terreno del Rule Engine de Fase 4).

**F3-M6 (dataset, stage `simulate` y suite de seguridad)** aplica la **opcion B de D11** en `params.yaml` (tasa 0,12, pesos 0,55/0,38/0,06/0,01) y aporta la parte 2 de `data/simulation/dataset_builder.py` (`RunRecord` por run con filas, etiquetas por severidad, episodios, conservacion, violaciones de regla sobre valor verdadero y medido y `sha256`; `build_dataset`, `write_dataset` -> `data/raw/simulation/manifest.json`, `write_metrics` -> `metrics/simulation_metrics.json`, ambos sin reloj ni rutas absolutas), `ReactorSimulator.build_dataset` con reparto de runs entre procesos `spawn` (`--workers`, 0 = uno por CPU; la salida no depende del numero), `CoverageCollector.merge`, el stage `simulate` en `dvc.yaml`, `__pycache__`/`*.pyc` en `.dvcignore` (el directorio `data/simulation` es dep), el preflight y el resumen de la simulacion en `Invoke-Pipeline.ps1` y la suite `tests/safety` reescrita (13 tests, sin `skip`) sobre una configuracion pequena de 34 runs de 60 pasos. **Dataset medido**: 12,27 % etiquetado, identico al plan de F3-M5; matriz del estado verdadero = la de F3-M4 (el vacio viola energia, potencia/flujo, ebullicion, rango de caudal y masa; el resto, ninguna) y 0 violaciones fuera de ventana. **Pendiente en Windows**: `Invoke-Pipeline.ps1 -Stage simulate` (genera la entrada de `dvc.lock`: los md5 del lock son de ficheros con CRLF y no se pueden generar en Linux) y medir el coste real del stage.

| ID | Tarea | Estado |
|----|-------|--------|
| T5.1 | OpenMC configurado: modelo PWR simplificado | Pendiente (F3-M8, opcional, corre en Docker; no esta en PyPI ni en conda-forge win-64) |
| T5.2 | Modelo termodinamico: ODEs coolant/core | **Completado en F3-M1** (scipy LSODA, no PyDy); `data/simulation/thermal_model.py` |
| T5.3 | `reactor_simulator.py`: neutronica + termica integradas | **Completado en F3-M3** en operacion normal (modelo ODE, 34 runs, 1.377.000 lecturas, determinista entre procesos, 414 pasos/s); los fallos de proceso llegaron en F3-M4 y los de instrumento en F3-M5 (`ReactorSimulator.planned` compone el dataset con fallos; generado entero con el plan factible: 75,6 MB, vacio 838 s por run) |
| T5.4 | `fault_injector.py`: drift, stuck, noise spike, bias + 4 tipos adicionales | **Completado en F3-M5 (los 8 tipos del TDD 2.2)**: 3 de proceso (F3-M4, `process_faults.py`) y 5 de instrumento (F3-M5, `instrument_faults.py`, 3 niveles cada uno) con etiquetas de severidad solo de `FAULT_SEVERITY`; sobre TEP ya los cubre `data/validation/fault_injector.py` (T3.6). Tasa y pesos de D11 decididos antes de F3-M6 (opcion B) |
| T5.5 | DVC stage `simulate` con labels | **Completado en F3-M6, verificado en F3-M7**: stage en `dvc.yaml`, 34 parquet con el layout del TDD 4.4 + `manifest.json` + `metrics/simulation_metrics.json`; 1.377.000 lecturas con verdad-terreno, 168.958 con fallo (12,27 %), 75,6 MB; entrada de `dvc.lock` generada en Windows (`a8bb24f`, 10 min 46 s con 8 procesos) y reproducida bit a bit desde cero por `Verify-Phase3.ps1 -FromScratch` |
| T5.6 | Validacion de constraints fisicos (Appendix B TDD) | **Matriz completa medida**: reglas y conservacion (F3-M2), fallos de proceso (F3-M4, seccion 12) y los 5 de instrumento, votada y por canal (F3-M5, secciones 9 y 13 de `Docs/physics_constraints.md`). **Suite de `tests/safety` activa desde F3-M6** (13 tests: tasa +-2 pp, etiquetas por eje, severidad estatica, 8/8 tipos, CRITICAL >= minimo, conservacion, matriz esperada y fuera de ventana, manifiesto, plan == frame y determinismo entre procesos). **Verificacion de la fase** con `infra/scripts/Verify-Phase3.ps1` (F3-M7): 4/4 criterios CUMPLIDOS |

---

## Fase 4 — ML Core: PINN Training
**Semanas 6–7** · Plan **aprobado** (2026-11-10, D4-1 a D4-16 tal como se proponen; la retirada de claves de
`training:` de D4-9 pasa a M3): [ReactorGuard_Fase4_Plan.md](ReactorGuard_Fase4_Plan.md) (preflight medido, choques
C1-C9, hitos F4-M1 a F4-M8, stages `prepare_sim`, `train` y `evaluate`, `Verify-Phase4.ps1`). **F4-M1 hecho**: stage
`prepare_sim`; **F4-M2 hecho**: red y perdidas fisicas; **F4-M3 hecho**: loop de entrenamiento, MLflow y stage `train`;
**F4-M4 a F4-M7 hechos**: validacion fisica, rejilla de lambdas, Rule Engine, fusion y seguridad, SHAP y latencia;
**F4-M8 hecho**: verificador y referencia de la fase (seccion 15 del plan).

**F4-M1 (datos de entrenamiento)** aporta `ml/training/pinn_params.py` (loader de la seccion nueva `pinn:`),
`ml/training/sim_dataset.py` (manifiesto con verificacion de `sha256`, reparto por run estratificado de D4-7, frame
ancho por instante con columnas `value:<tag>` y `true:<tag>` en el orden del catalogo, etiquetas agregadas, pares de
entrenamiento de D4-6, z-score de train) y `ml/training/prepare_sim.py`, mas el stage `prepare_sim` en `dvc.yaml`. Sobre
los 34 runs reproduce el preflight: 16/9/9 runs, **1.474 / 1.446 / 1.813 instantes CRITICAL** y rejilla 50,0 / 41,7 /
42,4 %; 15.105 / 8.071 / 7.645 pares entrenables. Hallazgo: 8.160 instantes tienen mas de un episodio activo (los de
instrumento se solapan en sensores distintos), por eso se guardan todos los `episode_ids` del instante.

**F4-M2 (modelo y perdidas fisicas, T6.1)** reescribe `ml/models/pinn.py` como el MLP del TDD 5.2 (`ReactorPINN(n_sensors,
n_context=4, hidden=256, n_hidden=3, dropout=0.1)`, 146.715 parametros con 27 sensores, prediccion del paso siguiente
en z-score; se retira el LSTM) y crea `ml/models/physics_state.py` (`PINN_STATE_ORDER` = flux, flow_in, t_in, t_out,
flow_out con test de contrato; roles del catalogo a indices, desnormalizacion y mediana por rol igual que las reglas) y
`ml/models/physics_loss.py` (energia `((Q_gen - Q_rem)/P0)^2` con cp de tabla sin gradiente y sin extrapolar; masa
`((m_out - m_in)/m_nom)^2` solo en cuasi-estacionario; `PhysicsLossTerms`). Sobre los 32.161 instantes normales
reproduce la seccion 2.3 del plan: residuo de energia medido 0,66 / 2,51 / 4,13 % (p50/p99/max), sobre `true_value`
0,0075 / 0,153 / 0,71 %; masa medida 0,67 / 2,54 / 4,28 %. Hallazgo: con lambda = 1 los terminos fisicos (~7e-5 y
~1e-4 sobre la medicion) son 300-1000 veces menores que el MSE de datos en z (0,03-0,08): la rejilla de M5 necesita
lambdas mayores que {0; 0,1; 1; 10} (plan, seccion 15).

**F4-M3 (loop, MLflow y stage `train`, T6.2-T6.4)** reescribe `ml/training/train.py` (Adam, `ReduceLROnPlateau`,
curriculum lineal de lambda 0 -> objetivo en 50 epocas, parada temprana y mejor epoca por la perdida total de val con
los lambdas objetivo, contando la paciencia solo tras el curriculum) y crea `ml/training/pinn_data.py` (contexto de 4
entradas de D4-2, z-score de train de sensores y contexto, pares sin etiqueta de D4-6, mascara de masa con (x(t), y(t+1))
medidos, hallazgo M2-3) y `ml/training/checkpoint.py` (`model.pt` de tensores y primitivos, carga con
`weights_only=True`). Registra cada epoca en MLflow con la URI explicita `sqlite:///mlruns/mlflow.db` (D4-14) y anade el
stage `train` a `dvc.yaml`. Se retiran de `training:` las diez claves del andamiaje y la semilla (D4-9); quedan las seis
del stage `split`. Medido en el contenedor Linux (torch 2.15, 4 hilos): 100 epocas sin parada temprana (mejor 91; el lr
llega a su suelo hacia la 87), 32-34 s el loop y ~40 s el stage; val_data **0,2893** frente a persistencia 0,5739 y
ruido 0,2846 (en la escala z de D4-6; en la del preflight 0,0343 frente a 0,0679 y 0,0332); frente al valor verdadero de
t+1 el MSE es 0,0047 (la red quita el ruido). Terminos fisicos de val 9,8e-8 (energia) y 1,0e-7 (masa): **con lambda = 1
pesan ~2e-6 del MSE de datos** (hallazgo M3-2). `model.pt` identico byte a byte entre dos ejecuciones, dos procesos y
con 1 o 4 hilos (H5): `torch.save` es estable y no hace falta serializador propio.

**F4-M4 (validacion fisica, T6.5)** crea `ml/validation/physics_check.py` y el stage `evaluate` (de momento solo con
`physics_check`; `safety_check` llega en M6). Predice cada instante de test que tiene t-1 en su run (etiquetados
incluidos, desde x(t-1) medido), desnormaliza con el z-score del checkpoint y aplica por run las 7 reglas votadas de
`physics_constraints`; el primer instante de cada run es no evaluable. Con el modelo de M3: **13.491 / 13.491
instantes de test satisfacen todas las reglas (100 %, criterio 1 CUMPLIDO)**, 7.837 / 7.837 los normales; ninguna regla
salta sobre la prediccion, tampoco las de potencia y flujo pese a que el flujo se predice 2,5 veces peor que su ruido
(M3-4): P_th y flujo se predicen coherentes entre si (|P_th - k flux| maximo 0,81 puntos frente al umbral de 4,5). La
MEDICION de esos mismos instantes satisface 11.885 / 13.491 (88,1 %; 7.837 / 7.837 los normales): la prediccion a un
paso nunca reproduce un estado de fallo (en los 1.606 instantes que violan en la medicion conserva los margenes de los
normales, y no predice ebullicion en el vacio), de modo que la deteccion de M6 tiene que salir del residuo y no de las
reglas sobre la prediccion. Stage ~2,7 s de pared; el JSON (12.483 bytes) es identico entre ejecuciones y con 1 o 4 hilos.

**F4-M5 (rejilla de lambdas, T7.1 y T7.2)** crea `ml/training/grid_search.py` (fuera de DVC, no se ejecuta en CI) y
extrae de `run_training` la funcion `train_model`, que comparten el stage y la rejilla. La rejilla
{0; 1e3; 1e4; 1e5}^2 (claves `pinn.grid_*`, vista `PinnGridParams`) entrena 16 redes sobre los mismos datos, repite
con 2 semillas mas la combinacion sin fisica y la provisional, registra cada run en MLflow con el tag `grid` y escribe
el manifiesto `metrics/pinn_grid.json` (combinacion, run_id, val_data, val_energy, val_mass, peso de la fisica y
satisfaccion en val con `physics_document`). Regla: admisibles con satisfaccion en val >= 99 %, minimo de val_data con
una tolerancia igual al ruido entre semillas y desempate por val_energy + val_mass. Medido en el contenedor (20 runs,
597 s de entrenamiento): val_data 0,28903-0,29173 en las 16 combinaciones, del orden del ruido entre semillas
(1,44e-4) salvo con lambda_energy = 1e5; satisfaccion en val 100 % en todas; la fisica si cambia la prediccion (energia
hasta 830 veces y masa hasta 11.000 veces menores que sin fisica). **Ganador lambda_energy = 1e3, lambda_mass = 1e5**,
copiado a mano a `params.yaml`; reentrenado, test sigue en 13.491 / 13.491 (100 %, criterio 1) y la medicion en 88,1 %.
Criterio 4 en el contenedor: 20 runs con tag `grid` en el store = 20 entradas del manifiesto. El manifiesto del
contenedor no se commitea (sus run_id solo existen en ese store, hallazgo M5-6): se genera en Windows.

**F4-M6 (Rule Engine, fusion y seguridad, T7.3-T7.5)** crea `ml/models/rules.py` (adaptador sobre
`physics_constraints`: las 7 reglas votadas o por canal y una octava, **senal congelada**, valor(t) == valor(t-1) en
algun sensor), `ml/models/fusion.py` (residuo medicion - prediccion dividido por su desviacion por sensor en los
normales de val y agregado con el maximo; `s_pinn = min(1, residuo / tau)` con tau = p99,9 de los normales de val;
`score = 0,5 s_pinn + 0,5 r`; override: una regla violada es alerta aunque el score sea bajo; umbral calibrado en val)
y `ml/validation/safety_check.py`, que entra en el stage `evaluate` (claves `pinn.safety_*`, vista `PinnSafetyParams`)
y escribe `metrics/pinn_safety_metrics.json`. Con el diseno acordado al abrir el hito (solo residuo y las 7 reglas) el
recall CRITICAL de test era el 60,2 %: **el bloqueado de test (0 / 711) no lo veia nada** (se bloquean `ROD-POS-01/02`
y `PT-SG-1`, que ninguna regla lee, y la PINN predice desde el valor ya congelado). La regla de senal congelada
(decision del usuario) lo detecta entero sin falsos positivos (0 de los normales de val y test). Con ella, **ningun
umbral cumple a la vez recall en val >= 99,9 % y falsos positivos <= 5 %**: se toma el mas bajo dentro del tope
(0,1357; val 99,65 % con 4,99 % de falsos positivos) y la calibracion queda marcada como no factible. **Test: recall
CRITICAL por instante 1.810 / 1.813 = 99,83 % (criterio 2 FALLADO, umbral > 99,9 %)**, cota de Clopper-Pearson al 95 %
99,57 %, episodios 8 / 8 (retardo maximo 1 instante), falsos positivos en normales 431 / 7.846 (5,5 %; todos del
residuo, 0 de las reglas). Por tipo: bloqueado 711 / 711, excursion 550 / 551, vacio 549 / 551; los 3 fallos son el
primer o el ultimo instante de su episodio. Votadas y por canal dan la misma fusion (por canal +29 CRITICAL en val
solo con reglas, ya cubiertos por el residuo, y 2-3 falsos positivos): deciden las votadas. Stage ~7,5 s de pared
(4,3 s de prediccion y reglas, 90 % en las 14 evaluaciones por canal); JSON de 14.877 bytes identico entre ejecuciones
y con 1 o 4 hilos.

**F4-M8 (verificacion y cierre)** crea `infra/scripts/Verify-Phase4.ps1` (4 capas, helpers copiados de
`Verify-Phase3.ps1` sin tocarlo) con cinco criterios que bloquean: 1 satisfaccion fisica recalculada de
`pinn_physics_metrics.json`; 2 recall CRITICAL recalculado de los conteos de `pinn_safety_metrics.json`, con un cuarto
estado, **FALLADO ACEPTADO**, que solo cubre la medicion aceptada (1.813 CRITICAL de test, como mucho 3 sin detectar) y
no bloquea; 3 latencia (peor p99 con 4 hilos; exige `local-cpu`, N >= 10.000, el modelo evaluado y 0 discrepancias;
sin fichero, NO MEDIDO); 4 MLflow (cada run_id de `pinn_grid.json` FINISHED con tag `grid` en `mlruns/mlflow.db`, leido
en solo lectura con `sqlite3`, y un run `train` cuyo `model_sha256` es el modelo evaluado); repro (`prepare_sim`,
`train` y `evaluate` en `dvc.lock` y limpias; con `-FromScratch`, rehechas en una copia de `git ls-files`). Entregables
de aviso: guardias de Fase 2 y 3 leidos de sus informes (no los ejecuta), `pinn_explain.json` y documentos. Salidas
0/1/2/3. `tests/unit/test_verify_phase4_script.py`: 44 tests, 22 sin PowerShell (contrato con los modulos y
`params.yaml`, campos de los JSON reales, lector del store sobre un store de MLflow; 8,7 s) y 22 con `pwsh`, que en el
contenedor se saltan y se ejecutan en Windows y en el CI. Referencia en
[ReactorGuard_Fase4_PINN.md](ReactorGuard_Fase4_PINN.md).

El andamiaje restante: `predictor.py` **no se puede importar** con `mapie 1.4.1` (`MapieRegressor` ya no existe en la API 1.x);
ademas espera la tupla del LSTM retirado. No se toca en Fase 4 (D4-16).

| ID | Tarea | Estado |
|----|-------|--------|
| T6.1 | `ml/models/pinn.py`: arquitectura + energy/mass balance loss | Completado (F4-M2): MLP del TDD 5.2, `physics_state.py` y `physics_loss.py`, 100 % de cobertura en `ml/models`; perdidas medidas sobre el dataset reproducen la seccion 2.3 del plan |
| T6.2 | Training loop PyTorch: Adam, LR scheduler, early stopping | Completado (F4-M3): `ml/training/train.py` (Adam, `ReduceLROnPlateau`, curriculum de lambdas, parada temprana tras el curriculum, mejor epoca restaurada), `pinn_data.py` y `checkpoint.py`; 100 % de cobertura; val_data 0,2893 (persistencia 0,5739, ruido 0,2846) |
| T6.3 | Integracion MLflow | Completado (F4-M3): un run por entrenamiento en `sqlite:///mlruns/mlflow.db` (artefactos en `mlruns/artifacts`), params y metricas por epoca (data, energy, mass, total, val_*, lr); nunca `mlflow.db` en la raiz (test) |
| T6.4 | DVC stage `train` | Parcial (F4-M3): stage en `dvc.yaml` y salida reproducible byte a byte (H5); falta generar `dvc.lock` en Windows con `Invoke-Pipeline.ps1 -Stage train` |
| T6.5 | `ml/validation/physics_check.py` | Completado (F4-M4): satisfaccion de las 7 reglas votadas sobre la prediccion de test 13.491 / 13.491 (100 %; normales 7.837 / 7.837; medicion 88,1 %), 100 % de cobertura en `ml/validation`; stage `evaluate` en `dvc.yaml` (solo `physics_check`); falta generar `dvc.lock` y `metrics/pinn_physics_metrics.json` en Windows |
| T7.1 | Reentrenamiento con dataset de simulacion | Parcial (F4-M5): reentrenado con los lambdas de la rejilla (1e3, 1e5) en el contenedor (val_data 0,28913; test 100 % de satisfaccion); falta regenerar `model.pt`, metricas y `dvc.lock` de `train` y `evaluate` en Windows |
| T7.2 | Grid search lambda_energy y lambda_mass | Parcial (F4-M5): `ml/training/grid_search.py`, 20 runs en MLflow (16 + 4 repeticiones de semilla), ganador (1e3, 1e5) en `params.yaml`, 100 % de cobertura; falta ejecutar la rejilla en Windows y commitear `metrics/pinn_grid.json` (criterio 4: `Verify-Phase4.ps1` busca cada run_id del manifiesto y el run `train` del modelo evaluado en el store local) |
| T7.3 | `ml/models/rules.py`: 6 constraints del TDD | Completado (F4-M6): adaptador sobre `physics_constraints` (7 reglas, votadas y por canal) + regla de senal congelada; sobre la medicion, 0 violaciones en normales votadas (2-3 por canal); 100 % de cobertura |
| T7.4 | Fusion PINN + Rules | Completado (F4-M6): `ml/models/fusion.py`, 0,5 s_pinn + 0,5 r con override de reglas; tau = p99,9 de los normales de val (11,36), umbral 0,1357 calibrado en val (no factible con recall 99,9 % y FP <= 5 %); 100 % de cobertura |
| T7.5 | `ml/validation/safety_check.py` | Parcial (F4-M6): en el stage `evaluate`; recall CRITICAL de test 1.810 / 1.813 = 99,83 % (**criterio 2 FALLADO**, > 99,9 %), cota 99,57 %, episodios 8 / 8, FP en normales 5,5 %; 100 % de cobertura; falta generar `dvc.lock` y `metrics/pinn_safety_metrics.json` en Windows. Aceptado como limite medido (F4-M7): `Verify-Phase4.ps1` lo da FALLADO ACEPTADO (no bloquea) solo con esa medicion o una mejor |
| T7.6 | SHAP: top 3 features por prediccion | Completado (F4-M7): `ml/validation/explain.py` (`shap.GradientExplainer` sobre la salida del sensor con mayor residuo normalizado, fondo de 100 normales de train, top-3 de las 31 entradas), fuera del camino de 50 ms; coste p50 10,5 ms con 200 muestras (2,9 ms con 50, 98 ms con 2.000), top-3 estable en el 94 % frente a la referencia (que se repite a si misma en el 90 %); 100 % de cobertura. `metrics/pinn_explain.json` se genera en Windows (fuera de DVC) |
| T7.7 | Benchmark latencia PINN < 50 ms p99 CPU | Parcial (F4-M7): `ml/validation/latency_benchmark.py` (fusion completa por instante: normalizar + forward + residuo + 8 reglas votadas + override; N = 10.000, 500 de calentamiento, 3 repeticiones, 1 y 4 hilos); en el contenedor p99 23,6 ms con 4 hilos y 19,1 ms con 1 (informativo), reglas 84-86 % del tiempo; 100 % de cobertura. Falta la medicion `local-cpu` en Windows y commitear `metrics/pinn_latency.json` (criterio 3); hasta entonces `Verify-Phase4.ps1` lo da NO MEDIDO |

---

## Fase 5 — Uncertainty: BNN + Conformal Prediction
**Semana 8** · Plan aprobado (F5-M0) · F5-M1 a F5-M4 hechos

**F5-M0 (apertura, 2026-12-04, contenedor Linux sobre `5df9044`)**: plan en
[ReactorGuard_Fase5_Plan.md](ReactorGuard_Fase5_Plan.md). Linea base: ruff limpio, mypy con los 2 errores conocidos,
3393 passed / 111 skipped / 99,66 % (pytest 596 s, puerta 633 s). Latencia del camino actual (PINN + reglas + fusion,
4 hilos, N = 10.000) p99 27,08 ms, 0 discrepancias; quedan ~23 ms. K pasadas en un lote cuestan < 3 ms de p99 hasta
K = 100. Sonda MC-dropout del PINN: cobertura conformal en normales de test 94,95 % (minimo por sensor 94,09 %),
Pearson anchura-error 0,18 en normales, ECE crudo 0,360: con los criterios estrictos aprobados (D5-4 a D5-6) hace
falta el BNN heteroscedastico. Decisiones del usuario: recall de la fusion completa con la regla FALLADO ACEPTADO de la
Fase 4; pesos fijos; Bayes by Backprop propio; K = 32 con banco fijo; `predictor.py` fuera (Fase 6); no se espera a
Windows (F5-M8 exige la Fase 4 cerrada); ficheros nuevos, deps de la Fase 4 estrechadas en F5-M1, `mapie>=1.4,<2`
solo como referencia.

**F5-M1 (parametros, layout y deps de DVC, 2026-12-05, contenedor Linux sobre `5c12278`)**:
- `ml/training/bnn_params.py` (vista `BnnTrainParams`, `load_bnn_train_params`) y seccion `bnn:` de `params.yaml` sin
  tocar `pinn:`: red 128 x 2 (unos 27k pesos; 256 x 3 haria dominar el KL / N con 15.105 pares de train), prior
  N(0, 1), rho inicial -5, suelo de sigma 1e-3, KL con peso 1 / N y calentamiento de 10 epocas, Adam 1e-3, lote 256,
  200 epocas, paciencia 15 tras el calentamiento, K = 32, alpha 0,05, `models/bnn/candidate`,
  `metrics/bnn_train_metrics.json`, experimento `reactorguard-bnn`. Las rutas de datos y del checkpoint del PINN no se
  repiten: `train_bnn` leera `pinn.data_dir` y `pinn.model_dir` (D5-2). 80 tests, cobertura del modulo 100 %.
- `dvc.yaml`: la dep `ml/models` pasa a ficheros; `train` declara `pinn.py`, `physics_state.py` y `physics_loss.py`,
  y `evaluate` ademas `rules.py` y `fusion.py` (imports comprobados con grep). Los tests de deps de `test_train.py` y
  `test_physics_check.py` se actualizan y ganan una guarda (`tests/support/import_graph.py`): las deps de
  `ml/models` de cada stage son exactamente los ficheros que alcanza por import (comprobado que falla si se quita
  `rules.py`). `train_bnn` y `evaluate_bnn` llegan en F5-M2 y F5-M4.
- `pyproject.toml`: `mapie>=1.4,<2` (CI ya resolvia la 1.6.0, sin `py.typed`: mypy no cambia; `predictor.py` sigue
  importando `MapieRegressor`, que no existe en 1.x, y queda para la Fase 6 por D5-13); la cobertura de los modulos
  nuevos ya entra en el alcance de `[tool.coverage.run]`.
- Mediciones: `dvc status train evaluate` solo cambia en las lineas de `ml/models` (directorio -> ficheros), y
  `dvc status` del resto del pipeline es identico con la seccion `bnn:`; `test_verify_phase4_script.py` da lo mismo
  antes y despues (18 passed; 21 saltados por pwsh y 5 por no haber metricas `pinn_*.json` en este contenedor).
- Puerta: ruff limpio, mypy con los 2 errores conocidos, 3476 passed / 110 skipped / 99,66 % (pytest 387 s, puerta
  393 s). Contenedor nuevo: se reinstalaron las dependencias; con lo que resuelve pip hoy (numpy 2.5.x, mlflow 3.18,
  pyarrow 26) mypy da 9 errores ajenos al hito (stubs de `ndarray.max()` en 5 sitios y 2 `type: ignore` sin uso en
  `train.py`); la linea base se reproduce con numpy 2.4.6, mlflow 3.15.2 y pyarrow 24.0.0. El store `mlruns/` del
  contenedor anterior (23 runs) se perdio.

**F5-M2 (BNN, T8.1, 2026-12-06, contenedor Linux sobre `7285ce9`)**:
- `ml/models/bnn.py`: `BayesLinear` (campo medio, sigma = softplus(rho), prior N(0, prior_sigma^2), reparametrizacion
  local, KL cerrado comprobado contra `torch.distributions`), `BayesianMLP` 31 -> 128 x 2 (Tanh, decision del usuario)
  -> (mu, sigma_floor + softplus) por sensor, `elbo_terms` (NLL sumada sobre sensores por par + kl_scale KL / N_train),
  banco fijo de ruido (un tensor (K, ancho) por capa, guardado en el checkpoint) y predictiva de K pasadas en un lote,
  resumida por los momentos de la mezcla (aleatoria + epistemica).
- `ml/training/train_bnn.py`: z-score y orden de sensores del checkpoint de la PINN (D5-2; el test lo comprueba con un
  z-score desplazado), Adam, calentamiento lineal del KL, parada temprana por el ELBO de val con el peso objetivo y el
  banco de K = 32, cuatro Generators derivados de `bnn.seed`, `deterministic_torch` e hilos de la PINN reutilizados;
  checkpoint con contrato propio (tensores y primitivos, sha256 de la PINN), ficha y metricas sin reloj ni rutas;
  MLflow en `reactorguard-bnn`. Linea base en el JSON (decision del usuario): gaussiana del residuo de la PINN con
  sigma por sensor ajustada en train y evaluada en val.
- `ml/training/bnn_params.py`: vista `BnnPinnInputs` (decision del usuario): lee solo `pinn.data_dir` y `pinn.model_dir`
  con los helpers de `pinn_params.py`; `check_outs_apart` impide anidar las salidas con lo que lee.
- `dvc.yaml`: stage `train_bnn` (params `bnn.*` salvo la URI, las 2 claves de `pinn:`, `simulation.sensors_path` y
  `simulation.plant_parameters_path`; deps `ml/models` = exactamente lo que importa, con guarda por imports; los stages
  de la Fase 4 no cambian).
- Tests: 63 nuevos (`test_bnn.py` 29, `test_train_bnn.py` 34; entrenamientos < 1 s); cobertura 100 % en `bnn.py`,
  `train_bnn.py` y `bnn_params.py`.
- Regeneracion: `dvc repro train` en 2 min (34 runs; 15.105 / 8.071 / 7.645 pares) reproduce el PINN `dcbb3a3c...`;
  `evaluate`: fisica 13.491/13.491, recall 1.810/1.813, falsos positivos 5,49 %, tau 11,36, umbral 0,1357.
- Mediciones (contenedor, 4 hilos): `train_bnn` 62 s; 111 epocas (mejor 95, parada temprana), 0,49 s/epoca con 4 hilos
  y 0,99 s con 1; `model.pt` y JSON identicos byte a byte entre ejecuciones y con 1 o 4 hilos. NLL de val por par
  4,336 (predictiva de momentos; mezcla 4,068) frente a 4,870 de la gaussiana de la PINN (-0,53); MSE de val igual
  (0,2892 frente a 0,2891); sigma media 0,434 (aleatoria 0,431, epistemica 0,049); KL / N = 6,15. Predictiva con
  K = 32 por instante: p99 0,46 ms (4 hilos), 0,33 ms (1 hilo). Lote frente a instante: diferencia maxima 3,6e-7
  (no bit a bit, por BLAS; la concordancia de decisiones se mide en F5-M5/M7).
- Senales tempranas en VAL (test sin tocar): D5-5 en camino (ECE de regresion sin recalibrar 0,017; peor sensor 0,071).
  **D5-6 no alcanzable**: Pearson anchura-error 0,21 en normales, y 0,19 seria el techo aunque sigma fuera exacta (la
  anchura apenas varia: CV mediano 7 %; el ruido simulado es casi homoscedastico). **D5-4 en riesgo**: calibrando en
  una mitad de los runs de val y midiendo en la otra, minimo por sensor 92,6 % / 94,1 % (7 y 14 sensores < 95 %); y
  aun con intercambiabilidad perfecta, cada sensor queda >= 95 % con probabilidad 0,52 (los 27 a la vez: 2e-8). Se
  vuelve al usuario (no se relaja nada).
- Puerta: ruff limpio, mypy con los 2 errores conocidos, 3539 passed / 110 skipped / 99,68 % (pytest 356 s, puerta
  361 s). `dvc.lock` y las metricas regeneradas en el contenedor no se commitean.

**F5-M3 (conformal y umbral de anchura, T8.2 y T8.3, 2026-12-07, contenedor Linux sobre `a05d5ac`)**:
- Decisiones del usuario al abrir el hito, a la vista de las senales de F5-M2: **D5-4** pasa a cobertura >= 95 % por
  lectura agregada (por sensor, informativa) y **D5-6** a Pearson sobre todas las lecturas de test con prediccion. El
  cuantil es el estadistico de orden k-esimo, k = ceil((n+1)(1-alpha)) (el mismo que MAPIE 1.x; el `method="higher"`
  del plan daba el (k+1)-esimo), y el `uncertainty_flag` agrega por el maximo de la anchura relativa a la mediana de
  val de cada sensor.
- `ml/models/conformal.py` (numpy puro, sin PINN ni torch): `conformal_rank` (rechaza el intervalo infinito y no sube
  un rango por coma flotante), `conformity_scores` (|y - mu| / sigma), `fit_conformal` (por sensor, solo filas de
  calibracion y celdas finitas), `intervals`, `interval_width`, `covered`, `coverage_summary` (por sensor, agregada y
  conjunta), `relative_width`, `calibrate_width_threshold` (mediana de val por sensor y p95 del maximo) y
  `uncertainty_flag`. 37 tests, cobertura 100 %; el de referencia con MAPIE 1.6 (`SplitConformalRegressor` prefit
  sobre el score normalizado) da el mismo cuantil (hasta 1e-12).
- Sin regenerar: datos, PINN `dcbb3a3c...` y BNN (`model.pt` sha256 `0be99791...`, el de F5-M2) seguian en disco.
- Mediciones (predictiva K = 32 con el banco fijo, unidades de ingenieria; script fuera del repo, 44 s):
  - val, 8.263 normales con prediccion por sensor, k = 7.851: q entre 1,42 y 1,96 (flujo neutronico 1,42-1,48, potencia
    1,56, resto 1,74-1,96); cobertura 95,01 % en cada sensor (por construccion: 7.851 / 8.263, sin empates).
  - **test (leido una sola vez; el JSON oficial es de F5-M4)**, 7.837 normales con prediccion: cobertura agregada
    **95,08 %** (211.599 lecturas; cumpliria el D5-4 revisado), por sensor minimo 94,50 % y maximo 95,64 % (9 de 27
    < 95 %, informativo), conjunta por instante 30,4 %; instantes con fallo 69,8 % (minimo por sensor 49,9 %).
  - anchura media por sensor igual en val y test (diferencia < 0,8 %); en escala del residuo de la PINN, 2,1-2,3 en
    flujo y potencia y 3,2-4,0 en el resto.
  - `uncertainty_flag`: umbral 1,659 (anchura relativa); 5,01 % en val, 4,91 % en normales de test y **44,8 % en los
    instantes con fallo**.
  - **Senal para F5-M4: el D5-6 revisado tampoco se alcanza**: Pearson anchura-error en escala del residuo 0,29 en todas
    las lecturas de test (Spearman 0,38) y 0,29 en normales (val de F5-M2: 0,21). Coherente con la sonda MC-dropout
    de F5-M0 (0,31 en todo test). Vuelve al usuario; no se relaja nada.
- Puerta: ruff limpio, mypy con los 2 errores conocidos, 3576 passed / 110 skipped / 99,68 % (pytest 407 s, puerta 413 s); `conformal.py` 100 %..

**F5-M4 (calibration check, T8.4, 2026-12-11, contenedor Linux sobre `4cbc37b`)**:
- Decisiones del usuario al abrir el hito: **D5-6 se mantiene en > 0,6** (si no se alcanza, FALLADO); el ECE que decide
  es la PIT unilateral sobre todas las celdas de los normales de test; la escala de D5-6 es la del residuo de la PINN
  (`fusion.fit_residual_scale` en los normales de val); clave nueva `bnn.calibration_metrics_path` con la vista
  `BnnCalibrationParams` (el test de claves de `bnn:` exige ahora la union de las vistas); `passed` global en el JSON.
- `ml/validation/calibration_check.py`: predictiva K = 32 con el banco fijo en lotes de 4.096 (entrada x(t-1) + contexto
  con el z-score del checkpoint, igual a `physics_check.model_inputs`), residuo de la PINN, calibracion en los normales
  de val (cuantiles conformales, escala del residuo, escala de sigma informativa, umbral de anchura) y bloques
  `coverage` (D5-4), `ece` (D5-5), `correlation` (D5-6) y `uncertainty_flag`; comprueba que la BNN viene de esa PINN
  (sha256) y el orden de sensores; JSON sin reloj ni rutas, con el sha256 de las 5 entradas. Sale con 0 aunque falle
  un criterio (como `safety_check`).
- `dvc.yaml`: stage `evaluate_bnn` (params `bnn.num_threads`, `bnn.alpha`, `bnn.model_dir`,
  `bnn.calibration_metrics_path`, `pinn.data_dir`, `pinn.model_dir`, `simulation.sensors_path`; deps `ml/models` =
  exactamente lo que importa, con guarda por imports; `uncertainty_safety.py` se anade en F5-M5).
- Tests: `test_calibration_check.py` (39; PINN y BNN diminutas sobre `pinn_safety_partitions`, ~9 s) y 13 nuevos en
  `test_bnn_params.py`; cobertura 100 % en `calibration_check.py` y `bnn_params.py`.
- Sin regenerar: datos, PINN `dcbb3a3c...` y BNN `0be99791...` seguian en disco.
- **JSON oficial** (contenedor, 2,1 s; bytes identicos entre ejecuciones y con 1 o 4 hilos, sha256 `471f0c62...`; test
  leido una sola vez con este codigo; no se commitea):
  - criterio 1 (D5-4) **CUMPLIDO**: cobertura agregada **95,08 %** en los normales de test (211.599 lecturas de 7.837
    instantes); por sensor 94,50-95,64 % (9 de 27 < 95 %), conjunta 30,4 %; con fallo 69,8 % (minimo por sensor
    49,9 %); val 95,01 % en cada sensor (k = 7.851 de n = 8.263; q 1,42-1,96).
  - criterio 2 (D5-5) **CUMPLIDO**: ECE sin recalibrar **0,0169** (val 0,0157); informativas: central 0,031, peor sensor
    0,078 (flujo neutronico; 23 de 27 < 0,05), con escala por sensor 0,013 (factores 0,94-1,00), instantes con fallo
    0,061.
  - criterio 3 (D5-6) **FALLADO**: Pearson **0,291** en todas las lecturas de test con prediccion (364.257; Spearman
    0,384); normales 0,286 (Spearman 0,216), fallo 0,253 (Spearman 0,497); por sensor mediana 0,54, de -0,59
    (`PT-CNT-01`) a 0,74 (`PT-PRZ-01`). Anchura media en escala del residuo 2,1-4,0.
  - `uncertainty_flag` (umbral 1,659): 5,01 % en val, 4,91 % en normales de test, 44,8 % en fallos.
  - Sin contradicciones con F5-M3 (mismas cifras de cobertura, flag y Pearson; el ECE de test es nuevo).
- Puerta: ruff limpio, mypy con los 2 errores conocidos, 3628 passed / 110 skipped / 99,69 % (pytest 424 s, puerta 431 s);
  `calibration_check.py` y `bnn_params.py` 100 %. Linea base al abrir: 3576 passed / 110 skipped / 99,68 % (507 s).

| ID | Tarea | Estado |
|----|-------|--------|
| T8.1 | `ml/models/bnn.py` | Hecho (F5-M2: BNN, `train_bnn.py`, stage `train_bnn`) |
| T8.2 | `ml/models/uncertainty.py` (MAPIE, method='plus', alpha=0.05) | Hecho (F5-M3: `ml/models/conformal.py`, split conformal normalizado por sensor propio, MAPIE 1.6 solo como referencia en un test; alpha 0,05) |
| T8.3 | `calibrate_threshold` | Hecho (F5-M3: `calibrate_width_threshold` y `uncertainty_flag`, p95 de la anchura relativa en los normales de val) |
| T8.4 | `ml/validation/calibration_check.py` | Hecho (F5-M4: stage `evaluate_bnn` -> `metrics/bnn_calibration_metrics.json`; en el contenedor cobertura 95,08 % y ECE 0,017 CUMPLIDOS, Pearson 0,291 FALLADO; JSON sin commitear, se genera en Windows) |
| T8.5 | `ml/models/fusion.py` completo | Pendiente |
| T8.6 | Logging de calibracion en MLflow | Pendiente |

---

## Fase 6 — API + K8s Serving
**Semanas 9–10** · No iniciada (andamiaje)

Existen `api/main.py`, `routers/health.py`, `routers/predict.py` y `routers/explain.py`. `predict` y `explain`
devuelven HTTP 501 ([predict.py:27](../api/routers/predict.py#L27), [explain.py:29](../api/routers/explain.py#L29)).
`api/Dockerfile` ya esta (multi-stage, no-root).

| ID | Tarea | Estado |
|----|-------|--------|
| T9.1 | `api/main.py`: carga de modelos desde GCS en startup | Pendiente |
| T9.2 | Endpoints del TDD 6.1 (analyze, batch, validate, constraints, explain, health) | Pendiente (solo `health` existe) |
| T9.3 | Autenticacion JWT con Secret Manager | Pendiente |
| T9.4 | OpenTelemetry | Pendiente |
| T9.5 | Tests de integracion de endpoints | Pendiente |
| T10.1 | Dockerfile multi-stage Python slim, no-root | **Completado** (en T2.5) |
| T10.2 | Trivy scan: 0 CRITICAL | Pendiente (no medido) |
| T10.3 | `deployment.yaml` del pinn-server | Pendiente |
| T10.4 | PodDisruptionBudget minAvailable=2 | Pendiente |
| T10.5 | HPA 3–10 replicas | Pendiente |
| T10.6 | Canary 10% | Pendiente |
| T10.7 | Kustomize overlays dev / staging / prod | Pendiente (`k8s/overlays/*` vacios) |

---

## Fase 7 — CI/CD + Security Gates
**Semana 11** · Solo esqueleto

| ID | Tarea | Estado |
|----|-------|--------|
| T11.1 | `ci.yaml` completo: Semgrep + Gitleaks + pip-audit + Trivy | Parcial (lint, tests, scan, build; endurecido en `98cd321`) |
| T11.2 | `terraform.yaml`: fmt + validate + tfsec + plan | Parcial (workflow existe) |
| T11.3 | `ml-training.yaml` (semanal) con safety gates | Pendiente |
| T11.4 | `ml-promote.yaml` con aprobacion manual | Pendiente |
| T11.5 | Binary Authorization | Pendiente |
| T11.6 | GitHub environments dev / staging / prod | Pendiente |
| T11.7 | `tests/safety/test_critical_faults.py` | Pendiente |

---

## Fase 8 — Observability Stack
**Semana 12** · No iniciada. `observability/` solo contiene el dashboard `data-pipeline` (T4.6) y su
`kustomization.yaml`; no hay Prometheus, reglas de alerta ni Alertmanager.

| ID | Tarea | Estado |
|----|-------|--------|
| T12.1 | Prometheus: 8 metricas custom + reglas de alerting | Pendiente |
| T12.2 | Grafana: 4 dashboards | Parcial: 1 de 4 (`data-pipeline`, hecho como T4.6) |
| T12.3 | Alertmanager: CRITICAL -> PagerDuty, WARNING -> Slack | Pendiente |
| T12.4 | Jaeger + OpenTelemetry Collector | Pendiente |
| T12.5 | Runbooks en `docs/runbooks/` | Pendiente |
| T12.6 | SLO dashboard 99,99% | Pendiente |

---

## Deuda de despliegue de la Fase 2

Lo que impide dar por cerrada la Fase 2 en el cluster y que **no** se resuelve en local:

| Deuda | Detalle | Donde se resuelve |
|-------|---------|-------------------|
| Criterios 1 y 3 sin medir en cluster | Solo una medicion con `environment: cluster` los cierra | Despliegue + `Invoke-KafkaTests.ps1` y `benchmark_feature_latency.py --environment cluster` |
| **No hay Grafana ni Prometheus en el cluster** | T2.6 de la Fase 1 nunca se hizo. El dashboard `data-pipeline` (ConfigMap con etiqueta `grafana_dashboard: "1"` en `reactorguard-observability`) no tiene donde cargarse, y no hay scrape de los pods en `:9090` | Fase 8 (T12.1, T12.2) o antes si se quiere observar el despliegue |
| Fuente del streamer en el cluster | No hay remoto DVC; hay que subir el parquet con `gsutil rsync data/processed/tep gs://reactorguard-data-raw-dev/tep/` | Paso manual del despliegue |
| Secretos copiados entre namespaces | Un pod no monta Secrets de otro namespace: `Sync-KafkaCredentials.ps1` copia usuario y CA; la rotacion es manual | Paso manual |
| Contrasena de Redis y copia en `reactorguard-ml` | Se crea fuera de banda, nunca en el repo | Paso manual |
| `feast apply` en el cluster | El registro vive en `data-processed`; solo `cicd-sa` tiene `objectAdmin` | CI/CD (sin cambio de Terraform en esta fase) |
| Imagen unica y grande | `api/Dockerfile` arrastra torch para streamer y validador | Fase 6 |
| Sin DLQ ni persistencia del estado | Mensajes venenosos solo en el log; cada rebalanceo cuesta 24 min de recalentamiento de stuck | Decision pendiente |

## Siguiente paso recomendado

1. **Despliegue en GCP con intervencion humana** (autenticacion, bucket de estado, revisar `terraform plan`
   y coste antes de `apply`): cierra los criterios pendientes de Fase 1 y los criterios 1 y 3 de Fase 2.
   Destruir la infraestructura al terminar. Guia en [Despliegue_GCP.md](Despliegue_GCP.md) (secciones 6 y 7).
2. Antes del despliegue, decidir: persistencia del estado de los detectores, DLQ, y que hacer con las
   100.934 alertas (hallazgo 9).
3. Fase 3 cerrada en local (F3-M8, calibracion con OpenMC en Docker, es opcional).
4. **Fase 4 (cierre en Windows)**: (a) `python ml/training/grid_search.py` (~10-11 min) y comprobar que el ganador de
   `metrics/pinn_grid.json` es (1e3, 1e5) como en `params.yaml` (si no, corregir `params.yaml`); (b)
   `.\infra\scripts\Invoke-Pipeline.ps1 -Stage evaluate` (rehace `train`); (c) sin otra carga en la CPU,
   `python ml/validation/latency_benchmark.py` (~13 min, entorno `local-cpu`, criterio 3) y
   `python ml/validation/explain.py` (~20 s); (d) commitear `dvc.lock`, `metrics/pinn_grid.json`,
   `metrics/pinn_train_metrics.json`, `metrics/pinn_physics_metrics.json`, `metrics/pinn_safety_metrics.json`,
   `metrics/pinn_latency.json` y `metrics/pinn_explain.json`; (e) `Verify-Phase2.ps1 -SkipCluster` (= 2),
   `Verify-Phase3.ps1` (= 0) y `Verify-Phase4.ps1 -FromScratch` (salida 0 esperada con el criterio 2 FALLADO
   ACEPTADO), anotando su duracion con y sin `-FromScratch`. F4-M1 a F4-M8 estan en `main`.
5. **Fase 5** (BNN y fusion completa): plan aprobado en F5-M0; F5-M1 hecho (seccion `bnn:` y deps `ml/models` de
   `train` y `evaluate` estrechadas: el `dvc.lock` de la Fase 4 ya puede generarse en Windows); F5-M2 hecho (BNN y
   stage `train_bnn`); F5-M3 hecho (conformal y umbral de anchura; D5-4 y D5-6 revisados a su version agregada);
   F5-M4 hecho (`calibration_check.py`, stage `evaluate_bnn`; D5-6 mantenido en > 0,6 por el usuario y FALLADO con
   0,291); siguiente hito **F5-M5** (`fusion_full.py` y `uncertainty_safety.py`, criterio 4). Ver
   [ReactorGuard_Fase5_Plan.md](ReactorGuard_Fase5_Plan.md).

Referencia tecnica del camino de streaming (invariantes, contrato de mensajes, commit, rebalanceo, metricas y
runbook): [ReactorGuard_Fase2_Streaming.md](ReactorGuard_Fase2_Streaming.md).

---

## Leyenda

| Estado | Significado |
|--------|-------------|
| Completado | Codigo escrito, con tests, verificado |
| Parcial | Existe una parte; la nota indica que falta |
| Pendiente | No iniciado |
| No medido | El criterio de exito requiere un entorno que no existe todavia |

---

## Notas Tecnicas

- **Entorno**: Windows 11, scripts en `.ps1` (PowerShell 7+); `.sh` solo dentro de contenedores o GitHub Actions
- **Python**: venv en 3.12 (`requires-python >= 3.11`)
- **Pipeline de datos**: ejecutar siempre `.\infra\scripts\Invoke-Pipeline.ps1`. `dvc repro` a pelo usa el
  Python del sistema y, peor, DVC borra los `outs` antes de ejecutar la stage
- **Stack local** (Kafka KRaft de un nodo y Redis en Docker): `.\infra\local\Invoke-LocalStack.ps1 -Up` /
  `-Down`; con `-Observability` anade Prometheus y Grafana
- **Verificacion de la Fase 2**: `.\infra\scripts\Verify-Phase2.ps1` (salida 0 todos cumplidos, 1 algun
  fallado, 2 alguno sin medir, 3 error del verificador). `-SkipCluster` evita kubectl; `-FromScratch` rehace
  el pipeline en una copia temporal (minutos, necesita red)
- **Verificacion de la Fase 3**: `.\infra\scripts\Verify-Phase3.ps1` (mismos estados y salidas). Lee
  `metrics/simulation_metrics.json`, los parquet de `data/raw/simulation` y `dvc.lock`, y ejecuta
  `tests/safety`; `-SkipPytest` reutiliza el ultimo JUnit; `-FromScratch` rehace solo `simulate` en una copia
  (~10 min, sin red, necesita los cambios commiteados)
- **`pyarrow` y `pandas`**: sus versiones cambian los bytes del dataset simulado; actualizarlas obliga a
  regenerar `simulate` y su entrada de `dvc.lock`
- **Puerto 8000 del host**: puede estar ocupado por otro proyecto; los servicios en el host fallan con
  `EXIT_RUNTIME`. Usar una copia de `params.yaml` con otro `health_port` y `--params`
- **Suspension de Windows**: la suspension moderna (Kernel-Power 506/507) falsea las mediciones largas;
  contrastarlas con esos eventos antes de darlas por buenas
- **`.gitignore` y JSON**: la regla `*.json` es deliberada (claves GCP). Todo directorio con JSON fuente
  necesita su excepcion explicita (`observability/**`, `metrics/*.json`)
- **Terraform**: los errores del LSP en VSCode son falsos positivos; recargar ventana
- **Region GCP**: `europe-southwest1`
- **Project ID GCP**: `sentinel-platform-485714` (nombre del proyecto: `reactorguard-platform`)
- **Backend de estado**: bucket `reactorguard-terraform-state`

---

*ReactorGuard Progreso · Basado en TDD v1.0*
