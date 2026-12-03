# Fase 4 (ML Core: PINN) - plan por hitos con guia de ejecucion

Estado: **APROBADO** (2026-11-10: D4-1 a D4-16 tal como se proponen, con un unico ajuste de calendario en D4-9:
la retirada de claves de `training:` pasa de M1 a M3). Plan redactado en F4-M0; **F4-M1, F4-M2 y F4-M3 hechos** (seccion 15). Las
sondas del preflight se ejecutaron fuera del repo (scratchpad), leyendo `data/raw/simulation` sin modificarlo. Etiquetas:
**[M]** medida durante la planificacion, **[L]** leida del codigo o de un documento, **[W]** documentacion externa
no medida, **[C]** calculada a partir de cifras [M] (aritmetica, no medicion). Prosa sin tildes, como el resto del
repositorio.

## 0. Contexto

Fase 4 debe entrenar la PINN (TDD 5.2), validarla fisicamente, montar el Rule Engine (TDD 5.4), la fusion parcial
PINN + reglas, el chequeo de seguridad, SHAP y el benchmark de latencia. Criterios de Plan_Fases: satisfaccion de
constraints > 99 % en el test de simulacion, recall CRITICAL > 99,9 %, latencia p99 < 50 ms en CPU y todos los runs
en MLflow. Fase 3 esta cerrada en local (dataset de 34 runs x 1500 pasos x 27 sensores con verdad-terreno). Fase 2
sigue con los criterios 1 y 3 NO MEDIDOS hasta el cluster; este plan no toca GCP ni el camino de streaming.

## 1. Linea base [M] - rama `feat/fase4-plan` desde `afa5e85`, arbol limpio

| Puerta | Resultado |
|---|---|
| `git status` / `git log` | limpio; HEAD `afa5e85` (F3-M7 commiteado); `main` = `d04b1f6`; PR de `feat/stage-simulate` pendiente |
| `ruff check .` | All checks passed (venv: `ruff 0.15.22`; el extra `dev` fija `0.17.3`) |
| `mypy ml/ api/ data/` | 2 errores `no-untyped-call` en `data/storage/parquet_codec.py` (entorno: `mypy 2.3.0` frente a 2.4.1 y `pyarrow 24.0.0` sin tipos; M7-4) |
| `pytest tests/unit tests/safety --cov --cov-fail-under=70` | **2867 passed, 1 skipped**, TOTAL **99,55 %** (7576 sentencias, 34 sin cubrir), **817 s** (13 min 37 s); sin eventos Kernel-Power 506/507 en el intervalo |
| `dvc status` | Data and pipelines are up to date |
| `Verify-Phase2.ps1 -SkipCluster` | salida **2** (criterios 2 y 4 CUMPLIDOS, 1 y 3 NO MEDIDOS), 32 s |
| `Verify-Phase3.ps1` | salida **0** (4/4 CUMPLIDOS), 30 s, sin `-FromScratch` (el pipeline no cambio desde F3-M7) |

La suite tardo 817 s frente a los 33 min 15 s del cierre de F3-M7: no se investigo la diferencia (misma maquina,
sin suspensiones en ninguna de las dos).

## 2. Preflight [M] salvo indicacion

### 2.1 Entorno y andamiaje

| Pregunta | Resultado |
|---|---|
| Versiones | `torch 2.13.0+cpu` (4 hilos intra-op, MKL 2026.1, sin CUDA), `mlflow 3.14.0`, `mapie 1.4.1`, `shap 0.52.0`, `scikit-learn 1.9.0`, `numpy 2.4.6`, `pandas 2.3.3`, `pyarrow 24.0.0`, `scipy 1.18.0`, `dvc 3.67.1`, `feast 0.64.0`. CPU i5-1135G7 4C/8T |
| `ml/models/pinn.py` [L] | `ReactorPINN` es un **LSTM** (4 capas, 256) con cabeza de reconstruccion y cabeza de anomalia sigmoide; **no es la red del TDD 5.2** (MLP `n+4 -> 256 Tanh x3 -> n`, prediccion del paso siguiente). `physics_residual` penaliza `dP/dt` del canal 0 (supuesta potencia), con `.detach()`: no hay perdida de energia ni de masa |
| `ml/training/train.py` [L] | sin loop; `input_size` sale de `features.sensor_selection.expected_sensor_count` (**52, TEP**); registra `placeholder_loss` en MLflow |
| `ml/serving/predictor.py` [M] | **no se puede importar**: `from mapie.regression import MapieRegressor` lanza `ImportError` con `mapie 1.4.1` (la API 1.x ofrece `SplitConformalRegressor`, `CrossConformalRegressor`, ...). Nada lo importa |
| Tests del andamiaje [L] | solo `tests/unit/test_pinn_forward.py` (3 tests de forma y rango del LSTM). `ml/models`, `ml/training`, `ml/serving` estan **fuera** de `[tool.coverage.run] source` (`data`, `ml/features`); `mypy` si los cubre |
| MLflow, backend por defecto | `sqlite:///<cwd>/mlflow.db`: `train.py` ejecutado en la raiz crearia `mlflow.db`, que **no esta en `.gitignore`** (solo `mlruns/`, `*.pt`, `*.pth`) |
| MLflow, backend de ficheros | **rechazado**: `MlflowException: The filesystem tracking backend (e.g., './mlruns') is in maintenance mode` salvo `MLFLOW_ALLOW_FILE_STORE=true` |
| MLflow sqlite, coste | `set_experiment` 2,69 s (creacion del esquema); un run con 2 params y 100 pasos x 5 metricas 1,33 s |

### 2.2 Dataset simulado como entrada de la PINN

| Pregunta | Resultado |
|---|---|
| Lectura | 34 parquet en 1,59 s; 1.377.000 filas; **1.244 MB** en memoria en formato largo (pandas, `deep=True`); pivotado a ancho de los 34 runs (`value` y `true_value`) 1,97 s |
| Matriz | 51.000 instantes x 27 sensores; 50.966 pares (t, t+1) dentro de un run |
| Instantes etiquetados (algun sensor con fallo) | 18.839 (36,9 %); **CRITICAL 4.733** instantes (9,28 %), 91.062 lecturas |
| CRITICAL por tipo (instantes) | excursion 1.653, vacio 1.653, bloqueado 1.427 (3 runs cada uno) |
| Modos (tipo x grupo x nivel) | 144/144 presentes; episodios por modo: **108 modos con 1 episodio**, 12 con 2, 6 con 3, 18 con >= 90 (pico); solo 24 modos (16,7 %) tienen >= 3 episodios y 23 >= 3 runs. Episodios por run: proceso 1, deriva/sesgo/bloqueado 6, intermitente 8-9, pico 236-237 |

**Cobertura de la rejilla y CRITICAL por particion con tres repartos** (k_min = 10 lecturas, como D6):

| Reparto | Rejilla train / val / test | Instantes CRITICAL train / val / test |
|---|---|---|
| (a) actual: temporal dentro de cada tipo sobre runs concatenados | 75,0 / 38,2 / 40,3 % | 2.920 / 1.033 / 780 |
| (b) por run, estratificado (ultimo run de cada escenario a test, penultimo a val) | 50,0 / 41,7 / 42,4 % | 1.474 / 1.446 / 1.813 |
| (c) temporal dentro de cada run (70/15/15 de cada run) | 95,8 / 62,5 / 42,4 % | 3.764 / 780 / 189 |

Ningun reparto por run o por episodio puede llevar a val **y** a test los 108 modos de un solo episodio: es un
limite del dataset (F3, M5-5), no del reparto.

### 2.3 Fisica sobre los datos medidos (5 columnas de la nota de arranque, mediana por rol, cp de tabla)

| Magnitud (instantes normales, n = 32.161) | p50 | p99 | max |
|---|---|---|---|
| Residuo de energia \|Q_gen - Q_rem\| / Q_gen, medido | 0,66 % | 2,51 % | 4,13 % |
| Idem sobre `true_value` | 0,0075 % | 0,153 % | 0,71 % |
| Residuo de masa \|m_hl - m_cl\| / m_cl, medido | 0,67 % | 2,54 % | 4,28 % |

La forma estacionaria de la perdida de energia (sin dU/dt) deja un suelo de 0,15 % (p99) sobre el estado verdadero:
basta para una perdida, no para una igualdad exacta.

**Lineas base triviales del predictor a un paso** (datos normalizados z por sensor, instantes normales): persistencia
(`x(t+1) = x(t)`) MSE **0,0833**; ruido de medida (`value - true_value`) MSE **0,0331**. Un MLP util debe quedar
entre ambas cifras.

**Rule Engine existente como detector** (`evaluate_rules` de `data/simulation/physics_constraints.py`, votado,
0,44 s el dataset entero): **0 / 32.161** instantes normales marcados; instantes CRITICAL detectados **1.727 / 4.733
(36,5 %)**: vacio 1.499 / 1.653 (90,7 %), bloqueado 228 / 1.427 (16,0 %), **excursion 0 / 1.653**. Sobre todas las
etiquetadas, 5.202 / 18.839 (27,6 %); caudal 8 / 1.558.

### 2.4 Coste de modelo en CPU (4 hilos, matriz medida, lote 256, Adam)

| Modelo | Parametros | Una epoca (35.676 pares, 70 %) | Inferencia de 1 muestra p50 / p99 |
|---|---|---|---|
| MLP del TDD 5.2 (31 -> 256 Tanh x3 -> 27) | 146.715 | **0,47 / 0,45 / 0,54 s** (3 epocas) | **0,073 / 0,110 ms** |
| LSTM del andamiaje, ventana 20 (1 h) | 1.924.252 | 73,3 s | 2,44 / 3,26 ms |
| LSTM del andamiaje, ventana 60 (3 h) | 1.924.252 | 209,7 s | 4,49 / 5,32 ms |

- Forward del MLP sobre los 50.966 pares: 0,108 s. Lote de 27 muestras: p99 0,30 ms (un maximo aislado de 43 ms).
- **Determinismo**: una epoca del MLP con `torch.manual_seed(42)` da el mismo digest de pesos (`89c684bf...`) en 3
  procesos distintos y con 1 y 4 hilos OpenMP.
- **SHAP** `GradientExplainer` (fondo de 100 muestras, `nsamples` = 200) sobre el MLP: **787 ms p50**, 1.017 ms max
  por muestra. No cabe en el presupuesto de 50 ms.
- [C] 100 epocas del MLP ~ 50 s; una rejilla de 9 combinaciones de lambda ~ 8 min. Con el LSTM de ventana 60, una
  sola configuracion de 100 epocas ~ 5,8 h.

## 3. Lo que dice el TDD [L]

- **5.2 PINN**: MLP `Linear(n_sensors + 4, 256) -> Tanh -> Linear(256,256) -> Tanh -> Linear(256,256) -> Tanh ->
  Linear(256, n_sensors)`, "+4: time features", "predict next state". Residuo prediccion - medicion = senal de
  anomalia. `energy_balance_loss` con `state[:, 0..3] = flux, flow, t_in, t_out`, `Cp = 4182`, `q_gen = flux * 3.2e-11
  * 2.5e18`; `mass_balance_loss` con `state[:, 1]` frente a `state[:, 4]`; `loss = data + lambda_e energy + lambda_m
  mass`, lambdas 1,0.
- **5.4 Rule Engine**: 6 reglas deterministas; si una se viola, severidad CRITICAL sin importar el modelo.
- **5.1 Fusion**: `0,35 pinn + 0,35 bnn + 0,30 reglas` (Fase 5); Plan_Fases pide en Fase 4 la parcial `0,5 pinn + 0,5
  reglas`.
- **2.3**: latencia p99 < 50 ms; tasa de falsos negativos < 0,1 % en CRITICAL; SHAP por prediccion.
- **9.2**: `physics_check.py --min-satisfaction 0.99` ("99 % of predictions must satisfy all physics constraints"),
  `safety_check.py --fault-types stuck,drift,thermal_excursion --min-recall 0.999`.
- **9.3 / 13.3**: stage `train` con `cmd: python ml/training/train_pinn.py`, deps en features y `ml/models/pinn.py`,
  outs `models/pinn/candidate/`; "starts with TEP, ~30min on CPU".
- **App. B**: energia `Q_gen = Q_removed + dU/dt` como "PINN loss term + hard rule check"; masa solo como regla.

## 4. Hallazgos [M]/[L] y choques

| # | Hallazgo |
|---|---|
| H1 | El andamiaje no es la red del TDD (LSTM frente a MLP) y su `physics_residual` no implementa ninguna de las dos perdidas del TDD |
| H2 | `predictor.py` no importa con `mapie 1.4.1` [M]; `pyproject.toml` admite `mapie>=0.8.0` sin techo. Es Fase 5/6, pero cambiar `ReactorPINN` en F4 rompe ademas su uso de `model(x)` como tupla |
| H3 | MLflow 3.14 rechaza el backend de ficheros y por defecto crea `mlflow.db` (sin ignorar) en el directorio de trabajo [M] |
| H4 | El MLP cuesta 0,5 s por epoca y 0,11 ms p99 por muestra: el criterio de latencia y la rejilla de lambdas son baratos. El LSTM es 150-450 veces mas caro por epoca [M] |
| H5 | El entrenamiento del MLP es determinista entre procesos y con 1/4 hilos [M]: un stage `train` reproducible bit a bit es plausible; falta medir los bytes de `torch.save` |
| H6 | El Rule Engine ya existe y esta probado (`data/simulation/physics_constraints.py`, 7 reglas, 100 % de cobertura): T7.3 es un adaptador, no una reimplementacion |
| H7 | Las reglas solo ven el 36,5 % de los instantes CRITICAL y **ninguno de la excursion** [M]: el recall CRITICAL depende de la PINN |
| H8 | 108 de 144 modos tienen un solo episodio [M]: ninguna particion de val/test puede cubrir la rejilla |
| H9 | `featurize` exige los 52 sensores del TEP y `train.py` toma de ahi `input_size` (52); el dataset simulado tiene 27 y no esta cableado (D13 de F3) [L] |
| H10 | `training:` de `params.yaml` mezcla hiperparametros de la PINN (sin consumidor real) con las claves del stage `split` de Fase 2 (`train_ratio`, `splits_dir`, ...) [L] |
| H11 | SHAP `GradientExplainer` cuesta 0,8-1,0 s por muestra en CPU [M] |
| H12 | Pandas en formato largo ocupa 1,24 GB para el dataset; el ancho es 51.000 x 27 float32 (5,5 MB) [M] |

### Choques

| # | Choque |
|---|---|
| C1 | Plan_Fases ("primera ejecucion con dataset TEP") frente a la fisica: el TEP es una planta quimica sin roles de flujo neutronico, caudal de primario ni temperaturas de nucleo; la perdida de energia/masa no tiene sentido sobre el |
| C2 | Plan_Fases y TDD 9.2 nombran como CRITICAL `stuck, drift, thermal_excursion`; la tabla TDD 2.2 (D10, vigente) da CRITICAL a bloqueado, excursion y **vacio**, y HIGH a la deriva |
| C3 | Recall > 99,9 % no es certificable con el test: con 0 fallos en n instantes, la cota superior al 95 % de la tasa de fallos es ~3/n [C]; con 1.813 instantes CRITICAL en test (reparto b) la cota es 0,17 % > 0,1 %. Ademas los instantes de un episodio no son independientes |
| C4 | TDD 5.2: `Cp = 4182` y `3.2e-11 x 2.5e18` no reconcilian el balance (F3, C8/D8): se usa cp de tabla y `Q_gen = P0 x flux / 100` |
| C5 | TDD 5.2 "+4: time features" no define cuales; con datos sinteticos la hora del dia no tiene contenido fisico |
| C6 | "Physics constraint satisfaction > 99 %" no dice sobre que se evalua (prediccion o medicion), sobre que instantes (normales o todos) ni que reglas (la de dT/dt es inobservable a 180 s, F3 C5) |
| C7 | TDD 5.4 son 6 reglas; el modulo de F3 tiene 7 (`mass_balance` de App. B) |
| C8 | Latencia "< 50 ms" sin definir el camino medido; SHAP no cabe en el (H11) |
| C9 | Stage `train` del TDD con deps en `data/processed/features/` (TEP, 52 sensores); la PINN de este plan entrena sobre la simulacion |

## 5. Decisiones (D4-1 a D4-16) - APROBADAS el 2026-11-10

Cada una con la recomendacion primero; el usuario aprobo la recomendada en las 16, incluidas las cuatro marcadas
**(criterio)**, que cambian la lectura de Plan_Fases. Unico ajuste (F4-M1): en D4-9 la retirada de claves de
`training:` se hace en M3 y no en M1, porque el andamiaje `ml/training/train.py` lee seis de ellas (`hidden_size`,
`n_layers`, `dropout`, `learning_rate`, `weight_decay`, `physics_lambda`) y retirarlas antes de reescribirlo lo dejaria
roto dos hitos.

| # | Decision | Propuesta (recomendada) | Alternativas |
|---|---|---|---|
| D4-1 | Arquitectura | **MLP del TDD 5.2** (prediccion del paso siguiente a 180 s); se retira el LSTM. Dropout 0,1 entre capas ocultas (riesgo de Plan_Fases) como parametro | LSTM con ventana (x150-450 coste por epoca, H4); MLP con k retardos de entrada como variante de la rejilla |
| D4-2 | Las "+4" entradas (C5) | Contexto de operacion: `power_level` (mediana de `P_th` / 100), `dP_th/dt` normalizada, `sin` y `cos` de la hora del dia (TDD 5.5 cita `hour_of_day` y `power_level_pct`) | 4 retardos de potencia; sin entradas extra (n -> n) |
| D4-3 | Estado fisico y orden (C9 de F3) | `[flux, flow_in(FT-CL), t_in(TC-CL), t_out(TC-HL), flow_out(FT-HL)]` = mediana de los canales de cada rol de `configs/sim_sensors.yaml`, calculado sobre la **prediccion desnormalizada**; el orden lo fija una constante con test de contrato | Media en vez de mediana; por canal |
| D4-4 | Perdida de energia | `((Q_gen - Q_rem) / P0)^2` con `Q_gen = P0 flux/100`, `Q_rem = n_loops m_in cp (t_out - t_in)`, **cp de `configs/water_table.yaml`** evaluado en (T_avg, P) predichos y tratado como coeficiente sin gradiente (fuera de rejilla la fila no cuenta). Forma estacionaria: suelo 0,15 % p99 en el estado verdadero [M] | cp diferenciable (interpolacion bilineal en torch); forma con dU/dt |
| D4-5 | Perdida de masa | `((m_out - m_in) / m_nom)^2` solo en filas cuasi-estacionarias (mascara de `quasi_steady_dt_avg_k_s` sobre la ENTRADA medida, como la regla) | Sin mascara (penalizaria el insurge del presurizador) |
| D4-6 | Que se entrena | Solo pares (t, t+1) **sin etiqueta en ninguno de los dos instantes** (normales de todos los runs, incluidos los tramos sanos de runs con fallo); objetivo = `value` medido de t+1; z-score por sensor con estadisticos de train guardados en el checkpoint | Objetivo `true_value` (denoising); entrenar tambien con fallos y cabeza de clasificacion |
| D4-7 | Particiones (C9, H8) | **Por run, estratificado** (reparto b): ultimo run de cada escenario a test, penultimo a val, resto a train (normal 2/1/1). Sin fuga entre particiones dentro de un run; CRITICAL equilibrado (1.474 / 1.446 / 1.813) [M]. La cobertura de la rejilla en val/test (~42 %) se informa, no es criterio de F4 | (c) temporal por run (val/test con solo 780/189 CRITICAL); (a) el actual |
| D4-8 | Cableado (H9, C9) | Stage nuevo `prepare_sim` que lee `data/raw/simulation` y escribe la matriz ancha por run, etiquetas por instante y la asignacion de particion; **`featurize`, `split` y el TEP no se tocan**. La primera ejecucion con TEP de Plan_Fases (C1) se marca **NO APLICA** | Cablear la simulacion a `featurize` (exige generalizar los 52 sensores); smoke con TEP y lambda = 0 |
| D4-9 | Parametros (H10) | Seccion nueva **`pinn:`** en `params.yaml` (M1, solo con las claves que algun stage lee); se retiran de `training:` las claves sin consumidor real (`learning_rate`, `weight_decay`, `optimizer`, `batch_size`, `max_epochs`, `early_stopping_patience`, `physics_lambda`, `hidden_size`, `n_layers`, `dropout`) **en M3, junto con la reescritura de `train.py`**; las del stage `split` quedan intactas (no lo invalida) | Ampliar `training:` |
| D4-10 | Conjunto CRITICAL **(criterio)** (C2) | Tabla estatica TDD 2.2 (D10): **bloqueado, excursion y vacio** | La lista de Plan_Fases/TDD 9.2 (bloqueado, deriva, excursion) |
| D4-11 | Unidad y certificacion del recall **(criterio)** (C3) | Recall por **instante** CRITICAL del test con el umbral calibrado en val; se informa ademas la cota de Clopper-Pearson al 95 % y el recall por episodio. CUMPLIDO si la estimacion puntual > 99,9 %; la cota se publica y no decide | Exigir la cota (no alcanzable sin mas datos CRITICAL: decision de Fase 3); evaluar sobre val+test (sesgo por calibrar en val) |
| D4-12 | Satisfaccion fisica **(criterio)** (C6, C7) | Fraccion de instantes de **test (todos)** cuyo estado **predicho** desnormalizado no viola ninguna de las 7 reglas evaluables (dT/dt incluida aunque a 180 s no dispare); se informa aparte el subconjunto normal. Referencia: la medicion normal viola 0/32.161 [M] | Solo instantes normales; solo energia y masa |
| D4-13 | Rule Engine y fusion (T7.3/T7.4) | `ml/models/rules.py` = adaptador sobre `data.simulation.physics_constraints` (7 reglas, votadas por defecto y por canal como opcion medida en M6). Fusion `0,5 s_pinn + 0,5 r`, `s_pinn = min(1, residuo / tau)` con `tau` en un percentil de los normales de val; regla violada -> CRITICAL (override del TDD) | Reimplementar las reglas en ml/ |
| D4-14 | MLflow (H3) | URI explicita en `pinn.mlflow_tracking_uri: sqlite:///mlruns/mlflow.db` (bajo `mlruns/`, ya ignorado) y artefactos en `mlruns/artifacts`; `mlflow.db` se anade a `.gitignore`. El store no es out de DVC. "Todos los runs logeados" = runs en el store == ejecuciones declaradas por el manifiesto de la rejilla | Servidor MLflow; `MLFLOW_ALLOW_FILE_STORE=true` (backend en mantenimiento) |
| D4-15 | Latencia y SHAP **(criterio)** (C8, H11) | p99 de una prediccion de un instante (normalizar + forward + desnormalizar + residuo + reglas), en proceso, CPU 4 hilos, tras calentamiento, N = 10.000. SHAP **fuera** del camino de 50 ms (bajo demanda, como `/explain` en Fase 6); se mide su coste aparte y se ofrece top-3 por prediccion | Incluir SHAP en el camino (inviable: 787 ms [M]); gradiente x entrada como aproximacion barata (no es SHAP) |
| D4-16 | `predictor.py` y MAPIE (H2) | **No se toca en F4** (es Fase 5/6); se documenta como roto. `ml/serving` sigue fuera de cobertura | Adaptarlo minimamente al nuevo `ReactorPINN` y a MAPIE 1.x ya en F4 |

Decisiones abiertas de fases anteriores que **afectan** a F4: **M7-4/M6-7** (fijar `pandas<3` y `pyarrow`): el
stage `prepare_sim` escribira parquet y heredara la misma dependencia de bytes; **M7-1** (criterio de volumen) no
afecta. **M5-6 de Fase 3** (votar o no las reglas) se decide en F4-M6 con la medicion delante (D4-13).

## 6. Convenciones transversales (aplican a todos los hitos)

1. **Layout**: `ml/models/` (red, estado fisico, perdidas, reglas, fusion), `ml/training/` (datos, loop, rejilla,
   parametros), `ml/validation/` (`physics_check.py`, `safety_check.py`, benchmark). Cada modulo que se implemente
   entra en `[tool.coverage.run] source` (`ml/models`, `ml/training`, `ml/validation`); `ml/serving` queda fuera (D4-16).
2. **Loaders**: patron de `data/generators/tep_params.py` / `data/simulation/simulation_params.py`
   (`DEFAULT_PARAMS_PATH`, `_SECTION = "pinn"`, dataclass `frozen=True`, `_require` con `KeyError` con la clave
   completa, `ValueError` con cifras).
3. **`main()` fino** como `data/generators/adapt_tep.py`; la logica en libreria testeable sin MLflow real (cliente
   inyectable o URI temporal sqlite en `tmp_path`).
4. **Aleatoriedad**: `torch.Generator` y `numpy.random.Generator` sembrados desde `pinn.seed`; `torch.manual_seed`
   solo en el punto de entrada; `torch.use_deterministic_algorithms(True)`; hilos fijados por parametro
   (`pinn.num_threads`). Prohibido `random` y `np.random.seed`.
5. **Salidas deterministas**: checkpoint con solo tensores y primitivos (`weights_only=True` compatible: pesos,
   `model_kwargs`, medias y desviaciones, orden de columnas, version de contrato); `model_card.json` y metricas sin reloj
   ni rutas absolutas, `sort_keys=True`. El reloj y el host van solo a MLflow.
6. **Unidades**: la perdida fisica opera en unidades de ingenieria (C, kg/s, bar, %); nunca sobre z-scores.
7. **Tests**: un `tests/unit/test_<modulo>.py` por modulo, clases por comportamiento, `tmp_path`, sin red; datasets
   pequenos con `tests/support/sim_frames.py` (se extiende, no se recrea); entrenamientos de test < 10 s. Cobertura
   >= 95 % por modulo nuevo. Tests de gradiente: la perdida fisica es 0 sobre el estado verdadero estacionario y su
   gradiente apunta a reducir el desbalance.
8. **Estandares**: ruff E,W,F,I,N,UP,S,B,A, line-length 100 (tambien tests); mypy strict; docstrings Google; `_LOG` con
   %-lazy; sin emojis; prosa en espanol sin tildes; Python >= 3.11.
9. **No se toca en toda la fase**: `data/schemas/*`, `data/validation/*`, `data/streaming/*`, `ml/features/*`,
   `data/simulation/*` (solo se importa), los stages `download_tep..split` y `simulate`, `Verify-Phase2.ps1`,
   `Verify-Phase3.ps1`. NO actualizar `pyarrow` ni `pandas` en el venv.
10. **Al abrir cada hito**: listar paths a crear/tocar y confirmar linea base. **Al cerrarlo**: puertas completas,
    cifras en tabla, filas T6.x/T7.x de Progreso, registro (seccion 15), mensaje de commit (el usuario commitea).

## 7. Hitos: que tocar y como

Orden: **M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 -> M8**. M7 (SHAP y latencia) puede adelantarse tras M3.

### F4-M1 - Datos de entrenamiento: stage `prepare_sim`

**Crear**: `ml/training/pinn_params.py` (loader de `pinn:`), `ml/training/sim_dataset.py` (lee parquet ->
matriz ancha por run en el orden del catalogo, etiquetas por instante: `labelled`, severidad maxima, tipo por eje,
episodios activos; asignacion de particion D4-7; pares validos D4-6; estadisticos z de train), `ml/training/prepare_sim.py`
(`main()` fino), tests de los tres.
**Tocar**: `params.yaml` (seccion `pinn:`; la retirada de D4-9 pasa a M3), `dvc.yaml` (stage, seccion 8),
`pyproject.toml` (cobertura), `.gitignore` (`mlflow.db`), `Invoke-Pipeline.ps1` (resumen de `data/processed/sim_pinn`).
**Salida**: `data/processed/sim_pinn/{train,val,test}.parquet` (ancho, una fila por instante, con `run_id`, `timestep`
y etiquetas) + `assignment.json` (run -> escenario y particion, orden de sensores) + `metrics/sim_pinn_metrics.json`
(pares por particion, CRITICAL por particion, cobertura informativa).
**Hecho (2026-11-10)**: ver seccion 15. Desviaciones respecto a lo escrito arriba, todas por evidencia del hito:
(1) los episodios de instrumento se SOLAPAN (8.160 instantes con mas de uno activo [M]), asi que en lugar de un
`episode_id` por instante se guardan `episode_ids` (todos, ordenados, unidos por `|`) y `n_episodes`; (2) el reparto se
parametriza con `pinn.val_runs_per_scenario` y `pinn.test_runs_per_scenario` en vez de `pinn.split_strategy` (una sola
estrategia no es un parametro) y `pinn.seed` no se declara (el reparto es determinista, sin aleatoriedad); (3) la
retirada de `training:` pasa a M3 (seccion 5).
**Medir**: que reproduce las cifras de 2.2 (1.474 / 1.446 / 1.813 CRITICAL), tiempo del stage, bytes, y que dos
ejecuciones dan el mismo hash. **Verificar**: `Verify-Phase2 -SkipCluster` = 2 y `Verify-Phase3` = 0 (el stage nuevo
entra en `dvc.lock`: el criterio 4 de Fase 2 compara todas las etapas, H13 de F3).

### F4-M2 - Modelo y perdidas fisicas (T6.1)

**Reescribir** `ml/models/pinn.py`: `ReactorPINN(n_sensors, n_context=4, hidden=256, n_hidden=3, dropout)` del TDD;
`forward(x) -> y`. **Crear** `ml/models/physics_state.py` (roles -> indices, `PINN_STATE_ORDER`, desnormalizar,
estado de 5 componentes por mediana) y `ml/models/physics_loss.py` (`energy_balance_loss`, `mass_balance_loss`,
`PhysicsLossTerms`, cp de `WaterTable` sin gradiente, mascaras de rejilla y cuasi-estacionario).
**Reescribir** `tests/unit/test_pinn_forward.py` y crear `test_physics_state.py`, `test_physics_loss.py`.
**Medir**: perdidas sobre `true_value` y sobre `value` de los runs normales (deben reproducir 2.3), coste por lote.
**Hecho (2026-11-24)**: ver seccion 15. Precisiones respecto a lo escrito arriba, todas por evidencia del hito:
(1) la presion no es componente del estado pero cp se evalua en (T_avg, P): `PhysicalState` lleva aparte
`pressure_bar` (mediana del rol `P`); (2) la mediana por rol es la de numpy/pandas (media de los dos centrales con un
numero par de canales): `torch.median` devuelve el inferior y no coincidiria con las reglas; (3) la mascara de masa
(`quasi_steady_mask`) recibe T_avg MEDIDA en dos instantes consecutivos y no fija cuales: con solo la entrada x(t)
haria falta x(t-1) (el primer instante de cada run quedaria fuera); con el par (x(t), y(t+1)) medido coincide con la
mascara que la regla aplica en t+1. Lo decide M3 (hallazgo M2-3); (4) `ml/training/train.py` (andamiaje) se adapta solo
a la firma nueva para que `mypy` siga limpio; su reescritura sigue en M3.

### F4-M3 - Loop de entrenamiento y MLflow (T6.2, T6.3, T6.4)

**Retirar** de `training:` las diez claves de D4-9 (avisando antes) y sacar `ml/training/train.py` del `omit` de
cobertura de `pyproject.toml`. **Reescribir** `ml/training/train.py`: Adam, `ReduceLROnPlateau`, parada temprana por perdida de val, curriculum
lambda 0 -> objetivo en `pinn.curriculum_epochs` (50 por defecto, riesgo de Plan_Fases), registro por epoca (`data`,
`energy`, `mass`, `total`, `val_*`, `lr`) y params en MLflow (D4-14), checkpoint y `model_card.json`. Stage `train`
(seccion 8). **Medir**: convergencia (curva), epocas hasta parar, tiempo del stage, **bytes de `model.pt` entre dos
ejecuciones y entre procesos** (H5); si `torch.save` no es estable, guardar con un serializador propio de tensores y
documentarlo. MSE de val frente a persistencia (0,0833) y ruido (0,0331).
**Hecho (2026-11-24)**: ver seccion 15. Decisiones del usuario al abrir el hito: (a) se retiran las diez claves de D4-9
**y** `training.seed`, cuyo unico lector era tambien el andamiaje (quedan las seis del stage `split`); (b) la mascara de
masa usa el par medido (x(t), y(t+1)) (M2-3); (c) claves nuevas de `pinn:` con los valores propuestos (seed 42, 4 hilos,
256 x 3, dropout 0,1, Adam 1e-3 sin decaimiento, lote 256, 100 epocas, paciencia 10, `ReduceLROnPlateau` 5 / 0,5 /
1e-6, lambdas 1 y 1, curriculum 50, salidas y MLflow); (d) parada temprana, planificador de lr y mejor epoca vigilan
`val_total` con los lambdas OBJETIVO y la paciencia solo cuenta tras el curriculum. Precisiones por evidencia del hito:
(1) el contexto de D4-2 es `power_level` = mediana de `P_th` / 100, `power_rate` = diferencia hacia atras de
`power_level` por hora (0 en el primer instante de cada run: solo usa el pasado), `hour_sin`/`hour_cos` de la hora UTC;
las cuatro se normalizan con media y desviacion de train y viajan en el checkpoint; (2) la logica se reparte en
`ml/training/pinn_data.py` (pares y contexto), `ml/training/checkpoint.py` (contrato de `model.pt`) y `train.py` (loop,
MLflow, salidas); `PinnTrainParams` es una vista aparte de `pinn:` para que `prepare_sim` y sus `params:` no cambien;
(3) el stage `train` declara exactamente las claves de `pinn:` que lee salvo la URI (no las tres de `prepare_sim` que
no lee) mas `simulation.{sensors,plant_parameters,water_table}_path`, y depende tambien de `pinn_data.py`,
`checkpoint.py`, `sim_dataset.py`, `ml/models` y `data/simulation` (lo que importa); (4) `torch.save` es estable
(H5): no hay serializador propio; (5) la inicializacion reproduce `nn.Linear.reset_parameters` con un `Generator`, y
`torch.manual_seed` solo se fija en `deterministic_torch` (lo necesita el dropout), que restaura el estado global al
salir; (6) las lineas base de 2.3 estan en otra escala z (hallazgo M3-1): se comparan las calculadas sobre val con el
z-score de D4-6, que el stage escribe en sus metricas.

### F4-M4 - Validacion fisica (T6.5)

**Crear** `ml/validation/physics_check.py` (D4-12): predice el test, desnormaliza, pivota a frame ancho con
`DatetimeIndex` y aplica `evaluate_rules_detailed`; escribe `metrics/pinn_physics_metrics.json` (satisfaccion total,
normal, por regla, no evaluables). Stage `evaluate` (seccion 8). **Medir** el criterio 1 con el modelo de M3.
**Hecho (2026-11-24)**: ver seccion 15. Decisiones del usuario al abrir el hito: (a) reciben prediccion **todos** los
instantes de test con t-1 en su run, etiquetados incluidos, con x(t-1) tal como se midio; (b) el primer instante de cada
run no tiene prediccion y cuenta como **no evaluable** (fuera del denominador, informado aparte); (c) reglas **votadas**
(defecto de D4-13; por canal en M6); (d) el stage `evaluate` entra ya en M4 solo con `physics_check` (`safety_check` se
anade en M6); (e) dT/dt cuenta como regla **evaluable que no dispara** (D4-12). Precisiones por evidencia del hito:
(1) vista nueva `PinnPhysicsParams` de `pinn:` (`data_dir`, `model_dir`, `num_threads` y la clave nueva
`physics_metrics_path`), que el stage declara exactamente; (2) las reglas se aplican por run sobre el frame ancho de las
PREDICCIONES de ese run, asi que dT/dt y la mascara cuasi-estacionaria de la masa usan y(t) - y(t-1) y no son evaluables
en el primer instante predicho de cada run; (3) un instante es evaluado si al menos una regla es evaluable en el y
satisfecho si ninguna regla evaluable se viola; (4) la referencia sobre la MEDICION se evalua sobre el run entero (sus
derivadas usan x(t-1) medido) y se resume sobre los mismos instantes que la prediccion; (5) el JSON lleva ademas el
desglose por escenario y los sha256 de `model.pt`, `test.parquet` y `assignment.json`; el stage no tiene outs, solo la
metrica.

### F4-M5 - Rejilla de lambdas (T7.1, T7.2)

**Crear** `ml/training/grid_search.py`: rejilla `lambda_energy x lambda_mass` (propuesta {0; 0,1; 1; 10}^2 = 16
combinaciones, [C] ~15 min con 100 epocas maximas), un run de MLflow por combinacion con tag de rejilla, manifiesto
`metrics/pinn_grid.json` (combinacion, run_id de MLflow, val_data, val_energy, val_mass, satisfaccion en val). Seleccion
por regla escrita (minimo de `val_data` con satisfaccion en val >= 99 %); el ganador se copia a `params.yaml` a mano
(cambio visible en el diff). Fuera de DVC (coste y MLflow); el stage `train` usa el lambda elegido.

Decidido al abrir F4-M5 (usuario, 2026-11-26): rejilla {0; 1e3; 1e4; 1e5}^2 (M3-2); regla = admisibles con
satisfaccion en val >= 99 %, minimo de `val_data` con tolerancia igual al mayor ruido entre 3 semillas de (0, 0) y de
la provisional, desempate por `val_energy + val_mass`; sin `min_delta` (M3-3); una semilla por combinacion mas 2
repeticiones en esos dos puntos; ningun checkpoint por combinacion; satisfaccion en val con `physics_document`.
Claves nuevas `pinn.grid_*` (vista `PinnGridParams`), fuera de todo stage.

### F4-M6 - Rule Engine, fusion y seguridad (T7.3, T7.4, T7.5)

**Crear** `ml/models/rules.py` (adaptador D4-13; medir votado frente a por canal y decidir M5-6 de Fase 3 con datos),
`ml/models/fusion.py` (parcial 0,5/0,5, normalizacion del residuo, override de reglas; el BNN entra en Fase 5),
`ml/validation/safety_check.py` (umbral y `tau` calibrados en val; recall CRITICAL por instante y por episodio en test,
cota de Clopper-Pearson, tasa de falsos positivos en normales de test, recall por tipo y nivel) ->
`metrics/pinn_safety_metrics.json`. **Medir** el criterio 2. Si el recall sale bajo (H7: la excursion no la ve ninguna
regla), se informa por tipo y se vuelve al usuario antes de tocar nada.

### F4-M7 - SHAP y latencia (T7.6, T7.7)

**Crear** `ml/validation/explain.py` (top-3 sensores por prediccion del residuo con `shap.GradientExplainer`, fondo de
normales de train; medir coste frente a `nsamples`) y `ml/validation/latency_benchmark.py` (D4-15) ->
`metrics/pinn_latency.json` con entorno, hilos, N, p50/p95/p99/max. Fuera de DVC (no determinista).

### F4-M8 - Verificacion y cierre de fase

**Crear** `infra/scripts/Verify-Phase4.ps1` (4 capas, CUMPLIDO/FALLADO/NO MEDIDO, salidas 0/1/2/3, informe
`tests/results/phase4_verification.json`, helpers minimos copiados de `Verify-Phase3.ps1` sin refactorizarlo),
`tests/unit/test_verify_phase4_script.py` (artefactos sinteticos, patron de `test_verify_phase3_script.py`),
`Docs/ReactorGuard_Fase4_PINN.md` (referencia: modelo, perdidas, datos, como regenerar, limites). **Tocar**: Progreso
(T6.x/T7.x), este plan (seccion 15).
**Hecho (2026-12-03)**: ver seccion 15. Decisiones del usuario al abrir el hito: (a) el criterio 2 por debajo del
umbral es **FALLADO ACEPTADO**, un cuarto estado que no bloquea la salida, solo si la medicion es la aceptada (1.813
CRITICAL de test y como mucho 3 sin detectar; una peor u otro test vuelven a FALLADO); (b) el criterio 3 sin fichero
`local-cpu` (o con otro entorno o N < 10.000) es NO MEDIDO (salida 2); (c) `-FromScratch` solo con el switch, y los
guardias de Fase 2 y 3 se LEEN de sus informes (`Verify-Phase4.ps1` no los ejecuta); (d) criterio 4: los 20 run_id de
`metrics/pinn_grid.json` en `mlruns/mlflow.db` local, FINISHED, activos y con tag `grid`, mas un run `train` sin tag de
rejilla cuyo `model_sha256` es el modelo evaluado; (e) `pinn_explain.json` es entregable de aviso (forma, no cifras);
(f) la referencia sigue el esquema de `ReactorGuard_Fase3_Simulacion.md` y declara M4-1, M6-4, M7-2 y M7-8; (g) fijar
pyarrow y borrar las ramas remotas siguen abiertas; el mensaje de `3fc1947` no se corrige. Precisiones por evidencia del hito: (1) `pinn_train_metrics.json`
no lleva run_id (es salida de DVC sin reloj): el run del train se identifica por su tag `model_sha256` contra el
`inputs.model.pt` de `pinn_physics_metrics.json`; (2) el store se lee con `sqlite3` en solo lectura desde un Python
embebido en el script (sin importar mlflow), y los tests ejecutan ese mismo programa sin PowerShell; (3) un modelo
distinto en `pinn_latency.json` deja el criterio 3 NO MEDIDO, y una discrepancia con la fusion por lotes lo deja
FALLADO; (4) `-FromScratch` rehace tambien `simulate` (dependencia de `prepare_sim`) y compara solo las salidas de las
tres etapas de la fase; (5) aviso si el ganador del manifiesto no es el lambda de `params.yaml`.

## 8. Stages DVC

```
prepare_sim:                                               # HECHO en F4-M1, tal cual en dvc.yaml
  cmd: python ml/training/prepare_sim.py                  # siempre via Invoke-Pipeline.ps1
  deps: [ml/training/prepare_sim.py, ml/training/sim_dataset.py, ml/training/pinn_params.py,
         data/simulation, configs/sim_sensors.yaml, configs/plant_parameters.yaml, data/raw/simulation]
  params: [pinn.data_dir, pinn.metrics_path, pinn.val_runs_per_scenario, pinn.test_runs_per_scenario,
           simulation.output_dir, simulation.sensors_path, simulation.plant_parameters_path]
  outs: [data/processed/sim_pinn]
  metrics: [metrics/sim_pinn_metrics.json: {cache: false}]

train:
  cmd: python ml/training/train.py
  deps: [ml/training/train.py, ml/training/pinn_params.py, ml/models/pinn.py, ml/models/physics_state.py,
         ml/models/physics_loss.py, data/simulation/water_properties.py, configs/water_table.yaml,
         configs/sim_sensors.yaml, configs/plant_parameters.yaml, data/processed/sim_pinn]
  params: [pinn]                                           # seccion entera salvo la URI de MLflow (se excluye)
  outs: [models/pinn/candidate]                            # model.pt + model_card.json
  metrics: [metrics/pinn_train_metrics.json: {cache: false}]

evaluate:                                                  # F4-M4: solo physics_check (safety_check en M6)
  cmd: python ml/validation/physics_check.py && python ml/validation/safety_check.py
  deps: [ml/validation/physics_check.py, ml/validation/safety_check.py, ml/models, models/pinn/candidate,
         data/processed/sim_pinn, data/simulation/physics_constraints.py]
  metrics: [metrics/pinn_physics_metrics.json, metrics/pinn_safety_metrics.json]   # cache: false
```

- `models/pinn/candidate` no esta ignorado por git salvo `*.pt`: anadir `models/` a `.gitignore` en M3 (out de DVC).
- MLflow escribe en `mlruns/` y no participa en el hash (D4-14). Los params de `train` excluyen la URI.
- Trampas heredadas: `Invoke-Pipeline.ps1` siempre; DVC borra los outs antes de ejecutar; `WinError 3` con rutas largas
  (copias en `%TEMP%\rg-<8hex>`, `--no-run-cache`); md5 de ficheros con CRLF (lock solo en Windows).

## 9. Reutilizacion (no reescribir)

| Que | Donde | Uso |
|---|---|---|
| `evaluate_rules_detailed`, `ConstraintLimits`, `removed_heat_mw`, `quasi_steady_mask` | `data/simulation/physics_constraints.py` | Rule Engine, `physics_check`, mascara de masa |
| `WaterTable.cp`, `load_water_table` | `data/simulation/water_properties.py` | cp de la perdida de energia |
| `load_sensor_catalog`, `SensorCatalog.roles` | `data/simulation/sensor_catalog.py` | orden y roles del estado fisico |
| `wide_frame_from_long`, `labelled_mask`, `LONG_COLUMNS` | `data/simulation/dataset_builder.py` | `sim_dataset.py` |
| `FAULT_SEVERITY`, `ScenarioKind` | `data/simulation/scenario.py` | conjunto CRITICAL (D4-10) |
| patron loader, `main()` fino, Verify | `tep_params.py`, `adapt_tep.py`, `Verify-Phase3.ps1` | M1, M3, M8 |

## 10. Criterios de exito medibles

| # | Criterio | Umbral | Evidencia | Como decide `Verify-Phase4.ps1` |
|---|---|---|---|---|
| 1 | Satisfaccion fisica (D4-12) | > 99 % de instantes de test | `metrics/pinn_physics_metrics.json` | recalcula `satisfied / evaluated`; el `passed` del informe no decide |
| 2 | Recall CRITICAL (D4-10/11) | > 99,9 % por instante en test | `metrics/pinn_safety_metrics.json` | recalcula desde los conteos; publica la cota y el recall por episodio |
| 3 | Latencia p99 (D4-15) | < 50 ms en CPU | `metrics/pinn_latency.json` | exige N >= 10.000 y entorno `local-cpu`; sin fichero = NO MEDIDO |
| 4 | MLflow (D4-14) | todos los runs registrados | `mlruns/mlflow.db` + `metrics/pinn_grid.json` + `train` | cuenta runs del store por run_id del manifiesto; uno ausente = FALLADO |
| repro | `dvc repro train` de extremo a extremo | hashes identicos | `dvc status`, `dvc.lock`, `-FromScratch` | `prepare_sim`, `train`, `evaluate` en copia de `git ls-files` |
| fase2 / fase3 | sin regresion | `Verify-Phase2 -SkipCluster` = 2 (2 y 4 CUMPLIDOS); `Verify-Phase3` = 0 | sus informes | como `Verify-Phase3` con Fase 2 |

Todo lo no medido se marca NO MEDIDO; no se estima.

## 11. Riesgos

| Riesgo | Sev. | Mitigacion |
|---|---|---|
| Recall CRITICAL < 99,9 %: las reglas no ven la excursion (0/1.653) y el bloqueado bajo es casi invisible (H7) | ALTO | medir por tipo en M6 y volver al usuario; la excursion es un evento fisico coherente, el predictor puede no verla si su dinamica es consistente |
| 99,9 % no certificable con el tamano del test (C3) | ALTO | D4-11 lo hace explicito; mas datos CRITICAL es decision de Fase 3 |
| PINN no converge con la perdida fisica | MEDIO | curriculum (Plan_Fases), perdidas relativas adimensionales, lambdas en rejilla |
| Sobreajuste a la simulacion; KAERI nunca usado | MEDIO | limitacion declarada (como en F3); dropout 0,1 |
| `torch.save` no estable en bytes -> `dvc.lock` no reproducible | MEDIO | medir en M3 (H5); serializador propio si hace falta |
| Bytes de `prepare_sim` dependen de `pyarrow`/`pandas` (M7-4) | MEDIO | no actualizar el venv; decision del usuario pendiente |
| Fuga temporal o de episodio entre particiones | MEDIO | reparto por run (D4-7) y test que lo comprueba |
| Memoria del formato largo (1,24 GB) | BAJO | leer columnas necesarias y pivotar por run |
| Suspension de Windows en mediciones largas | MEDIO | contrastar con Kernel-Power 506/507 |

## 12. Verificacion de punta a punta

- Por hito: `ruff check .`, `mypy ml/ api/ data/`, `pytest tests/unit tests/safety --cov --cov-fail-under=70` (+ >= 95 %
  por modulo nuevo), `.\infra\scripts\Invoke-Pipeline.ps1` (stages tocados), `dvc status`,
  `Verify-Phase2.ps1 -SkipCluster` (= 2) y `Verify-Phase3.ps1` (= 0).
- Cierre: `Verify-Phase4.ps1 -FromScratch` (con todo commiteado) y los dos guardias.

## 13. Cosas a tener en cuenta por hito

| Hito | Trampas y puntos de atencion |
|---|---|
| M1 | Avisar antes de editar `params.yaml` (retira claves de `training:`); comprobar con grep que ningun test lee las claves retiradas. El stage nuevo entra en `dvc.lock`: generar en Windows con `Invoke-Pipeline.ps1 -Stage prepare_sim` y rehacer los guardias. Leer solo las columnas necesarias (H12). El orden de sensores sale del catalogo, no del parquet |
| M2 | La perdida en unidades de ingenieria (convencion 6). cp fuera de rejilla -> fila sin perdida, nunca extrapolar. Flujo por canal = total / `n_loops`. Q_gen del flujo, no de `P_th` (M2-8 de F3). Test: perdida ~0 sobre `true_value` estacionario |
| M3 | Avisar antes de retirar las claves de `training:` (D4-9, movido desde M1) y comprobar con grep que solo `train.py` las leia. MLflow solo con URI explicita en `mlruns/`; nunca crear `mlflow.db` en la raiz. Medir bytes de `model.pt` entre dos procesos. `weights_only=True` al cargar. No dejar el reloj en el checkpoint |
| M4 | `evaluate_rules_detailed` exige `DatetimeIndex` y un unico run por frame: evaluar por run. dT/dt no dispara a 180 s (no es un fallo del modelo) |
| M5 | La rejilla no se vuelve a ejecutar en CI; el ganador se fija a mano en `params.yaml` |
| M6 | Calibrar umbral y `tau` SOLO en val; test una vez. Reportar falsos positivos en normales. Override de reglas: una violacion es CRITICAL aunque el score sea bajo |
| M7 | SHAP fuera del camino de latencia; calentar antes de medir; fijar hilos; contrastar con Kernel-Power |
| M8 | Copiar helpers de `Verify-Phase3.ps1`, no refactorizarlo (30 tests lo ejecutan). `-FromScratch` copia `git ls-files`: commitear antes. En PowerShell `R` es alias de `Invoke-History` |

## 14. Cierre de cada hito

Puertas en verde con cifras medidas, resumen de hallazgos, desviaciones con evidencia, deuda abierta, seccion 15
actualizada, filas T6.x/T7.x de Progreso y mensaje de commit (sin linea Co-Authored-By; el usuario commitea).

## 15. Registro de progreso (se rellena al cerrar cada hito)

| Hito | Estado | Fecha | Cifras medidas | Commit |
|---|---|---|---|---|
| F4-M0 | Hecho (plan propuesto, pendiente de aprobacion) | 2026-11-10 | puertas: 2867 passed / 1 skipped / 99,55 % (817 s); V2 = 2, V3 = 0; preflight en la seccion 2 | - |
| F4-M1 | Hecho (stage `prepare_sim`) | 2026-11-10 | 16/9/9 runs; CRITICAL 1.474 / 1.446 / 1.813 instantes y 30.126 / 30.390 / 30.546 lecturas (91.062); pares entrenables 15.105 / 8.071 / 7.645; rejilla 50,0 / 41,7 / 42,4 %; 8.160 instantes con >1 episodio; salidas 9,57 / 5,43 / 5,43 MB; stage 7,2-7,7 s via DVC (6,4 s el script); mismos md5 en 6 ejecuciones; puertas: ruff limpio, mypy con los 2 errores de entorno, 2976 passed / 1 skipped / 99,57 % (812 s, sin 506/507), 100 % en los 3 modulos nuevos, `dvc status` limpio, V2 = 2, V3 = 0. Nota: `dvc repro --force prepare_sim` rehace tambien `simulate` (~4 min, lock identico) | - |
| F4-M2 | Hecho (red y perdidas fisicas) | 2026-11-24 | MLP 146.715 parametros (27 sensores + 4 de contexto); sobre los 32.161 instantes normales, residuo de energia \|Q_gen - Q_rem\|/Q_gen medido 0,66 / 2,51 / 4,13 % (p50/p99/max) y sobre `true_value` 0,0075 / 0,153 / 0,71 %; masa \|m_hl - m_cl\|/m_cl medida 0,67 / 2,54 / 4,28 % (= seccion 2.3); perdida media de energia 6,76e-5 (medido) / 7,3e-8 (verdadero), de masa en cuasi-estacionario 9,98e-5 / 1,0e-8; 0 filas normales fuera de la tabla; 99,89 % de los normales cuasi-estacionarios. Coste por lote de 256 (float32, 4 hilos, Adam, contenedor Linux x86_64, torch 2.15.0): 3,31 ms p50 solo datos frente a 5,31 ms con los dos terminos (+60 %, ~0,12 s por epoca de 15.105 pares); terminos fisicos sin backward 0,56 ms. Puertas (Linux, pandas 2.3.3, pyarrow 24.0.0): ruff limpio, mypy con los 2 errores de entorno, `pytest tests/unit tests/safety --cov` 2965 passed / 85 skipped / 99,58 % (416 s), 100 % en `ml/models`. `dvc.lock`, V2 y V3 no se ejecutaron (Windows) | - |
| F4-M3 | Hecho (loop, MLflow y stage `train`) | 2026-11-24 | Contenedor Linux x86_64, torch 2.15.0, mlflow 3.14.0, 4 hilos: 15.105 / 8.071 pares train/val (todos cuasi-estacionarios); 100 epocas sin parada temprana, mejor la 91, lr 1e-3 -> 1e-6 (suelo hacia la 87); loop 32-34 s (41,6 s con 1 hilo), stage ~40 s de pared; curva de val_data 0,3051 (epoca 0) -> 0,2972 (1) -> 0,2906 (20) -> 0,2894 (49) -> 0,28928 (91); val_data **0,28928** frente a persistencia 0,57390 y ruido 0,28459 en el z de D4-6 (0,504 y 1,017 veces; en la escala de 2.3: 0,0343 / 0,0679 / 0,0332); MSE frente a `true_value` de t+1 0,0047; val_energy 9,81e-8, val_mass 1,02e-7; peso de la fisica (lambda = 1) ~2,2e-6 del MSE de datos en train y 6,9e-7 en val; `model.pt` 591.089 bytes, sha256 `f87d3377...` identico (con la ficha y las metricas) entre 2 ejecuciones, 2 procesos, 2 directorios y 1/4 hilos; puertas: ruff limpio, mypy con los 2 errores de entorno, `pytest tests/unit tests/safety --cov` 3093 passed / 85 skipped / 99,61 % (431 s), 100 % en `ml/training` y `ml/models`; tests de `test_train.py` 42 en 12,5 s (el entrenamiento mas largo 1,1 s). `dvc.lock`, V2 y V3 no se ejecutaron (Windows) | - |
| F4-M4 | Hecho (`physics_check` y stage `evaluate`) | 2026-11-24 | Contenedor Linux x86_64, torch 2.15.0, modelo de M3 (`model.pt` sha256 `f87d3377...`), 4 hilos: test 13.500 instantes en 9 runs, 13.491 con prediccion (9 primeros de run no evaluables, 0 sin ninguna regla evaluable); **satisfaccion de la prediccion 13.491 / 13.491 = 100 % (criterio 1 CUMPLIDO)**, normales 7.837 / 7.837, 0 violaciones en las 7 reglas y en los 9 escenarios; dT/dt y masa evaluables en 13.482 (el primer instante predicho de cada run no tiene y(t-1)); la MEDICION de los mismos instantes 11.885 / 13.491 (88,1 %): power_flux 1.533, energia 550, ebullicion 521, masa 283 (de 13.367 cuasi-estacionarios), caudal 113, dT/dt 0; normales 7.837 / 7.837; en val, prediccion 13.491 / 13.491 y medicion 92,0 %; stage ~2,7 s de pared (prediccion y reglas 0,3-1,1 s); `metrics/pinn_physics_metrics.json` 12.483 bytes, sha256 `c27fa362...` identico en 5 ejecuciones y con 1 o 4 hilos; puertas: ruff limpio, mypy con los 2 errores de entorno, `pytest tests/unit tests/safety --cov` 3133 passed / 85 skipped / 99,62 % (385 s), 100 % en `ml/validation`, `ml/training` y `ml/models`; `test_physics_check.py` 28 tests en 6,3 s (entrenamiento diminuto incluido). `dvc.lock`, la metrica versionada, V2 y V3 no se ejecutaron (Windows) | - |
| F4-M5 | Hecho (rejilla de lambdas, `grid_search.py`) | 2026-11-26 | Contenedor Linux x86_64, torch 2.15.0, mlflow 3.14.0, 4 hilos: rejilla {0; 1e3; 1e4; 1e5}^2 (16 combinaciones) + 2 repeticiones de semilla (43, 44) en (0, 0) y en la provisional (1e3, 0) = **20 runs, 597 s de entrenamiento y 629 s de pared** (19-38 s por run, mediana ~31 s; 11 de 20 paran antes de 100 epocas); val_data 0,28903-0,29173 (0,28928 sin fisica); ruido entre semillas de val_data 1,44e-4 en (0, 0) y 8,6e-5 en (1e3, 0) -> tolerancia 1,44e-4; satisfaccion en val 100 % en los 20 runs (16 admisibles); 4 candidatas (e0_m1e4, e1e3_m0, e1e3_m1e4, e1e3_m1e5); **ganador lambda_energy = 1e3, lambda_mass = 1e5** (val_data 0,289127, val_energy 1,51e-9, val_mass 8,9e-12, peso de la fisica 8,3e-6), copiado a `params.yaml`; criterio 4: 20 runs con tag `grid` en el store = 20 entradas del manifiesto, todos FINISHED. Reentreno con el ganador: 100 epocas (mejor 91), 31,6 s el loop, val identico al run de la rejilla; `physics_check` en test 13.491 / 13.491 (100 %, criterio 1 CUMPLIDO), normales 7.837 / 7.837, medicion 88,1 % (sin cambio); `model.pt` sha256 `dcbb3a3c...`, JSON de fisica 12.483 bytes (sha `81894408...`). Tests de la rejilla 22 (11,7 s el modulo: dos rejillas 2x2 y un store sqlite), 100 % de cobertura en `grid_search.py`, `train.py` y `pinn_params.py`; puertas: ruff limpio, mypy con los 2 errores conocidos, 3177 passed / 85 skipped / 99,63 % (457 s) | - |
| F4-M6 | Hecho (Rule Engine, fusion y `safety_check` en el stage `evaluate`) | 2026-11-30 | Contenedor Linux x86_64, torch 2.15.0, modelo de M5 (`model.pt` sha256 `dcbb3a3c...`), 4 hilos. Decisiones del usuario: residuo por sensor / desviacion del residuo normal de val, agregado con el maximo; tau = p99,9 de los normales de val (**11,36**); umbral: el mas alto con recall en val >= 99,9 % si sus falsos positivos en normales de val <= 5 %, si no el mas bajo dentro del tope; reglas votadas deciden (por canal se mide); todo por instante, primer instante de cada run solo reglas; **regla 8 de senal congelada** anadida tras medir (M6-1, M6-2). Calibracion **no factible** (M6-3): umbral **0,1357**, val 1.441 / 1.446 (99,65 %) con 4,99 % de falsos positivos. **Test: recall CRITICAL 1.810 / 1.813 = 99,83 % (criterio 2 FALLADO)**, cota Clopper-Pearson al 95 % 99,57 %, episodios 8 / 8 (retardo max 1 instante), falsos positivos en normales 431 / 7.846 (5,5 %); bloqueado 711 / 711, excursion 550 / 551, vacio 549 / 551; sin la regla 8 serian 1.313 / 1.813. Votadas = por canal en la fusion. `safety_check` ~7,5 s de pared (4,3 s de calculo); JSON 14.877 bytes, sha256 `9da3dc52...` identico en 4 ejecuciones y con 1 o 4 hilos; JSON de fisica sin cambio. Tests: `test_rules.py` 18 (4,5 s), `test_fusion.py` 30 (0,05 s), `test_safety_check.py` 32 (16,1 s, entrenamiento diminuto y 6 ejecuciones del stage), 100 % en `rules.py`, `fusion.py` y `safety_check.py`; puertas: ruff limpio, mypy con los 2 errores conocidos, 3285 passed / 85 skipped / 99,64 % (513 s). `dvc.lock`, la metrica versionada, V2 y V3 no se ejecutaron (Windows) | - |
| F4-M7 | Hecho (SHAP y benchmark de latencia, fuera de DVC) | 2026-11-30 | Contenedor Linux x86_64 (4 nucleos), torch 2.15.0, shap 0.52.0, modelo de M5 (`model.pt` sha256 `dcbb3a3c...`). Decisiones del usuario: criterio 2 FALLADO aceptado como limite medido (M6-4); SHAP explica la prediccion del sensor con mayor residuo normalizado frente a las 31 entradas (x(t-1) + contexto), fondo de 100 normales de train y 50 CRITICAL de test elegidos con `Generator(pinn.seed)`, barrido `nsamples` 50/100/200/500 frente a una referencia de 2.000; camino de latencia = fusion completa (normalizar + forward + residuo normalizado + score + 8 reglas votadas con `evaluate_engine` sobre (t-1, t) + override), N = 10.000 instantes de test tras 500 de calentamiento, 3 repeticiones con 1 y 4 hilos; claves `pinn.explain_*` y `pinn.latency_*` (vistas `PinnExplainParams` y `PinnLatencyParams`, sin stage). **Latencia (informativa, entorno `container`): p99 con 4 hilos 21,4 / 23,6 / 23,4 ms (decide el peor, 23,6 ms < 50)**, p50 11,5-11,7 ms; con 1 hilo p99 18,7-19,1 ms, p50 11,0 ms; las reglas son el 84-86 % del tiempo medio (p50 9,5 ms), el forward el 2-4 % (0,19 ms con 1 hilo, 0,37 ms con 4); el camino de un instante reproduce la fusion por lotes en los 10.000 instantes (0 alertas distintas de 3.886, score a 5,3e-7); 767 s de pared. **SHAP por instante explicado** (una salida, 4 hilos): p50 2,9 / 5,5 / 10,5 / 24-26 ms para 50 / 100 / 200 / 500 muestras (referencia 2.000: 98 ms), igual con 1 hilo; mismo top-3 que la referencia en 66 / 84 / 94 / 88 % de los instantes y la referencia frente a si misma con otra semilla en 90 %; atribuciones identicas entre ejecuciones y con 1 o 4 hilos. `physics_check` y `safety_check` sin cambio (`9da3dc52...`). Tests: `test_explain.py` 23 (9,3 s con cobertura), `test_latency_benchmark.py` 23 (8,8 s), 100 % en `explain.py` y `latency_benchmark.py`; puertas: ruff limpio, mypy con los 2 errores conocidos, 3375 passed / 85 skipped / 99,66 % (478 s), 100 % en `pinn_params.py` y `physics_check.py`. `metrics/pinn_latency.json` (con `local-cpu`) y `metrics/pinn_explain.json` se generan en Windows | - |
| F4-M8 | Hecho (verificador y referencia; veredicto pendiente de Windows) | 2026-12-03 | `infra/scripts/Verify-Phase4.ps1` (cinco criterios que bloquean y cuatro entregables de aviso, cuarto estado FALLADO ACEPTADO, salidas 0/1/2/3), `tests/unit/test_verify_phase4_script.py` (44 tests: 22 sin PowerShell en 8,7 s, 22 con `pwsh` que en el contenedor se SALTAN) y `Docs/ReactorGuard_Fase4_PINN.md`. Comprobado en el contenedor: los campos que el script lee estan en los JSON reales de `physics_check`, `safety_check`, `explain` y `latency_benchmark` (N = 200, `container`) regenerados aqui con el modelo `dcbb3a3c...` (13.491 / 13.491; 1.810 / 1.813) y borrados despues; el lector del store lee un store creado por MLflow 3.14 sin modificarlo (mismo sha256) y el del contenedor (20 runs de la rejilla y 3 de train). **Veredicto esperado en Windows**: 1 CUMPLIDO, 2 FALLADO ACEPTADO, 3, 4 y repro segun las metricas, el manifiesto y `dvc.lock` pendientes; hoy en `main` darian 1 y 2 NO MEDIDO (sin metricas versionadas) y repro FALLADO (`train` y `evaluate` fuera de `dvc.lock`). Puertas: ruff limpio, mypy con los 2 errores conocidos, 3393 passed / 111 skipped / 99,66 % (675 s), cobertura de `ml/` sin cambios (no se toco codigo de `ml/`). Sin medir: la duracion de `Verify-Phase4.ps1` con y sin `-FromScratch` (Windows) | - |

**Hallazgos de F4-M2**

| # | Hallazgo |
|---|---|
| M2-1 | Con lambda = 1 los terminos fisicos sobre la medicion (energia 6,8e-5, masa 1,0e-4) son 300-1000 veces menores que el MSE de datos en z (persistencia 0,0833, ruido 0,0331, seccion 2.3): la rejilla de M5 propuesta ({0; 0,1; 1; 10}^2) apenas moveria la red. Propuesta para M5 (decision del usuario): ampliar a {0; 10; 100; 1000} o normalizar cada termino por su suelo medido |
| M2-2 | El objetivo de D4-6 es `value` medido de t+1: una prediccion perfecta tiene perdida de energia 6,8e-5, no 0. El suelo con el estado verdadero es 7e-8 (forma estacionaria) |
| M2-3 | La mascara de masa necesita T_avg medida en dos instantes. Con solo la entrada x(t) hace falta x(t-1) (pierde el primer instante de cada run); con el par (x(t), y(t+1)) medido coincide con la mascara que la regla aplica en t+1. `quasi_steady_mask` admite ambos; se fija en M3 |
| M2-4 | `torch.median` devuelve el inferior de los dos centrales; con 2 canales por rol no coincide con la mediana de pandas de las reglas. `channel_median` usa la definicion de numpy (test que la compara con la mediana por rol sobre un frame con ruido) |
| M2-5 | Entorno: en el contenedor Linux `simulate` reproduce `sim_pinn_metrics.json` byte a byte, pero `metrics/simulation_metrics.json` cambia en 9 lineas (p. ej. `void_formation`: `boiling` 713 -> 712; `max_instant_residual` 3,0e-16 -> 6,1e-16): diferencias de coma flotante entre plataformas en el run de vacio. No se commitea; el lock y las metricas siguen siendo los de Windows |
| M2-6 | Entorno: torch desde PyPI (2.15.0+cu132, sin GPU) funciona en el contenedor; el indice de ruedas de PyTorch sigue bloqueado. La suite `tests` entera da 23 fallos dependientes del orden en `test_validation_consumer`/`test_stream_metrics`/`test_tep_streamer`/`test_validation_service`, identicos en `ce655e1` (antes de integrar) y que pasan aislados; con `tests/unit tests/safety` (la puerta del plan) no aparecen |

**Hallazgos de F4-M3**

| # | Hallazgo |
|---|---|
| M3-1 | Las lineas base de la seccion 2.3 (persistencia 0,0833, ruido 0,0331) se normalizaron con la desviacion de TODOS los instantes, fallos incluidos: el ruido 0,0331 se reproduce exacto asi (persistencia 0,0679 sobre los pares entrenables). Con el z-score de D4-6 (train sin etiqueta, la desviacion es menor) las mismas cifras en val son **0,5739 y 0,2846**; el stage escribe estas en `metrics/pinn_train_metrics.json` y la comparacion se hace en la misma escala. En la escala del preflight el modelo da 0,0343 (persistencia 0,0679, ruido 0,0332) |
| M3-2 | **Peso de la fisica con lambda = 1: ~2e-6 del MSE de datos** en train y 6,9e-7 en val (energia 9,8e-8, masa 1,0e-7 frente a val_data 0,289), no 1e-3 como estimaba M2-1: la red predice casi el estado verdadero (MSE frente a `true_value` de t+1: 0,0047), cuya energia (suelo 7,3e-8) y masa (1e-8) estan muy por debajo de las de la medicion (6,8e-5 y 1,0e-4). Para que la fisica pese un 1 % de los datos haria falta lambda ~1e4; con la rejilla propuesta ({0; 0,1; 1; 10}^2) o con {0; 10; 100; 1000} la red apenas cambiaria. La rejilla de M5 no se toca sin el usuario |
| M3-3 | Sin parada temprana en 100 epocas: la mejor es la 91 y `ReduceLROnPlateau` llega al suelo de 1e-6 hacia la 87; las mejoras de val de ~1e-5 relativo siguen reiniciando la paciencia. El tope `max_epochs` es el que manda; una `min_delta` cambiaria eso (no se anade sin consultar) |
| M3-4 | Por sensor, el MSE de val frente a su ruido es ~1 en caudales y temperaturas, pero **4,1 en los tres `NI-FLUX`**, 3,2 en `PWR-TH-01` y 1,6 en `TC-CL-1`: el flujo responde a cambios de carga que no se ven en t. El residuo normal del flujo sera alto: relevante para normalizar el residuo por sensor en M6 |
| M3-5 | `torch.save` es estable en bytes: las entradas del zip llevan fecha fija (1980), `.data/serialization_id` depende del contenido y el prefijo interno sale del nombre del fichero (`model/`). `model.pt` (591.089 bytes), `model_card.json` y las metricas son identicos entre dos ejecuciones, dos procesos, dos directorios y con 1 o 4 hilos (con 1 hilo el loop tarda 41,6 s frente a 32-34 s). Falta medir Windows frente a Linux (torch 2.13 frente a 2.15) |
| M3-6 | Con el par (x(t), y(t+1)) todos los pares entrenables son cuasi-estacionarios (15.105 / 15.105 en train, 8.071 / 8.071 en val): la mascara de masa no excluye ninguno en estos datos (M2 midio 99,89 % sobre los instantes normales) |
| M3-7 | Entorno: el contenedor no trae `mlflow`; `pip install mlflow==3.14.0` exige antes `pip install --ignore-installed blinker` (el `blinker` de Debian no se puede desinstalar). Crear el esquema sqlite cuesta ~3 s por store: los tests de MLflow comparten uno por modulo |
| M3-8 | `metrics/pinn_train_metrics.json` y `dvc.lock` del stage `train` se generan en Windows (`Invoke-Pipeline.ps1 -Stage train`): las cifras de esta seccion son del contenedor Linux y no se commitean. Hasta entonces `TestDvcCriterion::test_stage_names_and_hashes_agree_with_the_real_files` (`dvc.lock` debe registrar todas las etapas de `dvc.yaml`) falla en Windows y en el CI, que trae `pwsh`; en el contenedor sin `pwsh` se salta |

**Hallazgos de F4-M4**

| # | Hallazgo |
|---|---|
| M4-1 | **El criterio 1 se cumple con holgura y discrimina poco**: la prediccion a un paso satisface las 7 reglas en el 100 % de test (y de val), tambien en los 1.606 instantes de test cuya MEDICION viola alguna (sus margenes minimos alli son los de los normales: energia 0,045 de 0,05, ebullicion 23,8 K, power_flux 3,59 puntos). La red predice siempre un estado de operacion normal: en el vacio, el estado VERDADERO ebulle (margen -12,9 K) y la prediccion no. Consecuencia para M6: la deteccion tiene que salir del residuo medicion - prediccion (y de las reglas sobre la medicion), no de las reglas sobre la prediccion; y para M5, la restriccion de seleccion "satisfaccion en val >= 99 %" no discrimina entre combinaciones con lambda = 1 |
| M4-2 | M3-4 sobre test normal: el error de la prediccion frente a `true_value` es 0,75 puntos en `NI-FLUX` y 0,71 en `PWR-TH` (2,5 y 2,4 veces su ruido de 0,30), 0,12 C en T_out (ruido 0,15) y 1,6 kg/s en caudal (ruido 44,8). Aun asi las reglas de potencia y flujo no saltan: P_th y flujo se predicen coherentes, \|P_th - k flux\| p50 / p99 / max 0,018 / 0,37 / 0,81 puntos (umbral 4,5; medido 0,26 / 1,07 / 1,79) y residuo de energia 0,02 / 0,12 / 0,30 % (umbral 5 %; medido 0,58 / 2,26 / 3,5 %). La prediccion es mas fisica que la medicion porque quita el ruido |
| M4-3 | Las reglas con derivada temporal usan y(t) - y(t-1) sobre la prediccion: no son evaluables en el primer instante predicho de cada run (13.482 de 13.491). dT/dt no se dispara (margen minimo 9,98 de 10 C/s, D4-12). La mascara cuasi-estacionaria deja evaluables 13.482 instantes en la prediccion frente a 13.367 en la medicion: la prediccion suaviza los transitorios |
| M4-4 | La salida (`metrics/pinn_physics_metrics.json`) depende de `model.pt`: el de Linux (torch 2.15) puede no ser el de Windows (torch 2.13, M3-5 pendiente). Las cifras de esta seccion son del contenedor; la metrica versionada y el `dvc.lock` de `evaluate` se generan en Windows con `Invoke-Pipeline.ps1 -Stage evaluate`. Hasta entonces `TestDvcCriterion::test_stage_names_and_hashes_agree_with_the_real_files` sigue fallando en Windows y en el CI (ahora faltan `train` y `evaluate`) |

**Hallazgos de F4-M5**

| # | Hallazgo |
|---|---|
| M5-1 | **La rejilla apenas mueve el ajuste a los datos**: en 16 combinaciones val_data va de 0,28903 a 0,29173 (sin fisica 0,28928) y solo lambda_energy = 1e5 lo empeora claramente (+0,15 a +0,85 %); con lambda_energy <= 1e4 todas las diferencias (<= 3,5e-4) son del orden del ruido entre semillas (desviacion 1,44e-4 en (0, 0) con 3 semillas; 8,6e-5 en (1e3, 0)). La eleccion la decide el desempate, no val_data |
| M5-2 | **La fisica si cambia lo que la red predice**: con lambda_energy >= 1e3 el termino de energia en val baja de 1,3e-7 a 1,6e-10 - 1,8e-8 (hasta 830 veces) y con lambda_mass = 1e5 el de masa de 1,0e-7 a 8,9e-12 - 5,1e-11 (hasta 11.000 veces), por debajo del suelo del estado verdadero (7,3e-8 y 1e-8, M3-2): la red predice estados mas balanceados que la propia simulacion sin pagarlo en val_data. Aun asi la fisica pesa como mucho 5,7e-3 de la perdida total (e1e5_m1e4) y 8,3e-6 en el ganador: el termino se hace casi cero en vez de competir con los datos |
| M5-3 | La restriccion de satisfaccion en val (>= 99 %) no excluye nada: 100 % en los 20 runs (M4-1). Con el ganador el criterio 1 sigue en 100 % en test y la medicion en 88,1 %: el lambda no cambia lo que M6 tendra que detectar (la prediccion sigue sin reproducir estados de fallo) |
| M5-4 | Con lambdas grandes la parada temprana si actua (M3-3 sin `min_delta`): 7 de 16 combinaciones y 4 de 4 repeticiones paran entre las epocas 60 y 97 (con lambda = 1 ninguna); el ganador, como el stage train, corre las 100 (mejor 91). Tiempo por run 19-38 s; el run de 57,6 s se solapo con los tests |
| M5-5 | El stage train reentrenado con el ganador reproduce las cifras de su run de la rejilla (val_data 0,289127081633, val_energy 1,51495e-9): rejilla y stage comparten `train_model` y los datos, y la semilla del run de rejilla es `pinn.seed`. Al extraer `train_model` de `run_training` el resto de `train.py` no cambia (los tests de bytes de `model.pt` siguen en verde) |
| M5-6 | El manifiesto `metrics/pinn_grid.json` de esta seccion es del contenedor y **no se commitea**: sus run_id solo existen en el store del contenedor (`mlruns/` esta ignorado) y el criterio 4 cuenta runs del store LOCAL por run_id del manifiesto. Hay que ejecutar la rejilla en Windows (`python ml/training/grid_search.py`, ~10-11 min con 4 hilos) y commitear ese manifiesto; con torch 2.13 las cifras pueden diferir (M4-4): si el ganador de Windows no es (1e3, 1e5), se corrige `params.yaml` a mano. Ademas `params.yaml` (lambdas), `train.py` y `pinn_params.py` cambian: `train` y `evaluate` quedan desactualizados en `dvc.lock` hasta `Invoke-Pipeline.ps1 -Stage evaluate` |

**Hallazgos de F4-M6**

| # | Hallazgo |
|---|---|
| M6-1 | **Con el diseno acordado al abrir el hito (residuo + 7 reglas) el recall CRITICAL de test era el 60,2 %** (val 91,6 %), con umbral 0,5 (residuo >= tau): el **bloqueado de test 0 / 711**. Se bloquean `ROD-POS-01` (bajo), `ROD-POS-02` (alto) y `PT-SG-1`; ninguna regla los lee y la PINN predice desde x(t-1), que ya esta congelado, asi que el residuo queda en el nivel normal (p50 2,4 frente a tau 11,36). Bajar el umbral no lo arregla (con 56 % de falsos positivos el recall de test es 87,8 %). En val se bloquean `PT-SG-1`, `NI-FLUX-01`, `TC-HL-2` y `TC-CORE-03`, y las reglas votadas ven 228 / 344 |
| M6-2 | **Un sensor bloqueado repite EXACTAMENTE su valor**: valor(t) == valor(t-1) en el 100 % de los instantes bloqueados (344 / 344 en val, 711 / 711 en test) y en **0** de los normales de val y test en los 27 sensores. El usuario decidio anadirlo como regla 8 (`frozen_signal`, con override). Es un rasgo de la simulacion: un sensor real cuantizado puede repetir valor sin estar bloqueado. La regla detecta sola 104 CRITICAL de val y 497 de test que nada mas ve; sin ella la fusion final daria 1.337 / 1.446 en val y 1.313 / 1.813 en test |
| M6-3 | **La calibracion pedida no tiene solucion**: con la regla 8, recall CRITICAL >= 99,9 % en val (como mucho 1 fallo de 1.446) no se alcanza ni con umbral 0,088 (99,86 % con 56 % de falsos positivos). Se toma el umbral mas bajo con falsos positivos <= 5 % en val: **0,1357** (residuo >= 3,08 = 0,27 tau; val 1.441 / 1.446 = 99,65 %, 4,99 % de falsos positivos) y el JSON lo marca `feasible: false` |
| M6-4 | **Criterio 2 FALLADO en el contenedor: recall CRITICAL por instante en test 1.810 / 1.813 = 99,83 %** (> 99,9 % exigido); cota inferior de Clopper-Pearson al 95 % 99,57 %; episodios 8 / 8 con retardo maximo 1 instante (mediana 0). Por tipo: bloqueado 711 / 711 (alto 687, bajo 24), excursion 550 / 551, vacio 549 / 551. Los 3 fallos de test (y los 5 de val) son el **primer o el ultimo instante** de un episodio de excursion o vacio: la etiqueta ya esta (o sigue) puesta pero la desviacion fisica es aun minima. Con 1.813 instantes, el 99,9 % admite 1 fallo |
| M6-5 | **Falsos positivos en normales de test 431 / 7.846 (5,5 %), todos del residuo**: las reglas votadas y la congelada dan 0 en los normales de val y test. Con umbral 0,5 serian 0,05 %. Persistencia (informativa, no decide): exigir 2 instantes seguidos baja los falsos positivos a 1,7 % con recall 99,56 %; 3 instantes, 0,5 % con 99,23 % |
| M6-6 | **Votadas frente a por canal (M5-6 de Fase 3)**: solo con reglas, por canal ve 809 / 1.446 CRITICAL de val frente a 780 votadas (en test 1.248 los dos) a cambio de 2 falsos positivos en val y 3 en test; en la fusion los 29 extra ya los cubre el residuo y el recall es identico (1.441 y 1.810). Deciden las **votadas** (defecto de D4-13); por canal se publica en `rule_modes` |
| M6-7 | Contribucion en test (votadas): de 1.813 CRITICAL, 562 solo los ve el residuo, 497 solo las reglas (todos por la regla congelada), 751 ambos y 3 ninguno. Reglas que saltan en CRITICAL de test: congelada 711, ebullicion 521, power_flux 517, energia 516, masa 263, caudal 104; dT/dt y orden 0. La excursion la ve solo el residuo (0 reglas, H7) |
| M6-8 | Fallos no CRITICAL (informativos, misma alerta): sesgo 1.020 / 1.109, reduccion de caudal 517 / 520, pico 210 / 219, intermitente 678 / 891, deriva 300 / 1.102 (la baja, 34 / 822, es invisible como en Fase 3) |
| M6-9 | Coste: `safety_check` ~7,5 s de pared (4,1-4,3 s de prediccion, reglas y resumen; ~3 s de importaciones y lectura); el 90 % del tiempo son las 14 evaluaciones del modo por canal (1 votada + 13 canales redundantes por particion). `metrics/pinn_safety_metrics.json` 14.877 bytes, sha256 `9da3dc52...` identico en 4 ejecuciones y con 1 o 4 hilos; `pinn_physics_metrics.json` no cambia (`81894408...`) |
| M6-10 | Entorno: el patron `models/` de `.gitignore` tambien ignora `ml/models/`; los modulos nuevos (`rules.py`, `fusion.py`) se anaden con `git add -f`, como los de F4-M2. Las cifras son del contenedor (torch 2.15, M4-4); `metrics/pinn_safety_metrics.json` y `dvc.lock` del stage `evaluate` se generan en Windows |


**Hallazgos de F4-M7**

| # | Hallazgo |
|---|---|
| M7-1 | **Criterio 3 en el contenedor (informativo): p99 23,6 ms con 4 hilos**, el peor de 3 repeticiones de N = 10.000 (21,4 / 23,6 / 23,4 ms; p50 11,5-11,7 ms, p95 17,0-19,4 ms): margen x2 frente a 50 ms. Solo cierra el criterio una medicion `local-cpu` en Windows (`python ml/validation/latency_benchmark.py`, ~13 min con 1 y 4 hilos); su CPU (i5-1135G7) y torch 2.13 pueden dar otras cifras |
| M7-2 | **Las reglas dominan el camino**: `evaluate_engine` sobre dos filas (pandas: pivote por run, `DatetimeIndex`, tabla del agua) cuesta p50 9,5 ms y p99 16,4-19,4 ms, el 84-86 % del tiempo medio; normalizar (contexto con `context_features`) 0,93 ms, residuo y score 0,39 ms, forward 0,19 ms (1 hilo). Si Fase 6 necesita margen (API, BNN), el sitio es una evaluacion de las reglas sin pandas para un instante; D4-13 prohibe reimplementarlas en `ml/`, asi que seria un cambio en `data/simulation/physics_constraints.py` (decision del usuario) |
| M7-3 | **Con 4 hilos el camino es mas lento que con 1**: el forward de una fila pasa de p99 0,32 ms a 2,0-3,0 ms por el reparto intra-op, y el p99 total de 18,7-19,1 ms a 21,4-23,6 ms. Para servir instante a instante conviene 1 hilo por proceso (decision de Fase 6); el criterio se mide con 4 por D4-15 |
| M7-4 | **El camino de un instante es el de safety_check**: con una ventana de su run (t-2, t-1, t; dos filas si t-1 es el primero) la alerta coincide en los 10.000 instantes medidos (3.886 en alerta, 0 discrepancias) y el score difiere como mucho 5,3e-7 (forward float32 de una fila frente al lote). Hace falta t-2 porque el contexto `dP_th/dt` de x(t-1) lo usa; las reglas solo miran t-1. Un test lo comprueba en todos los instantes de test de `pinn_safety_partitions` |
| M7-5 | Dispersion: el p99 varia 0,35 ms entre repeticiones con 1 hilo y 2,2 ms con 4; los maximos son aislados (36-140 ms, recolector o planificador) y no mueven el p99. Carga media del contenedor antes / despues 1,14 / 1,34 (el propio benchmark; en Windows no hay `getloadavg` y el JSON lleva `null`). No se lanzo nada en paralelo (M5-4) |
| M7-6 | **Coste de SHAP por instante explicado** (una sola salida, fondo de 100, 4 hilos): p50 2,9 / 5,5 / 10,5 / 24-26 ms, p95 3,4-5,0 / 6,4-10,5 / 12,6-21,4 / 32,8-38,4 ms y maximo <= 43 ms para 50 / 100 / 200 / 500 muestras; lineal, ~0,05 ms por muestra; igual con 1 hilo. La referencia de 2.000 cuesta p50 98-106 ms. El 787 ms del preflight explicaba las 27 salidas: con una red aleatoria de la misma forma, 27 salidas cuestan ~15 veces mas que una (258 frente a 17 ms con 200 muestras). Aun con 200 muestras SHAP (~10 ms) no cabe junto al camino (p99 23,6 ms) con holgura: sigue fuera, bajo demanda (D4-15) |
| M7-7 | **Estabilidad del top-3** (50 CRITICAL de test frente a la referencia de 2.000): mismo conjunto 66 / 84 / 94 / 88 %, mismo orden 58 / 76 / 86 / 86 %, mismo primero 90 / 94 / 94 / 98 % para 50 / 100 / 200 / 500. **La propia referencia repetida con otra semilla coincide en el 90 % (orden 88 %)**: por encima de ~200 muestras el acuerdo satura en el ruido de la referencia (casi empates entre entradas de flujo). Error relativo de completitud de la referencia (suma de SHAP frente a f(x) - E[f(fondo)]): mediana 4,0 %, maximo 73 %. Propuesta para `/explain` (Fase 6): `nsamples` = 200 |
| M7-8 | **Que dice la explicacion (opcion a)**: el sensor objetivo es `ROD-POS-01` en 15 de 50, `ROD-POS-02` 7, `TC-HL-1` y `TC-HL-2` 7 cada uno (20 bloqueados, 17 vacios, 13 excursiones); en el top-3 de la referencia dominan `NI-FLUX-03` (32), `NI-FLUX-01` (26), `NI-FLUX-02` (16), `PT-PRZ-01` (15) y `power_level` (14), y la entrada del propio sensor objetivo aparece solo en el 20 %. SHAP explica de que depende la PREDICCION (flujo y potencia), no por que la medicion se aparta: en un bloqueado la causa es la medicion y la explicacion no la senala. Limitacion a declarar en la referencia de la fase (M8) |
| M7-9 | Aleatoriedad: `GradientExplainer` usa el estado global de numpy; con `rseed` por llamada sacado de `Generator(pinn.seed)` las atribuciones son identicas entre ejecuciones y con 1 o 4 hilos (shap fija internamente `np.random.seed(rseed)`; el modulo no lo llama, convencion 4). Los costes no son deterministas: `metrics/pinn_explain.json` y `metrics/pinn_latency.json` quedan fuera de DVC y se generan en Windows; los del contenedor no se commitean |
| M7-10 | Entorno: el contenedor no trae shap (`pip install shap==0.52.0`); importarlo emite 3 `PendingDeprecationWarning` de colormaps de matplotlib (`shap/plots/colors`), inocuos. `physics_check.predict_next` se partio en `model_inputs` y `denormalize` (los usan SHAP y el camino de latencia); `pinn_safety_metrics.json` sigue en `9da3dc52...` y `pinn_physics_metrics.json` en `81894408...`. La primera llamada de shap en un proceso nuevo costo 620 ms en una prueba aislada; dentro de `explain.py` la llamada de calentamiento descartada cuesta 5,6-8,8 ms |

**Hallazgos de F4-M8**

| # | Hallazgo |
|---|---|
| M8-1 | **Los 22 tests de PowerShell no se han ejecutado nunca**: no hay `pwsh` en el contenedor y no se pudo instalar (permiso denegado). Se saltan aqui y se ejecutan en Windows y en el CI, que trae `pwsh`: su primera ejecucion alli es la verificacion real de las capas 2-4 del script. Lo que si se probo aqui: el contrato con los modulos y `params.yaml`, los campos de los JSON reales y el lector del store (el mismo programa Python que embebe el script) |
| M8-2 | `pinn_train_metrics.json` no lleva run_id (salida de DVC sin reloj, M3): el run del train se identifica por su tag `model_sha256` contra `inputs.model.pt` de `pinn_physics_metrics.json`, que es la evidencia versionada del modelo evaluado. El store del contenedor tiene 3 runs `train` (uno del modelo de M3, `f87d3377...`, y dos de `dcbb3a3c...`): el criterio exige al menos uno del modelo evaluado y no penaliza los demas |
| M8-3 | **FALLADO ACEPTADO** depende de la medicion: se acepta solo con 1.813 CRITICAL de test y como mucho 3 sin detectar. Con torch 2.13 (M4-4) Windows puede dar otros conteos: si da 4 o mas fallos el criterio vuelve a FALLADO (salida 1) y es decision del usuario; con 1 o ninguno, CUMPLIDO |
| M8-4 | Con lo versionado hoy en `main` el veredicto seria: 1 y 2 NO MEDIDO (no hay `pinn_physics_metrics.json` ni `pinn_safety_metrics.json`), 3 NO MEDIDO, 4 NO MEDIDO (sin manifiesto) y repro **FALLADO** (`dvc.lock` no registra `train` ni `evaluate`): salida 1 hasta el commit de Windows |
| M8-5 | `-FromScratch` rehace `simulate` ademas de las tres etapas (la copia no tiene `data/raw/simulation`): cuesta lo de Fase 3 (~11 min con 8 procesos en el portatil) mas `prepare_sim`, `train` (~45 s) y `evaluate` (~10 s). Compara solo las salidas de `prepare_sim`, `train` y `evaluate`; `simulate` lo cubre `Verify-Phase3.ps1 -FromScratch` |
| M8-6 | Coste de SHAP medido de nuevo al regenerar `pinn_explain.json` para comprobar su forma: p50 20,6 ms con 200 muestras y 35,8 ms con 500 (F4-M7: 10,5 y 24-26 ms). No se investigo; el contenedor no estaba cargado con tests en ese momento. Es informativo (fuera de DVC y de los criterios) |
| M8-7 | Puerta completa 675 s frente a 478 s en F4-M7 con 18 tests mas que no ejecutan PowerShell: variabilidad del contenedor, no investigada |
| M8-8 | El criterio de Fase 5 de Plan_Fases "anomaly_score > 0,8 en > 99,9 % de los CRITICAL" choca con lo medido en F4-M6 (recall de la fusion 99,83 % con override de reglas): conviene redefinirlo al abrir la Fase 5 (seccion 8 de la referencia) |
