# Fase 5 (Uncertainty: BNN, conformal y fusion completa) - plan por hitos con guia de ejecucion

Estado: **APROBADO** (2026-12-04: D5-1 a D5-14 tal como se proponen salvo D5-4, D5-5 y D5-6, que el usuario endurecio:
cobertura en cada sensor, ECE sin recalibrar y Pearson solo en normales; seccion 5). Las sondas del
preflight se ejecutaron fuera del repo (scratchpad del contenedor), leyendo `data/processed/sim_pinn` y
`models/pinn/candidate` sin modificarlos. Etiquetas: **[M]** medida durante la planificacion, **[L]** leida del codigo
o de un documento, **[W]** documentacion externa no medida, **[C]** calculada a partir de cifras [M]. Prosa sin
tildes, como el resto del repositorio. Las cifras [M] son del contenedor Linux (Python 3.13.18, torch 2.15.0, 4
nucleos); las que se versionan se generan en Windows (M4-4 de la Fase 4).

## 0. Contexto

La Fase 5 anade cuantificacion de incertidumbre al detector de la Fase 4: un BNN con distribucion predictiva por
sensor, intervalos conformales con cobertura garantizada, metricas de calibracion y la fusion completa
`0,35 residuo + 0,35 incertidumbre + 0,30 reglas` con el override de reglas. Criterios de Plan_Fases: cobertura
conformal >= 95 % en test, ECE < 0,05, Pearson(anchura del intervalo, error real) > 0,6 y "anomaly_score > 0,8 en >
99,9 % de los CRITICAL". La Fase 4 tiene el codigo completo (F4-M1 a F4-M8, `5df9044`) y su veredicto esta
**pendiente de Windows** (seccion 8 de `ReactorGuard_Fase4_PINN.md`): mientras tanto `Verify-Phase4.ps1` sale con 1
porque `dvc.lock` no registra `train` ni `evaluate`. El modelo de referencia del contenedor es `dcbb3a3c...`.

## 1. Linea base [M] - `main` en `5df9044`, arbol limpio, contenedor Linux

| Puerta | Resultado |
|---|---|
| `git status` / `git log` | limpio; HEAD = `main` = `5df9044` (F4-M8) |
| `ruff check .` | All checks passed (`ruff 0.17.3`) |
| `python -m mypy ml/ api/ data/` | solo los 2 errores `no-untyped-call` conocidos de `data/storage/parquet_codec.py` (96 ficheros) |
| `pytest tests/unit tests/safety --cov --cov-fail-under=70` | **3393 passed, 111 skipped**, TOTAL **99,66 %** (9.998 sentencias, 34 sin cubrir); pytest 596 s; **633 s** la puerta entera (ruff + mypy + pytest) frente a la referencia de 675 s |
| `dvc status` | todo desactualizado en el contenedor (seccion 2.5); esperado |

## 2. Preflight [M] salvo indicacion

### 2.1 Entorno y andamiaje

| Pregunta | Resultado |
|---|---|
| Versiones | Python 3.13.18, `torch 2.15.0` (4 hilos), `mlflow 3.14.0`, `shap 0.52.0`, `scikit-learn 1.9.1`, `numpy 2.3.5`, `pandas 2.3.3`, `pyarrow 24.0.0`, `dvc 3.67.1`, `scipy`; 4 nucleos |
| `mapie` | **no instalado en el contenedor**; `pyproject.toml` declara `mapie>=0.8.0` sin techo; Windows tiene `1.4.1` (preflight de la Fase 4); ultima publicada **1.6.0** [M, `pip index`]. La API 1.x no tiene `MapieRegressor` [L] |
| `ml/serving/predictor.py` [L] | importa `mapie.regression.MapieRegressor` (no existe en 1.x) y espera el LSTM retirado; nada lo importa (ni `api/` ni los tests); fuera de cobertura (D4-16) |
| BNN, conformal, calibracion [L] | no existe nada: ni `ml/models/bnn.py`, ni `uncertainty.py`, ni `calibration_check.py` |
| PINN [L] | `ReactorPINN` tiene `nn.Dropout(0,1)` entre las capas ocultas: admite MC-dropout sin reentrenar |
| Fusion [L] | `fused_score(s_pinn, r, weight)` de dos terminos; `calibrate_threshold` acepta cualquier score en [0, 1] |

### 2.2 Latencia del camino actual (PINN + reglas + fusion parcial)

`python ml/validation/latency_benchmark.py --environment container --threads 4` (salida al scratchpad, no versionada):
N = 10.000 instantes de test, 500 de calentamiento, 3 repeticiones, modelo `dcbb3a3c...`, 7 min 24 s.

| Medida (4 hilos) | Valor |
|---|---|
| p99 del camino (peor de 3) | **27,08 ms** (rango 25,09-27,08); en F4-M7 fue 23,6 ms |
| p50 / p95 del camino (rep. 1) | 12,07 / 20,10 ms |
| Reparto del tiempo | reglas 83,8-84,4 %, normalizar 8,2 %, forward 4,0-4,6 %, residuo 3,4 % |
| p99 por tramo (rep. 1) | reglas 21,04 ms, normalizar 2,11, forward 2,51, residuo 0,84 |
| Concordancia con la fusion por lotes | 0 discrepancias en 10.000 (diferencia maxima de score 5,3e-7) |
| Presupuesto libre hasta 50 ms | **~23 ms** [C] (en el contenedor; en Windows, lo que diga `pinn_latency.json`) |

### 2.3 Coste de una pasada del PINN y de K pasadas estocasticas

Script del scratchpad sobre el `model.pt` del contenedor (146.715 parametros, entrada 31); en modo `train()` para
activar el dropout; 200 llamadas de calentamiento, 2.000 medidas (500 en las secuenciales).

| Caso | 1 hilo p50 / p99 (ms) | 4 hilos p50 / p99 (ms) |
|---|---|---|
| 1 pasada determinista (`eval`) | 0,043 / 0,104 | 0,070 / 0,205 |
| K = 10 en un lote (10, 31) | 0,138 / 0,319 | 0,179 / 1,160 |
| K = 20 en un lote | 0,218 / 0,455 | 0,271 / 0,646 |
| K = 30 en un lote | 0,287 / 0,458 | 0,277 / 0,612 |
| K = 50 en un lote | 0,456 / 0,806 | 0,638 / 2,848 |
| K = 100 en un lote | 0,855 / ~1,5 | 0,712 / 2,712 |
| K = 10 secuenciales | 0,581 / 0,827 | 0,791 / 2,149 |
| K = 30 secuenciales | 1,678 / 2,264 | 2,207 / 7,366 |
| Particion de test (13.500 filas), 1 pasada | 0,124 s | 0,083 s |
| Particion de test, 30 pasadas | 4,30 s | 2,80 s |

- [C] K = 30-50 en un lote cuesta < 3 ms de p99 con 4 hilos: cabe en los ~23 ms libres incluso con una red
  bayesiana de doble coste (reparametrizacion local). Las K pasadas deben ir en **un lote**: secuenciales cuestan
  3-10 veces mas.
- [C] En lote, el BNN de toda una particion con K = 32 cuesta ~3 s: `evaluate_bnn` es barato.

### 2.4 Sonda de incertidumbre: MC-dropout del PINN actual como BNN provisional

MC-dropout del PINN actual (dropout 0,1, K = 32, 4 hilos) como si fuera el BNN; escala del residuo por sensor =
desviacion del residuo determinista en los normales de val (como `fit_residual_scale`). Calibracion en normales de
val, evaluacion en test. No es la propuesta (D5-1): mide si basta el BNN mas barato.

| Medida | Valor |
|---|---|
| sigma de MC-dropout / escala del residuo, normales de test (mediana) | **0,15**: la dispersion epistemica es ~7 veces menor que el ruido |
| sigma en CRITICAL / sigma en normales (medianas) | 1,57 |
| Conformal normalizado (`\|y - mu\| / sigma`), cobertura en normales de test | **94,95 %** global; minimo por sensor 94,09 % |
| Idem en instantes CRITICAL | 61,7 % (el intervalo falla donde debe) |
| Conformal absoluto (anchura constante por sensor) | 95,12 % global; minimo por sensor 94,30 % |
| Pearson(anchura, \|error\|), normales de test | 0,18 global; 0,14 mediana por sensor |
| Pearson(anchura, \|error\|), todo test | **0,31** global; 0,54 mediana por sensor |
| ECE de regresion en normales de test, sigma crudo | **0,360** |
| ECE con un factor por sensor ajustado en val (mediana 5,45) | **0,041** |

Lectura [C]: (1) la incertidumbre de MC-dropout no incluye el ruido aleatorio, por eso hace falta una salida
heteroscedastica o un factor de escala; (2) la cobertura de test queda en el filo del 95 % aunque el cuantil se
calcule con correccion finita en val: val y test son runs distintos (C4); (3) el criterio de Pearson > 0,6 queda muy
lejos con este BNN; solo mejora con fallos incluidos y por sensor (0,54). Estas cifras son la linea base que el BNN
de F5-M2 tiene que mejorar.

### 2.5 DVC y MLflow

- `dvc status` en el contenedor: **todas** las etapas desactualizadas. Las del TEP (`download_tep` .. `feast_source`) por
  datos ausentes del cache; `simulate` y `prepare_sim` por md5 de ficheros (CRLF, el lock es de Windows) y outs fuera de
  cache; `train` y `evaluate` porque **no estan en `dvc.lock`** (registra hasta `prepare_sim`). Esperado: el lock se
  genera en Windows.
- `mlruns/mlflow.db`: experimento `reactorguard-pinn` con **23 runs FINISHED** (20 de la rejilla y 3 de train); tags
  `model_sha256` de train: `f87d3377...` (1) y `dcbb3a3c...` (2).
- `metrics/` sin ningun `pinn_*.json` (no se commitean los del contenedor; la sonda de latencia escribio fuera del repo).

## 3. Lo que dice el TDD y Plan_Fases [L]

- **TDD 5.1 (fusion)**: `anomaly_score = pinn_residual * 0,35 + bnn_uncertainty * 0,35 + rule_violations * 0,30`;
  `IF rule_violation == 1: severity = CRITICAL (overrides ML score)`. El BNN da "mu +- sigma por sensor, calibrado
  via Conformal Prediction".
- **TDD 5.3**: `UncertaintyQuantifier` con `MapieRegressor(MLPRegressor((128, 64)), method='plus', cv=5)`, `alpha =
  0,05`; `interval_width = upper - lower`; `uncertainty_flag = interval_width > umbral`; `calibrate_threshold` = p95 de
  `interval_width` en el conjunto de calibracion. Es un regresor escalar (`y_pis[:, 1, 0]`).
- **TDD 6.2 (respuesta)**: bloque `anomaly` con `score`, `severity` (NORMAL | LOW | MEDIUM | HIGH | CRITICAL),
  `is_anomaly`, `pinn_residual` y `bnn_prediction {value, lower, upper, coverage}` por sensor.
- **TDD 2.3 / 9.2**: ECE < 0,05 ("operator trust requires calibrated confidence"); paso de CI `--max-ece 0.05`;
  latencia p99 < 50 ms del camino completo; trazas Kafka -> features -> PINN -> BNN -> fusion -> alerta.
- **Plan_Fases, Fase 5**: `ml/models/bnn.py` (BayesianTorch o PyMC, inferencia variacional, ELBO);
  `ml/models/uncertainty.py` (MAPIE, base `MLPRegressor (128, 64)` o adaptador del PINN, `method='plus'`, `cv=5`,
  `alpha = 0,05`); `calibrate_threshold`; `ml/validation/calibration_check.py` (ECE, cobertura, correlacion); fusion
  completa; cobertura y ECE por epoca en MLflow; `uncertainty_flag` en escenarios de fallo; respuesta JSON del TDD 6.2;
  calibration check como paso de CI. Riesgos: BNN lento sin GPU (Laplace como alternativa), intervalos demasiado
  anchos, ECE > 0,05 en datos reales.

## 4. Hallazgos [M]/[L] y choques

| # | Hallazgo |
|---|---|
| H1 | Nada de la Fase 5 existe en el codigo; `predictor.py` no importa con MAPIE 1.x y espera el LSTM [L] |
| H2 | `mapie` no esta instalado en el contenedor aunque `pyproject.toml` lo declara; la API del TDD (0.x) ya no existe [M] |
| H3 | El PINN ya tiene dropout 0,1: MC-dropout es posible sin reentrenar, pero su sigma es 0,15 veces el ruido y su ECE crudo 0,36 [M] |
| H4 | Conformal normalizado sobre MC-dropout: 94,95 % en normales de test (en el filo); 61,7 % en CRITICAL [M] |
| H5 | Pearson(anchura, error) 0,18 en normales y 0,31 en todo test con MC-dropout: el criterio 3 de Plan_Fases (> 0,6) es el de mayor riesgo [M] |
| H6 | K pasadas en un lote cuestan < 3 ms de p99 hasta K = 100 con 4 hilos; secuenciales, 3-10 veces mas [M] |
| H7 | Camino actual p99 27,1 ms con 4 hilos (reglas 84 %); quedan ~23 ms para BNN, conformal y fusion [M] |
| H8 | Puerta completa 633 s (referencia 675 s) [M] |
| H9 | `train` y `evaluate` de la Fase 4 dependen del directorio `ml/models` (C8) [L] |

### Choques

| # | Choque |
|---|---|
| C1 | **"anomaly_score > 0,8 en > 99,9 % de los CRITICAL" es inalcanzable por construccion**: con pesos 0,35/0,35/0,30 un instante sin regla violada tiene score <= 0,70. La excursion (1.653 instantes CRITICAL del dataset, 0 vistos por las reglas, H7 de la Fase 4) nunca pasaria de 0,70. Ademas, con el override el score no decide los CRITICAL que ven las reglas, y la fusion de la Fase 4 ya da 99,83 % de recall con umbral 0,1357 |
| C2 | **Pesos 0,35/0,35/0,30 frente a umbral calibrado**: con override, el termino de reglas no cambia ninguna alerta (r = 1 ya es alerta); el umbral se calibra en val (`calibrate_threshold` acepta cualquier score en [0, 1]). Solo importa la proporcion residuo:incertidumbre. Calibrar los pesos en val consumiria la particion que ya calibra tau y el umbral |
| C3 | **"ECE < 0,05" no esta definido para regresion**: el ECE clasico es de probabilidades de clase. Para el BNN hay que elegir: ECE de regresion (|cobertura empirica - nivel nominal| promediado sobre niveles), o ECE de una probabilidad de anomalia (el score fusionado no es una probabilidad) |
| C4 | **Cobertura "en test set" sin decir que instantes**: la garantia conformal solo vale con datos intercambiables con los de calibracion (operacion normal). En los instantes con fallo el intervalo DEBE fallar (es la senal); medir la cobertura sobre todo test mezcla las dos cosas. Tampoco dice si es por lectura (sensor-instante), por sensor o conjunta por instante (27 sensores dentro a la vez) |
| C5 | **Pearson(anchura, error) > 0,6 sin poblacion ni unidades**: en unidades de ingenieria lo dominan las escalas de los sensores (trivialmente alto); por sensor en normales, con ruido homocedastico, la anchura apenas varia y la correlacion tiende a 0; con fallos incluidos depende de si el BNN ensancha fuera de distribucion |
| C6 | **TDD 5.3 es un regresor escalar de sklearn con MAPIE 0.x**; el detector predice 27 sensores con torch. MAPIE 1.x cambio la API (`SplitConformalRegressor`, `CrossConformalRegressor`, sin `MapieRegressor`); `method='plus', cv=5` (CV+) reentrena 5 modelos por sensor |
| C7 | **Dos `calibrate_threshold` con el mismo nombre**: el de Plan_Fases/TDD 5.3 (p95 de `interval_width`, para `uncertainty_flag`) y el de `ml/models/fusion.py` (umbral de alerta con recall y tope de falsos positivos). Son cosas distintas |
| C8 | **Los stages `train` y `evaluate` de la Fase 4 dependen del DIRECTORIO `ml/models`** (y de `pinn_params.py`, `checkpoint.py`, `pinn_data.py`, `sim_dataset.py`): anadir `ml/models/bnn.py` o tocar `fusion.py` (como pide Plan_Fases) invalida ambos stages y el criterio repro de `Verify-Phase4.ps1` hasta rehacer `dvc.lock` en Windows |
| C9 | **"Severity" de 5 niveles** (TDD 6.2) sin regla de asignacion; la Fase 4 solo distingue alerta y override CRITICAL |
| C10 | **"Validar en KAERI" / "recalibrar en KAERI"** (riesgos de Plan_Fases): KAERI nunca se uso (Fase 3); no hay datos reales |

## 5. Decisiones (D5-1 a D5-14) - APROBADAS el 2026-12-04

Cada una con la opcion aprobada primero. Las marcadas **(criterio)** cambian la lectura de Plan_Fases y las marcadas
**(pregunta)** se plantearon explicitamente al usuario en F5-M0. El usuario aprobo la recomendacion en todas salvo en la
calidad de la incertidumbre (D5-4 a D5-6), donde eligio la variante **estricta**: la recomendacion original queda en la
columna de alternativas. Riesgo asumido: la sonda 2.4 (MC-dropout) no cumpliria ninguno de los tres (cobertura minima
por sensor 94,09 %, ECE crudo 0,360, Pearson en normales 0,18); el BNN heteroscedastico de D5-1 tiene que mejorarlo, y
si no lo consigue se informa y se vuelve al usuario, sin relajar el criterio por cuenta propia.

**Revision del usuario al abrir F5-M3 (2026-12-07)**, a la vista de las senales de F5-M2 en val: **D5-4 pasa a la
recomendacion original** (cobertura >= 95 % por lectura agregada; por sensor, informativa) y **D5-6 tambien** (Pearson
sobre todas las lecturas de test con prediccion, normales + fallo). En la misma apertura el usuario fijo el cuantil de
D5-3 (estadistico de orden k-esimo, como MAPIE 1.x) y la agregacion del `uncertainty_flag` de D5-9 (maximo de la
anchura relativa a la mediana de val de cada sensor). Las filas de abajo ya recogen la revision.

**Decision del usuario al abrir F5-M4 (2026-12-11)**, a la vista de F5-M3 (Pearson 0,29 en todo test y en normales):
**D5-6 se mantiene en > 0,6** y, si no se alcanza, queda FALLADO (no se sustituye la medida ni se baja el umbral). En
la misma apertura fijo el ECE que decide (PIT unilateral sobre todas las celdas de los normales de test), la escala de
D5-6 (residuo de la PINN, `fusion.fit_residual_scale` en los normales de val), la clave
`bnn.calibration_metrics_path` con su vista `BnnCalibrationParams` y un `passed` global en el JSON (los tres criterios).

| # | Decision | Propuesta (recomendada) | Alternativas |
|---|---|---|---|
| D5-1 | Tipo de BNN **(pregunta)** | **Bayes by Backprop propio en torch** (campo medio gaussiano, truco de reparametrizacion local, ELBO con prior gaussiano), red aparte del PINN con la misma topologia de entrada/salida (31 -> 27) y salida heteroscedastica (mu, log sigma): incertidumbre epistemica (pesos) + aleatoria (ruido). Sin dependencia nueva (BayesianTorch/PyMC no) | MC-dropout del propio PINN (coste de entrenamiento 0, pero la incertidumbre sale del mismo modelo que el residuo y la sonda 2.4 la mide); MC-dropout de un MLP aparte; ensemble profundo de M redes (M entrenamientos); Laplace de ultima capa |
| D5-2 | Datos del BNN **(pregunta)** | Los de `prepare_sim` tal cual: pares (x(t), y(t+1)) sin etiqueta de train, z-score de train del checkpoint del PINN, contexto D4-2; parada temprana con el ELBO de val. Sin perdida fisica | Entrenar sobre `true_value` (solo epistemica); anadir terminos fisicos |
| D5-3 | Conformal **(pregunta)** | **Split conformal normalizado por sensor**, implementado en `ml/`: score `|y - mu| / sigma`, estadistico de orden k = `ceil((n+1)(1-alpha))` por sensor (el k-esimo score ordenado, como MAPIE 1.x; no
`np.quantile(k/n, method="higher")`, que da el (k+1)-esimo: decision del usuario en F5-M3) sobre los normales de **val**
(con prediccion), intervalo `mu +- q sigma`, `alpha = 0,05`. Anchura variable por instante (necesaria para C5). MAPIE 1.x solo como referencia en un test si se instala | MAPIE 1.x `SplitConformalRegressor(prefit=True)` por sensor (27 envoltorios sklearn del BNN); CV+ de TDD 5.3 (reentrena 5 x 27 modelos); conformal absoluto (anchura constante: Pearson indefinido) |
| D5-4 | Cobertura **(criterio)** (C4) | **(revisada en F5-M3)** Cobertura >= 95 % **por lectura agregada** (las 27 x n celdas) sobre los **normales de test con prediccion**; se publican por sensor, la conjunta por instante y la de los instantes con fallo (informativas) | (estricta de F5-M0) >= 95 % en cada uno de los 27 sensores; alpha de calibracion mas estricto; tolerancia de muestreo; conjunta (Bonferroni) |
| D5-5 | ECE **(criterio)** (C3) | **ECE de regresion** (Kuleshov 2018) de la predictiva gaussiana del BNN **sin recalibrar** (ningun factor de escala ajustado en val): media sobre 19 niveles 0,05..0,95 de \|cobertura empirica - nivel\| en los normales de test; la version con escala por sensor se publica como informativa | (recomendada en F5-M0) con factor de escala por sensor ajustado en val; ECE de una probabilidad de anomalia; ECE sobre intervalos conformales |
| D5-6 | Correlacion **(criterio)** (C5) | Pearson entre la anchura conformal y el error absoluto `|y - mu|`, ambos divididos por la escala del residuo de cada sensor (la de `fusion.fit_residual_scale`), sobre **todas** las lecturas de test con prediccion (normales + fallo; **revisada en F5-M3**); se publican Spearman, por sensor y solo normales (informativas) | (estricta de F5-M0) solo lecturas normales; Spearman por sensor o curva por bins; por sensor (mediana) |
| D5-7 | Recall de la fusion completa **(criterio)** **(pregunta)** (C1) | Se sustituye "score > 0,8" por el **recall CRITICAL por instante en test de la fusion completa** (umbral calibrado en val con `fusion.calibrate_threshold`, override incluido) **> 99,9 %**, con la regla de la Fase 4: CUMPLIDO por estimacion puntual; cota de Clopper-Pearson y episodios publicados; **FALLADO ACEPTADO** solo con 1.813 CRITICAL y como mucho 3 fallos; peor que la Fase 4 = FALLADO. La fraccion con score > 0,8 se publica (informativa) | Exigir la cota (inalcanzable con 1.813); excluir los CRITICAL con override; mantener "score > 0,8" con pesos que lo permitan |
| D5-8 | Pesos de la fusion **(pregunta)** (C2) | **Fijos** 0,35/0,35/0,30 (TDD 5.1), umbral calibrado en val como en la Fase 4; un barrido de la proporcion residuo:incertidumbre se publica como sensibilidad (no decide) | Calibrar la proporcion en val (minimo de falsos positivos con recall >= 99,9 %); reservar parte de val |
| D5-9 | Termino de incertidumbre `s_bnn` | `s_bnn = min(1, u / tau_u)`, `u` = maximo entre sensores de `|y - mu| / (q sigma)` (cuanto se sale la medicion de su intervalo conformal), `tau_u` = p99,9 de los normales de val (como tau de la PINN). `uncertainty_flag` = anchura > p95 de val (TDD 5.3), informativo, renombrado `calibrate_width_threshold` (C7); por instante, maximo entre sensores de la anchura dividida por la mediana de val del sensor, y p95 de ese maximo en los normales de val (decision del usuario en F5-M3) | `u` = anchura del intervalo (epistemica pura; la sonda 2.4 mide si separa) |
| D5-10 | Muestras de Monte Carlo y determinismo **(pregunta)** | **K = 32** pasadas en un lote (K, 31), con un **banco fijo de ruido** sembrado (el mismo para todos los instantes): la predictiva es funcion determinista de la entrada, el lote y el camino de un instante coinciden (0 discrepancias, como en la Fase 4) y los JSON son reproducibles | K = 16 / 64; ruido nuevo por instante (no reproducible, la concordancia con el lote pasaria a ser estadistica) |
| D5-11 | Latencia **(criterio)** | El camino de D4-15 ampliado: PINN + BNN (K en lote) + conformal + reglas + fusion completa, p99 < 50 ms con 4 hilos, `local-cpu`, N >= 10.000; sin fichero, NO MEDIDO | Sin criterio de latencia en la Fase 5 (lo hereda la Fase 6) |
| D5-12 | Layout y DVC (C8) **(pregunta)** | Codigo nuevo en **ficheros nuevos** sin tocar los de la Fase 4: `ml/models/bnn.py`, `ml/models/conformal.py`, `ml/models/fusion_full.py`, `ml/training/bnn_params.py`, `ml/training/train_bnn.py`, `ml/validation/calibration_check.py`, `ml/validation/uncertainty_safety.py`; y en F5-M1 se estrechan las deps `ml/models` de `train` y `evaluate` a los ficheros que importan (antes de que Windows genere su `dvc.lock`) | Tocar `fusion.py` y `pinn_params.py` (invalida la Fase 4); paquete aparte `ml/uncertainty/` sin tocar `dvc.yaml` de la Fase 4 |
| D5-13 | `ml/serving/predictor.py` **(pregunta)** | **Fuera de la Fase 5** (Fase 6 reescribe el servicio). La Fase 5 entrega una funcion de dominio que arma el bloque `anomaly` del TDD 6.2 (`score`, `severity`, `is_anomaly`, `pinn_residual`, `bnn_prediction` por sensor); severidad: CRITICAL si override, HIGH si alerta, NORMAL si no (LOW/MEDIUM sin definir) | Arreglarlo en la Fase 5 (MAPIE 1.x y el PINN nuevo); borrarlo |
| D5-14 | Dependencia de Windows (Fase 4) **(pregunta)** | **No se espera**: F5-M1.. se desarrollan sobre el modelo del contenedor (`dcbb3a3c...`); el cierre de la Fase 5 (F5-M8) exige la Fase 4 cerrada (`Verify-Phase4.ps1` = 0) y regenera en Windows las metricas de ambas | Esperar al veredicto de Windows antes de F5-M1 |

## 6. Convenciones transversales (aplican a todos los hitos)

Las de la seccion 6 del plan de la Fase 4, con estas precisiones:

1. **Layout** (D5-12): ficheros nuevos; `ml/models/fusion.py`, `ml/training/pinn_params.py`, `checkpoint.py`,
   `pinn_data.py`, `sim_dataset.py`, `physics_check.py` y `safety_check.py` solo se importan. Los modulos nuevos de
   `ml/models` necesitan `git add -f` (regla `models/` de `.gitignore`).
2. **Parametros**: seccion nueva **`bnn:`** en `params.yaml` con loader propio (`ml/training/bnn_params.py`, patron de
   `pinn_params.py`); no se anaden claves a `pinn:` (cambiarian las vistas de la Fase 4).
3. **Aleatoriedad**: `torch.Generator` sembrado desde `bnn.seed`; banco de ruido de Monte Carlo fijo (D5-10);
   `torch.use_deterministic_algorithms(True)`; hilos por parametro.
4. **Salidas deterministas**: checkpoint del BNN con solo tensores y primitivos; metricas sin reloj ni rutas; MLflow
   en `sqlite:///mlruns/mlflow.db`, experimento `reactorguard-bnn`.
5. **Particiones**: train ajusta el BNN; val calibra (escala, cuantiles conformales, tau_u, umbral, temperatura del
   ECE); test se evalua una sola vez.
6. **Tests**: un `tests/unit/test_<modulo>.py` por modulo, `tests/support/sim_frames.py` se extiende sin reformatear,
   entrenamientos de test < 10 s, cobertura >= 95 % por modulo nuevo.
7. **No se toca**: todo lo de la convencion 9 de la Fase 4 mas los ficheros de la Fase 4 listados en 1,
   `Verify-Phase4.ps1` y su test. NO actualizar `pyarrow` ni `pandas`.
8. **Al abrir cada hito**: listar paths y confirmar linea base. **Al cerrarlo**: puertas completas, cifras en tabla,
   filas T8.x de Progreso, registro (seccion 15), commit y push a `main`.

## 7. Hitos: que tocar y como

Orden: **M1 -> M2 -> M3 -> M4 -> M5 -> M6 -> M7 -> M8**. M3 (conformal) puede empezar sobre el MC-dropout de la sonda
si M2 se retrasa.

### F5-M1 - Parametros, layout y deps de DVC

**Crear** `ml/training/bnn_params.py` (seccion `bnn:`) y su test. **Tocar** `dvc.yaml` (estrechar `ml/models` en
`train` y `evaluate`, D5-12), `pyproject.toml` (cobertura de los modulos nuevos; `mapie` segun D5-3), `params.yaml`
(seccion `bnn:`). **Medir**: que `Verify-Phase4` no cambia de veredicto por el estrechamiento (los 22 tests sin pwsh).

### F5-M2 - BNN (T8.1)

**Crear** `ml/models/bnn.py` (capa bayesiana con reparametrizacion local, red, ELBO, banco de ruido) y
`ml/training/train_bnn.py` (loop, parada temprana por ELBO de val, MLflow, checkpoint, ficha). Stage `train_bnn`.
**Medir**: convergencia, tiempo por epoca, bytes del checkpoint entre ejecuciones, NLL de val frente a la gaussiana del
residuo de la PINN, coste por instante con K.

### F5-M3 - Conformal y umbral de anchura (T8.2, T8.3)

**Crear** `ml/models/conformal.py` (D5-3, cuantiles por sensor, intervalo, `calibrate_width_threshold`,
`uncertainty_flag`). **Medir**: cobertura en val (por construccion) y en test normales; anchura media por sensor.

### F5-M4 - Calibration check (T8.4)

**Crear** `ml/validation/calibration_check.py` (D5-4, D5-5, D5-6) -> `metrics/bnn_calibration_metrics.json`. Stage
`evaluate_bnn`. **Medir** los criterios 1 a 3.

### F5-M5 - Fusion completa y seguridad (T8.5)

**Crear** `ml/models/fusion_full.py` (D5-8, D5-9: `s_bnn`, score de tres terminos, override) y
`ml/validation/uncertainty_safety.py` (recall por instante y episodio, cota, falsos positivos, fraccion > 0,8,
`uncertainty_flag` en fallos frente a normales, sensibilidad de pesos) -> `metrics/bnn_safety_metrics.json`. **Medir** el
criterio 4 frente a la Fase 4 (1.810 / 1.813, FP 5,5 %).

### F5-M6 - MLflow y respuesta (T8.6)

Cobertura, ECE y NLL de val por epoca en MLflow (`train_bnn`); funcion de dominio del bloque `anomaly` del TDD 6.2
(D5-13).

### F5-M7 - Latencia

**Crear** `ml/validation/uq_latency_benchmark.py` (reutiliza `InstantDetector` y `measure` de la Fase 4 por
composicion) -> `metrics/bnn_latency.json`. **Medir** el criterio 5 y el reparto por tramo.

### F5-M8 - Verificacion y cierre de fase

**Crear** `infra/scripts/Verify-Phase5.ps1` (patron de `Verify-Phase4.ps1`, helpers copiados) y su test,
`Docs/ReactorGuard_Fase5_UQ.md` (referencia). Exige `phase4_verification.json` con salida 0.

## 8. Stages DVC (propuesta)

```
train_bnn:
  cmd: python ml/training/train_bnn.py
  deps: [ml/training/train_bnn.py, ml/training/bnn_params.py, ml/models/bnn.py, ml/training/pinn_data.py,
         ml/training/checkpoint.py, ml/training/sim_dataset.py, data/processed/sim_pinn, models/pinn/candidate]
  params: [bnn]                                  # salvo la URI de MLflow
  outs: [models/bnn/candidate]                   # model.pt + model_card.json
  metrics: [metrics/bnn_train_metrics.json: {cache: false}]

evaluate_bnn:
  cmd: [python ml/validation/calibration_check.py, python ml/validation/uncertainty_safety.py]
  deps: [ml/validation/calibration_check.py, ml/validation/uncertainty_safety.py, ml/models/bnn.py,
         ml/models/conformal.py, ml/models/fusion_full.py, ml/models/fusion.py, ml/models/rules.py,
         models/pinn/candidate, models/bnn/candidate, data/processed/sim_pinn, data/simulation]
  metrics: [metrics/bnn_calibration_metrics.json, metrics/bnn_safety_metrics.json]   # cache: false
```

`models/pinn/candidate` como dep de `train_bnn` solo si el BNN reutiliza su z-score (D5-2).

## 9. Reutilizacion (no reescribir)

| Que | Donde | Uso |
|---|---|---|
| Pares, contexto, z-score | `ml/training/pinn_data.py`, `checkpoint.py` | datos del BNN (D5-2) |
| `model_inputs`, `denormalize`, `first_of_run`, `torch_threads` | `ml/validation/physics_check.py` | entradas y salidas |
| `partition_signals`, `calibrate`, `clopper_pearson_lower`, bloques de episodio | `ml/validation/safety_check.py` | fusion completa |
| `fit_residual_scale`, `aggregate_residual`, `fit_tau`, `calibrate_threshold`, `alerts` | `ml/models/fusion.py` | escala, tau_u, umbral |
| `evaluate_engine`, `any_violation` | `ml/models/rules.py` | override |
| `InstantDetector`, `measure`, bloques de resumen | `ml/validation/latency_benchmark.py` | latencia (D5-11) |
| Patron del verificador | `infra/scripts/Verify-Phase4.ps1` | F5-M8 |

## 10. Criterios de exito medibles (propuesta)

| # | Criterio | Umbral | Evidencia |
|---|---|---|---|
| 1 | Cobertura conformal (D5-4) | >= 95 % por lectura agregada, normales de test (por sensor, informativa) | `metrics/bnn_calibration_metrics.json` |
| 2 | ECE de regresion sin recalibrar (D5-5) | < 0,05 en normales de test | idem |
| 3 | Pearson anchura-error (D5-6) | > 0,6 en todas las lecturas de test con prediccion | idem |
| 4 | Recall CRITICAL de la fusion completa (D5-7) | > 99,9 % por instante; FALLADO ACEPTADO como en la Fase 4 | `metrics/bnn_safety_metrics.json` |
| 5 | Latencia p99 del camino completo (D5-11) | < 50 ms, 4 hilos, `local-cpu`, N >= 10.000 | `metrics/bnn_latency.json` |
| 6 | MLflow | runs de `train_bnn` FINISHED con cobertura y ECE por epoca | `mlruns/mlflow.db` |
| repro | `dvc repro` de `train_bnn` y `evaluate_bnn` | hashes identicos | `dvc.lock`, `-FromScratch` |
| fase4 | Fase 4 cerrada | `phase4_verification.json` con salida 0 | su informe |

Todo lo no medido se marca NO MEDIDO; no se estima.

## 11. Riesgos

| Riesgo | Sev. | Mitigacion |
|---|---|---|
| Pearson > 0,6 inalcanzable con ruido homocedastico (C5): la sonda da 0,18 en normales y 0,31 en todo test; el BNN, 0,29 en todo test (F5-M3) y 0,291 en el JSON oficial (F5-M4: FALLADO, umbral mantenido por el usuario) | ALTO | salida heteroscedastica (D5-1); medir en F5-M2 antes de seguir; si falla, se informa por poblacion y vuelve al usuario |
| Cobertura por sensor < 95 % en test por no intercambiabilidad val/test (sonda: minimo 94,09 %; BNN en F5-M3: 94,50 %, agregada 95,08 %; por sensor ya es informativa) | MEDIO | cuantil con correccion finita; publicar val y test por sensor; volver al usuario si falla |
| ECE sin recalibrar > 0,05 (sonda: 0,360 con MC-dropout) | ALTO | sigma aprendida por la NLL del ELBO; peso del KL y calentamiento medidos en F5-M2 |
| BBB no converge o sobreestima la varianza (KL dominante) | MEDIO | KL con peso 1/N y calentamiento; MC-dropout como alternativa medida |
| La fusion completa empeora el recall o los falsos positivos de la Fase 4 | MEDIO | criterio 4 con no regresion; sensibilidad de pesos |
| Invalidar `dvc.lock` de la Fase 4 (C8) | MEDIO | D5-12 |
| Latencia: las reglas ya son el 84-86 % del camino | BAJO | K en un solo lote; medido en 2.3 |
| Veredicto de Windows de la Fase 4 con >= 4 fallos | MEDIO | la Fase 5 no cierra sin la Fase 4 (D5-14) |
| ECE > 0,05 en datos reales; KAERI nunca usado (C10) | ALTO | limitacion declarada |

## 12. Verificacion de punta a punta

- Por hito: `ruff check .`, `python -m mypy ml/ api/ data/` (solo los 2 errores de `parquet_codec.py`),
  `pytest tests/unit tests/safety --cov --cov-fail-under=70` (+ >= 95 % por modulo nuevo), `dvc status`.
- Cierre (Windows): `Verify-Phase4.ps1` = 0, `Verify-Phase5.ps1 -FromScratch`.

## 13. Cosas a tener en cuenta por hito

| Hito | Trampas y puntos de atencion |
|---|---|
| M1 | Estrechar deps de la Fase 4 antes de que Windows genere su `dvc.lock`; comprobar que ningun test fija la lista de deps |
| M2 | `git add -f` para `ml/models/bnn.py`; banco de ruido fijo; peso del KL; no importar MLflow en tests sin URI temporal |
| M3 | Cuantil con correccion finita (k-esimo, no `method="higher"`); calibrar SOLO en normales de val con prediccion |
| M4 | ECE y cobertura en normales; publicar tambien instantes con fallo; Pearson en unidades de escala del residuo |
| M5 | Test una sola vez; reutilizar `calibrate_threshold`; comparar con la Fase 4 en el mismo JSON |
| M7 | Calentar, fijar hilos, sin carga; el BNN en un lote de K, no K llamadas |
| M8 | Copiar helpers, no refactorizar `Verify-Phase4.ps1`; pwsh no existe en el contenedor |

## 14. Cierre de cada hito

Puertas en verde con cifras medidas, hallazgos, desviaciones con evidencia, deuda abierta, seccion 15 actualizada,
filas T8.x de Progreso, commit con prefijo del hito y push a `main`.

## 15. Registro de progreso (se rellena al cerrar cada hito)

| Hito | Estado | Fecha | Cifras medidas | Commit |
|---|---|---|---|---|
| F5-M0 | Hecho (plan aprobado con D5-4 a D5-6 estrictos) | 2026-12-04 | puertas: ruff limpio, mypy con los 2 errores conocidos, 3393 passed / 111 skipped / 99,66 % (pytest 596 s, puerta 633 s); latencia actual p99 27,08 ms (4 hilos, contenedor, 0 discrepancias); K = 32 en lote < 1 ms p50; sonda MC-dropout: cobertura 94,95 %, Pearson 0,18 / 0,31, ECE 0,36 crudo y 0,041 escalado; 23 runs FINISHED en `mlruns/mlflow.db` | - |
| F5-M1 | Hecho | 2026-12-05 | `bnn_params.py` (100 %, 80 tests) y seccion `bnn:` (128 x 2, K = 32, alpha 0,05); deps `ml/models` de `train` (3 ficheros) y `evaluate` (5) estrechadas con guarda por imports; `mapie>=1.4,<2`; `dvc status` solo cambia por el estrechamiento; `test_verify_phase4_script.py` igual (18 passed, 26 skipped); puerta 393 s: 3476 passed / 110 skipped / 99,66 %, mypy con los 2 errores conocidos (numpy 2.4.6, mlflow 3.15.2, pyarrow 24.0.0) | - |
| F5-M2 | Hecho (senales: D5-6 no alcanzable, D5-4 en riesgo; vuelve al usuario) | 2026-12-06 | `bnn.py` (100 %), `train_bnn.py` (100 %), vista `BnnPinnInputs`, stage `train_bnn`; 63 tests; PINN `dcbb3a3c...` reproducido (fisica 13.491/13.491, recall 1.810/1.813); 111 epocas, 0,49 s/epoca (4 hilos); bytes identicos entre ejecuciones y con 1 o 4 hilos; NLL val 4,336 frente a 4,870 de la gaussiana de la PINN; K = 32 p99 0,46 ms; en val: ECE 0,017, Pearson 0,21 (techo 0,19 con sigma exacta), conformal por mitades de runs minimo por sensor 92,6 %; puerta: ruff limpio, mypy con los 2 errores conocidos, 3539 passed / 110 skipped / 99,68 % (pytest 356 s, puerta 361 s) | - |
| F5-M3 | Hecho (D5-4 y D5-6 revisados por el usuario; senal: D5-6 revisado tampoco se alcanza, vuelve al usuario) | 2026-12-07 | `conformal.py` (100 %, 37 tests, MAPIE 1.6 da el mismo cuantil); cuantil k-esimo (k = 7.851 de n = 8.263 normales de val por sensor), q entre 1,42 (flujo neutronico) y 1,96; cobertura en val 95,01 % en cada sensor (por construccion); **test leido una vez** (normales, 7.837 instantes): agregada 95,08 %, por sensor minimo 94,50 % (9 de 27 < 95 %), conjunta 30,4 %; con fallo 69,8 %; anchura media val/test igual por sensor (< 0,8 % de diferencia); `uncertainty_flag` 5,01 % en val, 4,91 % en normales y 44,8 % en fallos de test; Pearson en escala del residuo 0,29 en todo test (Spearman 0,38) y 0,29 en normales; puerta: ruff limpio, mypy con los 2 errores conocidos, 3576 passed / 110 skipped / 99,68 % (pytest 407 s, puerta 413 s) | - |
| F5-M4 | Hecho (D5-6 mantenido en > 0,6 por el usuario: FALLADO) | 2026-12-11 | `calibration_check.py` (100 %, 39 tests) y vista `BnnCalibrationParams` (13 tests); stage `evaluate_bnn`; JSON oficial del contenedor (2,1 s, identico entre ejecuciones y con 1 o 4 hilos): **criterio 1 CUMPLIDO** cobertura agregada 95,08 % (por sensor 94,50-95,64 %, 9 < 95 %; conjunta 30,4 %; fallo 69,8 %), **criterio 2 CUMPLIDO** ECE sin recalibrar 0,0169 (peor sensor 0,078, escalado 0,013, val 0,0157), **criterio 3 FALLADO** Pearson 0,291 en todo test (Spearman 0,384; normales 0,286; mediana por sensor 0,54); `uncertainty_flag` 4,91 % normales / 44,8 % fallos; sin contradicciones con F5-M3; puerta: ruff limpio, mypy con los 2 errores conocidos, 3628 passed / 110 skipped / 99,69 % (pytest 424 s, puerta 431 s) | - |
