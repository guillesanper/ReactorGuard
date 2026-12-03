# Fase 4 - PINN, Rule Engine y fusion: referencia

Documento de referencia del detector de la Fase 4 (F4-M1 a F4-M8). Las decisiones (D4-1 a D4-16), el preflight y
los hallazgos por hito estan en `Docs/ReactorGuard_Fase4_Plan.md` (secciones 5 y 15); el dataset de partida, en
`Docs/ReactorGuard_Fase3_Simulacion.md`. Aqui se explica que hace cada pieza, como se regenera y verifica, que
garantiza y que no. Prosa sin tildes, como el resto del repositorio. Las cifras sin otra indicacion son del
contenedor Linux (torch 2.15); las de Windows (torch 2.13) pueden diferir (M4-4) y son las que se versionan.

## 1. Que es

Un predictor del paso siguiente (180 s) entrenado solo con instantes normales de la simulacion de Fase 3, con dos
terminos fisicos en la perdida (energia y masa), mas un Rule Engine sobre la MEDICION y una fusion de ambos que
decide la alerta. La deteccion sale del **residuo medicion - prediccion** y de las **reglas**: la prediccion
siempre es un estado de operacion normal (M4-1), asi que un fallo se ve cuando la medicion se aparta de ella o
cuando la propia medicion viola una regla.

| Pieza | Donde |
|---|---|
| Red (MLP del TDD 5.2, 27 sensores + 4 de contexto -> 27, 256 x 3, dropout 0,1) | `ml/models/pinn.py` |
| Estado fisico de 5 componentes por mediana de rol y orden | `ml/models/physics_state.py` |
| Perdidas de energia y masa (cp de la tabla del agua, sin gradiente) | `ml/models/physics_loss.py` |
| Adaptador del Rule Engine (7 reglas votadas o por canal + senal congelada) | `ml/models/rules.py` |
| Fusion, residuo normalizado y calibracion del umbral | `ml/models/fusion.py` |
| Parametros (`pinn:` de `params.yaml`, una vista por consumidor) | `ml/training/pinn_params.py` |
| Matriz ancha por run, particiones y estadisticos (stage `prepare_sim`) | `ml/training/sim_dataset.py`, `ml/training/prepare_sim.py` |
| Pares, contexto y checkpoint | `ml/training/pinn_data.py`, `ml/training/checkpoint.py` |
| Loop, MLflow y stage `train` | `ml/training/train.py` |
| Rejilla de lambdas (fuera de DVC) | `ml/training/grid_search.py` |
| Satisfaccion fisica (criterio 1) y seguridad (criterio 2), stage `evaluate` | `ml/validation/physics_check.py`, `ml/validation/safety_check.py` |
| SHAP (fuera del camino) y latencia por instante (criterio 3) | `ml/validation/explain.py`, `ml/validation/latency_benchmark.py` |
| Verificacion de la fase | `infra/scripts/Verify-Phase4.ps1` |

`ml/serving/predictor.py` (LSTM y MAPIE) no se toco (D4-16): es de Fase 5/6 y sigue fuera de cobertura.

## 2. Datos (stage `prepare_sim`, D4-6 a D4-8)

- **Particiones por run** (D4-7): el ultimo run de cada escenario a test, el penultimo a val, el resto a train
  (16 / 9 / 9 runs). Ningun run cruza particiones. CRITICAL por instante 1.474 / 1.446 / 1.813.
- **Que se entrena**: pares (x(t), y(t+1)) del mismo run **sin etiqueta en ninguno de los dos instantes**; el
  objetivo es el `value` medido de t+1. 15.105 pares de train y 8.071 de val.
- **Normalizacion**: z-score por sensor con media y desviacion de los instantes sin etiqueta de train; viajan en
  el checkpoint. Las cuatro entradas de contexto (D4-2): `power_level` (mediana de `P_th` / 100), `power_rate`
  (su diferencia hacia atras por hora, 0 en el primer instante del run), `hour_sin` y `hour_cos` de la hora UTC.
- **Salidas**: `data/processed/sim_pinn/{train,val,test}.parquet` (una fila por instante, con `run_id`,
  `timestep`, etiquetas y `episode_ids`, que pueden ser varios: los episodios se solapan), `assignment.json` y
  `metrics/sim_pinn_metrics.json`. Bytes identicos entre ejecuciones; dependen de `pyarrow` y `pandas`.

## 3. Modelo y perdidas (D4-1 a D4-5)

`ReactorPINN` es un MLP de 146.715 parametros: entrada x(t) normalizada (27) mas contexto (4), salida y(t+1)
normalizada (27). La perdida es

    L = MSE(y, y_hat) + lambda_energy L_energia + lambda_mass L_masa

con los terminos fisicos sobre la **prediccion desnormalizada** (estado por mediana de rol, D4-3):

- **Energia** (D4-4): `((Q_gen - Q_rem) / P0)^2`, `Q_gen = P0 flux / 100`, `Q_rem = n_loops m_in cp (t_out -
  t_in)`. cp sale de `configs/water_table.yaml` en (T_avg, P) y no lleva gradiente; fuera de la rejilla la fila no
  cuenta (nunca se extrapola).
- **Masa** (D4-5): `((m_out - m_in) / m_nom)^2` solo en pares cuasi-estacionarios, con T_avg medida en t y t+1.

**Curriculum**: lambda sube linealmente de 0 al objetivo en 50 epocas; Adam 1e-3, lote 256, `ReduceLROnPlateau`
(5, 0,5, suelo 1e-6), parada temprana con paciencia 10 tras el curriculum, todo sobre `val_total` con los lambdas
objetivo. **Rejilla** (F4-M5): {0; 1e3; 1e4; 1e5}^2 mas 2 semillas en (0, 0) y en la provisional; gana el minimo de
`val_data` entre las admisibles (satisfaccion en val >= 99 %) con tolerancia igual al ruido entre semillas, y
desempata `val_energy + val_mass`. Ganador en el contenedor: **(1e3, 1e5)**, copiado a mano a `params.yaml`.
La fisica apenas mueve `val_data` (0,28913 frente a 0,28928 sin ella; persistencia 0,5739, ruido 0,2846) pero
baja los residuos de energia y masa de la prediccion por debajo del suelo del estado verdadero (M5-2).

`torch.save` es estable en bytes (H5): el mismo `model.pt` entre ejecuciones, procesos, directorios y hilos.

## 4. Rule Engine y fusion (D4-13, F4-M6)

- **Reglas sobre la MEDICION**: las 7 de `data/simulation/physics_constraints.py` (TDD 5.4 + masa), votadas por
  mediana (deciden) o por canal (se publican), mas la **regla 8, senal congelada**: algun sensor repite
  exactamente su valor de t-1 en el mismo run. Las reglas no se reimplementan en `ml/`.
- **Residuo**: medicion - prediccion por sensor, dividido por la desviacion del residuo de los normales de val y
  agregado con el maximo. `s_pinn = min(1, residuo / tau)` con `tau` = p99,9 de los normales de val (11,36).
- **Score** `0,5 s_pinn + 0,5 r`, con `r` = 1 si alguna regla votada salta, y **override**: una regla violada es
  alerta CRITICAL aunque el score sea bajo. El umbral se calibra solo en val: el mas alto con recall CRITICAL >=
  99,9 % si sus falsos positivos en normales <= 5 %; si no existe, el mas bajo dentro del tope (`feasible: false`).
  Medido: no factible, umbral 0,1357.
- El primer instante de cada run no tiene prediccion: solo deciden las reglas.

## 5. SHAP y latencia (D4-15, F4-M7)

- **SHAP** (`explain.py`): `shap.GradientExplainer` sobre la prediccion del sensor con mayor residuo normalizado,
  frente a las 31 entradas; fondo de 100 normales de train, 50 CRITICAL de test, top-3. Fuera del camino de 50
  ms: p50 2,9 / 5,5 / 10,5 / ~25 ms con 50 / 100 / 200 / 500 muestras; top-3 igual a la referencia de 2.000 en
  el 66 / 84 / 94 / 88 % (la referencia frente a si misma, 90 %). Propuesta para `/explain` (Fase 6): 200.
- **Latencia** (`latency_benchmark.py`): el camino completo de un instante con la ventana t-2..t de su run
  (normalizar, forward, desnormalizar, residuo, score, 8 reglas votadas sobre (t-1, t), override) sobre 10.000
  instantes de test tras 500 de calentamiento, 3 repeticiones con 1 y 4 hilos; decide el **peor p99 con 4
  hilos**. El camino reproduce la fusion por lotes de `safety_check` (0 discrepancias en 10.000 instantes). En
  el contenedor: p99 23,6 ms con 4 hilos, 19,1 ms con 1; las reglas son el 84-86 % del tiempo.

## 6. Regenerar y verificar

```powershell
.\infra\scripts\Invoke-Pipeline.ps1 -Stage evaluate       # prepare_sim, train y evaluate (nunca dvc repro a pelo)
python ml/training/grid_search.py                         # rejilla (~10-11 min, 4 hilos), fuera de DVC
python ml/validation/latency_benchmark.py                 # criterio 3: sin carga, ~13 min, entorno local-cpu
python ml/validation/explain.py                           # SHAP (~20 s)
.\infra\scripts\Verify-Phase2.ps1 -SkipCluster            # guardia de Fase 2 (salida 2 esperada)
.\infra\scripts\Verify-Phase3.ps1                         # guardia de Fase 3 (salida 0)
.\infra\scripts\Verify-Phase4.ps1                         # criterios de la fase; salida 0/1/2/3
.\infra\scripts\Verify-Phase4.ps1 -FromScratch            # ademas, rehace las etapas en una copia y compara hashes
```

- El ganador de la rejilla se copia a mano a `pinn.lambda_energy` y `pinn.lambda_mass`; despues hay que rehacer
  `train` y `evaluate`. `Verify-Phase4.ps1` avisa si el manifiesto y `params.yaml` no coinciden.
- Los JSON de `evaluate` y `train` no llevan reloj ni rutas (identicos con 1 o 4 hilos). Los de la rejilla, SHAP y
  latencia si dependen de la maquina: se generan en Windows y se commitean; los del contenedor no.
- MLflow: `sqlite:///mlruns/mlflow.db` con artefactos en `mlruns/artifacts`, ignorado por git. El criterio 4 se
  comprueba contra el store **local**: los run_id del manifiesto solo existen en la maquina que ejecuto la rejilla.
- **`-FromScratch`** copia solo lo que `git ls-files` lista (los cambios deben estar commiteados) y rehace tambien
  `simulate`, de la que dependen: tarda lo que las cuatro etapas. No toca `data/`, `models/` ni `mlruns/`.
- Los guardias de Fase 2 y 3 se leen de sus informes (`tests/results/phase{2,3}_verification.json`):
  `Verify-Phase4.ps1` no los ejecuta. Conviene lanzarlos antes.

`Verify-Phase4.ps1` comprueba (seccion 10 del plan):

| # | Criterio | Evidencia | Como decide |
|---|---|---|---|
| 1 | Satisfaccion fisica > 99 % (D4-12) | `metrics/pinn_physics_metrics.json` | Recalcula `n_satisfied / n_evaluated` de la prediccion en test; el `passed` del informe no decide |
| 2 | Recall CRITICAL > 99,9 % (D4-10/11) | `metrics/pinn_safety_metrics.json` | Recalcula `detected / n` en test; publica la cota de Clopper-Pearson y los episodios. **FALLADO ACEPTADO** si es la medicion aceptada (1.813 CRITICAL, como mucho 3 sin detectar): no bloquea |
| 3 | Latencia p99 < 50 ms (D4-15) | `metrics/pinn_latency.json` | Peor p99 de las repeticiones con 4 hilos; exige `local-cpu`, N >= 10.000, el modelo evaluado y 0 discrepancias con la fusion por lotes. Sin fichero o con otro entorno, NO MEDIDO |
| 4 | MLflow (D4-14) | `metrics/pinn_grid.json` + `mlruns/mlflow.db` | Cada run_id del manifiesto en el store, FINISHED y con tag `grid`; un run `train` FINISHED cuyo `model_sha256` es el modelo evaluado. Uno ausente, FALLADO |
| repro | `dvc repro` de extremo a extremo | `dvc status`, `dvc.lock` (+ copia desde cero) | `prepare_sim`, `train` y `evaluate` en `dvc.lock` y limpias; con `-FromScratch`, mismos hashes |

Salida: 0 si todos CUMPLIDOS o FALLADO ACEPTADO, 1 si alguno FALLADO, 2 si alguno NO MEDIDO (y ninguno FALLADO), 3
error del verificador. Entregables de aviso: guardias de Fase 2 y 3, `pinn_explain.json` y estos documentos.

## 7. Limitaciones

| Limitacion | Consecuencia |
|---|---|
| **Criterio 2 por debajo del umbral** (M6-3, M6-4): recall CRITICAL de test 1.810 / 1.813 = 99,83 % (cota de Clopper-Pearson al 95 % 99,57 %), episodios 8 / 8; la calibracion en val no es factible con <= 5 % de falsos positivos | Aceptado por el usuario como limite medido (F4-M7): FALLADO ACEPTADO. Los 3 fallos son el primer o el ultimo instante de un episodio de excursion o vacio. Con 1.813 instantes el 99,9 % admite 1 fallo: certificarlo exige mas datos CRITICAL (decision de Fase 3) |
| **Falsos positivos en normales de test 5,5 %**, todos del residuo (M6-5) | Precio del umbral bajo. Exigir 2 instantes seguidos los baja a 1,7 % con recall 99,56 % (informativo, no decide) |
| **El criterio 1 discrimina poco** (M4-1): la prediccion satisface las reglas en el 100 % de test, tambien donde la medicion las viola | La prediccion siempre es un estado normal; la deteccion sale del residuo y de las reglas sobre la medicion, nunca de las reglas sobre la prediccion |
| **La senal congelada es un rasgo de la simulacion** (M6-2): un bloqueado repite exactamente su valor | Sin la regla 8 el recall de test seria 1.313 / 1.813. Un sensor real cuantizado puede repetir valor sin estar bloqueado: hay que revisar la regla con datos reales |
| **La excursion no la ve ninguna regla** (H7, M6-7): solo el residuo | Depende de tau y de la escala del residuo calibradas en val |
| **Las reglas dominan la latencia** (M7-2): `evaluate_engine` sobre dos filas con pandas es el 84-86 % del camino (p50 9,5 ms) | Si Fase 6 necesita margen, el sitio es una evaluacion de un instante sin pandas en `data/simulation/physics_constraints.py` (D4-13 prohibe reimplementarlas en `ml/`; decision del usuario). Con 4 hilos el forward de una fila es mas lento que con 1 (M7-3): servir con 1 hilo por proceso es decision de Fase 6 |
| **SHAP explica la prediccion, no la desviacion** (M7-8): en el top-3 dominan `NI-FLUX` y `power_level`; la entrada del propio sensor objetivo aparece solo en el 20 % | En un bloqueado la causa es la medicion y la explicacion no la senala. Para `/explain` hara falta otra lectura (p. ej. el residuo por sensor) junto a SHAP |
| **Cifras dependientes de la plataforma** (M4-4): torch 2.15 en Linux frente a 2.13 en Windows | `model.pt`, metricas y `dvc.lock` se generan en Windows; las cifras de este documento son del contenedor |
| Realismo no contrastado (Fase 3): KAERI nunca se uso, planta generica | El detector es coherente con su simulacion, no con una planta real |
| Val y test cubren el ~42 % de la rejilla de modos (D4-7) | Se informa; no es criterio de la Fase 4 |
| `predictor.py` y MAPIE sin adaptar (D4-16) | El servicio de Fase 6 no puede cargar todavia este modelo |

## 8. Notas de arranque de Fase 5 (BNN y fusion completa)

- `fused_score` de `ml/models/fusion.py` es la fusion parcial de D4-13 (`0,5 s_pinn + 0,5 r`, dos terminos); la
  de Plan_Fases (Fase 5) es `0,35 residuo + 0,35 incertidumbre del BNN + 0,30 reglas` con el mismo override.
  `calibrate_threshold` recibe cualquier score en [0, 1] y no depende de cuantos terminos tenga: el BNN puede
  entrar como un termino mas calibrado en val, con test evaluado una sola vez.
- El criterio de Fase 5 "anomaly_score > 0,8 en > 99,9 % de los CRITICAL" choca con lo medido aqui: con override
  de reglas el score no decide los CRITICAL que ven las reglas, y el recall de la fusion ya esta en 99,83 %
  (seccion 7). Conviene redefinirlo al abrir la fase.
- Las particiones, los pares y el z-score de `prepare_sim` sirven tal cual; el BNN debe usarlos para que su
  incertidumbre y el residuo de la PINN sean comparables. `ml/serving/predictor.py` sigue esperando LSTM y la API
  antigua de MAPIE (D4-16).
- El camino de latencia (`InstantDetector` de `latency_benchmark.py`) es el que hay que ampliar con el BNN; en el
  contenedor quedan ~26 ms de p99 hasta 50 con 4 hilos (en Windows, lo que diga `pinn_latency.json`).
