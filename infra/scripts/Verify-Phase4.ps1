#Requires -Version 7.0
<#
.SYNOPSIS
    Verifica los criterios de exito de la Fase 4 (PINN, Rule Engine y fusion).

.DESCRIPTION
    Cada criterio recibe uno de estos estados:

        CUMPLIDO          hay evidencia medida y cumple el umbral
        FALLADO           hay evidencia medida y NO cumple el umbral (o la evidencia es
                          incoherente: un run ausente, un hash que no coincide)
        NO MEDIDO         no hay evidencia valida: falta la metrica, la medicion no es
                          del entorno que decide, el pipeline esta desactualizado
        FALLADO ACEPTADO  FALLADO con una medicion concreta que el usuario acepto como
                          limite (solo el criterio 2, ver abajo). Se muestra y se
                          guarda en el informe, pero no bloquea.

    NO MEDIDO no es un fallo y tampoco un exito (la misma regla que Verify-Phase2.ps1 y
    Verify-Phase3.ps1). Ninguna cifra se estima: lo que falta se marca NO MEDIDO.

    Criterios (bloquean el codigo de salida; plan de Fase 4, seccion 10):
        1      Satisfaccion fisica > 99 %         metrics/pinn_physics_metrics.json
               Se recalcula n_satisfied / n_evaluated de la PREDICCION en test (D4-12):
               el `passed` del informe no decide.
        2      Recall CRITICAL > 99,9 %           metrics/pinn_safety_metrics.json
               Se recalcula detected / n de los CRITICAL de test por instante
               (D4-10/11); se publican la cota de Clopper-Pearson del informe y el
               recall por episodio. FALLADO ACEPTADO solo si la medicion es la que se
               acepto (M6-4: 1.813 CRITICAL de test y como mucho 3 sin detectar); una
               medicion peor u otro test vuelven a FALLADO.
        3      Latencia p99 < 50 ms en CPU        metrics/pinn_latency.json
               Decide el peor p99 de las repeticiones con 4 hilos, recalculado desde
               las repeticiones. Exige entorno local-cpu y N >= 10.000 instantes: sin
               fichero, con otro entorno o con menos instantes, NO MEDIDO. Un camino
               que discrepa de la fusion por lotes es FALLADO.
        4      MLflow: todos los runs registrados metrics/pinn_grid.json + mlruns/mlflow.db
               Cada run_id del manifiesto de la rejilla esta en el store, FINISHED y
               con el tag de la rejilla; y hay un run `train` FINISHED (sin tag de
               rejilla) cuyo model_sha256 es el modelo evaluado (inputs de
               pinn_physics_metrics.json). Uno ausente es FALLADO.
        repro  dvc repro de extremo a extremo     dvc status + dvc.lock (+ -FromScratch)
               prepare_sim, train y evaluate declaradas, en dvc.lock y con dvc status
               limpio. Con -FromScratch las rehace en una copia de `git ls-files` y
               compara los hashes de sus salidas con dvc.lock (bit a bit: vale dentro
               de una plataforma; el lock se genera en Windows).

    Entregables de aviso (mismos estados, NO bloquean):
        fase2    Sin regresion de Fase 2: el ultimo informe de Verify-Phase2.ps1 tiene
                 los criterios 2 y 4 CUMPLIDOS (-SkipCluster sale con 2).
        fase3    Sin regresion de Fase 3: el ultimo informe de Verify-Phase3.ps1 sale
                 con 0 y sus 4 criterios CUMPLIDOS.
        explain  metrics/pinn_explain.json existe, con el barrido de nsamples, el top-k
                 y una explicacion por instancia (informativo, fuera de DVC).
        docs     Documentos de la fase presentes y no vacios.

    Los guardias de Fase 2 y 3 se LEEN de sus informes: este script no los ejecuta.

    Codigos de salida:
        0  todos los criterios CUMPLIDOS (o FALLADO ACEPTADO)
        1  algun criterio FALLADO
        2  ninguno FALLADO, pero alguno NO MEDIDO
        3  error interno del verificador (no es un veredicto sobre la Fase 4)

    Informe: tests/results/phase4_verification.json (esta en .gitignore).

    Cuatro capas:
        Capa 1 - Configuracion : parametros, umbrales y rutas
        Capa 2 - Utilidades    : funciones puras que deciden el estado de cada criterio
        Capa 3 - Servicio      : dvc, git y el lector del store de MLflow (Python)
        Capa 4 - Orquestacion  : evalua, imprime, escribe el informe y devuelve el codigo

    Las utilidades comunes con Verify-Phase3.ps1 estan COPIADAS, no compartidas: el
    script de Fase 3 lo ejecutan sus propios tests y no se refactoriza.

.PARAMETER ProjectRoot
    Raiz del repositorio. Por defecto, dos niveles por encima de este script.

.PARAMETER ResultsDir
    Directorio de los informes (relativo a ProjectRoot).

.PARAMETER PythonPath
    Interprete con el que se lee el store de MLflow. Por defecto, el del venv del
    proyecto.

.PARAMETER FromScratch
    Ademas, rehace prepare_sim, train y evaluate (y simulate, de la que dependen) en
    una copia temporal sin dvc.lock y compara los hashes. Tarda lo que esas etapas
    (minutos). Necesita los ficheros nuevos COMMITEADOS: la copia sale de
    `git ls-files`. Nunca toca data/, models/ ni mlruns/ del repositorio.

.EXAMPLE
    .\infra\scripts\Verify-Phase4.ps1
    .\infra\scripts\Verify-Phase4.ps1 -FromScratch
#>

# =============================================================================
# CAPA 1 - CONFIGURACION
# =============================================================================
[CmdletBinding()]
param(
    [string]$ProjectRoot = "",
    [string]$ResultsDir  = "tests/results",
    [string]$PythonPath  = "",
    [switch]$FromScratch
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Estados. NO MEDIDO es ausencia de evidencia, no un fallo.
$StateMet            = "CUMPLIDO"
$StateFailed         = "FALLADO"
$StateNotMeasured    = "NO MEDIDO"
$StateAcceptedFailed = "FALLADO ACEPTADO"

# Codigos de salida.
$ExitMet         = 0
$ExitFailed      = 1
$ExitNotMeasured = 2
$ExitError       = 3

# Umbrales de los criterios (plan de Fase 4, seccion 10; D4-10, D4-12 y D4-15).
$EvaluationSplit    = "test"     # particion evaluada una sola vez
$PhysicsThreshold   = 0.99       # satisfaccion fisica, estrictamente mayor
$RecallThreshold    = 0.999      # recall CRITICAL por instante, estrictamente mayor
$LatencyThresholdMs = 50.0       # p99, estrictamente menor
$LatencyMinInstants = 10000      # N minimo de instantes medidos (D4-15)
$LatencyEnvironment = "local-cpu" # unico entorno que decide
$LatencyThreads     = 4          # hilos que deciden (pinn.num_threads)

# Criterio 2 aceptado como limite medido (M6-4; decision del usuario en F4-M7 y F4-M8):
# 1.810 / 1.813 CRITICAL de test. Solo esa medicion (o una mejor) se acepta.
$AcceptedCriticalTotal  = 1813
$AcceptedCriticalMissed = 3
$AcceptanceReference    = "M6-4: 1.810 / 1.813 = 99,83 %, aceptado como limite medido"

# Evidencia, relativa a ProjectRoot (rutas de la seccion pinn: de params.yaml).
$PhysicsMetricsFile = "metrics/pinn_physics_metrics.json"
$SafetyMetricsFile  = "metrics/pinn_safety_metrics.json"
$LatencyMetricsFile = "metrics/pinn_latency.json"
$ExplainMetricsFile = "metrics/pinn_explain.json"
$GridManifestFile   = "metrics/pinn_grid.json"
$ParamsFile         = "params.yaml"
$ModelFileName      = "model.pt"

# Store de MLflow (pinn.mlflow_tracking_uri = sqlite:///mlruns/mlflow.db).
$MlflowStore      = "mlruns/mlflow.db"
$MlflowExperiment = "reactorguard-pinn"
$GridTagKey       = "grid"
$GridTagValue     = "pinn-lambda"
$ModelShaTagKey   = "model_sha256"
$TrainRunName     = "train"
$FinishedStatus   = "FINISHED"
$ActiveLifecycle  = "active"

# Etapas de DVC de la fase (en orden; simulate las precede y es de la Fase 3).
$PinnStages = @("prepare_sim", "train", "evaluate")

# SHAP (pinn.explain_nsamples y pinn.explain_top_k).
$ExplainNsamples = @("50", "100", "200", "500")
$ExplainTopK     = 3

# Informes, relativos a ResultsDir.
$ReportFile       = "phase4_verification.json"
$Phase2ReportFile = "phase2_verification.json"
$Phase3ReportFile = "phase3_verification.json"

# Entregables.
$Phase2GuardCriteria = @("2", "4")
$Phase3GuardCriteria = @("1", "2", "3", "4")
$RequiredDocs = @(
    "Docs/ReactorGuard_Fase4_Plan.md",
    "Docs/ReactorGuard_Fase4_PINN.md"
)

# =============================================================================
# CAPA 2 - UTILIDADES PURAS (deciden estados; no llaman a ningun programa)
# =============================================================================

function Get-JsonProperty {
    <#
    .SYNOPSIS
        Lee una propiedad de un objeto JSON sin fallar si falta (StrictMode lo haria).
    #>
    [CmdletBinding()]
    param(
        [object]$Object,
        [Parameter(Mandatory)][string]$Name,
        [object]$Default = $null
    )

    if ($null -eq $Object) { return $Default }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property) { return $Default }
    return $property.Value
}

function Test-IsNumber {
    <#
    .SYNOPSIS
        Verdadero si el valor es un numero JSON (no un booleano ni una cadena).
    #>
    [CmdletBinding()]
    param([object]$Value)

    return ($Value -is [double]) -or ($Value -is [int]) -or ($Value -is [long]) -or ($Value -is [decimal])
}

function Format-Number {
    <#
    .SYNOPSIS
        Formatea un numero con punto decimal, independiente de la cultura del sistema.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][double]$Value,
        [string]$Format = "0.####"
    )

    return $Value.ToString($Format, [System.Globalization.CultureInfo]::InvariantCulture)
}

function Resolve-ProjectPath {
    <#
    .SYNOPSIS
        Resuelve una ruta contra la raiz del proyecto si es relativa.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Root,
        [Parameter(Mandatory)][string]$Path
    )

    if ([System.IO.Path]::IsPathRooted($Path)) { return $Path }
    return [System.IO.Path]::GetFullPath((Join-Path $Root $Path))
}

function New-Verdict {
    <#
    .SYNOPSIS
        Construye el veredicto de un criterio o entregable.
    .OUTPUTS
        [ordered] con id, name, blocking, state, detail, evidence y warnings.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Id,
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][bool]$Blocking,
        [Parameter(Mandatory)][string]$State,
        [Parameter(Mandatory)][string]$Detail,
        [System.Collections.IDictionary]$Evidence = @{},
        [string[]]$Warnings = @()
    )

    if ($State -notin @($StateMet, $StateFailed, $StateNotMeasured, $StateAcceptedFailed)) {
        throw "Estado desconocido '$State'."
    }
    return [ordered]@{
        id       = $Id
        name     = $Name
        blocking = $Blocking
        state    = $State
        detail   = $Detail
        evidence = $Evidence
        warnings = @($Warnings)
    }
}

function Read-JsonFile {
    <#
    .SYNOPSIS
        Lee un fichero JSON y distingue ausente, ilegible y correcto.
    .OUTPUTS
        [hashtable] con Found [bool], Data [object], Error [string] y WrittenUtc [datetime].
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Path)

    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return @{ Found = $false; Data = $null; Error = "no existe $Path"; WrittenUtc = $null }
    }
    $written = (Get-Item -LiteralPath $Path).LastWriteTimeUtc
    try {
        $data = Get-Content -LiteralPath $Path -Raw -Encoding UTF8 | ConvertFrom-Json
    }
    catch {
        return @{ Found = $false; Data = $null; Error = "no se pudo parsear ${Path}: $($_.Exception.Message)"; WrittenUtc = $written }
    }
    if ($null -eq $data) {
        return @{ Found = $false; Data = $null; Error = "$Path esta vacio"; WrittenUtc = $written }
    }
    return @{ Found = $true; Data = $data; Error = ""; WrittenUtc = $written }
}

function Get-HeadBase {
    <#
    .SYNOPSIS
        Devuelve un hash de commit sin el sufijo -dirty, o cadena vacia si es desconocido.
    #>
    [CmdletBinding()]
    param([string]$Commit)

    if ([string]::IsNullOrWhiteSpace($Commit) -or $Commit -eq "unknown") { return "" }
    return ($Commit -replace "-dirty$", "")
}

function Get-MissingFields {
    <#
    .SYNOPSIS
        Nombres de `Fields` que faltan en un objeto JSON o que no son numericos.
    #>
    [CmdletBinding()]
    param(
        [object]$Object,
        [Parameter(Mandatory)][string[]]$Fields
    )

    return @($Fields | Where-Object { -not (Test-IsNumber (Get-JsonProperty -Object $Object -Name $_)) })
}

function Format-Percent {
    <#
    .SYNOPSIS
        Fraccion en porcentaje con dos decimales y punto decimal ("99.83").
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][double]$Fraction)

    return Format-Number (100.0 * $Fraction) "0.00"
}

function Get-ModelSha {
    <#
    .SYNOPSIS
        sha256 de model.pt que declara un bloque `inputs` de una metrica, o cadena vacia.
    #>
    [CmdletBinding()]
    param([object]$Document)

    $inputs = Get-JsonProperty -Object $Document -Name "inputs"
    return [string](Get-JsonProperty -Object $inputs -Name $ModelFileName -Default "")
}

function Get-ParamsLambdas {
    <#
    .SYNOPSIS
        lambda_energy y lambda_mass de la seccion pinn: de params.yaml, o $null.
    .DESCRIPTION
        Lee solo las dos claves de primer nivel de la seccion (dos espacios de
        sangria), sin un parser de YAML: grid_lambda_* no coincide con el patron.
    #>
    [CmdletBinding()]
    param([AllowEmptyString()][Parameter(Mandatory)][string]$Text)

    $values = @{}
    foreach ($key in @("lambda_energy", "lambda_mass")) {
        if ($Text -notmatch "(?m)^  ${key}:\s*([^\s#]+)") { return $null }
        $parsed = 0.0
        $ok = [double]::TryParse($Matches[1], [System.Globalization.NumberStyles]::Float,
            [System.Globalization.CultureInfo]::InvariantCulture, [ref]$parsed)
        if (-not $ok) { return $null }
        $values[$key] = $parsed
    }
    return $values
}

function Resolve-PhysicsVerdict {
    <#
    .SYNOPSIS
        Estado del criterio 1: satisfaccion fisica de la prediccion en test.
    .DESCRIPTION
        La fraccion se recalcula con n_satisfied / n_evaluated del bloque
        prediction.all y se compara con el umbral del SCRIPT: ni el `threshold` ni el
        `passed` del informe deciden. La medicion se publica como referencia.
    .PARAMETER Metrics
        Resultado de Read-JsonFile sobre metrics/pinn_physics_metrics.json.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][hashtable]$Metrics)

    $id = "1"
    $name = "Satisfaccion fisica de la prediccion en test > 99 %"
    $howTo = "Ejecuta .\infra\scripts\Invoke-Pipeline.ps1 -Stage evaluate."

    if (-not $Metrics.Found) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Sin metricas de fisica: $($Metrics.Error). $howTo"
    }
    $split = [string](Get-JsonProperty -Object $Metrics.Data -Name "split" -Default "")
    if ($split -ne $EvaluationSplit) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Las metricas de fisica son de la particion '$split', no de $EvaluationSplit. $howTo"
    }
    $prediction = Get-JsonProperty -Object $Metrics.Data -Name "prediction"
    $all = Get-JsonProperty -Object $prediction -Name "all"
    $missing = @(Get-MissingFields -Object $all -Fields @("n_evaluated", "n_satisfied"))
    if ($missing.Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Metricas invalidas: faltan prediction.all.n_evaluated o n_satisfied ($($missing -join ', '))."
    }
    $evaluated = [long](Get-JsonProperty -Object $all -Name "n_evaluated")
    $satisfied = [long](Get-JsonProperty -Object $all -Name "n_satisfied")
    if ($evaluated -le 0 -or $satisfied -lt 0 -or $satisfied -gt $evaluated) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Metricas incoherentes: $satisfied instantes satisfechos de $evaluated evaluados."
    }
    $fraction = [double]$satisfied / [double]$evaluated
    $met = $fraction -gt $PhysicsThreshold

    $warnings = [System.Collections.Generic.List[string]]::new()
    $reportThreshold = Get-JsonProperty -Object $Metrics.Data -Name "threshold"
    if ((Test-IsNumber $reportThreshold) -and ([double]$reportThreshold -ne $PhysicsThreshold)) {
        $warnings.Add("Las metricas declaran umbral $(Format-Number ([double]$reportThreshold)); se usa $(Format-Number $PhysicsThreshold).")
    }
    $reportPassed = Get-JsonProperty -Object $Metrics.Data -Name "passed"
    if (($reportPassed -is [bool]) -and ($reportPassed -ne $met)) {
        $warnings.Add("Las metricas dicen passed=$reportPassed pero el recalculo da $met; se usa el recalculo.")
    }

    $evidence = [ordered]@{
        n_evaluated  = $evaluated
        n_satisfied  = $satisfied
        satisfaction = $fraction
        threshold    = $PhysicsThreshold
        model_sha256 = (Get-ModelSha -Document $Metrics.Data)
    }
    $notEvaluable = Get-JsonProperty -Object $all -Name "n_not_evaluable"
    $firstOfRun = Get-JsonProperty -Object $notEvaluable -Name "first_of_run"
    if (Test-IsNumber $firstOfRun) { $evidence["not_evaluable_first_of_run"] = [long]$firstOfRun }
    $normal = Get-JsonProperty -Object $prediction -Name "normal"
    $normalText = ""
    if (@(Get-MissingFields -Object $normal -Fields @("n_evaluated", "n_satisfied")).Count -eq 0) {
        $normalEvaluated = [long](Get-JsonProperty -Object $normal -Name "n_evaluated")
        $normalSatisfied = [long](Get-JsonProperty -Object $normal -Name "n_satisfied")
        $evidence["normal_n_evaluated"] = $normalEvaluated
        $evidence["normal_n_satisfied"] = $normalSatisfied
        $normalText = "; normales $normalSatisfied/$normalEvaluated"
    }
    $measurement = Get-JsonProperty -Object (Get-JsonProperty -Object $Metrics.Data -Name "measurement") -Name "all"
    $measured = Get-JsonProperty -Object $measurement -Name "satisfaction"
    $measuredText = ""
    if (Test-IsNumber $measured) {
        $evidence["measurement_satisfaction"] = [double]$measured
        $measuredText = "; la medicion $(Format-Percent ([double]$measured)) % (informativo)"
    }
    $text = "$satisfied/$evaluated instantes de test satisfacen las reglas ($(Format-Percent $fraction) %, " +
        "umbral > $(Format-Number (100 * $PhysicsThreshold) '0') %)$normalText$measuredText"
    $state = if ($met) { $StateMet } else { $StateFailed }
    return New-Verdict -Id $id -Name $name -Blocking $true -State $state -Detail $text `
        -Evidence $evidence -Warnings $warnings
}

function Resolve-SafetyVerdict {
    <#
    .SYNOPSIS
        Estado del criterio 2: recall CRITICAL por instante en test.
    .DESCRIPTION
        El recall se recalcula con detected / n de test.recall.critical. La cota de
        Clopper-Pearson se publica tal como la escribe safety_check (no se recalcula:
        no decide). Por debajo del umbral, FALLADO ACEPTADO si el test tiene los
        $AcceptedCriticalTotal CRITICAL aceptados y como mucho
        $AcceptedCriticalMissed sin detectar; si no, FALLADO.
    .PARAMETER Metrics
        Resultado de Read-JsonFile sobre metrics/pinn_safety_metrics.json.
    .PARAMETER PhysicsModelSha
        sha256 del modelo de pinn_physics_metrics.json (aviso si difiere).
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][hashtable]$Metrics,
        [string]$PhysicsModelSha = ""
    )

    $id = "2"
    $name = "Recall CRITICAL por instante en test > 99,9 %"
    $howTo = "Ejecuta .\infra\scripts\Invoke-Pipeline.ps1 -Stage evaluate."

    if (-not $Metrics.Found) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Sin metricas de seguridad: $($Metrics.Error). $howTo"
    }
    $split = [string](Get-JsonProperty -Object $Metrics.Data -Name "evaluation_split" -Default "")
    $test = Get-JsonProperty -Object $Metrics.Data -Name $EvaluationSplit
    if ($split -ne $EvaluationSplit -or $null -eq $test) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Las metricas de seguridad no evaluan la particion $EvaluationSplit (evaluation_split '$split'). $howTo"
    }
    $recallBlock = Get-JsonProperty -Object $test -Name "recall"
    $critical = Get-JsonProperty -Object $recallBlock -Name "critical"
    $missing = @(Get-MissingFields -Object $critical -Fields @("n", "detected"))
    if ($missing.Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Metricas invalidas: faltan $EvaluationSplit.recall.critical.n o detected ($($missing -join ', '))."
    }
    $total = [long](Get-JsonProperty -Object $critical -Name "n")
    $detected = [long](Get-JsonProperty -Object $critical -Name "detected")
    if ($total -le 0 -or $detected -lt 0 -or $detected -gt $total) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Metricas incoherentes: $detected CRITICAL detectados de $total."
    }
    $recall = [double]$detected / [double]$total
    $missed = $total - $detected

    $warnings = [System.Collections.Generic.List[string]]::new()
    $evidence = [ordered]@{
        critical  = $total
        detected  = $detected
        missed    = $missed
        recall    = $recall
        threshold = $RecallThreshold
    }
    $lower = Get-JsonProperty -Object $critical -Name "recall_lower_bound"
    $lowerText = ""
    if (Test-IsNumber $lower) {
        $evidence["recall_lower_bound"] = [double]$lower
        $confidence = Get-JsonProperty -Object (Get-JsonProperty -Object $Metrics.Data -Name "criterion") -Name "confidence"
        $level = if (Test-IsNumber $confidence) { Format-Number (100 * [double]$confidence) '0' } else { "?" }
        $lowerText = "; cota de Clopper-Pearson al $level % $(Format-Percent ([double]$lower)) %"
    }
    $episodes = Get-JsonProperty -Object $test -Name "episodes"
    $episodeText = ""
    if (@(Get-MissingFields -Object $episodes -Fields @("n", "detected")).Count -eq 0) {
        $episodeTotal = [long](Get-JsonProperty -Object $episodes -Name "n")
        $episodeDetected = [long](Get-JsonProperty -Object $episodes -Name "detected")
        $evidence["episodes"] = $episodeTotal
        $evidence["episodes_detected"] = $episodeDetected
        $episodeText = "; episodios $episodeDetected/$episodeTotal"
        if ($episodeDetected -lt $episodeTotal) {
            $warnings.Add("$($episodeTotal - $episodeDetected) episodios CRITICAL de $episodeTotal sin ninguna alerta.")
        }
    }
    $normal = Get-JsonProperty -Object $recallBlock -Name "normal"
    $normalText = ""
    if (@(Get-MissingFields -Object $normal -Fields @("n", "alerts")).Count -eq 0) {
        $normalTotal = [long](Get-JsonProperty -Object $normal -Name "n")
        $alerts = [long](Get-JsonProperty -Object $normal -Name "alerts")
        $evidence["normal"] = $normalTotal
        $evidence["normal_alerts"] = $alerts
        if ($normalTotal -gt 0) {
            $normalText = "; falsos positivos en normales $alerts/$normalTotal ($(Format-Percent ([double]$alerts / [double]$normalTotal)) %)"
        }
    }
    $feasible = Get-JsonProperty -Object (Get-JsonProperty -Object $Metrics.Data -Name "calibration") -Name "feasible"
    if ($feasible -is [bool]) { $evidence["calibration_feasible"] = $feasible }

    $reportThreshold = Get-JsonProperty -Object (Get-JsonProperty -Object $Metrics.Data -Name "criterion") -Name "recall_threshold"
    if ((Test-IsNumber $reportThreshold) -and ([double]$reportThreshold -ne $RecallThreshold)) {
        $warnings.Add("Las metricas declaran umbral $(Format-Number ([double]$reportThreshold)); se usa $(Format-Number $RecallThreshold).")
    }
    $met = $recall -gt $RecallThreshold
    $reportPassed = Get-JsonProperty -Object $Metrics.Data -Name "passed"
    if (($reportPassed -is [bool]) -and ($reportPassed -ne $met)) {
        $warnings.Add("Las metricas dicen passed=$reportPassed pero el recalculo da $met; se usa el recalculo.")
    }
    $testSha = Get-ModelSha -Document $test
    if ($PhysicsModelSha -and $testSha -and $testSha -ne $PhysicsModelSha) {
        $warnings.Add("pinn_safety_metrics.json evalua otro model.pt que pinn_physics_metrics.json. $howTo")
    }

    $text = "$detected/$total CRITICAL de test detectados ($(Format-Percent $recall) %, umbral > " +
        "$(Format-Number (100 * $RecallThreshold) '0.0') %)$lowerText$episodeText$normalText"
    if ($met) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateMet -Detail $text `
            -Evidence $evidence -Warnings $warnings
    }
    $accepted = ($total -eq $AcceptedCriticalTotal) -and ($missed -le $AcceptedCriticalMissed)
    $evidence["acceptance"] = [ordered]@{
        critical   = $AcceptedCriticalTotal
        max_missed = $AcceptedCriticalMissed
        reference  = $AcceptanceReference
        applies    = $accepted
    }
    if ($accepted) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateAcceptedFailed `
            -Detail "$text. Aceptado ($AcceptanceReference): no bloquea." -Evidence $evidence -Warnings $warnings
    }
    return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
        -Detail "$text. No es la medicion aceptada ($AcceptedCriticalTotal CRITICAL, como mucho $AcceptedCriticalMissed sin detectar)." `
        -Evidence $evidence -Warnings $warnings
}

function Resolve-LatencyVerdict {
    <#
    .SYNOPSIS
        Estado del criterio 3: p99 del camino de un instante con 4 hilos en local-cpu.
    .DESCRIPTION
        El p99 que decide es el PEOR de las repeticiones con $LatencyThreads hilos,
        recalculado desde threads.<hilos>.repeats[].total.p99: ni el `p99_ms` ni el
        `passed` del informe deciden. Una medicion de otro entorno (container), con
        menos de $LatencyMinInstants instantes o de otro modelo es NO MEDIDO; un
        camino cuyas alertas discrepan de la fusion por lotes es FALLADO.
    .PARAMETER Metrics
        Resultado de Read-JsonFile sobre metrics/pinn_latency.json.
    .PARAMETER PhysicsModelSha
        sha256 del modelo evaluado (pinn_physics_metrics.json).
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][hashtable]$Metrics,
        [string]$PhysicsModelSha = ""
    )

    $id = "3"
    $name = "Latencia p99 < 50 ms en CPU (local-cpu, 4 hilos)"
    $howTo = "Ejecuta en Windows, sin carga, python ml/validation/latency_benchmark.py (~13 min)."

    if (-not $Metrics.Found) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Sin medicion de latencia: $($Metrics.Error). $howTo"
    }
    $data = $Metrics.Data
    $environment = [string](Get-JsonProperty -Object $data -Name "environment" -Default "")
    $instants = Get-JsonProperty -Object $data -Name "n_instants"
    $byThreads = Get-JsonProperty -Object (Get-JsonProperty -Object $data -Name "threads") -Name ([string]$LatencyThreads)
    $repeats = @(Get-JsonProperty -Object $byThreads -Name "repeats" -Default @())
    $p99s = [System.Collections.Generic.List[double]]::new()
    foreach ($repeat in $repeats) {
        $value = Get-JsonProperty -Object (Get-JsonProperty -Object $repeat -Name "total") -Name "p99"
        if (Test-IsNumber $value) { $p99s.Add([double]$value) }
    }
    $evidence = [ordered]@{
        environment = $environment
        n_instants  = $(if (Test-IsNumber $instants) { [long]$instants } else { $null })
        threads     = $LatencyThreads
        threshold   = $LatencyThresholdMs
        repeats_p99 = $p99s.ToArray()
    }
    $worst = if ($p99s.Count -gt 0) { ($p99s | Measure-Object -Maximum).Maximum } else { $null }
    if ($null -ne $worst) { $evidence["p99_ms"] = $worst }

    if ($environment -ne $LatencyEnvironment) {
        $measured = if ($null -ne $worst) { " (p99 $(Format-Number $worst '0.0') ms, informativo)" } else { "" }
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "La medicion es del entorno '$environment'$measured; solo decide $LatencyEnvironment. $howTo" `
            -Evidence $evidence
    }
    if (-not (Test-IsNumber $instants) -or [long]$instants -lt $LatencyMinInstants) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "La medicion tiene $instants instantes; hacen falta >= $(Format-Number $LatencyMinInstants '#,0'). $howTo" `
            -Evidence $evidence
    }
    if ($p99s.Count -eq 0 -or $p99s.Count -ne $repeats.Count) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "La medicion no tiene repeticiones validas con $LatencyThreads hilos (threads.$LatencyThreads.repeats[].total.p99). $howTo" `
            -Evidence $evidence
    }
    $modelSha = Get-ModelSha -Document $data
    if ($PhysicsModelSha -and $modelSha -and $modelSha -ne $PhysicsModelSha) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "La latencia se midio con otro model.pt que el evaluado en pinn_physics_metrics.json. $howTo" `
            -Evidence $evidence
    }
    $agreement = Get-JsonProperty -Object $data -Name "agreement"
    $mismatches = Get-JsonProperty -Object $agreement -Name "mismatches"
    if (-not (Test-IsNumber $mismatches)) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "La medicion no publica agreement.mismatches: no se sabe si el camino medido es el que decide. $howTo" `
            -Evidence $evidence
    }
    $evidence["agreement_mismatches"] = [long]$mismatches

    $warnings = [System.Collections.Generic.List[string]]::new()
    $reportP99 = Get-JsonProperty -Object $data -Name "p99_ms"
    if ((Test-IsNumber $reportP99) -and ([double]$reportP99 -ne $worst)) {
        $warnings.Add("El informe dice p99_ms $(Format-Number ([double]$reportP99)) y el peor de las repeticiones con $LatencyThreads hilos es $(Format-Number $worst); se usa el recalculo.")
    }
    $met = $worst -lt $LatencyThresholdMs
    $reportPassed = Get-JsonProperty -Object $data -Name "passed"
    if (($reportPassed -is [bool]) -and ($reportPassed -ne $met)) {
        $warnings.Add("El informe dice passed=$reportPassed pero el recalculo da $met; se usa el recalculo.")
    }

    if ([long]$mismatches -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
            -Detail "El camino de un instante discrepa de la fusion por lotes en $mismatches alertas: lo medido no es lo que decide." `
            -Evidence $evidence -Warnings $warnings
    }
    $text = "p99 $(Format-Number $worst '0.0') ms con $LatencyThreads hilos (peor de $($p99s.Count) repeticiones, " +
        "N = $(Format-Number ([double]$instants) '#,0'), umbral < $(Format-Number $LatencyThresholdMs '0') ms); " +
        "0 discrepancias con la fusion por lotes"
    $state = if ($met) { $StateMet } else { $StateFailed }
    return New-Verdict -Id $id -Name $name -Blocking $true -State $state -Detail $text `
        -Evidence $evidence -Warnings $warnings
}

function Resolve-MlflowVerdict {
    <#
    .SYNOPSIS
        Estado del criterio 4: los runs de la rejilla y el del train estan en el store.
    .DESCRIPTION
        Cada run_id del manifiesto debe estar en el experimento, FINISHED, activo y
        con el tag de la rejilla; un run_id nulo es un run sin registrar. El train
        se identifica por el model_sha256 del modelo evaluado: un run `train`
        FINISHED, activo y sin tag de rejilla. Toda la evidencia de fallo se reune
        antes de decidir; solo sin fallos cuenta lo que falte por medir. Si el
        ganador del manifiesto no es el lambda de params.yaml, se avisa.
    .PARAMETER Manifest
        Resultado de Read-JsonFile sobre metrics/pinn_grid.json.
    .PARAMETER PhysicsModelSha
        sha256 del modelo evaluado (pinn_physics_metrics.json), o vacio si no hay.
    .PARAMETER Probe
        Salida del lector del store (Get-MlflowRuns): objeto con store, experiment y
        runs, o $null.
    .PARAMETER ProbeProblem
        Por que no se pudo leer el store (cuando Probe es $null).
    .PARAMETER Lambdas
        Resultado de Get-ParamsLambdas sobre params.yaml, o $null.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][hashtable]$Manifest,
        [string]$PhysicsModelSha = "",
        [AllowNull()][object]$Probe = $null,
        [string]$ProbeProblem = "",
        [AllowNull()][object]$Lambdas = $null
    )

    $id = "4"
    $name = "MLflow: runs de la rejilla y del train registrados"
    $failures = [System.Collections.Generic.List[string]]::new()
    $unmeasured = [System.Collections.Generic.List[string]]::new()
    $warnings = [System.Collections.Generic.List[string]]::new()
    $evidence = [ordered]@{ store = $MlflowStore; experiment = $MlflowExperiment }

    # Lo que deberia haber.
    $expected = [System.Collections.Generic.List[string]]::new()
    $unregistered = 0
    if (-not $Manifest.Found) {
        $unmeasured.Add("sin manifiesto de la rejilla ($($Manifest.Error); ejecuta python ml/training/grid_search.py en Windows)")
    }
    else {
        $entries = @(Get-JsonProperty -Object $Manifest.Data -Name "runs" -Default @())
        if ($entries.Count -eq 0) {
            $unmeasured.Add("el manifiesto de la rejilla no lista ningun run")
        }
        foreach ($entry in $entries) {
            $runId = [string](Get-JsonProperty -Object $entry -Name "run_id" -Default "")
            if ([string]::IsNullOrWhiteSpace($runId)) { $unregistered++ } else { $expected.Add($runId) }
        }
        if ($unregistered -gt 0) {
            $failures.Add("$unregistered runs del manifiesto sin run_id (no se registraron en MLflow)")
        }
        $declared = Get-JsonProperty -Object $Manifest.Data -Name "n_runs"
        if ((Test-IsNumber $declared) -and [long]$declared -ne $entries.Count) {
            $warnings.Add("El manifiesto declara n_runs=$declared y lista $($entries.Count) runs.")
        }
        $winner = Get-JsonProperty -Object (Get-JsonProperty -Object $Manifest.Data -Name "selection") -Name "winner"
        $winnerEnergy = Get-JsonProperty -Object $winner -Name "lambda_energy"
        $winnerMass = Get-JsonProperty -Object $winner -Name "lambda_mass"
        if ($null -ne $Lambdas -and (Test-IsNumber $winnerEnergy) -and (Test-IsNumber $winnerMass)) {
            $evidence["winner"] = "($(Format-Number ([double]$winnerEnergy) '0.###e+0'), $(Format-Number ([double]$winnerMass) '0.###e+0'))"
            if ([double]$winnerEnergy -ne $Lambdas["lambda_energy"] -or [double]$winnerMass -ne $Lambdas["lambda_mass"]) {
                $warnings.Add("El ganador de la rejilla $($evidence['winner']) no es el lambda de params.yaml " +
                    "($(Format-Number $Lambdas['lambda_energy'] '0.###e+0'), $(Format-Number $Lambdas['lambda_mass'] '0.###e+0')): corrigelo a mano y reentrena.")
            }
        }
        elseif ($null -eq $winner) {
            $warnings.Add("El manifiesto no tiene ganador (selection.winner).")
        }
    }
    if ([string]::IsNullOrWhiteSpace($PhysicsModelSha)) {
        $unmeasured.Add("sin el sha256 del modelo evaluado (pinn_physics_metrics.json) para identificar el run del train")
    }
    $evidence["grid_runs_expected"] = $expected.Count + $unregistered

    # Lo que hay.
    if ($null -eq $Probe) {
        $unmeasured.Add("no se pudo leer el store: $ProbeProblem")
    }
    elseif (-not [bool](Get-JsonProperty -Object $Probe -Name "store" -Default $false)) {
        $unmeasured.Add("no existe el store $MlflowStore (los runs se registran en el store LOCAL)")
    }
    elseif (-not [bool](Get-JsonProperty -Object $Probe -Name "experiment" -Default $false)) {
        $failures.Add("el store no tiene el experimento $MlflowExperiment")
    }
    else {
        $runs = @{}
        foreach ($run in @(Get-JsonProperty -Object $Probe -Name "runs" -Default @())) {
            $runs[[string](Get-JsonProperty -Object $run -Name "run_id")] = $run
        }
        $evidence["store_runs"] = $runs.Count

        $absent = [System.Collections.Generic.List[string]]::new()
        $wrong = [System.Collections.Generic.List[string]]::new()
        foreach ($runId in $expected) {
            if (-not $runs.ContainsKey($runId)) { $absent.Add($runId); continue }
            $run = $runs[$runId]
            $status = [string](Get-JsonProperty -Object $run -Name "status")
            $stage = [string](Get-JsonProperty -Object $run -Name "lifecycle_stage")
            $tag = [string](Get-JsonProperty -Object (Get-JsonProperty -Object $run -Name "tags") -Name $GridTagKey -Default "")
            if ($status -ne $FinishedStatus -or $stage -ne $ActiveLifecycle -or $tag -ne $GridTagValue) {
                $wrong.Add("$runId ($status, $stage, ${GridTagKey}='$tag')")
            }
        }
        $evidence["grid_runs_found"] = $expected.Count - $absent.Count
        if ($absent.Count -gt 0) {
            $failures.Add("$($absent.Count) runs de la rejilla no estan en el store ($($absent[0])...)")
        }
        if ($wrong.Count -gt 0) {
            $failures.Add("runs de la rejilla no FINISHED, borrados o sin el tag ${GridTagKey}=${GridTagValue}: $($wrong -join '; ')")
        }

        if (-not [string]::IsNullOrWhiteSpace($PhysicsModelSha)) {
            $candidates = @($runs.Values | Where-Object {
                    $tags = Get-JsonProperty -Object $_ -Name "tags"
                    ([string](Get-JsonProperty -Object $_ -Name "name") -eq $TrainRunName) -and
                    ([string](Get-JsonProperty -Object $tags -Name $GridTagKey -Default "") -eq "") -and
                    ([string](Get-JsonProperty -Object $tags -Name $ModelShaTagKey -Default "") -eq $PhysicsModelSha)
                })
            $finished = @($candidates | Where-Object {
                    ([string](Get-JsonProperty -Object $_ -Name "status") -eq $FinishedStatus) -and
                    ([string](Get-JsonProperty -Object $_ -Name "lifecycle_stage") -eq $ActiveLifecycle)
                })
            $evidence["train_runs"] = @($finished | ForEach-Object { [string](Get-JsonProperty -Object $_ -Name "run_id") })
            $short = $PhysicsModelSha.Substring(0, [math]::Min(12, $PhysicsModelSha.Length))
            if ($finished.Count -eq 0) {
                $failures.Add("ningun run '$TrainRunName' FINISHED del store registra el modelo evaluado ($ModelShaTagKey $short...)")
            }
        }
    }

    if ($failures.Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
            -Detail (($failures -join "; ") + ".") -Evidence $evidence -Warnings $warnings
    }
    if ($unmeasured.Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Falta evidencia: $($unmeasured -join '; ')." -Evidence $evidence -Warnings $warnings
    }
    $text = "$($expected.Count)/$($expected.Count) runs de la rejilla FINISHED con ${GridTagKey}=$GridTagValue y " +
        "$(@($evidence['train_runs']).Count) run '$TrainRunName' del modelo evaluado en $MlflowStore"
    return New-Verdict -Id $id -Name $name -Blocking $true -State $StateMet -Detail $text `
        -Evidence $evidence -Warnings $warnings
}

function Get-OutputTail {
    <#
    .SYNOPSIS
        Ultimas lineas utiles de la salida de un programa, sin barras de progreso (tqdm).
    #>
    [CmdletBinding()]
    param(
        [AllowEmptyString()][Parameter(Mandatory)][string]$Text,
        [int]$Lines = 8
    )

    $useful = @(($Text -split "\r?\n") | ForEach-Object { $_.Trim() } |
        Where-Object { $_ -and $_ -notmatch '%\||it/s\]|B/s\]' })
    return ($useful | Select-Object -Last $Lines) -join " | "
}

function Get-StageNames {
    <#
    .SYNOPSIS
        Nombres de etapa de un dvc.yaml o dvc.lock (claves de segundo nivel de `stages:`).
    #>
    [CmdletBinding()]
    param([AllowEmptyString()][Parameter(Mandatory)][string]$Text)

    $names = [System.Collections.Generic.List[string]]::new()
    $inStages = $false
    foreach ($line in ($Text -split "\r?\n")) {
        if ($line -match '^stages:\s*$') { $inStages = $true; continue }
        if ($inStages -and $line -match '^\S') { $inStages = $false }
        if ($inStages -and $line -match '^  ([A-Za-z0-9_-]+):\s*$') { $names.Add($Matches[1]) }
    }
    return $names.ToArray()
}

function Get-LockOutputHashes {
    <#
    .SYNOPSIS
        Mapa "etapa:ruta" -> md5 de las salidas registradas en un dvc.lock.
    #>
    [CmdletBinding()]
    param([AllowEmptyString()][Parameter(Mandatory)][string]$Text)

    $hashes = @{}
    $stage = ""
    $inOuts = $false
    $path = ""
    $inStages = $false
    foreach ($line in ($Text -split "\r?\n")) {
        if ($line -match '^stages:\s*$') { $inStages = $true; continue }
        if (-not $inStages) { continue }
        if ($line -match '^  ([A-Za-z0-9_-]+):\s*$') { $stage = $Matches[1]; $inOuts = $false; continue }
        if ($line -match '^    outs:\s*$') { $inOuts = $true; continue }
        # Las entradas de lista de dvc.lock van al mismo nivel que su clave ("    - path:"):
        # solo una clave nueva ("    deps:", "    params:") cierra la seccion de salidas.
        if ($line -match '^    [A-Za-z_]') { $inOuts = $false; continue }
        if (-not $inOuts) { continue }
        if ($line -match '^    - path: (.+?)\s*$') { $path = $Matches[1]; continue }
        if ($path -and $line -match '^\s+md5: (\S+)\s*$') {
            $hashes["${stage}:${path}"] = $Matches[1]
            $path = ""
        }
    }
    return $hashes
}

function Select-StageHashes {
    <#
    .SYNOPSIS
        Filtra un mapa de Get-LockOutputHashes a las salidas de unas etapas.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][hashtable]$Hashes,
        [Parameter(Mandatory)][string[]]$Stages
    )

    $selected = @{}
    foreach ($key in $Hashes.Keys) {
        foreach ($stage in $Stages) {
            if ($key.StartsWith("${stage}:")) { $selected[$key] = $Hashes[$key] }
        }
    }
    return $selected
}

function Compare-LockHashes {
    <#
    .SYNOPSIS
        Salidas cuyo hash difiere entre el dvc.lock del repositorio y el de una copia.
    .OUTPUTS
        [string[]] con "etapa:ruta (esperado X, obtenido Y)"; vacio si coinciden todas.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][hashtable]$Expected,
        [Parameter(Mandatory)][hashtable]$Actual
    )

    $differences = [System.Collections.Generic.List[string]]::new()
    foreach ($key in ($Expected.Keys | Sort-Object)) {
        if (-not $Actual.ContainsKey($key)) {
            $differences.Add("$key (esperado $($Expected[$key]), no se produjo)")
        }
        elseif ($Actual[$key] -ne $Expected[$key]) {
            $differences.Add("$key (esperado $($Expected[$key]), obtenido $($Actual[$key]))")
        }
    }
    return $differences.ToArray()
}

function Get-DvcStatusSummary {
    <#
    .SYNOPSIS
        Clasifica la salida de `dvc status --json` (ya parseada como hashtable).
    .OUTPUTS
        [pscustomobject] con ChangedDeps, OutsModified y OutsMissing (listas de "etapa: ruta").
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][System.Collections.IDictionary]$Status)

    $deps = [System.Collections.Generic.List[string]]::new()
    $modified = [System.Collections.Generic.List[string]]::new()
    $missing = [System.Collections.Generic.List[string]]::new()
    foreach ($stage in $Status.Keys) {
        foreach ($entry in @($Status[$stage])) {
            if ($entry -isnot [System.Collections.IDictionary]) {
                # Cadenas como "always changed": la etapa no es verificable.
                $deps.Add("${stage}: $entry")
                continue
            }
            foreach ($section in $entry.Keys) {
                $items = $entry[$section]
                foreach ($path in $items.Keys) {
                    $label = "${stage}: $path ($($items[$path]))"
                    if ($section -eq "changed deps") { $deps.Add($label) }
                    elseif ($items[$path] -eq "modified") { $modified.Add($label) }
                    else { $missing.Add($label) }
                }
            }
        }
    }
    return [pscustomobject]@{
        ChangedDeps = $deps.ToArray()
        OutsModified = $modified.ToArray()
        OutsMissing = $missing.ToArray()
    }
}

function Resolve-ReproducibilityVerdict {
    <#
    .SYNOPSIS
        Estado del criterio repro sobre prepare_sim, train y evaluate.
    .PARAMETER NotDeclared
        Etapas de la fase que dvc.yaml no declara.
    .PARAMETER NotLocked
        Etapas de la fase que dvc.lock no registra.
    .PARAMETER StatusSummary
        Resultado de Get-DvcStatusSummary para las etapas, o $null si dvc status no se pudo ejecutar.
    .PARAMETER StatusProblem
        Motivo por el que dvc status no se pudo ejecutar (cuando StatusSummary es $null).
    .PARAMETER Scratch
        Resultado de Invoke-FromScratch, o $null si no se pidio.
    #>
    [CmdletBinding()]
    param(
        [AllowEmptyCollection()][string[]]$NotDeclared = @(),
        [AllowEmptyCollection()][string[]]$NotLocked = @(),
        [AllowNull()][object]$StatusSummary,
        [string]$StatusProblem = "",
        [AllowNull()][object]$Scratch = $null
    )

    $id = "repro"
    $stages = $PinnStages -join ", "
    $name = "Reproducibilidad de prepare_sim, train y evaluate"
    $howTo = "Ejecuta .\infra\scripts\Invoke-Pipeline.ps1 -Stage evaluate (nunca dvc repro a pelo) y repite."

    if (@($NotDeclared).Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
            -Detail "dvc.yaml no declara la etapa $(@($NotDeclared) -join ', ')."
    }
    if (@($NotLocked).Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
            -Detail "dvc.lock no registra la etapa $(@($NotLocked) -join ', '): no hay hashes con los que comparar. $howTo"
    }
    if ($null -eq $StatusSummary) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "No se pudo ejecutar dvc status: $StatusProblem"
    }
    if (@($StatusSummary.OutsModified).Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
            -Detail "Salidas que no corresponden a su dvc.lock: $(@($StatusSummary.OutsModified) -join '; '). $howTo"
    }
    if ((@($StatusSummary.ChangedDeps).Count + @($StatusSummary.OutsMissing).Count) -gt 0) {
        $all = @($StatusSummary.ChangedDeps) + @($StatusSummary.OutsMissing)
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
            -Detail "Etapas desactualizadas o sin datos, no demostradas irreproducibles: $($all -join '; '). $howTo"
    }

    $evidence = [ordered]@{ stages = @($PinnStages); dvc_status = "clean"; from_scratch = "not requested" }
    if ($null -eq $Scratch) {
        return New-Verdict -Id $id -Name $name -Blocking $true -State $StateMet `
            -Detail "dvc status de $stages limpio y las etapas estan en dvc.lock (sin -FromScratch)." `
            -Evidence $evidence
    }
    $evidence["from_scratch"] = $Scratch.Status
    switch ($Scratch.Status) {
        "matched" {
            return New-Verdict -Id $id -Name $name -Blocking $true -State $StateMet `
                -Detail "dvc status limpio y la reproduccion desde cero coincide bit a bit: $($Scratch.Detail)" `
                -Evidence $evidence
        }
        "mismatch" {
            return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
                -Detail "La reproduccion desde cero produce salidas distintas: $($Scratch.Detail)" -Evidence $evidence
        }
        "failed" {
            return New-Verdict -Id $id -Name $name -Blocking $true -State $StateFailed `
                -Detail "dvc repro $stages desde cero fallo: $($Scratch.Detail)" -Evidence $evidence
        }
        default {
            return New-Verdict -Id $id -Name $name -Blocking $true -State $StateNotMeasured `
                -Detail "No se pudo completar la reproduccion desde cero: $($Scratch.Detail)" -Evidence $evidence
        }
    }
}

function Resolve-GuardVerdict {
    <#
    .SYNOPSIS
        Estado de un entregable "sin regresion de la Fase N" a partir del informe de su verificador.
    .DESCRIPTION
        Generaliza Resolve-Phase2RegressionVerdict de Verify-Phase3.ps1 (copiada, no
        compartida) a los dos guardias: los criterios pedidos deben estar CUMPLIDOS.
    .PARAMETER Id
        Identificador del entregable (fase2, fase3).
    .PARAMETER Phase
        Numero de la fase guardada.
    .PARAMETER Criteria
        Criterios que deben estar CUMPLIDOS.
    .PARAMETER HowTo
        Como regenerar el informe.
    .PARAMETER Report
        Resultado de Read-JsonFile sobre el informe.
    .PARAMETER HeadCommit
        Commit actual (con -dirty si procede), para avisar de un informe de otro commit.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Id,
        [Parameter(Mandatory)][int]$Phase,
        [Parameter(Mandatory)][string[]]$Criteria,
        [Parameter(Mandatory)][string]$HowTo,
        [Parameter(Mandatory)][hashtable]$Report,
        [string]$HeadCommit = ""
    )

    $name = "Sin regresion de Fase $Phase (criterios $($Criteria -join ', '))"
    if (-not $Report.Found) {
        return New-Verdict -Id $Id -Name $name -Blocking $false -State $StateNotMeasured `
            -Detail "Sin informe de Fase ${Phase}: $($Report.Error). $HowTo"
    }

    $states = @{}
    foreach ($criterion in @(Get-JsonProperty -Object $Report.Data -Name "criteria" -Default @())) {
        $states[[string](Get-JsonProperty -Object $criterion -Name "id")] = [string](Get-JsonProperty -Object $criterion -Name "state")
    }
    $warnings = [System.Collections.Generic.List[string]]::new()
    $commit = [string](Get-JsonProperty -Object $Report.Data -Name "commit" -Default "unknown")
    $headBase = Get-HeadBase -Commit $HeadCommit
    $reportBase = Get-HeadBase -Commit $commit
    if ($headBase -and $reportBase -and -not ($headBase.StartsWith($reportBase) -or $reportBase.StartsWith($headBase))) {
        $warnings.Add("El informe de Fase $Phase es del commit $commit; HEAD es $HeadCommit. $HowTo")
    }

    $evidence = [ordered]@{ commit = $commit }
    $exitCode = Get-JsonProperty -Object $Report.Data -Name "exit_code"
    if (Test-IsNumber $exitCode) { $evidence["exit_code"] = [int]$exitCode }
    $failed = [System.Collections.Generic.List[string]]::new()
    $unknown = [System.Collections.Generic.List[string]]::new()
    foreach ($guard in $Criteria) {
        $state = if ($states.ContainsKey($guard)) { $states[$guard] } else { "" }
        $evidence["criterion_$guard"] = $state
        if ($state -eq $StateFailed) { $failed.Add($guard) }
        elseif ($state -ne $StateMet) { $unknown.Add($guard) }
    }
    if ($failed.Count -gt 0) {
        return New-Verdict -Id $Id -Name $name -Blocking $false -State $StateFailed `
            -Detail "Verify-Phase$Phase.ps1 da FALLADO en el criterio $($failed -join ' y ')." -Evidence $evidence -Warnings $warnings
    }
    if ($unknown.Count -gt 0) {
        return New-Verdict -Id $Id -Name $name -Blocking $false -State $StateNotMeasured `
            -Detail "El informe de Fase $Phase no da CUMPLIDO en el criterio $($unknown -join ' y '). $HowTo" `
            -Evidence $evidence -Warnings $warnings
    }
    return New-Verdict -Id $Id -Name $name -Blocking $false -State $StateMet `
        -Detail "Verify-Phase$Phase.ps1 da CUMPLIDO en los criterios $($Criteria -join ', ')." `
        -Evidence $evidence -Warnings $warnings
}

function Resolve-ExplainVerdict {
    <#
    .SYNOPSIS
        Estado del entregable SHAP: metrics/pinn_explain.json con su forma.
    .DESCRIPTION
        Informativo (fuera de DVC, D4-15): se comprueba que existe, que barre los
        nsamples de params.yaml con coste y acuerdo, que el top-k es el pedido y que
        hay una explicacion por instancia. No mide ni decide nada de la fase.
    .PARAMETER Metrics
        Resultado de Read-JsonFile sobre metrics/pinn_explain.json.
    .PARAMETER PhysicsModelSha
        sha256 del modelo evaluado (aviso si difiere).
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][hashtable]$Metrics,
        [string]$PhysicsModelSha = ""
    )

    $id = "explain"
    $name = "Explicaciones SHAP (pinn_explain.json)"
    $howTo = "Ejecuta en Windows python ml/validation/explain.py."
    if (-not $Metrics.Found) {
        return New-Verdict -Id $id -Name $name -Blocking $false -State $StateNotMeasured `
            -Detail "Sin metricas de SHAP: $($Metrics.Error). $howTo"
    }
    $data = $Metrics.Data
    $problems = [System.Collections.Generic.List[string]]::new()
    $warnings = [System.Collections.Generic.List[string]]::new()

    $sweep = Get-JsonProperty -Object $data -Name "nsamples"
    $settings = if ($null -ne $sweep) { @($sweep.PSObject.Properties | ForEach-Object { $_.Name }) } else { @() }
    if ((@($settings | Sort-Object) -join ",") -ne (@($ExplainNsamples | Sort-Object) -join ",")) {
        $problems.Add("nsamples barridos [$($settings -join ', ')] en lugar de [$($ExplainNsamples -join ', ')]")
    }
    $costs = [ordered]@{}
    foreach ($setting in $settings) {
        $block = Get-JsonProperty -Object $sweep -Name $setting
        $p50 = Get-JsonProperty -Object (Get-JsonProperty -Object $block -Name "cost_ms") -Name "p50"
        $same = Get-JsonProperty -Object (Get-JsonProperty -Object $block -Name "agreement") -Name "same_set"
        if (-not (Test-IsNumber $p50) -or -not (Test-IsNumber $same)) {
            $problems.Add("nsamples $setting sin cost_ms.p50 o agreement.same_set")
            continue
        }
        $costs[$setting] = [double]$p50
    }
    $topK = Get-JsonProperty -Object $data -Name "top_k"
    if (-not (Test-IsNumber $topK) -or [int]$topK -ne $ExplainTopK) {
        $problems.Add("top_k $topK en lugar de $ExplainTopK")
    }
    $instances = Get-JsonProperty -Object (Get-JsonProperty -Object $data -Name "instances") -Name "n"
    $explanations = @(Get-JsonProperty -Object $data -Name "explanations" -Default @())
    if (-not (Test-IsNumber $instances) -or [long]$instances -le 0 -or $explanations.Count -ne [long]$instances) {
        $problems.Add("$($explanations.Count) explicaciones para instances.n = $instances")
    }
    $modelSha = Get-ModelSha -Document $data
    if ($PhysicsModelSha -and $modelSha -and $modelSha -ne $PhysicsModelSha) {
        $warnings.Add("Las explicaciones son de otro model.pt que el evaluado. $howTo")
    }

    $evidence = [ordered]@{ nsamples = @($settings); cost_ms_p50 = $costs; explanations = $explanations.Count }
    if ($problems.Count -gt 0) {
        return New-Verdict -Id $id -Name $name -Blocking $false -State $StateFailed `
            -Detail "pinn_explain.json incompleto: $($problems -join '; ')." -Evidence $evidence -Warnings $warnings
    }
    $text = "$($explanations.Count) explicaciones top-$ExplainTopK; coste p50 " +
        (@($costs.Keys | ForEach-Object { "$(Format-Number $costs[$_] '0.0') ms ($_)" }) -join ", ")
    return New-Verdict -Id $id -Name $name -Blocking $false -State $StateMet -Detail $text `
        -Evidence $evidence -Warnings $warnings
}

function Resolve-DocsVerdict {
    <#
    .SYNOPSIS
        Estado del entregable "documentos de la fase".
    .PARAMETER Sizes
        Ruta relativa -> tamano en bytes, o -1 si el fichero no existe.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][System.Collections.IDictionary]$Sizes)

    $id = "docs"
    $name = "Documentos de la Fase 4"
    $absent = @($Sizes.Keys | Where-Object { $Sizes[$_] -lt 0 } | Sort-Object)
    $empty = @($Sizes.Keys | Where-Object { $Sizes[$_] -eq 0 } | Sort-Object)
    $evidence = [ordered]@{ documents = @($Sizes.Keys | Sort-Object) }
    if (($absent.Count + $empty.Count) -gt 0) {
        $parts = @()
        if ($absent.Count -gt 0) { $parts += "ausentes: $($absent -join ', ')" }
        if ($empty.Count -gt 0) { $parts += "vacios: $($empty -join ', ')" }
        return New-Verdict -Id $id -Name $name -Blocking $false -State $StateFailed `
            -Detail "Documentos $($parts -join '; ')." -Evidence $evidence
    }
    return New-Verdict -Id $id -Name $name -Blocking $false -State $StateMet `
        -Detail "Presentes: $(@($Sizes.Keys | Sort-Object) -join ', ')." -Evidence $evidence
}

function Get-ExitCode {
    <#
    .SYNOPSIS
        Codigo de salida a partir de los criterios que bloquean.
    .OUTPUTS
        [int]: 1 si alguno FALLADO, 2 si alguno NO MEDIDO, 0 si el resto (CUMPLIDO o
        FALLADO ACEPTADO).
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][object[]]$Verdicts)

    $blocking = @($Verdicts | Where-Object { $_.blocking })
    if (@($blocking | Where-Object { $_.state -eq $StateFailed }).Count -gt 0) { return $ExitFailed }
    if (@($blocking | Where-Object { $_.state -eq $StateNotMeasured }).Count -gt 0) { return $ExitNotMeasured }
    return $ExitMet
}

function Get-StateCounts {
    <#
    .SYNOPSIS
        Cuenta veredictos por estado.
    #>
    [CmdletBinding()]
    param([AllowEmptyCollection()][object[]]$Verdicts = @())

    return [ordered]@{
        $StateMet            = @($Verdicts | Where-Object { $_.state -eq $StateMet }).Count
        $StateFailed         = @($Verdicts | Where-Object { $_.state -eq $StateFailed }).Count
        $StateNotMeasured    = @($Verdicts | Where-Object { $_.state -eq $StateNotMeasured }).Count
        $StateAcceptedFailed = @($Verdicts | Where-Object { $_.state -eq $StateAcceptedFailed }).Count
    }
}

function New-ReportDocument {
    <#
    .SYNOPSIS
        Documento JSON del informe de verificacion.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][object[]]$Criteria,
        [Parameter(Mandatory)][object[]]$Deliverables,
        [Parameter(Mandatory)][int]$ExitCode,
        [Parameter(Mandatory)][string]$Commit,
        [Parameter(Mandatory)][string]$GeneratedAt,
        [bool]$Scratch = $false
    )

    return [ordered]@{
        schema_version = 1
        phase          = 4
        generated_at   = $GeneratedAt
        commit         = $Commit
        from_scratch   = $Scratch
        exit_code      = $ExitCode
        summary        = [ordered]@{
            criteria     = (Get-StateCounts -Verdicts $Criteria)
            deliverables = (Get-StateCounts -Verdicts $Deliverables)
        }
        criteria       = @($Criteria)
        deliverables   = @($Deliverables)
    }
}

# =============================================================================
# CAPA 3 - SERVICIO (programas externos; efectos secundarios aislados)
# =============================================================================

function Invoke-Native {
    <#
    .SYNOPSIS
        Ejecuta un programa y devuelve su codigo de salida y su salida combinada.
    .DESCRIPTION
        stderr de un programa no es un error de PowerShell: se mezcla en la salida y
        el exito se decide por el codigo de salida. Un programa ausente devuelve -1.
    .OUTPUTS
        [pscustomobject] con ExitCode y Output.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$FilePath,
        [string[]]$Arguments = @(),
        [string]$WorkingDirectory = ""
    )

    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $global:LASTEXITCODE = 0
    $lines = @()
    $code = 0
    try {
        if ($WorkingDirectory) { Push-Location -LiteralPath $WorkingDirectory }
        try {
            $lines = @(& $FilePath @Arguments 2>&1 | ForEach-Object { "$_" })
            $code = $LASTEXITCODE
        }
        finally {
            if ($WorkingDirectory) { Pop-Location }
        }
    }
    catch {
        $lines = @($_.Exception.Message)
        $code = -1
    }
    finally {
        $ErrorActionPreference = $previous
    }
    return [pscustomobject]@{ ExitCode = $code; Output = ($lines -join "`n") }
}

function Get-GitCommit {
    <#
    .SYNOPSIS
        Commit abreviado de HEAD, con sufijo -dirty si el arbol tiene cambios.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][string]$Root)

    $head = Invoke-Native -FilePath "git" -Arguments @("-C", $Root, "rev-parse", "--short", "HEAD")
    if ($head.ExitCode -ne 0 -or [string]::IsNullOrWhiteSpace($head.Output)) { return "unknown" }
    $status = Invoke-Native -FilePath "git" -Arguments @("-C", $Root, "status", "--porcelain")
    $suffix = if ($status.ExitCode -eq 0 -and -not [string]::IsNullOrWhiteSpace($status.Output)) { "-dirty" } else { "" }
    return "$($head.Output.Trim())$suffix"
}

function Get-MlflowRuns {
    <#
    .SYNOPSIS
        Lee del store sqlite de MLflow los runs del experimento con sus tags (solo lectura).
    .DESCRIPTION
        Abre el store en modo solo lectura con sqlite3 (biblioteca estandar, sin
        importar mlflow ni crear nada) y devuelve, por run del experimento, su
        run_id, nombre, estado, ciclo de vida y los tags pedidos.
    .OUTPUTS
        [pscustomobject] con Probe (objeto con store, experiment y runs, o $null) y Problem.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$StorePath,
        [Parameter(Mandatory)][string]$Experiment,
        [Parameter(Mandatory)][string]$Python,
        [Parameter(Mandatory)][string[]]$TagKeys
    )

    $script = @'
import json
import sqlite3
import sys
from pathlib import Path

store = Path(sys.argv[1])
experiment = sys.argv[2]
keys = {key for key in sys.argv[3].split(",") if key}
result = {"store": store.is_file(), "experiment": False, "runs": []}
if result["store"]:
    connection = sqlite3.connect(store.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        found = connection.execute(
            "SELECT experiment_id FROM experiments WHERE name = ?", (experiment,)
        ).fetchone()
        if found is not None:
            result["experiment"] = True
            rows = connection.execute(
                "SELECT run_uuid, name, status, lifecycle_stage FROM runs"
                " WHERE experiment_id = ? ORDER BY start_time, run_uuid",
                (found[0],),
            ).fetchall()
            for run_id, name, status, stage in rows:
                tags = connection.execute(
                    "SELECT key, value FROM tags WHERE run_uuid = ?", (run_id,)
                ).fetchall()
                result["runs"].append(
                    {
                        "run_id": run_id,
                        "name": name,
                        "status": status,
                        "lifecycle_stage": stage,
                        "tags": {key: value for key, value in tags if key in keys},
                    }
                )
    finally:
        connection.close()
print(json.dumps(result))
'@
    $file = Join-Path ([System.IO.Path]::GetTempPath()) ("reactorguard-mlflow-probe-" + [guid]::NewGuid().ToString("N") + ".py")
    try {
        Set-Content -LiteralPath $file -Value $script -Encoding UTF8
        $run = Invoke-Native -FilePath $Python -Arguments @($file, $StorePath, $Experiment, ($TagKeys -join ","))
    }
    finally {
        Remove-Item -LiteralPath $file -Force -ErrorAction SilentlyContinue
    }
    if ($run.ExitCode -ne 0) {
        return [pscustomobject]@{ Probe = $null; Problem = "el lector del store fallo: $(Get-OutputTail -Text $run.Output -Lines 3)" }
    }
    $json = ($run.Output -split "\r?\n" | Where-Object { $_.TrimStart().StartsWith("{") } | Select-Object -Last 1)
    try {
        return [pscustomobject]@{ Probe = ($json | ConvertFrom-Json); Problem = "" }
    }
    catch {
        return [pscustomobject]@{ Probe = $null; Problem = "el lector del store no devolvio JSON: $(Get-OutputTail -Text $run.Output -Lines 3)" }
    }
}

function Get-DvcStatus {
    <#
    .SYNOPSIS
        Ejecuta `dvc status <etapas> --json` con el venv del proyecto al principio del PATH.
    .OUTPUTS
        [pscustomobject] con Summary (o $null) y Problem.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Root,
        [Parameter(Mandatory)][string[]]$Stages
    )

    # dvc.exe no activa el venv: anteponer, nunca sustituir (igual que Invoke-Pipeline.ps1).
    $scripts = Join-Path $Root ".venv\Scripts"
    $previousPath = $env:PATH
    if (Test-Path -LiteralPath $scripts) { $env:PATH = "$scripts$([System.IO.Path]::PathSeparator)$env:PATH" }
    try {
        if ($null -eq (Get-Command dvc -ErrorAction SilentlyContinue)) {
            return [pscustomobject]@{ Summary = $null; Problem = "dvc no esta en el PATH (instala el venv con Setup-DevEnv.ps1)." }
        }
        $run = Invoke-Native -FilePath "dvc" -Arguments (@("status") + $Stages + @("--json")) -WorkingDirectory $Root
    }
    finally {
        $env:PATH = $previousPath
    }
    if ($run.ExitCode -ne 0) {
        return [pscustomobject]@{ Summary = $null; Problem = "dvc status devolvio $($run.ExitCode): $($run.Output)" }
    }
    try {
        $parsed = $run.Output | ConvertFrom-Json -AsHashtable
    }
    catch {
        return [pscustomobject]@{ Summary = $null; Problem = "dvc status --json no devolvio JSON: $($run.Output)" }
    }
    if ($null -eq $parsed) { $parsed = @{} }
    return [pscustomobject]@{ Summary = (Get-DvcStatusSummary -Status $parsed); Problem = "" }
}

function Invoke-FromScratch {
    <#
    .SYNOPSIS
        Rehace unas etapas en una copia temporal y compara los hashes de sus salidas.
    .DESCRIPTION
        Copia los ficheros que git sigue (sin dvc.lock ni .dvc), inicializa DVC sin
        SCM y ejecuta `dvc repro --no-run-cache <etapas>`, que rehace tambien las
        etapas de las que dependen (simulate). El train de la copia registra su run
        en el mlruns/ de la copia. Jamas toca data/, models/ ni mlruns/ del
        repositorio: todo ocurre bajo el directorio temporal, que se borra siempre.
    .OUTPUTS
        [pscustomobject] con Status (matched, mismatch, failed, unavailable) y Detail.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Root,
        [Parameter(Mandatory)][string[]]$Stages
    )

    $lockPath = Join-Path $Root "dvc.lock"
    if (-not (Test-Path -LiteralPath $lockPath)) {
        return [pscustomobject]@{ Status = "unavailable"; Detail = "no hay dvc.lock con el que comparar." }
    }
    $expected = Select-StageHashes -Stages $Stages `
        -Hashes (Get-LockOutputHashes -Text (Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8))
    if ($expected.Count -eq 0) {
        return [pscustomobject]@{ Status = "unavailable"; Detail = "dvc.lock no registra salidas de $($Stages -join ', ')." }
    }
    $listing = Invoke-Native -FilePath "git" -Arguments @("-C", $Root, "ls-files")
    if ($listing.ExitCode -ne 0) {
        return [pscustomobject]@{ Status = "unavailable"; Detail = "git ls-files fallo: $($listing.Output)" }
    }

    $scripts = Join-Path $Root ".venv\Scripts"
    # Nombre CORTO a proposito: la run-cache de DVC crea .dvc\cache\runs\xx\<64>\<64> y con un
    # temporal largo la ruta supera MAX_PATH en Windows (WinError 3 tras ejecutar la etapa).
    $temp = Join-Path ([System.IO.Path]::GetTempPath()) ("rg-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    $previousPath = $env:PATH
    $previousPythonPath = $env:PYTHONPATH
    try {
        New-Item -ItemType Directory -Path $temp | Out-Null
        foreach ($relative in ($listing.Output -split "\r?\n" | Where-Object { $_ })) {
            if ($relative -eq "dvc.lock" -or $relative -like ".dvc/*") { continue }
            $source = Join-Path $Root $relative
            if (-not (Test-Path -LiteralPath $source -PathType Leaf)) { continue }
            $target = Join-Path $temp $relative
            New-Item -ItemType Directory -Path (Split-Path -Parent $target) -Force | Out-Null
            Copy-Item -LiteralPath $source -Destination $target
        }

        if (Test-Path -LiteralPath $scripts) { $env:PATH = "$scripts$([System.IO.Path]::PathSeparator)$env:PATH" }
        $env:PYTHONPATH = $temp
        $init = Invoke-Native -FilePath "dvc" -Arguments @("init", "--no-scm", "--quiet") -WorkingDirectory $temp
        if ($init.ExitCode -ne 0) {
            return [pscustomobject]@{ Status = "unavailable"; Detail = "dvc init fallo: $($init.Output)" }
        }
        # --no-run-cache: una etapa con las mismas entradas no debe darse por ejecutada.
        $repro = Invoke-Native -FilePath "dvc" -Arguments (@("repro", "--no-run-cache") + $Stages) -WorkingDirectory $temp
        if ($repro.ExitCode -ne 0) {
            return [pscustomobject]@{ Status = "failed"; Detail = (Get-OutputTail -Text $repro.Output) }
        }
        $newLock = Join-Path $temp "dvc.lock"
        if (-not (Test-Path -LiteralPath $newLock)) {
            return [pscustomobject]@{ Status = "failed"; Detail = "dvc repro no escribio dvc.lock." }
        }
        $actual = Select-StageHashes -Stages $Stages `
            -Hashes (Get-LockOutputHashes -Text (Get-Content -LiteralPath $newLock -Raw -Encoding UTF8))
        $differences = @(Compare-LockHashes -Expected $expected -Actual $actual)
        if ($differences.Count -gt 0) {
            return [pscustomobject]@{ Status = "mismatch"; Detail = ($differences -join "; ") }
        }
        return [pscustomobject]@{ Status = "matched"; Detail = "$($expected.Count) salidas de $($Stages -join ', ') con el mismo hash." }
    }
    finally {
        $env:PATH = $previousPath
        $env:PYTHONPATH = $previousPythonPath
        Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Write-ReportFile {
    <#
    .SYNOPSIS
        Escribe el informe en disco, creando el directorio si hace falta.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][object]$Document
    )

    $parent = Split-Path -Parent $Path
    if (-not (Test-Path -LiteralPath $parent)) { New-Item -ItemType Directory -Path $parent -Force | Out-Null }
    $Document | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $Path -Encoding UTF8
}

# =============================================================================
# CAPA 4 - ORQUESTACION
# =============================================================================

function Invoke-Guarded {
    <#
    .SYNOPSIS
        Evalua un criterio y convierte una excepcion en NO MEDIDO con su motivo.
    .DESCRIPTION
        Que no se pueda medir un criterio no debe impedir medir los demas, ni
        declararlo FALLADO: no hay evidencia, no hay veredicto.
    #>
    [CmdletBinding()]
    param(
        [Parameter(Mandatory)][string]$Id,
        [Parameter(Mandatory)][string]$Name,
        [Parameter(Mandatory)][bool]$Blocking,
        [Parameter(Mandatory)][scriptblock]$Evaluate
    )

    try {
        return (& $Evaluate)
    }
    catch {
        return New-Verdict -Id $Id -Name $Name -Blocking $Blocking -State $StateNotMeasured `
            -Detail "Error al medir: $($_.Exception.Message)"
    }
}

function Write-VerdictLine {
    <#
    .SYNOPSIS
        Imprime un veredicto en una linea con su color y sus avisos.
    #>
    [CmdletBinding()]
    param([Parameter(Mandatory)][object]$Verdict)

    $color = switch ($Verdict.state) {
        $StateMet { "Green" }
        $StateFailed { "Red" }
        $StateAcceptedFailed { "Magenta" }
        default { "Yellow" }
    }
    Write-Host ("  [{0,-16}] {1,-8} {2}" -f $Verdict.state, $Verdict.id, $Verdict.name) -ForegroundColor $color
    Write-Host "                      $($Verdict.detail)" -ForegroundColor Gray
    foreach ($warning in $Verdict.warnings) {
        Write-Host "                      aviso: $warning" -ForegroundColor DarkYellow
    }
}

function Invoke-VerifyPhase4 {
    <#
    .SYNOPSIS
        Punto de entrada: mide, imprime, escribe el informe y devuelve el codigo de salida.
    .OUTPUTS
        [int] 0, 1 o 2 segun los criterios que bloquean.
    #>
    [CmdletBinding()]
    param()

    $root = if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
        [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".." ".."))
    } else {
        [System.IO.Path]::GetFullPath($ProjectRoot)
    }
    $results = Resolve-ProjectPath -Root $root -Path $ResultsDir
    $python = if ([string]::IsNullOrWhiteSpace($PythonPath)) { Join-Path $root ".venv\Scripts\python.exe" } else { $PythonPath }
    $started = Get-Date

    Write-Host ""
    Write-Host "================================================================" -ForegroundColor Cyan
    Write-Host " ReactorGuard - Verificacion de la Fase 4 (PINN y fusion)" -ForegroundColor Cyan
    Write-Host " Raiz: $root" -ForegroundColor Cyan
    Write-Host "================================================================" -ForegroundColor Cyan

    $commit = Get-GitCommit -Root $root
    $physics = Read-JsonFile -Path (Join-Path $root $PhysicsMetricsFile)
    $modelSha = if ($physics.Found) { Get-ModelSha -Document $physics.Data } else { "" }

    # --- Criterio 1 ---
    $criterion1 = Invoke-Guarded -Id "1" -Name "Satisfaccion fisica de la prediccion en test > 99 %" -Blocking $true -Evaluate {
        Resolve-PhysicsVerdict -Metrics $physics
    }

    # --- Criterio 2 ---
    $criterion2 = Invoke-Guarded -Id "2" -Name "Recall CRITICAL por instante en test > 99,9 %" -Blocking $true -Evaluate {
        Resolve-SafetyVerdict -Metrics (Read-JsonFile -Path (Join-Path $root $SafetyMetricsFile)) -PhysicsModelSha $modelSha
    }

    # --- Criterio 3 ---
    $criterion3 = Invoke-Guarded -Id "3" -Name "Latencia p99 < 50 ms en CPU (local-cpu, 4 hilos)" -Blocking $true -Evaluate {
        Resolve-LatencyVerdict -Metrics (Read-JsonFile -Path (Join-Path $root $LatencyMetricsFile)) -PhysicsModelSha $modelSha
    }

    # --- Criterio 4 ---
    Write-Host ""
    Write-Host "[criterio 4] store de MLflow: $MlflowStore" -ForegroundColor Gray
    $criterion4 = Invoke-Guarded -Id "4" -Name "MLflow: runs de la rejilla y del train registrados" -Blocking $true -Evaluate {
        $manifest = Read-JsonFile -Path (Join-Path $root $GridManifestFile)
        $paramsPath = Join-Path $root $ParamsFile
        $lambdas = if (Test-Path -LiteralPath $paramsPath -PathType Leaf) {
            Get-ParamsLambdas -Text (Get-Content -LiteralPath $paramsPath -Raw -Encoding UTF8)
        } else { $null }
        $storePath = Join-Path $root $MlflowStore
        if (-not (Test-Path -LiteralPath $python)) {
            Resolve-MlflowVerdict -Manifest $manifest -PhysicsModelSha $modelSha -Probe $null `
                -ProbeProblem "no existe el interprete $python." -Lambdas $lambdas
        }
        else {
            $runs = Get-MlflowRuns -StorePath $storePath -Experiment $MlflowExperiment -Python $python `
                -TagKeys @($GridTagKey, $ModelShaTagKey)
            Resolve-MlflowVerdict -Manifest $manifest -PhysicsModelSha $modelSha -Probe $runs.Probe `
                -ProbeProblem $runs.Problem -Lambdas $lambdas
        }
    }

    # --- Criterio repro ---
    Write-Host "[repro] dvc status $($PinnStages -join ' ')" -ForegroundColor Gray
    $criterionRepro = Invoke-Guarded -Id "repro" -Name "Reproducibilidad de prepare_sim, train y evaluate" -Blocking $true -Evaluate {
        $yamlPath = Join-Path $root "dvc.yaml"
        if (-not (Test-Path -LiteralPath $yamlPath)) { throw "No existe dvc.yaml en $root." }
        $lockPath = Join-Path $root "dvc.lock"
        $lockText = if (Test-Path -LiteralPath $lockPath) { Get-Content -LiteralPath $lockPath -Raw -Encoding UTF8 } else { "" }
        $declaredNames = @(Get-StageNames -Text (Get-Content -LiteralPath $yamlPath -Raw -Encoding UTF8))
        $lockedNames = @(Get-StageNames -Text $lockText)
        $notDeclared = @($PinnStages | Where-Object { $_ -notin $declaredNames })
        $notLocked = @($PinnStages | Where-Object { $_ -notin $lockedNames })
        $status = if ($notDeclared.Count -eq 0 -and $notLocked.Count -eq 0) { Get-DvcStatus -Root $root -Stages $PinnStages } else { $null }
        $scratch = $null
        if ($FromScratch -and $null -ne $status -and $null -ne $status.Summary) {
            Write-Host "[repro] reproduccion de $($PinnStages -join ', ') desde cero en una copia temporal (minutos)..." -ForegroundColor Gray
            $scratch = Invoke-FromScratch -Root $root -Stages $PinnStages
        }
        Resolve-ReproducibilityVerdict -NotDeclared $notDeclared -NotLocked $notLocked `
            -StatusSummary $(if ($null -ne $status) { $status.Summary } else { $null }) `
            -StatusProblem $(if ($null -ne $status) { $status.Problem } else { "" }) -Scratch $scratch
    }

    # --- Entregables ---
    $phase2 = Invoke-Guarded -Id "fase2" -Name "Sin regresion de Fase 2 (criterios 2, 4)" -Blocking $false -Evaluate {
        Resolve-GuardVerdict -Id "fase2" -Phase 2 -Criteria $Phase2GuardCriteria `
            -HowTo "Ejecuta .\infra\scripts\Verify-Phase2.ps1 -SkipCluster." `
            -Report (Read-JsonFile -Path (Join-Path $results $Phase2ReportFile)) -HeadCommit $commit
    }
    $phase3 = Invoke-Guarded -Id "fase3" -Name "Sin regresion de Fase 3 (criterios 1, 2, 3, 4)" -Blocking $false -Evaluate {
        Resolve-GuardVerdict -Id "fase3" -Phase 3 -Criteria $Phase3GuardCriteria `
            -HowTo "Ejecuta .\infra\scripts\Verify-Phase3.ps1." `
            -Report (Read-JsonFile -Path (Join-Path $results $Phase3ReportFile)) -HeadCommit $commit
    }
    $explain = Invoke-Guarded -Id "explain" -Name "Explicaciones SHAP (pinn_explain.json)" -Blocking $false -Evaluate {
        Resolve-ExplainVerdict -Metrics (Read-JsonFile -Path (Join-Path $root $ExplainMetricsFile)) -PhysicsModelSha $modelSha
    }
    $docs = Invoke-Guarded -Id "docs" -Name "Documentos de la Fase 4" -Blocking $false -Evaluate {
        $sizes = [ordered]@{}
        foreach ($relative in $RequiredDocs) {
            $path = Join-Path $root $relative
            $sizes[$relative] = if (Test-Path -LiteralPath $path -PathType Leaf) { (Get-Item -LiteralPath $path).Length } else { -1 }
        }
        Resolve-DocsVerdict -Sizes $sizes
    }

    $criteria = @($criterion1, $criterion2, $criterion3, $criterion4, $criterionRepro)
    $deliverables = @($phase2, $phase3, $explain, $docs)
    $exitCode = Get-ExitCode -Verdicts $criteria

    Write-Host ""
    Write-Host "CRITERIOS (bloquean el codigo de salida)" -ForegroundColor White
    foreach ($verdict in $criteria) { Write-VerdictLine -Verdict $verdict }
    Write-Host ""
    Write-Host "ENTREGABLES (aviso, no bloquean)" -ForegroundColor White
    foreach ($verdict in $deliverables) { Write-VerdictLine -Verdict $verdict }

    $document = New-ReportDocument -Criteria $criteria -Deliverables $deliverables -ExitCode $exitCode `
        -Commit $commit -GeneratedAt ([DateTime]::UtcNow.ToString("yyyy-MM-ddTHH:mm:ssZ")) -Scratch ([bool]$FromScratch)
    $reportPath = Join-Path $results $ReportFile
    Write-ReportFile -Path $reportPath -Document $document

    $counts = Get-StateCounts -Verdicts $criteria
    $seconds = [math]::Round(((Get-Date) - $started).TotalSeconds, 1)
    Write-Host ""
    Write-Host "================================================================" -ForegroundColor Cyan
    Write-Host (" Criterios: {0} CUMPLIDO, {1} FALLADO ACEPTADO, {2} FALLADO, {3} NO MEDIDO   (salida {4})" -f `
            $counts[$StateMet], $counts[$StateAcceptedFailed], $counts[$StateFailed], $counts[$StateNotMeasured], $exitCode) -ForegroundColor Cyan
    Write-Host " Informe  : $reportPath ($seconds s)" -ForegroundColor Cyan
    Write-Host "================================================================" -ForegroundColor Cyan
    return $exitCode
}

# Punto de entrada. No se ejecuta si el fichero se carga con dot-sourcing (pruebas).
if ($MyInvocation.InvocationName -ne ".") {
    try {
        exit (Invoke-VerifyPhase4)
    }
    catch {
        Write-Host ""
        Write-Host "ERROR del verificador: $($_.Exception.Message)" -ForegroundColor Red
        exit $ExitError
    }
}
