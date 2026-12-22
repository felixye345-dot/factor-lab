$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:POLARS_MAX_THREADS = "6"
$env:MPLCONFIGDIR = "$PWD\.mpl"
$python = ".\.venv\Scripts\python.exe"
if ((Test-Path "outputs\locked.json") -or (Test-Path "data_cache\standard")) {
    throw "Existing research run found. Use fresh output and cache directories to avoid mixing samples."
}
New-Item -ItemType Directory -Force -Path outputs,data_cache | Out-Null
function Invoke-LabStage([string] $Stage) {
    & $python -u "src\$Stage.py"
    if ($LASTEXITCODE -ne 0) { throw "Stage $Stage failed" }
}
foreach ($stage in "base","normalize","align","panel","mine","select_model","backtest","reconcile","charts","audit","base") {
    Invoke-LabStage $stage
}
& .\.venv\Scripts\pytest.exe -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
Invoke-LabStage report
