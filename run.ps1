param([switch]$Reuse)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = (Get-Command python.exe).Source
$extra = @()
if ($Reuse) { $extra += '--reuse' }
& $python -s -E -B -S -X utf8 -u -m src.run @extra
if ($LASTEXITCODE -ne 0) { throw 'Pipeline failure' }
& $python -s -E -B -S -m unittest -v
if ($LASTEXITCODE -ne 0) { throw 'Test failure' }