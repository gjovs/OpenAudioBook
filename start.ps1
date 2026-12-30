[CmdletBinding()]
param(
    [int]$Port = 8000,
    [switch]$NoBrowser
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    throw "Ambiente .venv nao encontrado. Execute .\bootstrap.ps1 primeiro."
}
$openFlag = @()
if (-not $NoBrowser) { $openFlag = @("--open") }
& $Py -m app.server --port $Port @openFlag
