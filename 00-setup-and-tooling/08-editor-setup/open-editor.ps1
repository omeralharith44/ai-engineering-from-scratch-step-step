[CmdletBinding()]
param(
    [switch]$Install,
    [switch]$Check
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
if (-not (Test-Path -LiteralPath (Join-Path $root '.venv\Scripts\python.exe'))) {
    throw 'Create the project .venv first. See the root README.'
}

$cli = (Get-Command code.cmd -CommandType Application).Source
$base = Join-Path $root '.venv\editor-lab'
$options = @('--user-data-dir', "$base\data", '--extensions-dir', "$base\extensions")
$manifest = Get-Content -Raw -LiteralPath "$root\.vscode\extensions.json" | ConvertFrom-Json

function Get-LabMissingExtensions {
    $installed = & $cli @options --list-extensions
    if ($LASTEXITCODE -ne 0) { throw 'Could not list the lab extensions.' }
    $manifest.recommendations | Where-Object { $_ -notin $installed }
}

$missing = @(Get-LabMissingExtensions)
if ($Install -and $missing.Count) {
    $arguments = foreach ($id in $missing) { '--install-extension'; $id }
    & $cli @options @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Extension installation failed.' }
    $missing = @(Get-LabMissingExtensions)
}

if ($missing.Count) {
    throw "Missing extensions: $($missing -join ', '). Run open-editor.ps1 -Install."
}
Write-Output "Lab extensions installed: $($manifest.recommendations.Count)/$($manifest.recommendations.Count)"
if (-not $Check) {
    & $cli @options --new-window $root "$PSScriptRoot\main.py"
    if ($LASTEXITCODE -ne 0) { throw 'Could not open the workspace.' }
}
