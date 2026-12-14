# Run from PowerShell 7 on Windows. This script owns just one background process.
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
. "$PSScriptRoot\shell_tools.ps1"

$python = (Resolve-Path -LiteralPath "$PSScriptRoot\..\..\.venv\Scripts\python.exe").Path
$program = Join-Path $PSScriptRoot 'main.py'
$work = Join-Path $PSScriptRoot 'work\powershell'
New-Item -ItemType Directory -Path $work -Force | Out-Null

$worker = Start-Process -FilePath $python -PassThru -WindowStyle Hidden `
    -WorkingDirectory $PSScriptRoot -ArgumentList '-B -u main.py simulate --delay 0.02' `
    -RedirectStandardOutput "$work\metrics.log" -RedirectStandardError "$work\events.log"

# Monitor the exact process that this script started.
try {
    $sample = Get-Process -Id $worker.Id -ErrorAction SilentlyContinue
    if ($sample) {
        Write-Output "Background process observed: $($sample.ProcessName)"
    }
    if (-not $worker.WaitForExit(30000)) {
        throw 'The simulated run exceeded its time limit.'
    }
    $worker.WaitForExit()
    if ($worker.ExitCode -ne 0) { throw "Producer exited with $($worker.ExitCode)." }
}
finally {
    if (-not $worker.HasExited) { $worker.Kill() }
    $worker.Dispose()
}

$metrics = "$work\metrics.log"
$count = (Get-Content -LiteralPath $metrics | Get-LabLoss | Measure-Object).Count
if ($count -ne 100) { throw "Unexpected loss count: $count" }
Show-LabTail -Path $metrics
Get-Content -LiteralPath $metrics | & $python -B $program summarize |
    Tee-Object -FilePath "$work\summary.txt"
if ($LASTEXITCODE -ne 0) { throw 'Summary failed.' }

# Save each native exit code before invoking the next native command.
& $python -B $program simulate --fail-at 4 > "$work\partial.log" 2> "$work\failure.log"
$producerExit = $LASTEXITCODE
$partial = (Get-Content -LiteralPath "$work\partial.log" | Get-LabLoss | Measure-Object).Count
Get-Content -LiteralPath "$work\partial.log" | & $python -B $program summarize 2> "$work\rejected.log"
$summaryExit = $LASTEXITCODE
if ($producerExit -ne 3 -or $partial -ne 3 -or $summaryExit -ne 1) {
    throw 'The controlled interruption did not behave as expected.'
}
Write-Output "Interrupted: producer=$producerExit rows=$partial summary=$summaryExit"
Get-Content -LiteralPath "$work\failure.log", "$work\rejected.log" |
    Select-String -Pattern '^ERROR' | ForEach-Object { $_.Line }
