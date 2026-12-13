# Run from the repository root. Only the two lesson environments receive NumPy.
$ErrorActionPreference = 'Stop'
$projectPython = Join-Path $PSScriptRoot '..\..\.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) {
    throw 'Create the project .venv first. See the repository quick start.'
}

& $projectPython -B -c "import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else 1)"
if ($LASTEXITCODE) { throw 'Use Python 3.12 through 3.14 for these two locks.' }

foreach ($profileName in 'legacy', 'modern') {
    $environment = Join-Path $PSScriptRoot "$profileName\.venv"
    $lockFile = Join-Path $PSScriptRoot "$profileName.lock"
    if (-not (Test-Path -LiteralPath $environment)) {
        & $projectPython -B -m venv --without-pip $environment
        if ($LASTEXITCODE) { throw "Failed to create the $profileName environment." }
    }

    $interpreter = Join-Path $environment 'Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $interpreter -PathType Leaf)) {
        throw "The $profileName directory already exists without a working interpreter."
    }

    Write-Output "Installing the $profileName lock"
    & $projectPython -B -m pip --python $interpreter --disable-pip-version-check install --retries 1 --no-cache-dir --only-binary=:all: --require-hashes -r $lockFile
    if ($LASTEXITCODE) { throw "The $profileName installation failed." }

    & $projectPython -B -m pip --python $interpreter --disable-pip-version-check check
    if ($LASTEXITCODE) { throw "The $profileName dependency check failed." }
}
