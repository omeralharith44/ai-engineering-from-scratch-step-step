# Build the lesson with a second, narrow context for the shared synthetic CSV.
$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot '..\09-data-management\data'
$dataset = (Resolve-Path -LiteralPath $source).Path
$image = 'ai-linux-lab:local'
docker build --build-context "ticketdata=$dataset" --tag $image $PSScriptRoot
if ($LASTEXITCODE -ne 0) { throw 'The Linux lab image build failed.' }

$options = @(
    'run', '--rm', '--network', 'none', '--read-only',
    '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
    '--pids-limit', '64', '--memory', '128m',
    '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777',
    $image
)

docker @options
if ($LASTEXITCODE -ne 0) { throw 'The Linux filesystem or process checks failed.' }

docker @options python -B -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw 'The Linux Python tests failed.' }
