# Use this after the lab has started. Only the lab's Qdrant container is recreated.
$ErrorActionPreference = 'Stop'
$composeFile = Join-Path $PSScriptRoot 'compose.yaml'

function Invoke-TicketCompose {
    & docker compose -f $composeFile @args
    if ($LASTEXITCODE) { throw 'The lab Compose command failed.' }
}

$address = Invoke-TicketCompose port api 8000
if ($address -notmatch '^127\.0\.0\.1:\d+$') { throw 'Expected a loopback-only API.' }

foreach ($threshold in '0.50', '0.70', '0.90') {
    $response = Invoke-RestMethod -Uri "http://$address/tickets?threshold=$threshold" -NoProxy -TimeoutSec 10
    $expected = switch ($threshold) {
        '0.50' { 'T2,T3,T4,T5' }
        '0.70' { 'T4,T5' }
        '0.90' { 'T5' }
    }
    if ($response.total -ne 5 -or ($response.urgent -join ',') -ne $expected) {
        throw "Unexpected ticket selection at $threshold."
    }
    Write-Output "Threshold $threshold | $expected"
}

Invoke-TicketCompose exec -T api python check_db.py --create
$before = Invoke-TicketCompose ps -q qdrant
Invoke-TicketCompose up -d --no-deps --force-recreate qdrant
$after = Invoke-TicketCompose ps -q qdrant
if (-not $before -or -not $after -or $before -eq $after) {
    throw 'Could not verify that Qdrant was recreated.'
}
# This second call cannot create the collection. It must find the existing one.
Invoke-TicketCompose exec -T api python check_db.py
Write-Output 'PASS | Qdrant was replaced and the collection survived.'
