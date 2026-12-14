# Dot-source in a PowerShell session. Nothing is written to the user profile.
function Get-LabLoss {
    [CmdletBinding()]
    param([Parameter(Mandatory, ValueFromPipeline)][string]$Line)
    process {
        if ($Line -match '^epoch=[0-9]+ loss=([0-9]+\.[0-9]+)$') {
            [double]::Parse($Matches[1], [System.Globalization.CultureInfo]::InvariantCulture)
        }
    }
}

function Show-LabTail {
    param([Parameter(Mandatory)][string]$Path)
    Get-Content -LiteralPath $Path -Tail 3
}
