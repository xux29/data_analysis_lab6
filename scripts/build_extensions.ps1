$ErrorActionPreference = 'Stop'
. "$PSScriptRoot\activate.ps1"
if (-not (Get-Command nvcc.exe -ErrorAction SilentlyContinue)) { throw 'CUDA compiler missing' }
if (-not (Get-Command cl.exe -ErrorAction SilentlyContinue)) { throw 'MSVC compiler missing' }
$env:MAX_JOBS = '2'
$repoRoot = Split-Path $PSScriptRoot -Parent
foreach ($project in @('BiTrack', 'JMODT')) {
    Push-Location "$repoRoot\$project"
    try {
        python setup.py build_ext --inplace
        if ($LASTEXITCODE) { throw "$project extension build failed" }
    } finally { Pop-Location }
}
