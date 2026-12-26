param([switch]$Check)

$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$mode = if ($Check) { 'show' } else { 'run' }
Push-Location $PSScriptRoot
try {
    if ($Check) {
        & $python -m catanatron.jax_rl.recipes check
        if ($LASTEXITCODE -ne 0) { throw 'Recipe validation failed' }
    }
    & $python -m catanatron.jax_rl.recipes $mode psro4-v3
    if ($LASTEXITCODE -ne 0) { throw 'Check runs\recipes\psro4-v3\train.log for details' }
} finally {
    Pop-Location
}
