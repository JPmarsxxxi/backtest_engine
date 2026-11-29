# Runs the new-family record (selection/SPEC.md S12) as its own process. Rerun to resume: finished tasks are skipped.
$ErrorActionPreference = "Continue"
$engine2 = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
$results = Join-Path $PSScriptRoot "results"
$workers = if ($args.Count -ge 1) { $args[0] } else { 12 }
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"; $env:NUMBA_NUM_THREADS = "1"
Set-Location $engine2
"started $(Get-Date -Format s) workers=$workers" | Out-File -Append -Encoding utf8 (Join-Path $results "_families_run_status.txt")
python -B -m mc_generators.known_answers.run_record run $results $workers famil 2>&1 | Out-File -Append -Encoding utf8 (Join-Path $results "_families_run_log.txt")
"finished $(Get-Date -Format s) exit=$LASTEXITCODE" | Out-File -Append -Encoding utf8 (Join-Path $results "_families_run_status.txt")
