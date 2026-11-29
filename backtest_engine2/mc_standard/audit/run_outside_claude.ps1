# Runs what is left of the Stage 6 audit as its own Windows process, one step at a time.
# Finished steps and finished tasks are skipped, so running this again resumes the work.
# Results: mc_standard\audit\results. Progress: results\_outside_log.txt. Outcome: results\_outside_status.txt.
param(
    [Parameter(Mandatory = $true)][string]$Python,
    [int]$Workers = 8,
    [int]$StructureWorkers = 4
)
$ErrorActionPreference = "Stop"

$engine2 = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$repo = Split-Path $engine2 -Parent
$routine = Join-Path (Split-Path $repo -Parent) "backtest-routine"
$results = Join-Path $PSScriptRoot "results"
$log = Join-Path $results "_outside_log.txt"
$status = Join-Path $results "_outside_status.txt"

function Write-Log([string]$text) {
    $os = Get-CimInstance Win32_OperatingSystem
    $line = "{0} [free RAM {1:N1} GB] {2}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), ($os.FreePhysicalMemory / 1MB), $text
    Add-Content -Path $log -Value $line -Encoding utf8
}

function Set-Status([string]$text) {
    Set-Content -Path $status -Value ("{0} {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $text) -Encoding utf8
}

function Invoke-Step([string]$name, [string]$arguments, [string]$output) {
    if ($output -and (Test-Path $output)) {
        Write-Log "SKIP $name (already has a result)"
        return $true
    }
    Write-Log "START $name"
    Set-Status "RUNNING $name"
    & cmd.exe /d /c "`"`"$Python`" -m $arguments >> `"$log`" 2>&1`""
    $code = $LASTEXITCODE
    Write-Log "END $name (exit code $code)"
    return ($code -eq 0)
}

Set-Location $engine2
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:MC_AUDIT_ACCESS_LOG = Join-Path $results "_access_log.txt"

# Keeps the PC from going to sleep while this process lives. No setting is changed, and it ends with the process.
Add-Type -Namespace McAudit -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[void][McAudit.Power]::SetThreadExecutionState([uint32]"0x80000001")

Write-Log "LAUNCHER started, pid $PID, $Workers audit workers"
$failed = @()
try {
    $structure = Join-Path $results "structure_checks.json"
    if (-not (Invoke-Step "structure_checks" "mc_standard.audit.structure_checks `"$structure`" $StructureWorkers" $structure)) { $failed += "structure_checks" }

    $callers = Join-Path $results "connection_callers.json"
    if (-not (Invoke-Step "connection_scan" "mc_standard.audit.connection_scan `"$repo`" `"$routine`" `"$callers`"" $callers)) { $failed += "connection_scan" }

    $oldTests = Join-Path $results "old_tests.json"
    if (-not (Invoke-Step "run_old_tests" "mc_standard.audit.run_old_tests `"$oldTests`"" $oldTests)) { $failed += "run_old_tests" }

    # Always runs, and never carries an output path: it skips finished tasks itself.
    if (-not (Invoke-Step "run_audit" "mc_standard.audit.run_audit run `"$results`" $Workers" "")) { $failed += "run_audit" }
}
catch {
    Write-Log "LAUNCHER ERROR $($_.Exception.Message)"
    $failed += "launcher"
}

if ($failed.Count -eq 0) {
    Write-Log "ALL STEPS FINISHED"
    Set-Status "FINISHED"
    exit 0
}
Write-Log "STOPPED with failed steps: $($failed -join ', ')"
Set-Status "STOPPED failed steps: $($failed -join ', ')"
exit 1
