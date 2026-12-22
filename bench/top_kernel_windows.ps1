# Compare one case per fresh Julia process under the same working-set guard
# as the Windows benchmark harness. Run from the repository root.
param(
    [Parameter(Mandatory = $true)][string]$Julia,
    [ValidateSet("l96", "controls")][string]$Group,
    [string]$Batch,
    [string]$Label = "batch"
)

$cases = if ($Batch) {
    $Batch
} elseif ($Group -eq "l96") {
    foreach ($mode in "chordal", "dense") {
        foreach ($n in 128, 256, 512, 1024, 2048) {
            foreach ($toggle in "on", "off") { "l96 $n 2 $toggle $mode" }
        }
    }
} else {
    foreach ($toggle in "on", "off") {
        "l96 12 4 $toggle dense"
        "l96 16 4 $toggle dense"
        "kolmo 4 4 $toggle dense"
        "kolmo 4 4 $toggle signed"
        "ks 8 4 $toggle dense"
        "le 1 2 $toggle signed"
        "cyclic 128 2 $toggle signed"
    }
}

$env:OPENBLAS_NUM_THREADS = "1"
$logs = Join-Path (Get-Location).Path "bench/results/logs"
New-Item -ItemType Directory -Path $logs -Force | Out-Null
foreach ($case in $cases) {
    $name = "top_kernel_" + $(if ($Batch) { $Label } else { $case.Replace(" ", "_") })
    $out = Join-Path $logs "$name.out"
    $err = Join-Path $logs "$name.err"
    $proc = Start-Process -FilePath $Julia -ArgumentList "--compiled-modules=existing --startup-file=no --project=bench --heap-size-hint=4G -t1 bench/top_kernel.jl $case" `
        -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
    $clock = [System.Diagnostics.Stopwatch]::StartNew()
    $peak = 0.0
    $status = "exited"
    while (!$proc.HasExited) {
        $proc.Refresh()
        $peak = [Math]::Max($peak, $proc.PeakWorkingSet64 / 1GB)
        if ($peak -gt 6.7 -or $clock.Elapsed.TotalSeconds -gt 330) {
            $status = if ($peak -gt 6.7) { "memory guard" } else { "time guard" }
            if (!$proc.HasExited) { $proc.Kill() }
            break
        }
        Start-Sleep -Milliseconds 120
    }
    $proc.WaitForExit()
    $peak = [Math]::Max($peak, $proc.PeakWorkingSet64 / 1GB)
    "$case | $status | $($proc.ExitCode) | $([Math]::Round($peak, 3)) | $([Math]::Round($clock.Elapsed.TotalSeconds, 2))"
    Get-Content $out
    Get-Content $err -Tail 8
}
