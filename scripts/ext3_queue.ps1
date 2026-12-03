# Stage 2 of the group-dropout study (hypotheses_ext3.yaml): train the 32 runs one at a time and
# evaluate each on the validation split right after it. Before every launch it waits until
# nvidia-smi shows the GPU idle (utilization under 15 percent on three reads 10 s apart), so a
# job of the team is never slowed (-Wait is needed for ExitCode to be filled in); it never touches a process it did not start. A run that
# fails is logged and the queue goes on; nothing is retried for results.
# Usage: powershell -File scripts/ext3_queue.ps1
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:WANDB_MODE = "disabled"
if (-not $env:FLYPRIOR_DATA) { $env:FLYPRIOR_DATA = "C:\Users\skumare\Documents\FlyPrior\data" }
$py = "$repo\.venv\Scripts\python.exe"
$logdir = "$repo\results\logs\ext3"
New-Item -ItemType Directory -Force $logdir | Out-Null
$arms = "C-fly-gd", "C-null-gd", "C-dense-early-gd", "C-dense-late-gd"

function Wait-Idle {
    while ($true) {
        $u = 1..3 | ForEach-Object { [int](& nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits).Trim(); Start-Sleep 10 }
        if (($u | Measure-Object -Maximum).Maximum -lt 15) { return }
        "$(Get-Date -Format s) GPU busy ($($u -join ',') %), waiting" | Out-File "$logdir\gpu_wait.txt" -Append -Encoding ascii
        Start-Sleep 60
    }
}

foreach ($seed in 0..7) {
    foreach ($arm in $arms) {
        $id = "$arm-s$seed"
        if (Test-Path "$repo\results\ext3\val\$id.json") { continue }
        Wait-Idle
        "$(Get-Date -Format s) start $id" | Out-File "$logdir\queue.txt" -Append -Encoding ascii
        $p = Start-Process -FilePath $py -ArgumentList "scripts\train.py arm=$arm seed=$seed post_freeze=true wandb.mode=disabled" -WorkingDirectory $repo -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput "$logdir\$id.train.out" -RedirectStandardError "$logdir\$id.train.err"
        $p.WaitForExit()
        "$(Get-Date -Format s) trained $id exit $($p.ExitCode)" | Out-File "$logdir\queue.txt" -Append -Encoding ascii
        if ($p.ExitCode -ne 0) { continue }
        $q = Start-Process -FilePath $py -ArgumentList "scripts\ext3_val.py results\runs\$id.json" -WorkingDirectory $repo -WindowStyle Hidden -PassThru -Wait -RedirectStandardOutput "$logdir\$id.val.out" -RedirectStandardError "$logdir\$id.val.err"
        $q.WaitForExit()
        "$(Get-Date -Format s) validated $id exit $($q.ExitCode)" | Out-File "$logdir\queue.txt" -Append -Encoding ascii
    }
}
"$(Get-Date -Format s) ALL DONE" | Out-File "$logdir\queue.txt" -Append -Encoding ascii
