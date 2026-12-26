# 与 scripts/h1_benchmark.py 并行，在单独的 PowerShell 中运行。Ctrl+C 停止。
param([string]$Destination = "output/h1_perf", [int]$Interval = 2)
$ErrorActionPreference = 'Stop'
$directory = New-Item -ItemType Directory -Force -Path $Destination
$device = Join-Path $directory.FullName "device.csv"
$memory = Join-Path $directory.FullName "ram.csv"
if ((Test-Path $device) -or (Test-Path $memory)) {
    throw "请指定新的 -Destination 目录，已有采样记录将保留。"
}
while ($true) {
    $sample = nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv,noheader,nounits -i 0
    Add-Content -LiteralPath $device -Value $sample -Encoding utf8
    # Windows 虚拟环境可能有两层 python.exe，包含实际运行的子进程。
    $workers = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match 'h1_profile_worker\.py|h1_benchmark\.py' } |
        Select-Object -ExpandProperty ProcessId
    if ($workers) {
        $processes = Get-Process -Id $workers -ErrorAction SilentlyContinue
        $mb = ($processes | Measure-Object WorkingSet64 -Sum).Sum / 1MB
        $cpu = ($processes | Measure-Object CPU -Sum).Sum
        $row = "{0},{1},{2},{3}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"),[math]::Round($mb,2),$cpu,($workers -join " ")
        Add-Content -LiteralPath $memory -Value $row -Encoding utf8
    }
    Start-Sleep -Seconds $Interval
}
