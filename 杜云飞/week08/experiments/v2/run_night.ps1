# v2 夜间执行入口：等到 02:00:00 再开跑，08:00 之后不再启动新 run。
# 为什么用「睡眠 + 后台作业」：用户要睡觉，2 点前任何 GPU 活动都会吵到人。
# 这个脚本在 2 点前只做 Start-Sleep，CPU/GPU 占用为 0。
$ErrorActionPreference = 'Continue'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root
$env:PYTHONIOENCODING = 'utf-8'
$env:KMP_DUPLICATE_LIB_OK = 'TRUE'
$py  = 'D:\Programs\Dev\Miniconda3\envs\py312\python.exe'
$log = Join-Path $root 'experiments\v2\night.log'

"[{0:yyyy-MM-dd HH:mm:ss}] launcher: armed, sleeping until 02:00" -f (Get-Date) | Out-File $log -Encoding utf8
$target = (Get-Date).Date.AddHours(2)
$wait   = ($target - (Get-Date)).TotalSeconds
if ($wait -gt 0) { Start-Sleep -Seconds ([int]$wait) }

"[{0:HH:mm:ss}] queue start (deadline 08:00)" -f (Get-Date) | Out-File $log -Append -Encoding utf8
& $py experiments/v2/runner.py --plan experiments/v2/plan.json --all --deadline 08:00 *>> $log
"[{0:HH:mm:ss}] queue done exit=$LASTEXITCODE" -f (Get-Date) | Out-File $log -Append -Encoding utf8

# 收尾：最终分析重跑一遍（覆盖 P2 新 ckpt）；失败不影响已有产物
"[{0:HH:mm:ss}] final analysis" -f (Get-Date) | Out-File $log -Append -Encoding utf8
& $py experiments/v2/analyze.py --models experiments/v2/analysis_models.json --outdir experiments/v2/runs/analysis-final --split validation *>> $log
"[{0:HH:mm:ss}] all done exit=$LASTEXITCODE" -f (Get-Date) | Out-File $log -Append -Encoding utf8
