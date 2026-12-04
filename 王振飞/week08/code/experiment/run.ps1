param(
    [string]$Python = 'D:\miniconda3\envs\py312\python.exe',
    [string]$BertPath = ''
)
$ErrorActionPreference = 'Stop'
$env:PYTHONUTF8 = '1'
Set-Location (Join-Path $PSScriptRoot '..')
if (-not $BertPath) { $BertPath = (Resolve-Path '..\..\week07\code\pretrain_models\bert-base-chinese').Path }
& $Python experiment/prepare.py
if ($LASTEXITCODE -ne 0) { throw 'Preparing data failed.' }
foreach ($dataset in @('bq_corpus','lcqmc')) {
  $data = "experiment/data/$dataset"
  foreach ($arch in @('biencoder','crossencoder')) {
    & $Python "$arch/train.py" --bert_path $BertPath --data_dir $data --tag $dataset --epochs 3 --num_hidden_layers 4 --batch_size 16 --seed 42
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $dataset $arch" }
    $checkpoint = if ($arch -eq 'biencoder') { "outputs/checkpoints/biencoder_cosine_${dataset}_best.pt" } else { "outputs/checkpoints/crossencoder_${dataset}_best.pt" }
    & $Python "$arch/evaluate.py" --bert_path $BertPath --data_dir $data --tag "${dataset}_test" --ckpt $checkpoint --split test --batch_size 32
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed: $dataset $arch" }
  }
}
& $Python experiment/report.py
if ($LASTEXITCODE -ne 0) { throw 'Generating report failed.' }
