$ErrorActionPreference = "Stop"

$modelName = "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
$modelsPath = Join-Path $PSScriptRoot "models"
$modelPath = Join-Path $modelsPath $modelName
$archivePath = Join-Path $modelsPath "$modelName.$([guid]::NewGuid().ToString('N')).tar.bz2"
$downloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$modelName.tar.bz2"

if ((Test-Path (Join-Path $modelPath "tokens.txt")) -and
    (Test-Path (Join-Path $modelPath "encoder-epoch-99-avg-1.int8.onnx")) -and
    (Test-Path (Join-Path $modelPath "decoder-epoch-99-avg-1.onnx")) -and
    (Test-Path (Join-Path $modelPath "joiner-epoch-99-avg-1.int8.onnx"))) {
  Write-Host "Speech model is already installed at $modelPath"
  exit 0
}

New-Item -ItemType Directory -Path $modelsPath -Force | Out-Null
Write-Host "Downloading the small local speech model..."
Invoke-WebRequest -Uri $downloadUrl -OutFile $archivePath
Write-Host "Extracting speech model..."
tar -xf $archivePath -C $modelsPath
$requiredFiles = @(
  "tokens.txt",
  "encoder-epoch-99-avg-1.int8.onnx",
  "decoder-epoch-99-avg-1.onnx",
  "joiner-epoch-99-avg-1.int8.onnx"
)
foreach ($file in $requiredFiles) {
  if (-not (Test-Path (Join-Path $modelPath $file))) {
    throw "Model extraction did not produce $file."
  }
}
Remove-Item -LiteralPath $archivePath
Write-Host "Speech model is ready."
