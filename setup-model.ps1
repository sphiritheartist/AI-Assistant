$ErrorActionPreference = "Stop"

$modelName = "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16"
$modelsPath = Join-Path $PSScriptRoot "models"
$modelPath = Join-Path $modelsPath $modelName
$archivePath = Join-Path $modelsPath "$modelName.$([guid]::NewGuid().ToString('N')).tar.bz2"
$downloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$modelName.tar.bz2"

if (Test-Path (Join-Path $modelPath "tokens.txt")) {
  Write-Host "Speech model is already installed at $modelPath"
  exit 0
}

New-Item -ItemType Directory -Path $modelsPath -Force | Out-Null
Write-Host "Downloading the small local speech model..."
Invoke-WebRequest -Uri $downloadUrl -OutFile $archivePath
Write-Host "Extracting speech model..."
tar -xf $archivePath -C $modelsPath
if (-not (Test-Path (Join-Path $modelPath "tokens.txt"))) {
  throw "Model extraction did not produce the expected files."
}
Remove-Item -LiteralPath $archivePath
Write-Host "Speech model is ready."
