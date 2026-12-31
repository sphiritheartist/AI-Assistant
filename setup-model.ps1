$ErrorActionPreference = "Stop"

$modelName = "sherpa-onnx-streaming-zipformer-en-2023-06-21"
$modelsPath = Join-Path $PSScriptRoot "models"
$modelPath = Join-Path $modelsPath $modelName
$speakerModelPath = Join-Path $modelsPath "speaker\nemo_en_titanet_small.onnx"
$archivePath = Join-Path $modelsPath "$modelName.$([guid]::NewGuid().ToString('N')).tar.bz2"
$downloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$modelName.tar.bz2"
$speakerDownloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx"

New-Item -ItemType Directory -Path $modelsPath -Force | Out-Null
if (-not ((Test-Path (Join-Path $modelPath "tokens.txt")) -and
    (Test-Path (Join-Path $modelPath "encoder-epoch-99-avg-1.int8.onnx")) -and
    (Test-Path (Join-Path $modelPath "decoder-epoch-99-avg-1.int8.onnx")) -and
    (Test-Path (Join-Path $modelPath "joiner-epoch-99-avg-1.int8.onnx")))) {
  Write-Host "Downloading the improved local streaming speech model..."
  Invoke-WebRequest -Uri $downloadUrl -OutFile $archivePath
  try {
    Write-Host "Extracting speech model..."
    tar -xf $archivePath -C $modelsPath
  } finally {
    Remove-Item -LiteralPath $archivePath -Force -ErrorAction SilentlyContinue
  }
}

$speakerDirectory = Split-Path -Parent $speakerModelPath
New-Item -ItemType Directory -Path $speakerDirectory -Force | Out-Null
if (-not (Test-Path $speakerModelPath)) {
  Write-Host "Downloading the local speaker recognition model..."
  Invoke-WebRequest -Uri $speakerDownloadUrl -OutFile $speakerModelPath
}

if (-not (Test-Path $speakerModelPath)) {
  throw "Speaker model download did not produce $speakerModelPath."
}
Write-Host "Local speech and speaker models are ready."
