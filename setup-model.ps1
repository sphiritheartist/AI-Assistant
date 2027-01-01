$ErrorActionPreference = "Stop"

$modelName = "sherpa-onnx-streaming-zipformer-en-2023-06-21"
$modelsPath = Join-Path $PSScriptRoot "models"
$modelPath = Join-Path $modelsPath $modelName
$speakerModelPath = Join-Path $modelsPath "speaker\nemo_en_titanet_small.onnx"
$whisperModelName = "sherpa-onnx-whisper-base.en"
$whisperModelPath = Join-Path $modelsPath $whisperModelName
$archivePath = Join-Path $modelsPath "$modelName.$([guid]::NewGuid().ToString('N')).tar.bz2"
$downloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$modelName.tar.bz2"
$speakerDownloadUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx"
$whisperBaseUrl = "https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base.en/resolve/main"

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

if (-not ((Test-Path (Join-Path $whisperModelPath "base.en-encoder.int8.onnx")) -and
    (Test-Path (Join-Path $whisperModelPath "base.en-decoder.int8.onnx")) -and
    (Test-Path (Join-Path $whisperModelPath "base.en-tokens.txt")))) {
  Write-Host "Downloading the local English Whisper base refinement model (about 160 MB)..."
  New-Item -ItemType Directory -Path $whisperModelPath -Force | Out-Null
  Invoke-WebRequest -Uri "$whisperBaseUrl/base.en-encoder.int8.onnx" -OutFile (Join-Path $whisperModelPath "base.en-encoder.int8.onnx")
  Invoke-WebRequest -Uri "$whisperBaseUrl/base.en-decoder.int8.onnx" -OutFile (Join-Path $whisperModelPath "base.en-decoder.int8.onnx")
  Invoke-WebRequest -Uri "$whisperBaseUrl/base.en-tokens.txt" -OutFile (Join-Path $whisperModelPath "base.en-tokens.txt")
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
if (-not ((Test-Path (Join-Path $whisperModelPath "base.en-encoder.int8.onnx")) -and
    (Test-Path (Join-Path $whisperModelPath "base.en-decoder.int8.onnx")) -and
    (Test-Path (Join-Path $whisperModelPath "base.en-tokens.txt")))) {
  throw "Whisper refinement model download did not produce the required files in $whisperModelPath."
}
Write-Host "Local streaming speech, Whisper refinement and speaker models are ready."
