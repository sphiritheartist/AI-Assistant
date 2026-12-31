# Third-party notices

Sightline's original source code is licensed under MIT. The following bundled models and libraries have separate upstream licenses:

| Component | Use | Upstream license and source |
|---|---|---|
| sherpa-onnx | Local streaming speech recognition and speaker embedding runtime | Apache-2.0 · [project](https://github.com/k2-fsa/sherpa-onnx) |
| Streaming Zipformer English model | Local speech recognition; downloaded by `setup-model.ps1` and bundled in the Windows installer | Apache-2.0 · [model card](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-21) |
| NVIDIA NeMo TitaNet Small ONNX model | Local voice enrollment and speaker matching; downloaded by `setup-model.ps1` and bundled in the Windows installer | Apache-2.0 · [NVIDIA NeMo license](https://github.com/NVIDIA/NeMo/blob/main/LICENSE) · [model source](https://huggingface.co/csukuangfj/speaker-embedding-models) |

The npm dependencies are recorded in `package-lock.json`; their upstream license files are included with the packaged dependencies. Ollama and its chat or vision models are installed or downloaded separately and are not included in the Sightline installer. Check the exact model's upstream license before redistributing it.
