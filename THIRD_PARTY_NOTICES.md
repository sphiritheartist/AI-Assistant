# Third-party notices

Sightline's original source code is licensed under MIT. The following bundled models and libraries have separate upstream licenses:

| Component | Use | Upstream license and source |
|---|---|---|
| sherpa-onnx | Local streaming speech recognition and speaker embedding runtime | Apache-2.0 · [project](https://github.com/k2-fsa/sherpa-onnx) |
| Streaming Zipformer English model | Local speech recognition; downloaded by `setup-model.ps1` and bundled in the Windows installer | Apache-2.0 · [model card](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-21) |
| Whisper Base English ONNX model | Local second-pass transcript refinement; downloaded by `setup-model.ps1` and bundled in the Windows installer | MIT · [model card and attribution](https://huggingface.co/csukuangfj/sherpa-onnx-whisper-base.en) |
| NVIDIA NeMo TitaNet Small ONNX model | Local voice enrollment and speaker matching; downloaded by `setup-model.ps1` and bundled in the Windows installer | Apache-2.0 · [NVIDIA NeMo license](https://github.com/NVIDIA/NeMo/blob/main/LICENSE) · [model source](https://huggingface.co/csukuangfj/speaker-embedding-models) |
| OpenCluely Electron v1 | Adapted desktop window management pattern for always-on-top display, OS capture protection, and a global show/hide shortcut in `desktop.js` | Apache-2.0 · [source](https://github.com/TechyCSR/OpenCluely/tree/v1) · full license in `licenses/OPENCLUELY_V1_APACHE_LICENSE` |
| Tesseract.js | Local browser-based OCR engine, loaded only when the user asks a visual question about a shared screen | Apache-2.0 · [project](https://github.com/naptha/tesseract.js) |
| English OCR data | Local English text recognition data for Tesseract.js | MIT · [`@tesseract.js-data/eng`](https://www.npmjs.com/package/@tesseract.js-data/eng) |

The npm dependencies are recorded in `package-lock.json`; their upstream license files are included with the packaged dependencies. Ollama and its chat or vision models are installed or downloaded separately and are not included in the Sightline installer. Check the exact model's upstream license before redistributing it.
