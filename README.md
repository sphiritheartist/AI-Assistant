# Sightline

Sightline is a local conversation copilot. It streams microphone audio to a local speech model, keeps a live transcript for follow-up questions, and uses a local chat and vision model. Saved notes live in `data/memories.json`.

## Set up on Windows

1. Install Node.js 22 or later and [Ollama](https://ollama.com/download).
2. Open a terminal in this folder and run `ollama pull gemma3:4b`.
3. Run `.\setup-model.ps1` to download the small streaming speech model.
4. Run `npm install`, then `npm start`.
5. Open `http://127.0.0.1:3000`. Allow microphone access when you select **Start listening**.

Use **Share camera** only when you want Sightline to answer a visual question. The camera preview remains on your computer; one frame is sent to the local Ollama model with your next question.

Sightline automatically answers detected questions while it listens; there is no wake phrase or extra ask step. It transcribes other speech into the conversation view. Type follow-up questions in the box. Use the visible **What should I know about you?** form to save up to 1,000,000 characters of background or project history per entry. Sightline searches saved text locally and puts relevant passages into the model context for each answer. Select **Save note** beside any transcript line for details you want available in future sessions. Saved notes can be reviewed and removed under **Saved notes**.

## Local model details

- Chat and image understanding: Ollama `gemma3:4b` (about 3.4 GB). This machine has 4 GB of GPU memory, so generation may also use system RAM and can be slower than a cloud model. The app keeps context at 8K tokens to limit memory use.
- Live transcription: sherpa-onnx streaming Zipformer. Its small English and Chinese model runs locally on CPU.
- Spoken answers use the browser’s available speech synthesis voice.
- No API key or cloud model account is used. The one-time model downloads need internet access; inference works locally afterward.

The local transcript is kept in the browser session. Only notes explicitly saved by you persist across restarts, in `data/memories.json`.
