# Sightline

Sightline is a local conversation copilot. It streams microphone audio to a local speech model, keeps a live transcript for follow-up questions, and uses a local chat and vision model. Saved notes live in `data/memories.json`.

## Set up on Windows

1. Install Node.js 22 or later and [Ollama](https://ollama.com/download).
2. Open a terminal in this folder and run `ollama pull qwen2.5:1.5b` and `ollama pull gemma3:4b` if either model is missing. Sightline starts the local `ollama serve` process automatically when it cannot find a running server and the Ollama CLI is available on PATH.
3. Run `.\setup-model.ps1` to download the small streaming speech model.
4. Run `npm install`, then `npm start`.
5. Open `http://127.0.0.1:3000`. Allow microphone access when you select **Start listening**.

## Windows desktop app

Run `npm run desktop` to open Sightline in its own Windows window while developing. Run `npm run desktop:installer` to build a Windows installer in `release/`. The installer bundles the local speech model; Ollama, `qwen2.5:1.5b` for chat, and `gemma3:4b` for camera questions remain installed separately on the computer. Neither requires an API key. Installed desktop notes and history live in the app's Windows user data folder. To move your current web app knowledge, download a backup from the web app and select **Import a backup** in the desktop app.

Use **Share camera** only when you want Sightline to answer a visual question. The camera preview remains on your computer; one frame is sent to the local Ollama model with your next question.

Sightline automatically answers detected questions and meeting prompts while it listens; there is no wake phrase or extra ask step. Meeting answers lead with a short speakable reply and then give up to three supporting points. It transcribes other speech into the conversation view and appends each transcript, typed question, and answer to a local history archive. Expand **Context sent to model** below an answer to see the notes and conversation excerpts provided to Ollama, including response timing. Choose **Text only** or **Text + voice** below the follow-up box. When voice is enabled, Sightline pauses speech capture while its answer plays, then resumes listening. Type follow-up questions there when needed. Use the visible **What should I know about you?** form to save up to 1,000,000 characters of background or project history per entry. Sightline searches saved text and archived conversations locally for relevant passages and uses relevant work notes to ground meeting answers. Select **Save note** beside any transcript line for details you want available in future sessions. Use **Download a backup** to export your saved knowledge and history.

## Local model details

- Chat: Ollama `qwen2.5:1.5b` (about 1 GB) for quicker live replies. Camera questions use `gemma3:4b` (about 3.4 GB). The app warms the chat model when opened, keeps it loaded for 30 minutes after use, and limits chat context to 4K tokens.
- Live transcription: sherpa-onnx streaming Zipformer. Its small English-only int8 model runs locally on CPU.
- Spoken answers use the browser’s available speech synthesis voice.
- No API key or cloud model account is used. The one-time model downloads need internet access; inference works locally afterward.

Saved knowledge and the conversation archive persist in the local `data` folder, which is excluded from Git. Export a backup before moving to another device or reinstalling the app.
