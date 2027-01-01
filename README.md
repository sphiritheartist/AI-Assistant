# Sightline

Sightline is a local conversation copilot. It streams microphone audio to a local speech model, keeps a live transcript for follow-up questions, and uses a local chat and vision model. Saved notes live in `data/memories.json`.

## Set up on Windows

1. Install Node.js 22 or later and [Ollama](https://ollama.com/download).
2. Open a terminal in this folder and run `ollama pull qwen2.5:1.5b` if it is missing. For optional screen questions, also run `ollama pull gemma3:4b`. Sightline starts the local `ollama serve` process automatically when it cannot find a running server and the Ollama CLI is available on PATH.
3. Run `.\setup-model.ps1` to download the local streaming speech model, English Whisper refinement model and small speaker model. The streaming model archive is about 500 MB; Whisper adds a one-time download of about 160 MB. Sightline uses Whisper locally to refine each completed transcript while the streaming model supplies immediate partial text.
4. Run `npm install`, then `npm start`.
5. Open `http://127.0.0.1:3000`. Allow microphone access when you select **Start listening**.

## Windows desktop app

Run `npm run desktop` to open Sightline in its own Windows window while developing. Run `npm run desktop:installer` to build a Windows installer in `release/`. The installer bundles the local speech and speaker models; Ollama and `qwen2.5:1.5b` for chat remain installed separately. `gemma3:4b` is optional and only needed for screen questions. Neither requires an API key. Installed desktop notes and history live in the app's Windows user data folder. To move your current web app knowledge, download a backup from the web app and select **Import a backup** in the desktop app.

The desktop window stays above other apps. Press **Alt+Shift+C** or select **Compact overlay** for a small, movable answer view; press it again or choose **Expand** to return to the full app. Press **Alt+Shift+S** to hide or restore Sightline during a call. Sightline also requests operating-system screen-capture protection for its own window; support varies by capture app and Windows version. These controls apply only to the desktop app, not the browser version.

### Retest checklist

1. Install the latest build and import your backup if the desktop app has no saved notes. Ask **Who am I?** and check that Sightline summarizes your profile and projects instead of returning only your name or one detail.
2. Select **Share screen** before or after starting audio. Check that the Windows source picker opens and that the shared screen appears in Sightline. Then select **Start listening**. If available, include computer audio in the share.
3. Wait for a question. Sightline should show the speaker/transcript and a concise **Suggested reply** without pressing **Ask**. Speak an answer and check that the enrolled voice is labeled **You** rather than triggering another response.
4. Select **Compact overlay** or press **Alt+Shift+C**. Check that the answer remains readable above the meeting window. Press **Alt+Shift+S** to hide and restore Sightline.
5. Share a slide with readable text and ask “read this” or “summarize this slide”; Sightline should use local OCR and the fast chat model. Then ask about a chart or diagram; that visual analysis uses the optional local `gemma3:4b` model.

Sightline does not request camera access. Use **Share screen** when you want it to read a slide, document, chart, or other on-screen content. If your browser or desktop picker offers computer audio, you can include it so Sightline can transcribe meeting participants directly; otherwise it listens through your microphone. Audio and video stay on your computer. For text-focused screen questions, Sightline runs local English OCR in the browser and sends the recognized text to the fast chat model. It sends a screen frame to the local vision model for visual questions or when OCR cannot read enough text. Ordinary questions continue through the faster chat model. The vision model unloads after each visual answer to leave memory available for speech and chat. OCR starts only when you ask a screen question.

Sightline automatically answers detected questions and meeting prompts while it listens. Use **Enroll my voice · 8 sec** to create a local speaker profile. Sightline identifies your enrolled voice in either the microphone or computer-audio stream. It clusters distinct voices from shared computer audio as **Speaker 1**, **Speaker 2**, and so on; short or unclear utterances may remain unassigned. It avoids treating your response as another question just after a different speaker asked one. The voice embedding stays on this device; the enrollment recording is discarded. Use **Forget voice** to remove the profile. Meeting answers lead with a short speakable reply and then give up to three supporting points. It transcribes other speech into the conversation view and appends each transcript, typed question, and answer to a local history archive. Expand **Context sent to model** below an answer to see the notes and conversation excerpts provided to Ollama, including response timing. Choose **Text only** or **Text + voice** below the follow-up box. When voice is enabled, Sightline pauses speech capture while its answer plays, then resumes listening. Type follow-up questions there when needed. Use the visible **What should I know about you?** form to save up to 1,000,000 characters of background or project history per entry. Sightline searches saved text and archived conversations locally for relevant passages and uses relevant work notes to ground meeting answers. Select **Save note** beside any transcript line for details you want available in future sessions. Use **Download a backup** to export your saved knowledge and history.

## Local model details

- Chat: Ollama `qwen2.5:1.5b` (about 1 GB) for quicker live replies. Screen questions optionally use `gemma3:4b` (about 3.4 GB), only when the question calls for visual analysis; it unloads after each visual response. The app warms the chat model when opened, keeps it loaded for 30 minutes after use, and limits chat context to 4K tokens.
- Live transcription: sherpa-onnx streaming Zipformer provides immediate partial text. A local int8 Whisper Base English model then refines completed utterances and adds punctuation. Both run locally on CPU, without an API key; final transcript delivery waits for that refinement.
- Speaker recognition: sherpa-onnx NeMo TitaNet small. It compares each completed utterance with the locally enrolled voice profile; it does not store the enrollment audio.
- Spoken answers use the browser’s available speech synthesis voice.
- No API key or cloud model account is used. The one-time model downloads need internet access; inference works locally afterward.

Saved knowledge and the conversation archive persist in the local `data` folder, which is excluded from Git. Export a backup before moving to another device or reinstalling the app.

## License and third-party components

Sightline's original source code is licensed under the MIT License; see [LICENSE](LICENSE). Bundled model and library licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Ollama and its chat or vision models are installed or downloaded separately and retain their own terms. `package.json` is marked private to prevent accidental publication of the application as an npm package; it does not restrict use of the source under the MIT License.
