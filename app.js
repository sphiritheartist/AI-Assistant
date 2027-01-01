const startButton = document.querySelector("#startButton");
const stopButton = document.querySelector("#stopButton");
const cameraButton = document.querySelector("#cameraButton");
const cameraPreview = document.querySelector("#cameraPreview");
const cameraFrame = document.querySelector("#cameraFrame");
const statusText = document.querySelector("#statusText");
const statusOrb = document.querySelector("#statusOrb");
const cameraStateText = document.querySelector("#cameraStateText");
const stageHint = document.querySelector("#stageHint");
const listeningText = document.querySelector("#listeningText");
const assistantMood = document.querySelector("#assistantMood");
const conversationBody = document.querySelector("#conversationBody");
const errorBanner = document.querySelector("#errorBanner");
const soundBars = document.querySelector("#soundBars");
const liveChip = document.querySelector("#liveChip");
const frameTime = document.querySelector("#frameTime");
const askForm = document.querySelector("#askForm");
const askInput = document.querySelector("#askInput");
const responseMode = document.querySelector("#responseMode");
const memoryPanel = document.querySelector("#memoryPanel");
const memoryList = document.querySelector("#memoryList");
const memoryCount = document.querySelector("#memoryCount");
const knowledgeForm = document.querySelector("#knowledgeForm");
const knowledgeInput = document.querySelector("#knowledgeInput");
const voiceEnrollButton = document.querySelector("#voiceEnrollButton");
const voiceForgetButton = document.querySelector("#voiceForgetButton");
const voiceStatus = document.querySelector("#voiceStatus");
const topNote = document.querySelector("#topNote");
const compactToggle = document.querySelector("#compactToggle");

if (new URLSearchParams(location.search).has("desktop")) {
  topNote.append(document.createTextNode(" · Alt+Shift+S hides/restores · Alt+Shift+C compact"));
  compactToggle.hidden = false;
  compactToggle.title = "Switch between the full app and the compact overlay (Alt+Shift+C)";
  compactToggle.addEventListener("click", async () => {
    try {
      document.body.classList.toggle("compact-overlay", await window.sightlineDesktop.toggleCompact());
      compactToggle.textContent = document.body.classList.contains("compact-overlay") ? "Expand" : "Compact overlay";
    } catch {
      showError("Could not change the desktop overlay size.");
    }
  });
  window.sightlineDesktop.onCompactMode((compact) => {
    document.body.classList.toggle("compact-overlay", compact);
    compactToggle.textContent = compact ? "Expand" : "Compact overlay";
  });
}

let socket;
let microphone;
let audioContext;
let processor;
let silentGain;
let cameraStream;
let sharedAudioSource;
let sharedAudioProcessor;
let sharedAudioSocket;
let ocrWorkerPromise;
let activeOcrJobs = 0;
let closeOcrWhenIdle = false;
const partialStreams = new Map();
let elapsedTimer;
let startedAt;
let liveTranscript = "";
let history = [];
let thinking = false;
let answerQueue = Promise.resolve();
let assistantSpeaking = false;
let pendingMeetingQuestionUntil = 0;
let answeringMeetingUntil = 0;
responseMode.value = localStorage.getItem("sightline-response-mode") === "text" ? "text" : "both";
responseMode.addEventListener("change", () => {
  localStorage.setItem("sightline-response-mode", responseMode.value);
  if (responseMode.value === "text" && "speechSynthesis" in window) speechSynthesis.cancel();
});

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
}

function appendHistory(kind, text) {
  if (!text?.trim()) return;
  void fetch("/api/history", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ kind, text }),
  }).then((response) => {
    if (!response.ok) showError("Sightline couldn’t save this conversation entry to local history.");
  }).catch(() => showError("Sightline couldn’t reach its local history store."));
}

function addMessage(text, kind = "assistant", saveable = false) {
  const row = document.createElement("div");
  row.className = `message ${kind}-message`;
  if (kind === "assistant") {
    const mark = document.createElement("span");
    mark.className = "message-mark";
    mark.textContent = "✳";
    row.append(mark);
  }
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  row.append(paragraph);
  if (saveable) {
    const save = document.createElement("button");
    save.className = "save-transcript";
    save.type = "button";
    save.textContent = "Save note";
    save.addEventListener("click", () => void saveMemory(text));
    row.append(save);
  }
  conversationBody.append(row);
  conversationBody.scrollTop = conversationBody.scrollHeight;
  return paragraph;
}

function addAnswerContext(answer, sources) {
  const details = document.createElement("details");
  details.className = "answer-context";
  const summary = document.createElement("summary");
  summary.textContent = `Context sent to model · ${sources.length}`;
  details.append(summary);
  if (sources.length) {
    const list = document.createElement("div");
    list.className = "answer-context-list";
    for (const source of sources) {
      const item = document.createElement("section");
      const label = document.createElement("strong");
      const date = source.createdAt ? new Date(source.createdAt).toLocaleDateString() : "";
      label.textContent = date ? `${source.source} · ${date}` : source.source;
      const excerpt = document.createElement("p");
      excerpt.textContent = source.text;
      item.append(label, excerpt);
      list.append(item);
    }
    details.append(list);
  } else {
    const empty = document.createElement("p");
    empty.className = "answer-context-empty";
    empty.textContent = "No saved note or past conversation passage matched. This answer used the question and general knowledge.";
    details.append(empty);
  }
  answer.parentElement.append(details);
  return details;
}

function addAnswerMetrics(answer, metrics) {
  const details = answer.parentElement.querySelector(".answer-context");
  if (!details) return;
  const timing = document.createElement("small");
  const parts = [];
  if (Number.isFinite(metrics.firstTokenMs)) parts.push(`first text ${formatDuration(metrics.firstTokenMs)}`);
  if (Number.isFinite(metrics.modelLoadMs)) parts.push(`model load ${formatDuration(metrics.modelLoadMs)}`);
  if (Number.isFinite(metrics.tokensPerSecond)) parts.push(`${metrics.tokensPerSecond} tokens/sec`);
  if (Number.isFinite(metrics.elapsedMs)) parts.push(`${formatDuration(metrics.elapsedMs)} total`);
  timing.textContent = `Response timing · ${parts.join(" · ")}`;
  timing.className = "answer-timing";
  details.append(timing);
}

function renderAssistantAnswer(answer, text) {
  const normalized = text
    .replace(/^\s*\*\*(SUGGESTED REPLY|SUPPORTING POINTS)\*\*\s*:?[ \t]*$/gim, "$1")
    .replace(/^\s*(SUGGESTED REPLY|SUPPORTING POINTS)\s*:\s*/gim, "$1\n");
  const sections = normalized.match(/^\s*SUGGESTED REPLY\s*:?\s*\r?\n([\s\S]*?)(?:\r?\n\s*SUPPORTING POINTS\s*:?\s*\r?\n([\s\S]*))?\s*$/i);
  if (!sections) {
    answer.textContent = text;
    return text;
  }
  const replyText = sections[1].trim();
  const row = answer.parentElement;
  const context = row.querySelector(".answer-context");
  answer.remove();
  const reply = document.createElement("section");
  reply.className = "answer-section suggested-reply";
  const replyHeading = document.createElement("strong");
  replyHeading.textContent = "Suggested reply";
  const replyBody = document.createElement("p");
  replyBody.textContent = replyText;
  reply.append(replyHeading, replyBody);
  row.insertBefore(reply, context || null);

  const supportText = sections[2]?.trim();
  if (supportText) {
    const supporting = document.createElement("section");
    supporting.className = "answer-section supporting-points";
    const heading = document.createElement("strong");
    heading.textContent = "Supporting points";
    supporting.append(heading);
    const points = supportText.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
    if (points.every((line) => /^(?:[-*•]|\d+[.)])\s+/.test(line))) {
      const list = document.createElement("ul");
      for (const point of points) {
        const item = document.createElement("li");
        item.textContent = point.replace(/^(?:[-*•]|\d+[.)])\s+/, "");
        list.append(item);
      }
      supporting.append(list);
    } else {
      const body = document.createElement("p");
      body.textContent = supportText;
      supporting.append(body);
    }
    row.insertBefore(supporting, context || null);
  }
  return replyText || text;
}

function formatDuration(milliseconds) {
  return milliseconds < 1000 ? `${Math.round(milliseconds)} ms` : `${(milliseconds / 1000).toFixed(1)} s`;
}

function resample(input, fromRate, toRate) {
  if (fromRate === toRate) return new Float32Array(input);
  const ratio = fromRate / toRate;
  const length = Math.floor(input.length / ratio);
  const output = new Float32Array(length);
  for (let i = 0; i < length; i++) {
    const position = i * ratio;
    const left = Math.floor(position);
    const fraction = position - left;
    output[i] = input[left] * (1 - fraction) + (input[Math.min(left + 1, input.length - 1)] || 0) * fraction;
  }
  return output;
}

function soundsLikeQuestion(text) {
  const value = text.trim().replace(/^["'“”‘’\s]+/, "");
  if (/[?？]\s*["'”’)]*$/.test(value)) return true;
  if (/\b(?:walk me (?:through|to) (?:your|my) background|walk me through|talk me through|take me through|tell me about|tell us about|tell me about a time|describe your background|what brought you|what led you|what made you|what is your background|what's your background)\b/i.test(value)) return true;
  return /^(?:(?:what|where|when|why|who|whom|whose|which|how)\s+(?:is|are|am|was|were|do|does|did|can|could|would|will|should|may|might|have|has|had)|(?:what|where|when|why|who|whom|whose|which|how)\s+about|how\s+(?:many|much|long|far|often|old)|is|are|am|was|were|do|does|did|can|could|would|will|should|may|might|have|has|had|anyone|anybody|somebody|someone)\b/i.test(value)
    || /^(?:what about|how about|any thoughts|any feedback|any concerns|quick thoughts|thoughts on|feedback on|your take|your view|your opinion|can you weigh in|can i get your|could i get your|does anyone|can someone|would anyone|tell me|explain|describe|i wonder|i'd like your|i would like your|i'd love to hear|do you know|can you tell me|could you explain)\b/i.test(value);
}

function queueAnswer(question, showQuestion = true, liveMeeting = false) {
  answerQueue = answerQueue.then(() => askSightline(question, showQuestion, liveMeeting)).catch(() => {});
}

function onAudio(data) {
  if (data.type === "ready") {
    statusText.textContent = "Listening · local models";
    statusOrb.classList.add("active");
    assistantMood.textContent = "Keeping up with the conversation";
    listeningText.textContent = "Listening to your microphone. Share screen to include computer audio; enroll your voice to reduce false question triggers.";
    liveChip.classList.add("visible");
    soundBars.classList.add("active");
    cameraButton.disabled = false;
    return;
  }
  const source = data.source || "microphone";
  let partial = partialStreams.get(source);
  if (data.type === "partial") {
    if (!partial) {
      partial = { paragraph: addMessage("", "user"), text: "" };
      partialStreams.set(source, partial);
    }
    partial.paragraph.textContent = data.text;
    conversationBody.scrollTop = conversationBody.scrollHeight;
    partial.text = data.text;
  }
  if (data.type === "final") {
    const text = (data.text || partial?.text || "").trim();
    if (partial?.paragraph.parentElement) partial.paragraph.parentElement.remove();
    partialStreams.delete(source);
    if (!text) return;
    const meetingPrompt = soundsLikeQuestion(text);
    const explicitlyAddressed = /^(?:hey\s+)?sightline\b/i.test(text);
    liveTranscript = `${liveTranscript} ${text}`.trim().slice(-12000);
    appendHistory("transcript", text);
    const transcript = addMessage(text, "user", true);
    const speaker = data.speaker === "you"
      ? "you"
      : source === "computer" ? data.speaker && data.speaker !== "unknown" ? data.speaker : "other" : data.speaker;
    if (speaker && speaker !== "unknown") {
      const label = document.createElement("span");
      label.className = "speaker-label";
      const speakerName = /^speaker-(\d+)$/.exec(speaker);
      const displayName = speaker === "you" ? "You" : speakerName ? `Speaker ${speakerName[1]}` : "Other speaker";
      label.textContent = speaker === "you" ? displayName : meetingPrompt ? `Question · ${displayName.toLowerCase()}` : displayName;
      transcript.parentElement.insertBefore(label, transcript);
    }
    const query = text.replace(/^(?:hey\s+)?sightline[,:\s-]*/i, "").trim();
    if (explicitlyAddressed && /^remember\b/i.test(query)) {
      const note = query.replace(/^remember\b[,:\s-]*/i, "").trim();
      if (note) {
        void saveMemory(note).then((saved) => {
          if (saved) addMessage("I saved that to your local notes.", "assistant");
        });
      }
    } else if (query && explicitlyAddressed) {
      pendingMeetingQuestionUntil = 0;
      answeringMeetingUntil = 0;
      queueAnswer(query, false, false);
    } else {
      const now = Date.now();
      if (speaker !== "you" && speaker !== "unknown" && meetingPrompt) pendingMeetingQuestionUntil = now + 45000;
      const userAnswering = speaker === "you" && now < pendingMeetingQuestionUntil;
      if (userAnswering) {
        pendingMeetingQuestionUntil = 0;
        answeringMeetingUntil = now + 15000;
      } else if (speaker === "you" && now < answeringMeetingUntil) {
        // Keep the rest of the user's answer from being treated as a follow-up question.
      } else if (meetingPrompt) {
        queueAnswer(text, false, true);
      }
    }
  }
  if (data.type === "error") showError(data.message || "Local transcription stopped.");
}

async function startAudioPipeline() {
  microphone = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true }, video: false });
  socket = new WebSocket(`ws://${location.host}/asr`);
  socket.binaryType = "arraybuffer";
  const activeSocket = socket;
  await new Promise((resolve, reject) => {
    let ready = false;
    const timeout = setTimeout(() => reject(new Error("Local speech recognition did not become ready. Restart Sightline and try again.")), 10000);
    activeSocket.addEventListener("error", () => {
      clearTimeout(timeout);
      reject(new Error("Could not connect to local speech recognition. Restart Sightline and try again."));
    }, { once: true });
    activeSocket.addEventListener("close", () => {
      if (!ready) {
        clearTimeout(timeout);
        reject(new Error("Local speech recognition closed before it was ready. Check the speech model and restart Sightline."));
      } else if (socket === activeSocket && microphone) {
        showError("The local speech connection closed. Select Start listening to reconnect.");
        stopListening();
      }
    });
    activeSocket.addEventListener("message", ({ data }) => {
      let event;
      try { event = JSON.parse(data); } catch { return; }
      onAudio(event);
      if (event.type === "ready" && !ready) {
        ready = true;
        clearTimeout(timeout);
        resolve();
      } else if (event.type === "error" && !ready) {
        clearTimeout(timeout);
        reject(new Error(event.message || "Local speech recognition failed to start."));
      }
    });
  });
  audioContext = new AudioContext();
  await audioContext.resume();
  const source = audioContext.createMediaStreamSource(microphone);
  processor = audioContext.createScriptProcessor(4096, 1, 1);
  silentGain = audioContext.createGain();
  silentGain.gain.value = 0;
  processor.onaudioprocess = (event) => {
    if (socket?.readyState !== WebSocket.OPEN) return;
    if (assistantSpeaking) {
      socket.send(new Float32Array(Math.floor(event.inputBuffer.length * 16000 / audioContext.sampleRate)).buffer);
      return;
    }
    const samples = resample(event.inputBuffer.getChannelData(0), audioContext.sampleRate, 16000);
    socket.send(samples.buffer);
  };
  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(audioContext.destination);
}

function releaseCamera() {
  sharedAudioProcessor?.disconnect();
  sharedAudioProcessor = undefined;
  sharedAudioSocket?.close();
  sharedAudioSocket = undefined;
  sharedAudioSource?.disconnect();
  sharedAudioSource = undefined;
  cameraStream?.getTracks().forEach((track) => track.stop());
  cameraStream = undefined;
  if (activeOcrJobs) closeOcrWhenIdle = true;
  else shutdownOcrWorker();
  cameraPreview.srcObject = null;
  cameraFrame.classList.remove("video-active");
  cameraButton.querySelector("span:last-child").textContent = "Share screen";
  cameraStateText.textContent = "Screen not shared";
  stageHint.textContent = "Screen frames are analyzed only when you ask a visual question.";
}

async function toggleCamera() {
  if (cameraStream) {
    releaseCamera();
    return;
  }
  cameraButton.disabled = true;
  try {
    cameraStream = await navigator.mediaDevices.getDisplayMedia({ video: true, audio: true });
    const screenTrack = cameraStream.getVideoTracks()[0];
    if (screenTrack) void screenTrack.applyConstraints({ frameRate: { ideal: 1 } }).catch(() => {});
    const sharedAudioTrack = cameraStream.getAudioTracks()[0];
    if (sharedAudioTrack && audioContext && processor) {
      sharedAudioSocket = new WebSocket(`ws://${location.host}/asr`);
      sharedAudioSocket.binaryType = "arraybuffer";
      sharedAudioSocket.addEventListener("open", () => {
        sharedAudioSocket?.send(JSON.stringify({ type: "source", source: "computer" }));
      }, { once: true });
      sharedAudioSocket.addEventListener("message", ({ data }) => {
        try { onAudio({ ...JSON.parse(data), source: "computer" }); } catch { /* Ignore malformed local speech events. */ }
      });
      sharedAudioSocket.addEventListener("error", () => showError("Computer audio transcription could not connect. Microphone listening is still active."), { once: true });
      sharedAudioProcessor = audioContext.createScriptProcessor(4096, 1, 1);
      sharedAudioProcessor.onaudioprocess = (event) => {
        if (sharedAudioSocket?.readyState !== WebSocket.OPEN) return;
        const samples = assistantSpeaking
          ? new Float32Array(Math.floor(event.inputBuffer.length * 16000 / audioContext.sampleRate))
          : resample(event.inputBuffer.getChannelData(0), audioContext.sampleRate, 16000);
        sharedAudioSocket.send(samples.buffer);
      };
      sharedAudioSource = audioContext.createMediaStreamSource(new MediaStream([sharedAudioTrack]));
      sharedAudioSource.connect(sharedAudioProcessor);
      sharedAudioProcessor.connect(silentGain);
    }
    cameraPreview.srcObject = cameraStream;
    await cameraPreview.play();
    cameraFrame.classList.add("video-active");
    screenTrack?.addEventListener("ended", releaseCamera, { once: true });
    cameraButton.querySelector("span:last-child").textContent = "Stop sharing";
    cameraStateText.textContent = sharedAudioTrack ? "Screen + computer audio · local only" : "Screen shared · local only";
    stageHint.textContent = sharedAudioTrack
      ? "Screen and computer audio stay local. Screen frames are inspected only for visual questions."
      : "Your screen stays local. Ask a visual question when you want Sightline to inspect it.";
  } catch (error) {
    if (cameraStream) releaseCamera();
    const reason = error.message ? ` ${error.message}` : "";
    showError(error.name === "NotAllowedError"
      ? `Screen sharing was cancelled or blocked. Allow screen sharing in app settings, then try again.${reason}`
      : `Could not start screen sharing (${error.name || "unknown error"}).${reason}`);
  } finally {
    cameraButton.disabled = false;
  }
}

function shouldUseVisualContext(question) {
  const text = question.toLowerCase();
  return /\b(screen|screenshot|window|slide|presentation|document|page|chart|graph|diagram|photo|picture|image|visual(?:ly)?|what do you see|what can you see|can you see|what is in|what's in|what is on|what's on|what is this|what's this|what does this say|what does this show|what does it say|what is shown|what's shown|read this|read the screen|summari[sz]e this|analy[sz]e this|explain this|review this|inspect this|describe this|describe the|look at|inspect|based on this|according to this|help me answer this|how should i respond|what should i say|respond to this|on my screen|on the screen|this slide|this page|this document)\b/.test(text);
}

async function getSharedScreenFrame() {
  if (!cameraStream || !cameraPreview.videoWidth) return undefined;
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1600 / cameraPreview.videoWidth);
  canvas.width = Math.round(cameraPreview.videoWidth * scale);
  canvas.height = Math.round(cameraPreview.videoHeight * scale);
  canvas.getContext("2d").drawImage(cameraPreview, 0, 0, canvas.width, canvas.height);
  return { canvas, image: canvas.toDataURL("image/jpeg", 0.9) };
}

function shutdownOcrWorker() {
  const current = ocrWorkerPromise;
  ocrWorkerPromise = undefined;
  closeOcrWhenIdle = false;
  if (current) void current.then((worker) => worker.terminate()).catch(() => {});
}

async function extractSharedScreenText(image) {
  if (!window.Tesseract?.createWorker) throw new Error("Local OCR is unavailable.");
  activeOcrJobs++;
  if (!ocrWorkerPromise) {
    ocrWorkerPromise = window.Tesseract.createWorker("eng", 1, {
      workerPath: "/node_modules/tesseract.js/dist/worker.min.js",
      corePath: "/node_modules/tesseract.js-core",
      langPath: "/node_modules/@tesseract.js-data/eng/4.0.0",
      gzip: true,
      workerBlobURL: false,
    }).catch((error) => {
      ocrWorkerPromise = undefined;
      throw error;
    });
  }
  try {
    const worker = await ocrWorkerPromise;
    const result = await worker.recognize(image);
    return String(result.data.text || "").trim().slice(0, 12000);
  } finally {
    activeOcrJobs--;
    if (closeOcrWhenIdle && !activeOcrJobs) shutdownOcrWorker();
  }
}

function prefersScreenText(question) {
  return /\b(?:read|transcribe|extract (?:the )?text|what does (?:this|it) say|what(?:'s| is) written|summari[sz]e (?:this|the) (?:document|page|slide|screen)|answer (?:the )?questions? from (?:this|the) (?:document|slide|page))\b/i.test(question);
}

async function askSightline(question, showQuestion = true, liveMeeting = false) {
  const trimmed = question.trim();
  if (!trimmed) return;
  thinking = true;
  errorBanner.hidden = true;
  if (showQuestion) addMessage(trimmed, "user");
  if (showQuestion) appendHistory("question", trimmed);
  const answer = addMessage("", "assistant");
  assistantMood.textContent = "Thinking locally";
  answer.textContent = "Connecting to the local model…";
  try {
    const hasVisualQuestion = Boolean(cameraStream && shouldUseVisualContext(trimmed));
    let image = "";
    let screenText = "";
    if (hasVisualQuestion) {
      answer.textContent = "Reading your shared screen locally…";
      const frame = getSharedScreenFrame();
      image = frame?.image || "";
      try {
        if (frame) screenText = await extractSharedScreenText(frame.canvas);
      } catch (error) {
        console.warn("Sightline's local screen OCR failed; trying the vision model.", error.message);
      }
      if (screenText.length >= 8 && prefersScreenText(trimmed)) image = "";
      answer.textContent = image ? "Checking the screen with your local vision model…" : "Answering from local screen text…";
    }
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: trimmed, transcript: liveTranscript, history, image, screenText, liveMeeting }),
    });
    if (!response.ok) {
      const error = await response.json();
      answer.textContent = error.error || "Local model could not answer.";
      return;
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    let fullAnswer = "";
    let contextAdded = false;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const packets = pending.split("\n\n");
      pending = packets.pop() || "";
      for (const packet of packets) {
        const line = packet.split("\n").find((item) => item.startsWith("data: "));
        if (!line) continue;
        const payload = line.slice(6);
        if (payload === "[DONE]") continue;
        const item = JSON.parse(payload);
        if (Array.isArray(item.sources) && !contextAdded) {
          addAnswerContext(answer, item.sources);
          contextAdded = true;
        }
        if (item.metrics) addAnswerMetrics(answer, item.metrics);
        fullAnswer += item.text || "";
        answer.textContent = fullAnswer;
        conversationBody.scrollTop = conversationBody.scrollHeight;
      }
    }
    if (!fullAnswer) answer.textContent = "The local model returned no answer. Try asking again.";
    const spokenReply = fullAnswer ? renderAssistantAnswer(answer, fullAnswer) : "";
    history.push({ role: "user", content: trimmed }, { role: "assistant", content: fullAnswer });
    if (fullAnswer) appendHistory("answer", fullAnswer);
    history = history.slice(-12);
    if (spokenReply && responseMode.value === "both" && "speechSynthesis" in window) {
      const utterance = new SpeechSynthesisUtterance(spokenReply);
      utterance.rate = 1.06;
      assistantSpeaking = true;
      if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "reset" }));
      const resumeListening = () => {
        assistantSpeaking = false;
        if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: "reset" }));
      };
      utterance.onend = resumeListening;
      utterance.onerror = resumeListening;
      speechSynthesis.speak(utterance);
    }
  } catch {
    answer.textContent = "I couldn’t reach the local model. Check that Ollama is running.";
  } finally {
    thinking = false;
    assistantMood.textContent = socket?.readyState === WebSocket.OPEN ? "Here with you" : "Ready to help";
    if (showQuestion && askInput.value.trim() === trimmed) {
      askInput.value = "";
      askInput.focus();
    }
  }
}

async function saveMemory(text) {
  try {
    const response = await fetch("/api/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      showError(error.error || "Could not save that note.");
      return false;
    }
    await loadMemories();
    memoryPanel.hidden = false;
    return true;
  } catch { showError("Could not save the note on this device."); }
  return false;
}

async function loadMemories() {
  const response = await fetch("/api/memory");
  const memories = await response.json();
  memoryCount.textContent = String(memories.length);
  memoryList.replaceChildren();
  for (const entry of memories) {
    const row = document.createElement("div");
    row.className = "memory-row";
    const text = document.createElement("span");
    text.textContent = entry.length > entry.text.length ? `${entry.text}… (${entry.length.toLocaleString()} characters)` : entry.text;
    text.title = "Included in Sightline’s local knowledge search";
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.addEventListener("click", async () => { await fetch(`/api/memory/${entry.id}`, { method: "DELETE" }); await loadMemories(); });
    row.append(text, remove);
    memoryList.append(row);
  }
}

async function checkStatus() {
  try {
    const response = await fetch("/api/status");
    const state = await response.json();
    if (state.ollamaStarting) {
      statusText.textContent = "Starting local Ollama…";
      statusOrb.classList.add("active");
      errorBanner.hidden = true;
      setTimeout(checkStatus, 2000);
      return;
    }
    if (state.warming && state.speech && state.ollama && state.modelLoaded) {
      statusText.textContent = "Warming local chat model…";
      statusOrb.classList.add("active");
      errorBanner.hidden = true;
      setTimeout(checkStatus, 3000);
      return;
    }
    if (!state.speech || !state.ollama || !state.modelLoaded) {
      statusText.textContent = "Setup needed · local models";
      statusOrb.classList.remove("active");
      if (!state.speech) showError("Install the local speech model with setup-model.ps1, then restart Sightline.");
      else if (!state.ollama) showError(state.ollamaStartError ? `Could not start Ollama automatically. Start it with ollama serve. ${state.ollamaStartError}` : "Sightline could not reach Ollama. Start it with ollama serve.");
      else if (!state.modelLoaded) showError(`Ollama is running, but ${state.model} is not installed. In PowerShell, run: ollama pull ${state.model}`);
    } else {
      statusText.textContent = "Ready · local models loaded";
      statusOrb.classList.add("active");
      errorBanner.hidden = true;
    }
  } catch { statusText.textContent = "Local server unavailable"; }
}

async function enrollVoice() {
  if (microphone) {
    showError("Stop listening before enrolling your voice.");
    return;
  }
  voiceEnrollButton.disabled = true;
  voiceForgetButton.disabled = true;
  errorBanner.hidden = true;
  let enrollmentMicrophone;
  let enrollmentContext;
  let enrollmentProcessor;
  let enrollmentGain;
  try {
    enrollmentMicrophone = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: true, autoGainControl: true }, video: false });
    enrollmentContext = new AudioContext();
    await enrollmentContext.resume();
    const source = enrollmentContext.createMediaStreamSource(enrollmentMicrophone);
    enrollmentProcessor = enrollmentContext.createScriptProcessor(4096, 1, 1);
    enrollmentGain = enrollmentContext.createGain();
    enrollmentGain.gain.value = 0;
    const chunks = [];
    let sampleCount = 0;
    enrollmentProcessor.onaudioprocess = (event) => {
      const samples = resample(event.inputBuffer.getChannelData(0), enrollmentContext.sampleRate, 16000);
      chunks.push(samples);
      sampleCount += samples.length;
    };
    source.connect(enrollmentProcessor);
    enrollmentProcessor.connect(enrollmentGain);
    enrollmentGain.connect(enrollmentContext.destination);
    voiceStatus.textContent = "Speak naturally for 8 seconds…";
    await new Promise((resolve) => setTimeout(resolve, 8000));
    enrollmentProcessor.disconnect();
    const samples = new Float32Array(sampleCount);
    let offset = 0;
    for (const chunk of chunks) {
      samples.set(chunk, offset);
      offset += chunk.length;
    }
    voiceStatus.textContent = "Creating your local voice profile…";
    const response = await fetch("/api/voice/enroll", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ samples: Array.from(samples) }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not enroll your voice.");
    voiceStatus.textContent = "Voice enrolled on this device.";
    voiceEnrollButton.textContent = "Re-enroll my voice · 8 sec";
    voiceForgetButton.hidden = false;
  } catch (error) {
    voiceStatus.textContent = "Voice recognition is not enrolled.";
    voiceEnrollButton.textContent = "Enroll my voice · 8 sec";
    showError(error.message || "Could not record the voice sample.");
  } finally {
    enrollmentProcessor?.disconnect();
    enrollmentGain?.disconnect();
    enrollmentMicrophone?.getTracks().forEach((track) => track.stop());
    if (enrollmentContext && enrollmentContext.state !== "closed") await enrollmentContext.close();
    voiceEnrollButton.disabled = false;
    voiceForgetButton.disabled = false;
  }
}

async function forgetVoice() {
  try {
    const response = await fetch("/api/voice/profile", { method: "DELETE" });
    if (!response.ok) throw new Error("Could not remove the voice profile.");
    voiceStatus.textContent = "Voice recognition is not enrolled.";
    voiceForgetButton.hidden = true;
    pendingMeetingQuestionUntil = 0;
    answeringMeetingUntil = 0;
  } catch (error) {
    showError(error.message || "Could not remove the voice profile.");
  }
}

async function refreshVoiceStatus() {
  try {
    const response = await fetch("/api/voice/status");
    if (!response.ok) return;
    const state = await response.json();
    voiceEnrollButton.disabled = !state.available || Boolean(microphone);
    voiceEnrollButton.textContent = state.enrolled ? "Re-enroll my voice · 8 sec" : "Enroll my voice · 8 sec";
    voiceForgetButton.hidden = !state.enrolled;
    voiceStatus.textContent = !state.available ? "Speaker model missing. Run setup-model.ps1." : state.enrolled ? "Voice enrolled on this device." : "Voice recognition is not enrolled.";
  } catch { /* The speech setup status reports if the local server is unavailable. */ }
}

async function startListening() {
  startButton.disabled = true;
  voiceEnrollButton.disabled = true;
  errorBanner.hidden = true;
  statusText.textContent = "Starting local listening…";
  try {
    await startAudioPipeline();
    stopButton.disabled = false;
    startedAt = Date.now();
    elapsedTimer = setInterval(() => {
      const seconds = Math.floor((Date.now() - startedAt) / 1000);
      frameTime.textContent = `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
    }, 500);
  } catch (error) {
    stopListening();
    showError(error.name === "NotAllowedError" ? "Microphone access was blocked. Allow it in browser settings, then try again." : error.message || "Could not start local listening.");
  }
}

function stopListening() {
  clearInterval(elapsedTimer);
  elapsedTimer = undefined;
  processor?.disconnect();
  processor = undefined;
  silentGain?.disconnect();
  silentGain = undefined;
  if (audioContext && audioContext.state !== "closed") void audioContext.close();
  audioContext = undefined;
  microphone?.getTracks().forEach((track) => track.stop());
  microphone = undefined;
  socket?.close();
  socket = undefined;
  partialStreams.clear();
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  assistantSpeaking = false;
  statusText.textContent = "Ready · local models";
  statusOrb.classList.remove("active");
  assistantMood.textContent = "Ready to help";
  listeningText.textContent = "Live audio stays on this device.";
  soundBars.classList.remove("active");
  liveChip.classList.remove("visible");
  startButton.disabled = false;
  voiceEnrollButton.disabled = false;
  stopButton.disabled = true;
  cameraButton.disabled = false;
  releaseCamera();
}

startButton.addEventListener("click", startListening);
stopButton.addEventListener("click", stopListening);
cameraButton.addEventListener("click", toggleCamera);
voiceEnrollButton.addEventListener("click", enrollVoice);
voiceForgetButton.addEventListener("click", forgetVoice);
askForm.addEventListener("submit", (event) => { event.preventDefault(); queueAnswer(askInput.value); });
knowledgeForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const note = knowledgeInput.value.trim();
  if (!note) return;
  void saveMemory(note).then((saved) => { if (saved) knowledgeInput.value = ""; });
});
document.querySelector("#memoryOpen").addEventListener("click", () => { memoryPanel.hidden = !memoryPanel.hidden; });
document.querySelector("#memoryClose").addEventListener("click", () => { memoryPanel.hidden = true; });
document.querySelector("#memoryForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const field = document.querySelector("#memoryInput");
  const text = field.value;
  void saveMemory(text).then(() => { field.value = ""; });
});
document.querySelector("#helpButton").addEventListener("click", () => showError("While listening, I answer detected questions and meeting prompts automatically. Saved work notes help me tailor an answer, but are not required for general questions. Choose text only or text + voice below the follow-up box."));
document.querySelector("#exportButton").addEventListener("click", async () => {
  try {
    const response = await fetch("/api/export");
    if (!response.ok) throw new Error("Backup export failed.");
    const url = URL.createObjectURL(await response.blob());
    const link = document.createElement("a");
    link.href = url;
    link.download = `sightline-backup-${new Date().toISOString().slice(0, 10)}.json`;
    link.click();
    URL.revokeObjectURL(url);
  } catch { showError("Could not download your local backup."); }
});
const importFile = document.querySelector("#importFile");
document.querySelector("#importButton").addEventListener("click", () => importFile.click());
importFile.addEventListener("change", async () => {
  const file = importFile.files?.[0];
  if (!file) return;
  try {
    const backup = JSON.parse(await file.text());
    const response = await fetch("/api/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(backup),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not import this backup.");
    await loadMemories();
    addMessage(`Imported ${result.memoriesImported} saved notes and ${result.historyImported} conversation entries.`, "assistant");
  } catch (error) {
    showError(error.message || "Could not read this backup file.");
  } finally {
    importFile.value = "";
  }
});
void loadMemories();
void checkStatus();
void refreshVoiceStatus();
