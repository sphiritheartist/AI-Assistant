import express from "express";
import { WebSocketServer } from "ws";
import sherpaOnnx from "sherpa-onnx-node";
import { createServer } from "node:http";
import { fileURLToPath } from "node:url";
import path from "node:path";
import fs from "node:fs/promises";

const app = express();
const server = createServer(app);
const port = Number(process.env.PORT || 3000);
const root = path.dirname(fileURLToPath(import.meta.url));
const modelDir = process.env.SHERPA_MODEL_DIR || path.join(root, "models", "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16");
const memoryPath = path.join(root, "data", "memories.json");
const model = process.env.OLLAMA_MODEL || "gemma3:4b";
const { OnlineRecognizer } = sherpaOnnx;

app.use(express.json({ limit: "12mb" }));
app.use(express.static(root, { index: "index.html" }));

let recognizer;
try {
  recognizer = new OnlineRecognizer({
    featConfig: { sampleRate: 16000, featureDim: 80 },
    modelConfig: {
      transducer: {
        encoder: path.join(modelDir, "encoder-epoch-99-avg-1.onnx"),
        decoder: path.join(modelDir, "decoder-epoch-99-avg-1.onnx"),
        joiner: path.join(modelDir, "joiner-epoch-99-avg-1.onnx"),
      },
      tokens: path.join(modelDir, "tokens.txt"),
      numThreads: 2,
      provider: "cpu",
    },
    decodingMethod: "greedy_search",
    enableEndpoint: true,
    rule1MinTrailingSilence: 2.4,
    rule2MinTrailingSilence: 1.2,
  });
  console.log("Loaded local streaming speech model");
} catch (error) {
  console.warn("Speech model unavailable. Run setup-model.ps1.", error.message);
}

async function readMemories() {
  try {
    const data = JSON.parse(await fs.readFile(memoryPath, "utf8"));
    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

function retrieveKnowledge(memories, query) {
  const stopWords = new Set("about above after again against all also am an and any are as at be because been before being below between both but by can could did do does doing down during each few for from further had has have having he her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they this those through to too under until up very was we were what when where which while who whom why will with would you your yours yourself yourselves anyone anybody somebody someone hey sightline maybe think tell help answer say know need want use into based according please explain give find about make do does is are have can could should would what where why how who which when save notes".split(/\s+/));
  const terms = [...new Set((query.toLowerCase().match(/[a-z0-9']{3,}/g) || []).filter((word) => !stopWords.has(word)))].slice(-80);
  const candidates = [];
  memories.forEach((memory, memoryIndex) => {
    const text = String(memory.text || "");
    const step = 520;
    const span = 700;
    for (let offset = 0; offset < text.length; offset += step) {
      const chunk = text.slice(offset, offset + span).trim();
      if (!chunk) continue;
      let score = 0;
      for (const term of terms) if (chunk.toLowerCase().includes(term)) score += 1;
      candidates.push({ text: chunk, score, memoryIndex, offset });
    }
  });
  candidates.sort((a, b) => b.score - a.score || a.memoryIndex - b.memoryIndex || a.offset - b.offset);
  const selected = [];
  const seen = new Set();
  let used = 0;
  for (const candidate of candidates) {
    if (terms.length && candidate.score === 0 && selected.length >= 3) break;
    const key = candidate.text.slice(0, 180).toLowerCase();
    if (seen.has(key)) continue;
    const addition = `- ${candidate.text}`;
    if (used + addition.length > 6500) continue;
    selected.push(addition);
    seen.add(key);
    used += addition.length;
    if (selected.length >= 12) break;
  }
  return selected.join("\n");
}

app.get("/api/status", async (_request, response) => {
  let ollama = false;
  try {
    const result = await fetch("http://127.0.0.1:11434/api/tags", { signal: AbortSignal.timeout(1200) });
    ollama = result.ok;
  } catch { /* Ollama is optional while the server starts. */ }
  response.json({ speech: Boolean(recognizer), ollama, model });
});

app.get("/api/memory", async (_request, response) => response.json(await readMemories()));
app.post("/api/memory", async (request, response) => {
  const text = String(request.body?.text || "").trim().slice(0, 1_000_000);
  if (!text) return response.status(400).json({ error: "Add a note first." });
  const memories = await readMemories();
  if (memories.length >= 100) return response.status(413).json({ error: "The local knowledge store can hold up to 100 entries. Remove an old note first." });
  const storedCharacters = memories.reduce((total, item) => total + String(item.text || "").length, 0);
  if (storedCharacters + text.length > 50_000_000) return response.status(413).json({ error: "The local knowledge store is full (50 million characters). Remove old notes first." });
  const entry = { id: crypto.randomUUID(), text, createdAt: new Date().toISOString() };
  memories.unshift(entry);
  await fs.mkdir(path.dirname(memoryPath), { recursive: true });
  await fs.writeFile(memoryPath, JSON.stringify(memories.slice(0, 100), null, 2), "utf8");
  response.status(201).json(entry);
});
app.delete("/api/memory/:id", async (request, response) => {
  const memories = (await readMemories()).filter((item) => item.id !== request.params.id);
  await fs.mkdir(path.dirname(memoryPath), { recursive: true });
  await fs.writeFile(memoryPath, JSON.stringify(memories, null, 2), "utf8");
  response.json({ ok: true });
});

app.post("/api/chat", async (request, response) => {
  const question = String(request.body?.question || "").trim().slice(0, 4000);
  if (!question) return response.status(400).json({ error: "Ask a question first." });
  const memories = await readMemories();
  const recentTranscript = String(request.body?.transcript || "").slice(-12000);
  const history = Array.isArray(request.body?.history)
    ? request.body.history.slice(-12).map(({ role, content }) => ({
      role: role === "assistant" ? "assistant" : "user",
      content: String(content || "").slice(0, 4000),
    }))
    : [];
  const relevantKnowledge = retrieveKnowledge(memories, `${question}\n${recentTranscript.slice(-1600)}`);
  const context = [
    "You are Sightline, a concise, helpful live conversation copilot. The user may be listening to a live discussion. If the transcript contains a question, answer it automatically and offer a concise response the user could say. Use the saved user notes and discussion context to tailor the suggestion. Never invent the user's beliefs, experience, commitments, or private facts. If important personal context is missing, state the gap briefly and offer a neutral reply. Distinguish what was actually said from your suggestions. Keep follow-up context in mind.",
    relevantKnowledge ? `Relevant passages from the user's saved knowledge:\n${relevantKnowledge}` : "No saved user notes yet.",
    recentTranscript ? `Recent live transcript (may contain recognition errors):\n${recentTranscript}` : "No live transcript has been captured yet.",
  ].join("\n\n");
  const image = typeof request.body?.image === "string" ? request.body.image.replace(/^data:image\/[a-zA-Z0-9.+-]+;base64,/, "") : "";
  const messages = [
    { role: "system", content: context },
    ...history,
    { role: "user", content: question, ...(image ? { images: [image] } : {}) },
  ];
  try {
    const upstream = await fetch("http://127.0.0.1:11434/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, messages, stream: true, options: { temperature: 0.35, num_ctx: 8192 } }),
    });
    if (!upstream.ok) {
      const detail = await upstream.text();
      return response.status(502).json({ error: detail.includes("not found") ? `Ollama model ${model} is missing. Run: ollama pull ${model}` : "Ollama could not answer. Check that it is running." });
    }
    response.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    response.setHeader("Cache-Control", "no-cache, no-transform");
    response.setHeader("Connection", "keep-alive");
    const reader = upstream.body.getReader();
    const decoder = new TextDecoder();
    let pending = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      pending += decoder.decode(value, { stream: true });
      const lines = pending.split("\n");
      pending = lines.pop() || "";
      for (const line of lines) {
        if (!line.trim()) continue;
        try {
          const item = JSON.parse(line);
          if (item.message?.content) response.write(`data: ${JSON.stringify({ text: item.message.content })}\n\n`);
          if (item.done) response.write("data: [DONE]\n\n");
        } catch { /* Skip an incomplete Ollama event. */ }
      }
    }
    response.end();
  } catch {
    response.status(503).json({ error: "Ollama is not running. Start Ollama and load the chat model first." });
  }
});

const wss = new WebSocketServer({ noServer: true, maxPayload: 128 * 1024 });
server.on("upgrade", (request, socket, head) => {
  if (request.url !== "/asr" || !recognizer) return socket.destroy();
  wss.handleUpgrade(request, socket, head, (ws) => wss.emit("connection", ws));
});
wss.on("connection", (ws) => {
  const stream = recognizer.createStream();
  ws.send(JSON.stringify({ type: "ready" }));
  ws.on("message", (data, isBinary) => {
    if (!isBinary) return;
    const bytes = Buffer.from(data);
    if (bytes.byteLength % 4) return;
    const samples = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    stream.acceptWaveform({ samples, sampleRate: 16000 });
    while (recognizer.isReady(stream)) recognizer.decode(stream);
    const result = recognizer.getResult(stream);
    if (result.text) ws.send(JSON.stringify({ type: recognizer.isEndpoint(stream) ? "final" : "partial", text: result.text }));
    if (recognizer.isEndpoint(stream)) recognizer.reset(stream);
  });
});

server.listen(port, "127.0.0.1", () => {
  console.log(`Sightline local is ready at http://127.0.0.1:${port}`);
});
