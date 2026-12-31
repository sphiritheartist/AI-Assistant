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
  const text = String(request.body?.text || "").trim().slice(0, 10000);
  if (!text) return response.status(400).json({ error: "Add a note first." });
  const memories = await readMemories();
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
  const context = [
    "You are Sightline, a concise, helpful live conversation copilot. The user may be listening to a live discussion. If the transcript contains a question, answer it automatically and offer a concise response the user could say. Use the saved user notes and discussion context to tailor the suggestion. Never invent the user's beliefs, experience, commitments, or private facts. If important personal context is missing, state the gap briefly and offer a neutral reply. Distinguish what was actually said from your suggestions. Keep follow-up context in mind.",
    memories.length ? `Saved user notes (use when relevant):\n${memories.slice(0, 20).map((item) => `- ${item.text}`).join("\n").slice(0, 6000)}` : "No saved user notes yet.",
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
