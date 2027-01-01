import { app, BrowserWindow, desktopCapturer, dialog, globalShortcut, ipcMain, screen, session } from "electron";
import { spawn } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.dirname(fileURLToPath(import.meta.url));
let mainWindow;
let backend;
let backendPort;
let compactOverlay = false;
let expandedBounds;

function toggleCompactOverlay() {
  if (!mainWindow || mainWindow.isDestroyed()) return false;
  if (!mainWindow.isVisible()) mainWindow.show();
  if (compactOverlay) {
    mainWindow.setMinimumSize(920, 680);
    if (expandedBounds) mainWindow.setBounds(expandedBounds, true);
    compactOverlay = false;
  } else {
    expandedBounds = mainWindow.getBounds();
    mainWindow.setMinimumSize(390, 420);
    const { workArea } = screen.getDisplayMatching(expandedBounds);
    const width = Math.min(480, workArea.width);
    const height = Math.min(680, workArea.height);
    mainWindow.setBounds({
      x: workArea.x + workArea.width - width - 18,
      y: workArea.y + 42,
      width,
      height,
    }, true);
    compactOverlay = true;
  }
  mainWindow.webContents.send("desktop:compact-mode", compactOverlay);
  mainWindow.focus();
  return compactOverlay;
}

function toggleWindowVisibility() {
  if (!mainWindow || mainWindow.isDestroyed()) return;
  if (mainWindow.isVisible()) {
    mainWindow.hide();
  } else {
    mainWindow.show();
    mainWindow.focus();
  }
}

const hasInstanceLock = app.requestSingleInstanceLock();
if (!hasInstanceLock) app.quit();

function startBackend() {
  return new Promise((resolve, reject) => {
    const packaged = app.isPackaged;
    const modelDir = packaged
      ? path.join(process.resourcesPath, "models", "sherpa-onnx-streaming-zipformer-en-2023-06-21")
      : path.join(root, "models", "sherpa-onnx-streaming-zipformer-en-2023-06-21");
    const whisperModelDir = path.join(packaged ? process.resourcesPath : root, "models", "sherpa-onnx-whisper-base.en");
    const speakerModelPath = path.join(packaged ? process.resourcesPath : root, "models", "speaker", "nemo_en_titanet_small.onnx");
    const dataDir = packaged ? path.join(app.getPath("userData"), "data") : path.join(root, "data");
    const appRoot = app.getAppPath();
    const serverRoot = packaged ? path.join(process.resourcesPath, "app.asar.unpacked") : appRoot;
    const serverPath = path.join(serverRoot, "server.js");
    let output = "";
    let settled = false;
    const timeout = setTimeout(() => finish(new Error("Sightline's local service did not start in time.")), 30000);
    function finish(error, port) {
      if (settled) return;
      settled = true;
      clearTimeout(timeout);
      if (error) reject(error);
      else resolve(port);
    }
    backend = spawn(process.execPath, [serverPath], {
      cwd: serverRoot,
      windowsHide: true,
      env: {
        ...process.env,
        ELECTRON_RUN_AS_NODE: "1",
        PORT: "0",
        SIGHTLINE_APP_ROOT: appRoot,
        SHERPA_MODEL_DIR: modelDir,
        SHERPA_WHISPER_MODEL_DIR: whisperModelDir,
        SHERPA_SPEAKER_MODEL_PATH: speakerModelPath,
        SIGHTLINE_DATA_DIR: dataDir,
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    backend.stdout.setEncoding("utf8");
    backend.stderr.setEncoding("utf8");
    backend.stdout.on("data", (chunk) => {
      output += chunk;
      const match = output.match(/Sightline local is ready at http:\/\/127\.0\.0\.1:(\d+)/);
      if (match) finish(undefined, Number(match[1]));
      if (output.length > 8000) output = output.slice(-4000);
    });
    backend.stderr.on("data", (chunk) => {
      output += chunk;
      if (output.length > 8000) output = output.slice(-4000);
    });
    backend.once("error", (error) => finish(error));
    backend.once("exit", (code) => {
      if (!settled) finish(new Error(`Sightline's local service exited (${code}). ${output.slice(-1200)}`));
    });
  });
}

async function createWindow() {
  backendPort = await startBackend();
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback, details) => {
    let origin = "";
    try { origin = new URL(details.requestingUrl || webContents.getURL()).origin; } catch { /* Deny invalid origins. */ }
    const localOrigin = `http://127.0.0.1:${backendPort}`;
    callback(origin === localOrigin && ["media", "audioCapture", "videoCapture", "display-capture"].includes(permission));
  });
  mainWindow = new BrowserWindow({
    width: 1320,
    height: 900,
    minWidth: 920,
    minHeight: 680,
    title: "Sightline",
    alwaysOnTop: true,
    webPreferences: {
      preload: path.join(root, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      backgroundThrottling: false,
    },
  });
  // Adapted from OpenCluely's Electron v1 window manager (Apache-2.0):
  // keep the copilot above meeting apps and request OS capture exclusion.
  mainWindow.setAlwaysOnTop(true);
  mainWindow.setContentProtection(true);
  session.defaultSession.setDisplayMediaRequestHandler(async (request, callback) => {
    if (!mainWindow || request.securityOrigin !== `http://127.0.0.1:${backendPort}`) {
      callback(null);
      return;
    }
    try {
      const sources = await desktopCapturer.getSources({ types: ["screen"], thumbnailSize: { width: 1, height: 1 }, fetchWindowIcons: false });
      if (!sources.length) {
        callback(null);
        return;
      }
      const buttons = [...sources.map((source) => source.name.slice(0, 90)), "Cancel"];
      const selected = await dialog.showMessageBox(mainWindow, {
        type: "question",
        title: "Share a screen or window",
        message: "Choose what Sightline can inspect. Screen video and available computer audio stay local. A frame goes to the local vision model only for a visual question.",
        buttons,
        cancelId: sources.length,
        defaultId: sources.length,
      });
      callback(selected.response < sources.length
        ? { video: sources[selected.response], ...(request.audioRequested ? { audio: "loopback" } : {}) }
        : null);
    } catch {
      callback(null);
    }
  });
  mainWindow.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  mainWindow.webContents.on("will-navigate", (event, url) => {
    if (url !== `http://127.0.0.1:${backendPort}/`) event.preventDefault();
  });
  ipcMain.removeHandler("desktop:toggle-compact");
  ipcMain.handle("desktop:toggle-compact", (event) => {
    if (event.sender !== mainWindow?.webContents) return false;
    return toggleCompactOverlay();
  });
  await mainWindow.loadURL(`http://127.0.0.1:${backendPort}/?desktop=1`);
  if (!globalShortcut.register("Alt+Shift+S", toggleWindowVisibility)) {
    console.warn("Sightline could not register Alt+Shift+S; another app may already use it.");
  }
  if (!globalShortcut.register("Alt+Shift+C", toggleCompactOverlay)) {
    console.warn("Sightline could not register Alt+Shift+C; another app may already use it.");
  }
  mainWindow.on("closed", () => { mainWindow = undefined; });
}

if (hasInstanceLock) {
  app.whenReady().then(() => createWindow()).catch((error) => {
    console.error(error);
    dialog.showErrorBox("Sightline could not start", error.message);
    app.quit();
  });
  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) void createWindow();
  });
  app.on("second-instance", () => {
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.show();
      mainWindow.focus();
    }
  });
  app.on("before-quit", () => {
    globalShortcut.unregisterAll();
    if (backend && !backend.killed) backend.kill();
  });
  app.on("window-all-closed", () => app.quit());
}
