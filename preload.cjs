const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("sightlineDesktop", {
  toggleCompact: () => ipcRenderer.invoke("desktop:toggle-compact"),
  onCompactMode: (callback) => {
    const listener = (_event, compact) => callback(Boolean(compact));
    ipcRenderer.on("desktop:compact-mode", listener);
    return () => ipcRenderer.removeListener("desktop:compact-mode", listener);
  },
});
