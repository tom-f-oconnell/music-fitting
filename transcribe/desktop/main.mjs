// The desktop app: the same page as `npm run serve`, in its own window, with
// nothing to install first. It starts the local server on a free port on
// this machine only, and keeps the downloaded models and yt-dlp in the
// user's application-data folder.
import { app, BrowserWindow, Menu, dialog, net, shell } from "electron";
import { mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const data = app.getPath("userData");
const modelsDir = join(data, "models");
process.env.TRANSCRIBE_BIN = join(data, "bin"); // read by scripts/download-ytdlp.mjs
mkdirSync(modelsDir, { recursive: true });

// Downloads go through Chromium's network stack, which follows the system's
// proxy settings; Node's own fetch does not.
globalThis.fetch = (url, init) => net.fetch(url, init);

// Imported after TRANSCRIBE_BIN is set.
const { createAppServer } = await import("../scripts/server.mjs");
const { downloadModels, missingModels, modelBytes } = await import("../scripts/download-models.mjs");
const { installYtDlp } = await import("../scripts/download-ytdlp.mjs");
const { forgetTool } = await import("../scripts/link-helper.mjs");

let win, url, busy = false;

function title(text) { if (win && !win.isDestroyed()) win.setTitle(text ? `Transcribe: ${text}` : "Transcribe"); }

async function getModels() {
  if (busy) return;
  const names = missingModels(modelsDir);
  if (!names.length) { await dialog.showMessageBox(win, { message: "All models are already downloaded." }); return; }
  busy = true;
  const lines = [];
  try {
    const ok = await downloadModels({
      dest: modelsDir, names, log: (l) => lines.push(l),
      onProgress: (done, total) => {
        if (win.isDestroyed()) return;
        win.setProgressBar(done / total);
        title(`downloading models, ${Math.round(done / 1e6)} of ${Math.round(total / 1e6)} MB`);
      },
    });
    if (win.isDestroyed()) return;
    win.setProgressBar(-1); title("");
    if (ok) win.reload();
    else await dialog.showMessageBox(win, { type: "error", message: "Some models could not be downloaded.", detail: `${lines.filter((l) => l.startsWith("  ") && !l.endsWith("ok") && !l.endsWith("verified")).join("\n")}\n\nCheck your connection and try again from the Transcribe menu. Files already downloaded are kept.` });
  } finally { busy = false; }
}

async function getYtDlp() {
  if (busy) return;
  busy = true; title("downloading yt-dlp");
  try {
    const version = await installYtDlp(() => {});
    forgetTool();
    title("");
    await dialog.showMessageBox(win, { message: `YouTube links are ready (yt-dlp ${version}).`, detail: "Use this menu item again when links start failing: YouTube changes often and an old yt-dlp stops working." });
    win.reload();
  } catch (e) {
    title("");
    await dialog.showMessageBox(win, { type: "error", message: "yt-dlp could not be installed.", detail: e.message });
  } finally { busy = false; }
}

function menu() {
  const mac = process.platform === "darwin";
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(mac ? [{ role: "appMenu" }] : []),
    { label: "Transcribe", submenu: [
      { label: "Download models…", click: getModels },
      { label: "Install or update YouTube support (yt-dlp)…", click: getYtDlp },
      { label: "Open the models folder", click: () => shell.openPath(modelsDir) },
      { type: "separator" },
      mac ? { role: "close" } : { role: "quit" },
    ] },
    { role: "editMenu" },
    { label: "View", submenu: [{ role: "reload" }, { role: "toggleDevTools" }, { type: "separator" }, { role: "resetZoom" }, { role: "zoomIn" }, { role: "zoomOut" }, { type: "separator" }, { role: "togglefullscreen" }] },
  ]));
}

function open() {
  win = new BrowserWindow({ width: 1280, height: 900, title: "Transcribe", webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true } });
  win.on("page-title-updated", (e) => e.preventDefault());
  // Links to other sites open in the normal browser, never in the app.
  win.webContents.setWindowOpenHandler(({ url: to }) => { if (/^https?:/.test(to)) shell.openExternal(to); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, to) => { if (!to.startsWith(url)) e.preventDefault(); });
  win.loadURL(url);
}

if (!app.requestSingleInstanceLock()) app.quit();
app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
app.on("window-all-closed", () => app.quit());

// Not a top-level await: Electron holds back "ready" until this file has loaded.
app.whenReady().then(async () => {
  const server = createAppServer({ root: join(here, "..", "dist"), modelsDir });
  await new Promise((ok, fail) => server.once("error", fail).listen(0, "127.0.0.1", ok));
  url = `http://127.0.0.1:${server.address().port}/`;
  menu();
  open();

  // First launch: offer the models. Without them the page still works, with the small general model.
  if (missingModels(modelsDir).length === 4 && !process.env.TRANSCRIBE_NO_PROMPT) {
    const { response } = await dialog.showMessageBox(win, {
      type: "question", buttons: ["Download", "Not now"], defaultId: 0, cancelId: 1,
      message: "Download the transcription models?",
      detail: `The guitar, piano, beat and instrument-isolation models make transcription far more accurate. They are about ${Math.round(modelBytes() / 1e6)} MB and are downloaded once. Without them a small general model is used. You can also do this later from the Transcribe menu.`,
    });
    if (response === 0) getModels();
  }
}).catch((e) => { dialog.showErrorBox("Transcribe could not start", String(e?.stack || e)); app.quit(); });
