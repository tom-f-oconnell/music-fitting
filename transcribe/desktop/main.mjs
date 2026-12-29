// The desktop app: the same page as `npm run serve`, in its own window, with
// nothing to install first. It starts the local server on a free port on
// this machine only, and keeps the downloaded models and yt-dlp in the
// user's application-data folder.
import { app, BrowserWindow, Menu, dialog, net, shell } from "electron";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { accessSync, chmodSync, constants, createReadStream, createWriteStream, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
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
const { RELEASES_API, pickUpdate } = await import("./update.mjs");

const PORT = 47813;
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

// ---- Updates -------------------------------------------------------------
// On startup the app asks GitHub for the releases and, if a newer one has an
// installer for this system, offers it. Accepting downloads the installer,
// checks it, and hands over to it:
//   Windows  runs the installer, which replaces the app and starts it again
//   Linux    replaces the AppImage file and starts it again
//   macOS    opens the disk image; the new app is dragged into Applications
const settingsFile = join(data, "settings.json");
const settings = (() => { try { return JSON.parse(readFileSync(settingsFile, "utf8")); } catch { return {}; } })();
const saveSettings = () => { try { writeFileSync(settingsFile, JSON.stringify(settings, null, 2)); } catch { /* not worth failing over */ } };

async function findUpdate() {
  const res = await fetch(process.env.TRANSCRIBE_RELEASES_URL || RELEASES_API, { headers: { Accept: "application/vnd.github+json" } });
  if (!res.ok) throw new Error(`GitHub answered ${res.status}.`);
  return pickUpdate(await res.json(), { version: app.getVersion(), platform: process.platform, arch: process.arch });
}

async function downloadUpdate(update) {
  const path = join(app.getPath("temp"), update.name);
  const res = await fetch(update.url);
  if (!res.ok) throw new Error(`The download answered ${res.status}.`);
  let got = 0;
  const hash = createHash("sha256");
  const count = new TransformStream({
    transform(chunk, ctrl) {
      got += chunk.length; hash.update(chunk);
      if (!win.isDestroyed()) { win.setProgressBar(got / update.size); title(`downloading version ${update.version}, ${Math.round(got / 1e6)} of ${Math.round(update.size / 1e6)} MB`); }
      ctrl.enqueue(chunk);
    },
  });
  await pipeline(Readable.fromWeb(res.body.pipeThrough(count)), createWriteStream(path));
  if (got !== update.size || (update.sha256 && hash.digest("hex") !== update.sha256)) {
    rmSync(path, { force: true });
    throw new Error("The download does not match the release's size or checksum.");
  }
  return path;
}

async function installUpdate(update) {
  if (busy) return;
  busy = true;
  try {
    const path = await downloadUpdate(update);
    if (process.platform === "win32") {
      spawn(path, [], { detached: true, stdio: "ignore" }).unref();
      app.quit();
    } else if (process.platform === "linux") {
      // An AppImage is one file; APPIMAGE is where the running one lives.
      const target = process.env.APPIMAGE;
      if (!target) throw new Error("This copy was not started from an AppImage file, so it cannot replace itself.");
      accessSync(dirname(target), constants.W_OK);
      const next = `${target}.new`;
      await pipeline(createReadStream(path), createWriteStream(next));
      chmodSync(next, 0o755);
      renameSync(next, target);
      rmSync(path, { force: true });
      spawn(target, [], { detached: true, stdio: "ignore", env: { ...process.env, APPIMAGE: undefined } }).unref();
      app.quit();
    } else {
      await shell.openPath(path);
      await dialog.showMessageBox(win, { message: `Version ${update.version} is downloaded.`, detail: "Its disk image is open. Quit Transcribe, then drag the new Transcribe into Applications and choose Replace." });
    }
  } catch (e) {
    const { response } = await dialog.showMessageBox(win, { type: "error", buttons: ["Open the download page", "Close"], defaultId: 0, cancelId: 1, message: "The update could not be installed.", detail: String(e?.message || e) });
    if (response === 0) shell.openExternal(update.page);
  } finally {
    busy = false;
    if (!win.isDestroyed()) { win.setProgressBar(-1); title(""); }
  }
}

/** Offer a newer release if there is one. Returns true if an update was started. `asked`: from the menu, so say so when there is none. */
async function checkForUpdate(asked = false) {
  let update;
  try { update = await findUpdate(); } catch (e) {
    if (asked) await dialog.showMessageBox(win, { type: "warning", message: "Could not check for updates.", detail: String(e?.message || e) });
    return false;
  }
  if (!update) {
    if (asked) await dialog.showMessageBox(win, { message: `Transcribe ${app.getVersion()} is the latest version.` });
    return false;
  }
  if (!asked && settings.skipVersion === update.version) return false;
  const { response } = await dialog.showMessageBox(win, {
    type: "question", buttons: ["Update now", "Later", "Skip this version"], defaultId: 0, cancelId: 1,
    message: `Transcribe ${update.version} is available. Update now?`,
    detail: `You have version ${app.getVersion()}. The download is about ${Math.round(update.size / 1e6)} MB. Your models and settings are kept.`,
  });
  if (response === 2) { settings.skipVersion = update.version; saveSettings(); }
  if (response !== 0) return false;
  await installUpdate(update);
  return true;
}

function menu() {
  const mac = process.platform === "darwin";
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    ...(mac ? [{ role: "appMenu" }] : []),
    { label: "Transcribe", submenu: [
      { label: "Download models…", click: getModels },
      { label: "Install or update YouTube support (yt-dlp)…", click: getYtDlp },
      { label: "Open the models folder", click: () => shell.openPath(modelsDir) },
      { label: "Check for updates…", click: () => checkForUpdate(true) },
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
  // Links to other sites open in the normal browser, never in the app, and
  // a bug report's email in the mail program.
  win.webContents.setWindowOpenHandler(({ url: to }) => { if (/^(https?|mailto):/.test(to)) shell.openExternal(to); return { action: "deny" }; });
  win.webContents.on("will-navigate", (e, to) => { if (!to.startsWith(url)) e.preventDefault(); });
  win.loadURL(url);
}

if (!app.requestSingleInstanceLock()) app.quit();
app.on("second-instance", () => { if (win) { if (win.isMinimized()) win.restore(); win.focus(); } });
app.on("window-all-closed", () => app.quit());

// Not a top-level await: Electron holds back "ready" until this file has loaded.
app.whenReady().then(async () => {
  const server = createAppServer({ root: join(here, "..", "dist"), modelsDir });
  // The same port each time, so the page's remembered settings (which the
  // browser keeps per address) carry over between launches. If something
  // else has it, any free port will do and only the settings are not kept.
  const listen = (port) => new Promise((ok, fail) => server.once("error", fail).listen(port, "127.0.0.1", () => { server.removeListener("error", fail); ok(); }));
  await listen(PORT).catch(() => listen(0));
  url = `http://127.0.0.1:${server.address().port}/`;
  menu();
  open();

  // A newer release, if there is one. Not when run from source.
  if ((app.isPackaged || process.env.TRANSCRIBE_RELEASES_URL) && !process.env.TRANSCRIBE_NO_PROMPT) {
    if (await checkForUpdate()) return;
  }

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
