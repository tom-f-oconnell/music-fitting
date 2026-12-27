// Where the page gets its model files. If the server has them under
// ./models/ (after `npm run models`, or in the desktop app) they are used
// from there. Otherwise, on a hosted copy of the page, each model is
// downloaded from its public source the first time it is needed, checked,
// and kept in the browser's storage, so it also works offline afterwards.

import spec from "../scripts/models.json";

const DESKTOP = /\bElectron\//.test(navigator.userAgent); // the desktop app manages its own models
const CACHE = "transcribe-models-v1";
const NAMES = { guitar: "guitar model", piano: "piano model", beats: "beat tracker", separator: "instrument isolation model", hands: "hand tracker" };
const blobUrls = new Map(); // file name -> object URL of the stored copy

const localUrl = (name) => new URL(`./models/${name}`, document.baseURI).href;
const remoteUrl = (model, name) => `${model.url || `${spec.source}/resolve/${spec.revision}`}/${name}`;
const canStore = () => !DESKTOP && typeof caches !== "undefined";

/** Size of a model's files in MB, for labels. */
export const modelMB = (id) => Math.round(spec.models[id].files.reduce((a, f) => a + f.bytes, 0) / 1e6);

async function headOk(url) {
  try { return (await fetch(url, { method: "HEAD" })).ok; } catch { return false; }
}

/**
 * Where a model stands: "local" (served beside the page), "stored" (already
 * downloaded into this browser), "remote" (will be downloaded on first use)
 * or null (not available here).
 */
export async function modelState(id) {
  const model = spec.models[id];
  if (await headOk(localUrl(model.files[0].name))) return "local";
  if (!canStore()) return null;
  const cache = await caches.open(CACHE);
  const stored = await Promise.all(model.files.map((f) => cache.match(remoteUrl(model, f.name))));
  return stored.every(Boolean) ? "stored" : "remote";
}

async function sha256(blob) {
  const hash = await crypto.subtle.digest("SHA-256", await blob.arrayBuffer());
  return [...new Uint8Array(hash)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function download(id, file, onBytes) {
  const model = spec.models[id];
  const url = remoteUrl(model, file.name);
  let res;
  try { res = await fetch(url); } catch {
    throw new Error(`The ${NAMES[id]} is not on this device yet and could not be downloaded. Check your connection, or pick "Basic Pitch" as the note model.`);
  }
  if (res.status === 429) throw new Error(`The site that hosts the ${NAMES[id]} is limiting downloads right now. Try again in a few minutes, or pick "Basic Pitch" as the note model.`);
  if (!res.ok) throw new Error(`Could not download ${file.name} (HTTP ${res.status}).`);
  const chunks = [];
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    onBytes(value.length);
  }
  const blob = new Blob(chunks, { type: "application/octet-stream" });
  if (blob.size !== file.bytes) throw new Error(`${file.name} arrived incomplete. Check your connection and try again.`);
  let hash = null;
  try { hash = await sha256(blob); } catch { /* too large to hash in this browser's memory; the size matched */ }
  if (hash && hash !== file.sha256) throw new Error(`${file.name} does not match its expected checksum.`);
  try {
    await (await caches.open(CACHE)).put(url, new Response(blob, { headers: { "Content-Type": "application/octet-stream", "Content-Length": String(blob.size) } }));
    navigator.storage?.persist?.().catch(() => {}); // ask the browser not to evict it
  } catch { /* storage is full or unavailable: use it for this visit only */ }
  return blob;
}

/**
 * URLs that ONNX Runtime can load a model's files from, downloading them
 * first if needed. Returns {name: url}. onStatus gets progress text.
 */
export async function modelUrls(id, onStatus = () => {}) {
  const model = spec.models[id];
  const state = await modelState(id);
  if (state === "local") return Object.fromEntries(model.files.map((f) => [f.name, localUrl(f.name)]));
  if (!state) throw new Error(`The ${id} model is not downloaded.`);
  const cache = await caches.open(CACHE);
  const total = model.files.reduce((a, f) => a + f.bytes, 0);
  let got = 0, shown = -1;
  const urls = {};
  for (const file of model.files) {
    if (!blobUrls.has(file.name)) {
      const hit = await cache.match(remoteUrl(model, file.name));
      const blob = hit ? await hit.blob() : await download(id, file, (n) => {
        got += n;
        const mb = Math.round(got / 1e6);
        if (mb !== shown) { shown = mb; onStatus(`Downloading the ${NAMES[id]}, ${mb} of ${Math.round(total / 1e6)} MB. It is kept on this device for next time.`); }
      });
      blobUrls.set(file.name, URL.createObjectURL(blob));
    }
    urls[file.name] = blobUrls.get(file.name);
  }
  return urls;
}
