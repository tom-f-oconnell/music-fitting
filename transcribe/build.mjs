// Bundle the page into dist/ and copy the models and the libraries' own files
// next to it. `node build.mjs --serve` also serves dist/ on
// http://localhost:8123 (or --port N), rebuilds on change, and answers
// /api/link, which downloads the audio of a YouTube link (scripts/link-helper.mjs).
import * as esbuild from "esbuild";
import { createHash } from "node:crypto";
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { execFileSync } from "node:child_process";

const out = "dist";
// Clear everything but the big downloaded models, which are copied only when they change.
if (existsSync(out)) for (const f of readdirSync(out)) if (f !== "models") rmSync(join(out, f), { recursive: true, force: true });
mkdirSync(`${out}/alphatab/font`, { recursive: true });
mkdirSync(`${out}/alphatab/soundfont`, { recursive: true });
mkdirSync(`${out}/ort`, { recursive: true });
mkdirSync(`${out}/models`, { recursive: true });
cpSync("index.html", `${out}/index.html`);
cpSync("style.css", `${out}/style.css`);
cpSync("node_modules/@spotify/basic-pitch/model", `${out}/model`, { recursive: true });

// alphaTab is loaded as its own ES module so it can find its worker and
// worklet scripts next to itself. The minified builds import each other by
// their .min names, so copy them under the plain names the page imports.
const at = "node_modules/@coderline/alphatab/dist";
for (const f of ["alphaTab", "alphaTab.core", "alphaTab.worker", "alphaTab.worklet"]) {
  const src = readFileSync(`${at}/${f}.min.mjs`, "utf8").replace(/(alphaTab(?:\.\w+)?)\.min\.mjs/g, "$1.mjs");
  writeFileSync(`${out}/alphatab/${f}.mjs`, src);
}
for (const f of ["Bravura.woff2", "Bravura.woff", "Bravura-OFL.txt"]) cpSync(`${at}/font/${f}`, `${out}/alphatab/font/${f}`);
cpSync(`${at}/soundfont/sonivox.sf3`, `${out}/alphatab/soundfont/sonivox.sf3`);
cpSync(`${at}/soundfont/LICENSE`, `${out}/alphatab/soundfont/LICENSE`);

// ONNX Runtime, also as its own module, with its WebAssembly build beside it.
// MediaPipe's hand tracker loads its WebAssembly from a folder beside the page.
mkdirSync(`${out}/mediapipe`, { recursive: true });
for (const f of ["vision_wasm_internal.js", "vision_wasm_internal.wasm"]) cpSync(`node_modules/@mediapipe/tasks-vision/wasm/${f}`, `${out}/mediapipe/${f}`);

const ort = "node_modules/onnxruntime-web/dist";
for (const f of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) cpSync(`${ort}/${f}`, `${out}/ort/${f}`);

// What makes a hosted copy installable on a phone: the manifest and icons.
cpSync("web/manifest.webmanifest", `${out}/manifest.webmanifest`);
cpSync("web/icons", `${out}/icons`, { recursive: true });

// The guitar and piano models, if `npm run models` has fetched them.
if (existsSync("models")) {
  for (const f of readdirSync("models").filter((f) => /\.(onnx(\.data)?|task)$/.test(f))) {
    const to = `${out}/models/${f}`;
    if (!existsSync(to) || statSync(to).size !== statSync(`models/${f}`).size) cpSync(`models/${f}`, to);
  }
}
for (const f of readdirSync(`${out}/models`)) if (!existsSync(`models/${f}`)) rmSync(`${out}/models/${f}`);

// What a bug report says about this build. The version is the one the
// release workflow sets in package.json, which only the desktop app shows;
// the commit and the nearest release tag identify any build.
const git = (...args) => { try { return execFileSync("git", args, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim() || null; } catch { return null; } };
const BUILD = {
  version: JSON.parse(readFileSync("package.json", "utf8")).version,
  commit: process.env.GITHUB_SHA || git("rev-parse", "HEAD"),
  describe: git("describe", "--tags", "--match", "transcribe-v*", "--always", "--dirty"),
  built: new Date().toISOString().slice(0, 16).replace("T", " ") + " UTC",
  // Where the report button can offer email, for people without a GitHub
  // account: set as the repository variable TRANSCRIBE_REPORT_EMAIL.
  reportEmail: process.env.TRANSCRIBE_REPORT_EMAIL || "",
};

const serve = process.argv.includes("--serve");
const opts = {
  entryPoints: ["src/main.js"], bundle: true, format: "esm", minify: true, sourcemap: serve,
  define: { __BUILD__: JSON.stringify(BUILD) },
  outfile: `${out}/app.js`, external: ["./alphatab/alphaTab.mjs", "./ort/ort.wasm.min.mjs"], logLevel: "info",
};

if (serve) {
  const ctx = await esbuild.context(opts);
  await ctx.watch();
  const { createAppServer } = await import("./scripts/server.mjs");
  const server = createAppServer({ root: out });
  // `npm run serve -- --port 9000` uses another port.
  const at = process.argv.indexOf("--port");
  const port = at > 0 ? Number(process.argv[at + 1]) : 8123;
  server.on("error", (e) => {
    console.error(e.code === "EADDRINUSE"
      ? `Port ${port} is already in use. Try: npm run serve -- --port ${port + 1}`
      : `Could not start the server: ${e.message}`);
    process.exit(1);
  });
  server.listen(port, "127.0.0.1", () => console.log(`Serving on http://localhost:${port}  (Ctrl+C to stop)`));
} else {
  await esbuild.build(opts);
  writeServiceWorker();
}

// The service worker, with the list of files to keep for offline use (all
// of the page except the big models) and a version that changes with them.
function writeServiceWorker() {
  const files = [];
  const walk = (dir, rel) => {
    for (const f of readdirSync(dir)) {
      const path = join(dir, f), name = rel ? `${rel}/${f}` : f;
      if (statSync(path).isDirectory()) { if (name !== "models") walk(path, name); }
      else if (!/\.(map|txt)$|^LICENSE$|^sw\.js$/.test(f)) files.push(name);
    }
  };
  walk(out, "");
  const hash = createHash("sha256");
  for (const f of files.sort()) hash.update(f).update(readFileSync(join(out, f)));
  const sw = readFileSync("web/sw.js", "utf8")
    .replace("__VERSION__", hash.digest("hex").slice(0, 12))
    .replace('"__FILES__"', JSON.stringify(["./", ...files.filter((f) => f !== "index.html").map((f) => `./${f}`)]));
  writeFileSync(`${out}/sw.js`, sw);
}
