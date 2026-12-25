// Bundle the page into dist/ and copy the models and the libraries' own files
// next to it. `node build.mjs --serve` also serves dist/ on
// http://localhost:8123 (or --port N), rebuilds on change, and answers
// /api/link, which downloads the audio of a YouTube link (scripts/link-helper.mjs).
import * as esbuild from "esbuild";
import { cpSync, createReadStream, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";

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
const ort = "node_modules/onnxruntime-web/dist";
for (const f of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) cpSync(`${ort}/${f}`, `${out}/ort/${f}`);

// The guitar and piano models, if `npm run models` has fetched them.
if (existsSync("models")) {
  for (const f of readdirSync("models").filter((f) => /\.onnx(\.data)?$/.test(f))) {
    const to = `${out}/models/${f}`;
    if (!existsSync(to) || statSync(to).size !== statSync(`models/${f}`).size) cpSync(`models/${f}`, to);
  }
}
for (const f of readdirSync(`${out}/models`)) if (!existsSync(`models/${f}`)) rmSync(`${out}/models/${f}`);

const serve = process.argv.includes("--serve");
const opts = {
  entryPoints: ["src/main.js"], bundle: true, format: "esm", minify: true, sourcemap: serve,
  outfile: `${out}/app.js`, external: ["./alphatab/alphaTab.mjs", "./ort/ort.wasm.min.mjs"], logLevel: "info",
};

if (serve) {
  const ctx = await esbuild.context(opts);
  await ctx.watch();
  const types = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
    ".json": "application/json", ".wasm": "application/wasm", ".woff": "font/woff", ".woff2": "font/woff2", ".map": "application/json",
  };
  const root = resolve(out);
  const { handleLink } = await import("./scripts/link-helper.mjs");
  const server = createServer(async (req, res) => {
    try {
      if (await handleLink(req, res)) return;
    } catch (e) {
      console.error(e);
      if (!res.headersSent) res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "The link helper failed. See the server's terminal." }));
      return;
    }
    let path = normalize(join(root, decodeURIComponent(new URL(req.url, "http://x").pathname)));
    if (!path.startsWith(root)) { res.writeHead(403).end(); return; }
    if (existsSync(path) && statSync(path).isDirectory()) path = join(path, "index.html");
    if (!existsSync(path)) { res.writeHead(404).end("Not found"); return; }
    res.writeHead(200, {
      "Content-Type": types[extname(path)] || "application/octet-stream",
      "Content-Length": statSync(path).size,
      "Cache-Control": "no-cache",
      // Cross-origin isolation, so ONNX Runtime can use several threads.
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    });
    if (req.method === "HEAD") res.end(); else createReadStream(path).pipe(res);
  });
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
}
