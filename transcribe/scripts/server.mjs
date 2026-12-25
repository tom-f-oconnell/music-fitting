// The local web server behind `npm run serve` and the desktop app. It serves
// the built page with the headers that let the models use several CPU
// threads, and answers /api/link (scripts/link-helper.mjs).
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve, sep } from "node:path";
import { handleLink } from "./link-helper.mjs";

const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".wasm": "application/wasm", ".woff": "font/woff", ".woff2": "font/woff2", ".map": "application/json",
};

/** The file a URL path names under root, or null if it would fall outside it. */
function under(root, urlPath) {
  const path = normalize(join(root, urlPath));
  return path === root || path.startsWith(root + sep) ? path : null;
}

/**
 * A server for the page in `root`. If `modelsDir` is given, /models/ is
 * served from there instead, so models can live outside the page's folder.
 */
export function createAppServer({ root, modelsDir }) {
  root = resolve(root);
  if (modelsDir) modelsDir = resolve(modelsDir);
  return createServer(async (req, res) => {
    try {
      if (await handleLink(req, res)) return;
    } catch (e) {
      console.error(e);
      if (!res.headersSent) res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ error: "The link helper failed. See the server's terminal." }));
      return;
    }
    let urlPath;
    try { urlPath = decodeURIComponent(new URL(req.url, "http://x").pathname); } catch { res.writeHead(400).end(); return; }
    let path = modelsDir && urlPath.startsWith("/models/") ? under(modelsDir, urlPath.slice("/models/".length)) : under(root, urlPath);
    if (!path) { res.writeHead(403).end(); return; }
    if (existsSync(path) && statSync(path).isDirectory()) path = join(path, "index.html");
    if (!existsSync(path)) { res.writeHead(404).end("Not found"); return; }
    res.writeHead(200, {
      "Content-Type": TYPES[extname(path)] || "application/octet-stream",
      "Content-Length": statSync(path).size,
      "Cache-Control": "no-cache",
      // Cross-origin isolation, so ONNX Runtime can use several threads.
      "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp",
    });
    if (req.method === "HEAD") res.end(); else createReadStream(path).pipe(res);
  });
}
