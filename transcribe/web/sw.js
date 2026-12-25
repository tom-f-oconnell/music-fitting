// Service worker for hosted copies of the page (see registerServiceWorker in
// src/main.js). It does two things:
//
// 1. Keeps the page's own files so it opens offline. The models are stored
//    separately by the page (src/modelstore.js) when they are first used.
// 2. Adds the cross-origin isolation headers to the page's files. Static
//    hosts such as GitHub Pages cannot send them, and without them the
//    models run on one CPU core.
//
// build.mjs fills in the version and the file list.
const CACHE = "transcribe-page-__VERSION__";
const FILES = "__FILES__";

self.addEventListener("install", (event) => {
  event.waitUntil((async () => {
    const cache = await caches.open(CACHE);
    // One at a time and tolerant of failures: a file that is missed is
    // fetched and stored the first time the page asks for it.
    for (const f of FILES) await cache.add(new Request(f, { cache: "reload" })).catch(() => {});
    await self.skipWaiting();
  })());
});

self.addEventListener("activate", (event) => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith("transcribe-page-") && name !== CACHE) await caches.delete(name);
    }
    await self.clients.claim();
  })());
});

function isolated(response) {
  if (!response || response.status === 0) return response;
  const headers = new Headers(response.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  headers.set("Cross-Origin-Resource-Policy", "same-origin");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}

self.addEventListener("fetch", (event) => {
  const req = event.request;
  // Only the page's own files. Model downloads from other sites pass through.
  if (req.method !== "GET" || new URL(req.url).origin !== self.location.origin) return;
  event.respondWith((async () => {
    const cache = await caches.open(CACHE);
    const stored = await cache.match(req, { ignoreSearch: req.mode === "navigate" });
    // The page itself comes from the network when there is one, so a new
    // version shows up on the next visit; everything else is versioned with it.
    if (stored && req.mode !== "navigate") return isolated(stored);
    try {
      const fresh = await fetch(req);
      if (fresh.ok && fresh.status === 200) cache.put(req, fresh.clone()).catch(() => {});
      return isolated(fresh);
    } catch (e) {
      if (stored) return isolated(stored);
      throw e;
    }
  })());
});
