// A helper for the local server (`npm run serve`): given a YouTube link, it
// downloads the audio with yt-dlp and hands it to the page, which then
// transcribes it like an uploaded file. A page in a browser cannot fetch
// YouTube's audio itself, so this only exists when the page is served by
// `npm run serve`, on your own machine.
//
//   GET /api/link           -> {"available": true|false, "tool": "..."}
//   GET /api/link?url=...   -> the audio file, with its title in X-Title
//
// It needs yt-dlp (https://github.com/yt-dlp/yt-dlp). `npm run ytdlp` puts a
// copy in transcribe/bin/, which is used first; otherwise one on the PATH is
// used, or the command named by YT_DLP.

import { execFile } from "node:child_process";
import { createReadStream, mkdtempSync, readdirSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { pipeline } from "node:stream/promises";
import { extname, join } from "node:path";
import { localPath } from "./download-ytdlp.mjs";

const HOSTS = new Set(["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"]);
const MAX_SECONDS = 20 * 60;
const TYPES = { ".webm": "audio/webm", ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".opus": "audio/ogg", ".ogg": "audio/ogg", ".mp3": "audio/mpeg", ".wav": "audio/wav" };

// Ways to start yt-dlp, tried in order: [command, leading arguments].
const candidates = () => process.env.YT_DLP
  ? [[process.env.YT_DLP, []]]
  : [[localPath(), []], ["yt-dlp", []], ["python3", ["-m", "yt_dlp"]], ["python", ["-m", "yt_dlp"]], ["py", ["-m", "yt_dlp"]]];

// yt-dlp is given this program as its JavaScript runtime. Inside the desktop
// app that program is Electron, which behaves as Node.js with this set.
const childEnv = process.versions.electron ? { ...process.env, ELECTRON_RUN_AS_NODE: "1" } : process.env;

const run = (cmd, args, opts = {}) => new Promise((resolve) => {
  execFile(cmd, args, { windowsHide: true, maxBuffer: 16 * 1024 * 1024, env: childEnv, ...opts },
    (error, stdout, stderr) => resolve({ error, stdout: String(stdout), stderr: String(stderr) }));
});

let tool; // undefined = not looked for yet, null = not found
/** Look for yt-dlp again on the next request, after installing it. */
export function forgetTool() { tool = undefined; }
async function findTool() {
  if (tool !== undefined) return tool;
  tool = null;
  for (const [cmd, pre] of candidates()) {
    const r = await run(cmd, [...pre, "--version"], { timeout: 20000 });
    if (r.error || !r.stdout.trim()) continue;
    // YouTube needs yt-dlp to run some JavaScript. Recent versions can use
    // the Node.js that is running this server; older ones lack the option.
    const help = await run(cmd, [...pre, "--help"], { timeout: 20000 });
    const js = help.stdout.includes("--js-runtimes") ? ["--js-runtimes", `node:${process.execPath}`] : [];
    tool = { cmd, pre: [...pre, ...js], version: r.stdout.trim() };
    break;
  }
  return tool;
}

const VIDEO_ID = /^[A-Za-z0-9_-]{11}$/;

/**
 * The video a YouTube link points at, as a plain watch address with nothing
 * but the video's id, or null if the link is not a single YouTube video.
 * Everything else in the link is dropped: the playlist it was opened from,
 * the time it starts at, and sharing or tracking parameters. Handles
 * watch?v=, youtu.be/, /shorts/, /live/ and /embed/ links.
 */
export function youtubeUrl(text) {
  let u;
  try { u = new URL(String(text).trim()); } catch { return null; }
  if (u.protocol !== "https:" && u.protocol !== "http:") return null;
  const host = u.hostname.toLowerCase();
  if (!HOSTS.has(host) || u.username || u.password) return null;
  const parts = u.pathname.split("/").filter(Boolean);
  let id = null;
  if (host === "youtu.be") id = parts[0];
  else if (parts[0] === "watch") id = u.searchParams.get("v");
  else if (["shorts", "live", "embed", "v"].includes(parts[0])) id = parts[1];
  return id && VIDEO_ID.test(id) ? new URL(`https://www.youtube.com/watch?v=${id}`) : null;
}

/** The last line of yt-dlp's error output, without its "ERROR:" prefix. */
export function lastError(stderr) {
  const lines = stderr.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.startsWith("ERROR"));
  return (lines.at(-1) || stderr.trim().split(/\r?\n/).at(-1) || "yt-dlp failed").replace(/^ERROR:\s*/, "").slice(0, 300);
}

function json(res, code, body) {
  res.writeHead(code, { "Content-Type": "application/json", "Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin" });
  res.end(JSON.stringify(body));
}

/**
 * Handle a request to /api/link. Returns false if the request is for
 * something else, so the caller can serve it as a file.
 */
export async function handleLink(req, res) {
  const url = new URL(req.url, "http://localhost");
  if (url.pathname !== "/api/link") return false;
  // Only this page may use the helper: another site open in the browser must
  // not be able to make this machine download things.
  if (req.headers["sec-fetch-site"] !== "same-origin") { json(res, 403, { error: "Only the transcription page may use this." }); return true; }
  const found = await findTool();
  const link = url.searchParams.get("url");
  if (link === null) { json(res, 200, { available: !!found, tool: found ? `yt-dlp ${found.version}` : null }); return true; }
  if (!found) { json(res, 503, { error: 'yt-dlp is not installed. Run "npm run ytdlp" in transcribe/ and restart the server.' }); return true; }
  const target = youtubeUrl(link);
  if (!target) { json(res, 400, { error: "That is not a link to a single YouTube video. Open the video and copy its address." }); return true; }

  const dir = mkdtempSync(join(tmpdir(), "transcribe-link-"));
  try {
    const r = await run(found.cmd, [...found.pre,
      "--no-playlist", "--no-progress", "--no-warnings",
      "--format", "bestaudio[ext=webm]/bestaudio[ext=m4a]/bestaudio/best", // formats browsers decode, without needing ffmpeg
      "--match-filter", `duration <= ${MAX_SECONDS}`,
      "--max-filesize", "300m",
      "--output", join(dir, "audio.%(ext)s"),
      "--print", "after_move:%(title)s",
      "--", target.href], { timeout: 10 * 60 * 1000 });
    const file = readdirSync(dir).find((f) => f.startsWith("audio.") && !f.endsWith(".part"));
    if (r.error || !file) {
      const why = r.error?.killed ? "The download took too long."
        : !r.error ? `Nothing was downloaded. Videos over ${MAX_SECONDS / 60} minutes are skipped.`
        : lastError(r.stderr);
      json(res, 502, { error: why });
      return true;
    }
    const path = join(dir, file);
    const title = r.stdout.trim().split(/\r?\n/).at(-1) || "audio";
    res.writeHead(200, {
      "Content-Type": TYPES[extname(file)] || "application/octet-stream",
      "Content-Length": statSync(path).size,
      "Cache-Control": "no-store",
      "Cross-Origin-Resource-Policy": "same-origin",
      "X-Title": encodeURIComponent(title),
    });
    await pipeline(createReadStream(path), res).catch(() => {}); // the page may have gone away
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
  return true;
}
