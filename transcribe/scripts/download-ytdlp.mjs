#!/usr/bin/env node
// Download yt-dlp's standalone program for this computer into transcribe/bin/,
// so the YouTube link box works without installing Python or anything else.
// It is the latest release from https://github.com/yt-dlp/yt-dlp, checked
// against that release's SHA-256 list. Run it again to update: YouTube
// changes often, and an old yt-dlp stops working.
//
//   node scripts/download-ytdlp.mjs      (or: npm run ytdlp)

import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";

const RELEASE = "https://github.com/yt-dlp/yt-dlp/releases/latest/download";
const ASSETS = {
  "win32-x64": "yt-dlp.exe", "win32-arm64": "yt-dlp_arm64.exe", "win32-ia32": "yt-dlp_x86.exe",
  "darwin-x64": "yt-dlp_macos", "darwin-arm64": "yt-dlp_macos",
  "linux-x64": "yt-dlp_linux", "linux-arm64": "yt-dlp_linux_aarch64",
};

/**
 * Where the downloaded program lives, for this platform: transcribe/bin/, or
 * the folder named by TRANSCRIBE_BIN (the desktop app sets it, because it
 * cannot write inside its own package).
 */
export function localPath(platform = process.platform) {
  const dir = process.env.TRANSCRIBE_BIN || join(dirname(fileURLToPath(import.meta.url)), "..", "bin");
  return join(dir, platform === "win32" ? "yt-dlp.exe" : "yt-dlp");
}

async function get(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} from ${url}`);
  return Buffer.from(await res.arrayBuffer());
}

/** Download, verify and install yt-dlp. Returns its version. Throws with a message for the user. */
export async function installYtDlp(log = console.log) {
  const asset = ASSETS[`${process.platform}-${process.arch}`];
  if (!asset) throw new Error(`There is no standalone yt-dlp for ${process.platform} ${process.arch}. Install it yourself (see the README); any yt-dlp on the PATH is found.`);
  log(`Downloading ${asset} (about 35 MB)…`);
  const [sums, program] = await Promise.all([get(`${RELEASE}/SHA2-256SUMS`), get(`${RELEASE}/${asset}`)]);
  const want = sums.toString("utf8").split(/\r?\n/).map((l) => l.trim().split(/\s+/)).find((p) => p[1] === asset)?.[0];
  const got = createHash("sha256").update(program).digest("hex");
  if (!want || want !== got) throw new Error(`${asset} does not match the release's SHA-256 list. Nothing was installed.`);
  const path = localPath();
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(`${path}.part`, program);
  rmSync(path, { force: true });
  renameSync(`${path}.part`, path);
  if (process.platform !== "win32") chmodSync(path, 0o755);
  try {
    return execFileSync(path, ["--version"], { encoding: "utf8", timeout: 60000, windowsHide: true }).trim();
  } catch (e) {
    throw new Error(`yt-dlp was saved to ${path} but would not run: ${e.message.split("\n")[0]}\nOn Linux systems without glibc (such as Alpine), install yt-dlp with your package manager instead.`);
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  try {
    const version = await installYtDlp();
    console.log(`yt-dlp ${version} is in ${localPath()}. Restart "npm run serve" and the YouTube link box will work.`);
  } catch (e) {
    console.error(e.message);
    process.exit(1);
  }
}
