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

/** Where the downloaded program lives, for this platform. */
export function localPath(platform = process.platform) {
  const here = dirname(fileURLToPath(import.meta.url));
  return join(here, "..", "bin", platform === "win32" ? "yt-dlp.exe" : "yt-dlp");
}

async function get(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} from ${url}`);
  return Buffer.from(await res.arrayBuffer());
}

async function main() {
  const asset = ASSETS[`${process.platform}-${process.arch}`];
  if (!asset) {
    console.error(`There is no standalone yt-dlp for ${process.platform} ${process.arch}. Install it yourself (see the README); the page finds any yt-dlp on the PATH.`);
    process.exit(1);
  }
  console.log(`Downloading ${asset} (about 35 MB)…`);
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
  let version = "";
  try {
    version = execFileSync(path, ["--version"], { encoding: "utf8", timeout: 60000 }).trim();
  } catch (e) {
    console.error(`It was saved to ${path} but would not run: ${e.message.split("\n")[0]}\nOn Linux systems without glibc (such as Alpine), install yt-dlp with your package manager instead.`);
    process.exit(1);
  }
  console.log(`yt-dlp ${version} is in ${path}. Restart "npm run serve" and the YouTube link box will work.`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  main().catch((e) => { console.error(e.message); process.exit(1); });
}
