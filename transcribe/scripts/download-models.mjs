#!/usr/bin/env node
// Download the guitar and piano transcription models, the beat tracker (80 to
// 100 MB each) and the source separation model (285 MB) into
// transcribe/models/, and check each file's size and SHA-256.
//
//   node scripts/download-models.mjs            all four models, about 570 MB
//   node scripts/download-models.mjs guitar     only some (guitar | piano | beats | separator)
//   node scripts/download-models.mjs --check    verify what is there, download nothing
//
// Files that are already present and correct are skipped. Needs Node 18+.
// MUSICFIT_MODELS_URL overrides the base URL, for a mirror or a local copy.

import { createHash } from "node:crypto";
import { createReadStream, createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync } from "node:fs";
import { dirname, join } from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const spec = JSON.parse(readFileSync(join(here, "models.json"), "utf8"));
const base = `${spec.source}/resolve/${spec.revision}`;

export const MODEL_NAMES = Object.keys(spec.models);
/** Total size in bytes of the named models' files. */
export const modelBytes = (names = MODEL_NAMES) => names.flatMap((n) => spec.models[n].files).reduce((a, f) => a + f.bytes, 0);

async function sha256(path) {
  const hash = createHash("sha256");
  await pipeline(createReadStream(path), hash);
  return hash.digest("hex");
}

async function isGood(path, file) {
  return existsSync(path) && statSync(path).size === file.bytes && (await sha256(path)) === file.sha256;
}

async function download(file, from, dest, onBytes) {
  const path = join(dest, file.name), tmp = `${path}.part`;
  const res = await fetch(`${from}/${file.name}`);
  if (!res.ok) throw new Error(`${file.name}: HTTP ${res.status} from ${res.url}`);
  let got = 0;
  const progress = new TransformStream({
    transform(chunk, ctrl) {
      got += chunk.length;
      onBytes(chunk.length, got);
      ctrl.enqueue(chunk);
    },
  });
  await pipeline(Readable.fromWeb(res.body.pipeThrough(progress)), createWriteStream(tmp));
  if (!(await isGood(tmp, file))) {
    rmSync(tmp, { force: true });
    throw new Error(`${file.name}: downloaded file does not match the expected size or SHA-256`);
  }
  renameSync(tmp, path);
}

/** Which of the named models are missing or damaged in `dest` (sizes only, so it is quick). */
export function missingModels(dest, names = MODEL_NAMES) {
  return names.filter((n) => spec.models[n].files.some((f) => {
    const path = join(dest, f.name);
    return !existsSync(path) || statSync(path).size !== f.bytes;
  }));
}

/**
 * Download the named models into `dest`, skipping files already there and
 * correct. `log(line)` gets one line per step; `onProgress(done, total)` gets
 * bytes so far over all files to fetch; `onFile(file, got)` gets one file's.
 * Returns true if every file is now present and verified.
 */
export async function downloadModels({ dest, names = MODEL_NAMES, checkOnly = false, log = console.log, onProgress = () => {}, onFile = () => {} }) {
  mkdirSync(dest, { recursive: true });
  let ok = true, done = 0;
  const total = modelBytes(names);
  for (const name of names) {
    const model = spec.models[name];
    log(`${name}: ${model.about}`);
    for (const file of model.files) {
      const path = join(dest, file.name);
      if (await isGood(path, file)) { log(`  ${file.name}  ok`); done += file.bytes; onProgress(done, total); continue; }
      if (checkOnly) { log(`  ${file.name}  ${existsSync(path) ? "WRONG (size or hash)" : "missing"}`); ok = false; continue; }
      const before = done;
      try {
        // A model can come from its own repository; the override replaces them all.
        await download(file, process.env.MUSICFIT_MODELS_URL || model.url || base, dest,
          (n, got) => { done += n; onProgress(done, total); onFile(file, got); });
        log(`  ${file.name}  downloaded and verified`);
      } catch (e) {
        done = before;
        log(`  ${e.message}`);
        ok = false;
      }
    }
  }
  return ok;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  const checkOnly = args.includes("--check");
  const wanted = args.filter((a) => !a.startsWith("--"));
  for (const w of wanted) {
    if (!spec.models[w]) {
      console.error(`Unknown model "${w}". Choose from: ${MODEL_NAMES.join(", ")}.`);
      process.exit(2);
    }
  }
  const dest = join(here, "..", "models");
  const mb = (n) => (n / 1e6).toFixed(1);
  let shown = "";
  const ok = await downloadModels({
    dest, names: wanted.length ? wanted : MODEL_NAMES, checkOnly,
    log: (line) => { if (shown) { process.stdout.write("\n"); shown = ""; } console.log(line); },
    onFile: (file, got) => {
      const text = `  ${file.name}  ${mb(got)} / ${mb(file.bytes)} MB`;
      const step = Math.floor((got / file.bytes) * 20);
      if (process.stdout.isTTY && step !== shown) { shown = step; process.stdout.write(`\r${text}`); }
    },
  });
  if (!ok) process.exit(1);
  if (!checkOnly) console.log(`\nModels are in ${dest}. Run "npm run build" (or "npm run serve") so the page picks them up.`);
}
