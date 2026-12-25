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
const dest = join(here, "..", "models");
const base = process.env.MUSICFIT_MODELS_URL || `${spec.source}/resolve/${spec.revision}`;

const args = process.argv.slice(2);
const checkOnly = args.includes("--check");
const wanted = args.filter((a) => !a.startsWith("--"));
for (const w of wanted) {
  if (!spec.models[w]) {
    console.error(`Unknown model "${w}". Choose from: ${Object.keys(spec.models).join(", ")}.`);
    process.exit(2);
  }
}
const names = wanted.length ? wanted : Object.keys(spec.models);

async function sha256(path) {
  const hash = createHash("sha256");
  await pipeline(createReadStream(path), hash);
  return hash.digest("hex");
}

async function isGood(path, file) {
  return existsSync(path) && statSync(path).size === file.bytes && (await sha256(path)) === file.sha256;
}

async function download(file, from) {
  const path = join(dest, file.name), tmp = `${path}.part`;
  const res = await fetch(`${from}/${file.name}`);
  if (!res.ok) throw new Error(`${file.name}: HTTP ${res.status} from ${res.url}`);
  let got = 0, shown = -1;
  const mb = (n) => (n / 1e6).toFixed(1);
  const progress = new TransformStream({
    transform(chunk, ctrl) {
      got += chunk.length;
      const pct = Math.floor((got / file.bytes) * 20);
      if (pct !== shown && process.stdout.isTTY) {
        shown = pct;
        process.stdout.write(`\r  ${file.name}  ${mb(got)} / ${mb(file.bytes)} MB`);
      }
      ctrl.enqueue(chunk);
    },
  });
  await pipeline(Readable.fromWeb(res.body.pipeThrough(progress)), createWriteStream(tmp));
  if (process.stdout.isTTY) process.stdout.write("\n");
  if (!(await isGood(tmp, file))) {
    rmSync(tmp, { force: true });
    throw new Error(`${file.name}: downloaded file does not match the expected size or SHA-256`);
  }
  renameSync(tmp, path);
}

mkdirSync(dest, { recursive: true });
let failed = false;
for (const name of names) {
  const model = spec.models[name];
  console.log(`${name}: ${model.about}`);
  for (const file of model.files) {
    const path = join(dest, file.name);
    if (await isGood(path, file)) { console.log(`  ${file.name}  ok`); continue; }
    if (checkOnly) { console.log(`  ${file.name}  ${existsSync(path) ? "WRONG (size or hash)" : "missing"}`); failed = true; continue; }
    try {
      // A model can come from its own repository; the override replaces them all.
      await download(file, process.env.MUSICFIT_MODELS_URL || model.url || base);
      console.log(`  ${file.name}  downloaded and verified`);
    } catch (e) {
      console.error(`  ${e.message}`);
      failed = true;
    }
  }
}
if (failed) process.exit(1);
if (!checkOnly) console.log(`\nModels are in ${dest}. Run "npm run build" (or "npm run serve") so the page picks them up.`);
