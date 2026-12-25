#!/usr/bin/env node
// Score the page's note detection against known notes, in a headless browser.
//
//   npm run serve                       (in another terminal)
//   node scripts/eval.mjs guitar guitar,basic-pitch clip1.wav clip2.wav
//   node scripts/eval.mjs piano piano,basic-pitch piece.flac
//
// Arguments: the instrument, a comma-separated list of note models
// (guitar | piano | basic-pitch), then audio files. Beside each audio file
// there must be its true notes, with the same name: a .mid or .midi file, or
// a .json file holding {"notes": [[onsetSeconds, midiPitch], ...]}. A .json
// file may also hold "beats" and "downbeats": [seconds, ...]; the detected
// beats and bar lines are then scored too, each counting as right within 70 ms.
//
// A detected note counts as right when its pitch matches and its onset is
// within 50 ms, the usual "note onset" F-measure. Add --isolate to tick
// "Full song: isolate the instrument first", for recordings of a full mix. Needs Playwright, which is
// not installed by default: npm install --no-save playwright && npx playwright install chromium
// EVAL_URL overrides the page address (default http://localhost:8123/).

import { existsSync, readFileSync } from "node:fs";
import { basename } from "node:path";
import midiPkg from "@tonejs/midi";

const isolate = process.argv.includes("--isolate");
const [instrument, modelList, ...files] = process.argv.slice(2).filter((a) => a !== "--isolate");
if (!instrument || !modelList || !files.length) {
  console.error("usage: node scripts/eval.mjs <guitar|piano> <model,model,...> <audio files...>");
  process.exit(2);
}
const models = modelList.split(",");

function truthFor(file) {
  const stem = file.replace(/\.[^.]+$/, "");
  for (const ext of [".mid", ".midi"]) {
    if (existsSync(stem + ext)) {
      const midi = new midiPkg.Midi(readFileSync(stem + ext));
      return { notes: midi.tracks.flatMap((t) => t.notes).map((n) => [n.time, n.midi]) };
    }
  }
  if (existsSync(`${stem}.json`)) {
    const json = JSON.parse(readFileSync(`${stem}.json`, "utf8"));
    return { notes: json.notes.map((n) => [n[0], n[1]]), beats: json.beats, downbeats: json.downbeats };
  }
  throw new Error(`No true notes for ${file}: expected ${stem}.mid, .midi or .json`);
}

export function score(truth, detected, tolerance = 0.05) {
  const used = new Set();
  let hits = 0;
  for (const [time, pitch] of truth) {
    let best = -1, bestDist = tolerance;
    detected.forEach((d, j) => {
      const dist = Math.abs(d.start - time);
      if (!used.has(j) && d.pitch === pitch && dist <= bestDist) { bestDist = dist; best = j; }
    });
    if (best >= 0) { used.add(best); hits++; }
  }
  const precision = detected.length ? hits / detected.length : 0;
  const recall = truth.length ? hits / truth.length : 0;
  return { precision, recall, f: precision + recall ? (2 * precision * recall) / (precision + recall) : 0 };
}

/** Beat F-measure: each true beat matches at most one detected beat within the tolerance. */
export function scoreBeats(truth, detected, tolerance = 0.07) {
  return score(truth.map((t) => [t, 0]), detected.map((t) => ({ start: t, pitch: 0 })), tolerance);
}

let chromium;
try {
  ({ chromium } = await import("playwright"));
} catch {
  console.error("Playwright is not installed. Run: npm install --no-save playwright && npx playwright install chromium");
  process.exit(2);
}

const pct = (x) => (x * 100).toFixed(1).padStart(5);
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(process.env.EVAL_URL || "http://localhost:8123/");
await page.waitForFunction(() => document.querySelectorAll("#model option").length > 1);
const missing = await page.$$eval("#model option", (opts, wanted) => opts.filter((o) => wanted.includes(o.value) && o.disabled).map((o) => o.value), models);
if (missing.length) {
  console.error(`Not downloaded: ${missing.join(", ")}. Run "npm run models" and restart "npm run serve".`);
  await browser.close();
  process.exit(1);
}
await page.selectOption("#instrument", instrument);
if (isolate) {
  if (await page.isDisabled("#isolate")) { console.error('The separation model is not downloaded. Run "npm run models".'); await browser.close(); process.exit(1); }
  await page.check("#isolate");
}

const totals = Object.fromEntries(models.map((m) => [m, []]));
const beatScores = [], barScores = [];
console.log(`${"file".padEnd(28)} ${"model".padEnd(12)}  prec   rec     F  notes found/true  beat F  bar F  metre  tempo  time`);
for (const file of files) {
  const { notes: truth, beats: trueBeats, downbeats: trueBars } = truthFor(file);
  for (const model of models) {
    await page.selectOption("#model", model);
    await page.setInputFiles("#file", file);
    await page.waitForFunction(([name, id]) => {
      const s = window.transcribeState;
      return !s.busy && !s.again && ((s.doneFile && s.doneFile.name === name && s.model.id === id) || document.getElementById("status").textContent.startsWith("Failed"));
    }, [basename(file), model], { timeout: 30 * 60 * 1000 });
    const status = await page.textContent("#status");
    if (status.startsWith("Failed")) { console.log(`${basename(file).padEnd(28)} ${model.padEnd(12)}  ${status}`); continue; }
    const detected = await page.evaluate(() => window.transcribeState.result.notes.map((n) => ({ start: n.start, pitch: n.pitch })));
    const s = score(truth, detected);
    totals[model].push(s);
    const found = await page.evaluate(() => { const r = window.transcribeState.result; return { beats: r.beats, downbeats: r.downbeats, bpm: r.bpm, beatsPerBar: r.beatsPerBar }; });
    // Score beats inside the span the truth covers.
    const b = trueBeats ? scoreBeats(trueBeats, found.beats.filter((t) => t >= trueBeats[0] - 0.07 && t <= trueBeats.at(-1) + 0.07)) : null;
    const inSpan = (t) => t >= trueBeats[0] - 0.07 && t <= trueBeats.at(-1) + 0.07;
    const d = trueBars && trueBeats ? scoreBeats(trueBars, found.downbeats.filter(inSpan)) : null;
    if (b && model === models[0]) beatScores.push(b.f);
    if (d && model === models[0]) barScores.push(d.f);
    console.log(`${basename(file).slice(0, 28).padEnd(28)} ${model.padEnd(12)} ${pct(s.precision)} ${pct(s.recall)} ${pct(s.f)}  ${String(detected.length).padStart(5)}/${String(truth.length).padEnd(5)}      ${b ? pct(b.f) : "    -"}  ${d ? pct(d.f) : "    -"}    ${found.beatsPerBar}/4  ${String(Math.round(found.bpm)).padStart(5)}  ${(status.match(/Done in ([\d.]+ s)/) || [])[1] || ""}`);
  }
}
for (const [model, all] of Object.entries(totals)) {
  if (all.length < 2) continue;
  const mean = (k) => all.reduce((a, s) => a + s[k], 0) / all.length;
  console.log(`${"MEAN".padEnd(28)} ${model.padEnd(12)} ${pct(mean("precision"))} ${pct(mean("recall"))} ${pct(mean("f"))}`);
}
const mean = (xs) => pct(xs.reduce((a, x) => a + x, 0) / xs.length);
if (beatScores.length > 1) console.log(`MEAN beat F ${mean(beatScores)}${barScores.length ? `, bar F ${mean(barScores)}` : ""} (${models[0]})`);
await browser.close();
