import test from "node:test";
import assert from "node:assert/strict";
import { trackBeats, quantize, toChords } from "../src/rhythm.js";
import { assignFingering } from "../src/guitar.js";
import { splitDuration } from "../src/musicxml.js";
import { notesToScore } from "../src/pipeline.js";
import { estimateKey } from "../src/key.js";

const FPS = 86;

// Eighth notes at 100 BPM, a C major arpeggio, with small timing jitter.
function fakePerformance(bpm = 100, bars = 4) {
  const beat = 60 / bpm;
  const pitches = [48, 52, 55, 60, 64, 60, 55, 52];
  const notes = [];
  let seed = 1;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.03;
  for (let i = 0; i < bars * 8; i++) {
    const start = 0.5 + i * beat / 2 + rnd();
    notes.push({ start, end: start + beat / 2 * 0.9, pitch: pitches[i % 8], velocity: i % 2 ? 0.6 : 0.9 });
  }
  const nFrames = Math.ceil((notes.at(-1).end + 1) * FPS);
  const onsets = Array.from({ length: nFrames }, () => new Array(88).fill(0));
  for (const n of notes) onsets[Math.round(n.start * FPS)][n.pitch - 21] = n.velocity;
  return { notes, onsets };
}

test("beat tracker finds the tempo", () => {
  const { onsets } = fakePerformance(100);
  const env = onsets.map((r) => r.reduce((a, b) => a + b));
  const { bpm } = trackBeats(Float32Array.from(env), FPS);
  // 100 BPM, or its double since the notes are eighths.
  assert.ok(Math.abs(bpm - 100) < 4 || Math.abs(bpm - 200) < 8, `bpm ${bpm}`);
});

test("quantize puts eighth notes on even 16th slots", () => {
  const { notes } = fakePerformance(100);
  const beats = Array.from({ length: 40 }, (_, i) => 0.5 + i * 0.6);
  const { notes: q } = quantize(notes, beats);
  const slots = q.map((n) => n.slot);
  for (let i = 1; i < slots.length; i++) assert.equal(slots[i] - slots[i - 1], 2);
  assert.equal(slots[0] % 16, 0);
});

test("fingering keeps a C chord in open position", () => {
  const [f] = assignFingering([[48, 52, 55, 60, 64]]);
  assert.deepEqual(f.map((n) => `${n.string}:${n.fret}`), ["1:0", "2:1", "3:0", "4:2", "5:3"]);
});

test("fingering moves little along a scale", () => {
  const scale = [55, 57, 59, 60, 62, 64, 65, 67].map((p) => [p]);
  const f = assignFingering(scale).map((c) => c[0].fret);
  assert.ok(Math.max(...f) <= 5, `frets ${f}`);
});

test("splitDuration writes a bar-long note across beats", () => {
  assert.deepEqual(splitDuration(0, 16).map((v) => v[0]), [16]);
  assert.deepEqual(splitDuration(2, 6).map((v) => v[0]), [2, 4]);
  assert.equal(splitDuration(1, 15).reduce((a, v) => a + v[0], 0), 15);
});

test("key of a C major arpeggio is C", () => {
  assert.equal(estimateKey([48, 52, 55, 60, 64, 67].map((p) => ({ pitch: p }))).fifths, 0);
});

test("pipeline makes MusicXML with string and fret", () => {
  const { notes, onsets } = fakePerformance(100);
  for (const instrument of ["guitar", "piano"]) {
    const { xml, staves } = notesToScore(notes, onsets, FPS, { instrument, bpm: 100 });
    assert.match(xml, /<score-partwise/);
    if (instrument === "guitar") assert.match(xml, /<string>\d<\/string><fret>\d+<\/fret>/);
    else assert.equal(staves.length, 2);
    // Every measure's durations add up per staff.
    for (const m of xml.split("<measure ").slice(1)) {
      const parts = m.split("<backup>");
      for (const p of parts) {
        const durs = [...p.matchAll(/<note>(?!<chord\/>).*?<duration>(\d+)<\/duration>/g)].map((x) => +x[1]);
        assert.equal(durs.reduce((a, b) => a + b, 0), 16, m.slice(0, 200));
      }
    }
  }
});

test("cleanup merges a split note and drops an overtone", async () => {
  const { mergeSplitNotes, dropOvertones } = await import("../src/cleanup.js");
  const merged = mergeSplitNotes([{ start: 0, end: 0.3, pitch: 50, velocity: 0.8 }, { start: 0.31, end: 0.6, pitch: 50, velocity: 0.6 }]);
  assert.equal(merged.length, 1);
  assert.equal(merged[0].end, 0.6);
  const kept = dropOvertones([{ start: 0, end: 1, pitch: 50, velocity: 0.8 }, { start: 0.01, end: 1, pitch: 62, velocity: 0.4 }]);
  assert.deepEqual(kept.map((n) => n.pitch), [50]);
});
