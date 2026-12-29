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

test("a capo moves the tab frets down and leaves the pitches alone", async () => {
  const { fingerPiece } = await import("../src/guitar.js");
  // An open D chord shape, played with a capo on fret 2 (sounds E).
  const { fingering, lost } = fingerPiece([[52, 59, 64, 68]], { capo: 2 });
  assert.equal(lost, 0);
  assert.deepEqual(fingering[0].map((n) => `${n.string}:${n.fret}`), ["1:2", "2:3", "3:2", "4:0"]);
  assert.deepEqual(fingering[0].map((n) => n.pitch).sort((a, b) => a - b), [52, 59, 64, 68]);
});

test("drop D reaches the low D that standard tuning cannot", async () => {
  const { fingerPiece, tuningById } = await import("../src/guitar.js");
  const std = fingerPiece([[38, 45, 50]]);
  assert.equal(std.lost, 1);
  const drop = fingerPiece([[38, 45, 50]], { tuning: tuningById("dropD").pitches });
  assert.equal(drop.lost, 0);
  assert.deepEqual(drop.fingering[0].map((n) => `${n.string}:${n.fret}`), ["4:0", "5:0", "6:0"]);
});

test("the tuning is guessed only from solid low notes", async () => {
  const { suggestTuning } = await import("../src/guitar.js");
  const riff = Array.from({ length: 40 }, (_, i) => [40, 47, 52, 55, 59, 64][i % 6]);
  assert.equal(suggestTuning(riff), "standard");
  assert.equal(suggestTuning([...riff, 38]), "standard", "one stray low note is ignored");
  assert.equal(suggestTuning([...riff, 38, 38, 38, 45]), "dropD");
  assert.equal(suggestTuning([...riff, 39, 39, 39, 39]), "halfDown");
  assert.equal(suggestTuning([...riff, 36, 36, 36, 38]), "dropC");
  assert.equal(suggestTuning([]), "standard");
});

test("the score carries the chosen tuning and capo", () => {
  const { notes, onsets } = fakePerformance(100);
  const low = notes.map((n) => ({ ...n, pitch: n.pitch === 48 ? 38 : n.pitch }));
  const res = notesToScore(low, onsets, FPS, { capo: 0 });
  assert.equal(res.setup.tuning, "dropD");
  assert.ok(res.setup.guessed);
  assert.match(res.xml, /<staff-tuning line="1"><tuning-step>D<\/tuning-step><tuning-octave>2<\/tuning-octave>/);
  assert.ok(res.notes.some((n) => n.pitch === 38));
  const capo = notesToScore(notes, onsets, FPS, { tuning: "standard", capo: 3 });
  assert.match(capo.xml, /<capo>3<\/capo>/);
  assert.ok(!capo.setup.guessed);
  // Standard tuning set by hand: the low D cannot be played and is left out.
  const forced = notesToScore(low, onsets, FPS, { tuning: "standard" });
  assert.ok(forced.notes.every((n) => n.pitch >= 40));
});

test("piano notes are divided between two staves", () => {
  const { notes, onsets } = fakePerformance(100);
  const res = notesToScore(notes, onsets, FPS, { instrument: "piano" });
  assert.equal(res.staves.length, 2);
  assert.equal(res.setup, null);
  const count = res.staves.reduce((a, s) => a + s.chords.reduce((b, c) => b + c.notes.length, 0), 0);
  assert.equal(count, res.quantized.length);
});

test("notes within one hand position are not moved up the neck (issue 12)", () => {
  // The opening of a fingerstyle piece played with a capo on fret 4, in first
  // position: frets 1 and 3 alternate with open strings. Going between frets
  // 1 and 3 needs no move of the hand, so nothing belongs at fret 5.
  const bars = [[52], [64, 59], [68, 64], [52], [64, 59], [68, 64], [52], [59],
    [64], [66], [68, 52], [64], [71, 59], [64], [68], [66, 51], [71, 59], [66]];
  const got = assignFingering(bars, { capo: 4 });
  assert.ok(got.flat().every((n) => n.fret <= 3), JSON.stringify(got.map((c) => c.map((n) => `${n.string}:${n.fret}`))));
  // E4 on the B string at fret 1, B4 on the top string at fret 3, B3 on the open G string
  assert.deepEqual(got[11].map((n) => [n.string, n.fret]), [[2, 1]]);
  assert.deepEqual(got[12].map((n) => [n.string, n.fret]), [[1, 3], [3, 0]]);
});
