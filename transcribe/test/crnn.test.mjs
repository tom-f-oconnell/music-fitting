import test from "node:test";
import assert from "node:assert/strict";
import { runWindows, decodeNotes, onsetRows, OUTPUTS, N_PITCHES, FPS, SAMPLE_RATE } from "../src/crnn.js";

// A fake model: every output frame holds the window's first sample, so the
// stitched output shows which window each frame came from.
const fake = async (win) => Object.fromEntries(OUTPUTS.map((k) => [k, new Float32Array(1001 * N_PITCHES).fill(win[0])]));

test("runWindows stitches the middle of overlapping windows", async () => {
  const samples = new Float32Array(22 * SAMPLE_RATE);
  for (let i = 0; i < samples.length; i++) samples[i] = Math.floor(i / (5 * SAMPLE_RATE)); // 0,1,2,3,4 per 5 s
  const out = await runWindows(samples, fake);
  assert.equal(out.nFrames, 22 * FPS);
  const at = (sec) => out.frame[Math.round(sec * FPS) * N_PITCHES];
  // Windows start at 0, 5, 10, 15 s and are labelled 0..3. The first covers 0-7.5 s.
  assert.deepEqual([1, 7, 8, 12, 13, 17, 18, 21].map(at), [0, 0, 1, 1, 2, 2, 3, 3]);
});

test("runWindows pads a short clip to one window", async () => {
  let calls = 0;
  const out = await runWindows(new Float32Array(3 * SAMPLE_RATE), async (w) => { calls++; assert.equal(w.length, 160000); return fake(w); });
  assert.equal(calls, 1);
  assert.equal(out.nFrames, 300);
});

function blank(nFrames) {
  const z = () => new Float32Array(nFrames * N_PITCHES);
  return { onset: z(), offset: z(), frame: z(), velocity: z(), nFrames };
}
const set = (arr, frame, pitch, v) => { arr[frame * N_PITCHES + (pitch - 21)] = v; };
function peak(arr, frame, pitch, left = 0.5, right = 0.5) {
  set(arr, frame - 2, pitch, 0.1); set(arr, frame - 1, pitch, left); set(arr, frame, pitch, 0.9);
  set(arr, frame + 1, pitch, right); set(arr, frame + 2, pitch, 0.1);
}

test("decodeNotes finds a note and where its frames end", () => {
  const out = blank(500);
  peak(out.onset, 100, 60);
  for (let f = 100; f < 180; f++) set(out.frame, f, 60, 0.8);
  set(out.velocity, 100, 60, 0.7);
  const notes = decodeNotes(out);
  assert.equal(notes.length, 1);
  assert.equal(notes[0].pitch, 60);
  assert.ok(Math.abs(notes[0].start - 1.0) < 1e-6);
  assert.ok(Math.abs(notes[0].end - 1.8) < 1e-6);
  assert.ok(Math.abs(notes[0].velocity - 0.7) < 1e-6);
});

test("decodeNotes places an onset between frames", () => {
  const out = blank(300);
  peak(out.onset, 100, 60, 0.3, 0.7); // leans late
  for (let f = 100; f < 150; f++) set(out.frame, f, 60, 0.8);
  const [n] = decodeNotes(out);
  assert.ok(n.start > 1.0 && n.start < 1.005, `start ${n.start}`);
});

test("decodeNotes ends a note at the next onset of the same pitch", () => {
  const out = blank(400);
  peak(out.onset, 100, 64); peak(out.onset, 150, 64);
  for (let f = 100; f < 250; f++) set(out.frame, f, 64, 0.8);
  const notes = decodeNotes(out);
  assert.equal(notes.length, 2);
  assert.ok(Math.abs(notes[0].end - 1.49) < 1e-6);
  assert.ok(Math.abs(notes[1].end - 2.5) < 1e-6);
});

test("decodeNotes respects the onset threshold", () => {
  const out = blank(300);
  peak(out.onset, 100, 60);
  assert.equal(decodeNotes(out, { onsetThreshold: 0.95 }).length, 0);
});

test("onsetRows gives one row of 88 per frame", () => {
  const out = blank(10);
  set(out.onset, 3, 21, 1);
  const rows = onsetRows(out);
  assert.equal(rows.length, 10);
  assert.equal(rows[3].length, 88);
  assert.equal(rows[3][0], 1);
});
