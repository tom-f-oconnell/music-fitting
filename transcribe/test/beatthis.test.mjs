import test from "node:test";
import assert from "node:assert/strict";
import { melFilters, logMel, runChunks, pickPeaks, decodeBeats, metre, SAMPLE_RATE, N_MELS } from "../src/beatthis.js";
import { quantize } from "../src/rhythm.js";
import { notesToScore } from "../src/pipeline.js";

test("mel filters cover 30 Hz to 11 kHz in 128 rising bands", () => {
  const f = melFilters();
  assert.equal(f.length, 128);
  const centre = (taps) => taps.reduce((a, [k, w]) => a + k * w, 0) / taps.reduce((a, [, w]) => a + w, 0);
  const hz = (bin) => (bin * SAMPLE_RATE) / 1024;
  const usable = f.filter((t) => t.length);
  // The lowest bands are narrower than one FFT bin and can be empty, as in torchaudio.
  assert.ok(usable.length > 110, `${usable.length} non-empty bands`);
  const centres = usable.map(centre);
  for (let i = 1; i < centres.length; i++) assert.ok(centres[i] >= centres[i - 1]);
  assert.ok(hz(centres.at(-1)) > 10000 && hz(centres.at(-1)) < 11000);
  assert.ok(Math.max(...f.flat().map(([, w]) => w)) <= 1);
});

test("logMel puts a sine in the band at its frequency, at 50 frames a second", () => {
  const samples = Float32Array.from({ length: SAMPLE_RATE * 2 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 1000 * i) / SAMPLE_RATE));
  const { data, nFrames } = logMel(samples);
  assert.equal(nFrames, 101);
  const frame = data.subarray(50 * N_MELS, 51 * N_MELS);
  const peak = frame.indexOf(Math.max(...frame));
  const filters = melFilters();
  const bins = filters[peak].map(([k]) => (k * SAMPLE_RATE) / 1024);
  assert.ok(Math.min(...bins) <= 1000 && Math.max(...bins) >= 1000, `peak band spans ${bins}`);
  // A full-scale-ish sine: magnitude 0.5 * 512 / sqrt(1024) = 8 at the peak bin, so log1p(8000 * w) is about 8 to 9.
  assert.ok(frame[peak] > 7 && frame[peak] < 9.5, `peak value ${frame[peak]}`);
  assert.ok(logMel(new Float32Array(SAMPLE_RATE)).data.every((v) => v === 0));
});

test("runChunks covers every frame once, earlier chunks winning", async () => {
  for (const nFrames of [200, 1500, 1600, 4000]) {
    const spect = { data: new Float32Array(nFrames * N_MELS), nFrames };
    for (let t = 0; t < nFrames; t++) spect.data[t * N_MELS] = t + 1; // frame number, 0 = padding
    const lens = [];
    const out = await runChunks(spect, async (chunk, frames) => {
      lens.push(frames);
      const col = Float32Array.from({ length: frames }, (_, i) => chunk[i * N_MELS]);
      return { beat: col, downbeat: col };
    });
    assert.ok(lens.every((l) => l <= 1500));
    for (let t = 0; t < nFrames; t++) assert.equal(out.beat[t], t + 1, `frame ${t} of ${nFrames}`);
  }
});

test("pickPeaks keeps positive local maxima and merges neighbours", () => {
  const x = new Float32Array(60).fill(-5);
  x[10] = 2; x[11] = 2; // a flat top: one beat at 10.5
  x[30] = 3; x[32] = 1; // 32 is within 3 frames of a larger value
  x[50] = -1; // negative: no beat
  assert.deepEqual(pickPeaks(x), [10.5, 30]);
});

test("decodeBeats snaps downbeats to beats, and metre reads 3/4", () => {
  const beat = new Float32Array(1000).fill(-5), downbeat = new Float32Array(1000).fill(-5);
  for (let i = 0; i < 18; i++) { beat[25 + i * 50] = 4; if (i % 3 === 1) downbeat[26 + i * 50] = 4; }
  const info = decodeBeats({ beat, downbeat });
  assert.equal(info.beats.length, 18);
  assert.deepEqual(info.downbeats.slice(0, 2), [1.5, 4.5]);
  const m = metre(info);
  assert.equal(Math.round(m.bpm), 60);
  assert.equal(m.beatsPerBar, 3);
  assert.equal(m.downbeat, 1);
});

test("quantize starts bars on the given downbeat", () => {
  const beats = Array.from({ length: 12 }, (_, i) => i * 0.5);
  // First note is on beat 1, a pickup; the bar starts on beat 2.
  const notes = [1, 2, 3, 4, 5].map((b) => ({ start: b * 0.5, end: b * 0.5 + 0.4, pitch: 60, velocity: 0.8 }));
  const { notes: q, slotsPerBar } = quantize(notes, beats, { beatsPerBar: 3, downbeat: 2 });
  assert.equal(slotsPerBar, 12);
  assert.deepEqual(q.map((n) => n.slot), [8, 12, 16, 20, 24]);
});

test("pipeline writes 3/4 bars from beat tracker output", () => {
  const beats = Array.from({ length: 13 }, (_, i) => 0.2 + i * 0.5);
  const info = { beats, downbeats: beats.filter((_, i) => i % 3 === 0) };
  const notes = beats.slice(0, 12).map((t, i) => ({ start: t, end: t + 0.45, pitch: 60 + (i % 3) * 4, velocity: 0.8 }));
  const res = notesToScore(notes, [new Array(88).fill(0)], 100, { instrument: "piano", beatInfo: info });
  assert.equal(res.beatSource, "model");
  assert.equal(res.beatsPerBar, 3);
  assert.equal(Math.round(res.bpm), 120);
  assert.match(res.xml, /<beats>3<\/beats>/);
  const measures = res.xml.split("<measure ").slice(1);
  assert.equal(measures.length, 4);
  for (const m of measures) for (const part of m.split("<backup>")) {
    const durs = [...part.matchAll(/<note>(?!<chord\/>).*?<duration>(\d+)<\/duration>/g)].map((x) => +x[1]);
    assert.equal(durs.reduce((a, b) => a + b, 0), 12);
  }
  // A typed tempo replaces the tracker's beats.
  assert.equal(notesToScore(notes, [new Array(88).fill(0)], 100, { instrument: "piano", beatInfo: info, bpm: 120 }).beatSource, "set");
});
