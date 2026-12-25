import test from "node:test";
import assert from "node:assert/strict";
import { separateStem, wavBytes, SEGMENT, STEMS } from "../src/separate.js";

// A fake model: stem k is the input times (k + 1) / 10.
const fake = async (input) => {
  const out = new Float32Array(6 * 2 * SEGMENT);
  for (let k = 0; k < 6; k++) for (let i = 0; i < 2 * SEGMENT; i++) out[k * 2 * SEGMENT + i] = input[i] * ((k + 1) / 10);
  return out;
};

test("separateStem cross-fades windows back into one seamless signal", async () => {
  for (const n of [1000, SEGMENT, SEGMENT + 5, Math.round(SEGMENT * 2.6)]) {
    const left = Float32Array.from({ length: n }, (_, i) => Math.sin(i / 50));
    const right = Float32Array.from({ length: n }, (_, i) => Math.cos(i / 70));
    let calls = 0;
    const [l, r] = await separateStem(left, right, "guitar", async (x) => { calls++; return fake(x); });
    assert.equal(l.length, n);
    // Guitar is stem 4, so the fake returns half the normalized input. Undoing
    // the normalization gives mean + (x - mean) / 2.
    let mean = 0;
    for (let i = 0; i < n; i++) mean += (left[i] + right[i]) / 2 / n;
    let worst = 0;
    for (let i = 0; i < n; i++) {
      worst = Math.max(worst, Math.abs(l[i] - (mean + (left[i] - mean) / 2)), Math.abs(r[i] - (mean + (right[i] - mean) / 2)));
    }
    assert.ok(worst < 1e-4, `n=${n}: worst error ${worst}`);
    assert.equal(calls, Math.max(1, Math.ceil((n - SEGMENT / 4) / (SEGMENT * 0.75))));
  }
});

test("separateStem rejects an unknown stem and handles silence", async () => {
  await assert.rejects(separateStem(new Float32Array(10), new Float32Array(10), "banjo", fake));
  const [l] = await separateStem(new Float32Array(100), new Float32Array(100), "piano", fake);
  assert.ok(l.every((v) => v === 0));
  assert.deepEqual(STEMS.slice(4), ["guitar", "piano"]);
});

test("separateStem adds several stems together", async () => {
  const left = Float32Array.from({ length: 500 }, (_, i) => Math.sin(i / 9)), right = left.slice();
  const [both] = await separateStem(left, right, ["piano", "other"], fake);
  const [piano] = await separateStem(left, right, "piano", fake);
  const [other] = await separateStem(left, right, "other", fake);
  let mean = 0;
  for (const v of left) mean += v / left.length;
  // Each result carries the mix's mean once, so the sum of two has it twice.
  for (let i = 0; i < 500; i++) assert.ok(Math.abs(both[i] - (piano[i] + other[i] - mean)) < 1e-5);
});

test("wavBytes writes a valid 16-bit header and interleaved samples", () => {
  const b = wavBytes([Float32Array.of(0, 1, -1), Float32Array.of(0.5, 2, 0)], 44100);
  const v = new DataView(b.buffer);
  assert.equal(String.fromCharCode(...b.slice(0, 4)), "RIFF");
  assert.equal(b.length, 44 + 12);
  assert.equal(v.getUint16(22, true), 2);
  assert.equal(v.getUint32(24, true), 44100);
  assert.deepEqual([0, 1, 2, 3, 4, 5].map((i) => v.getInt16(44 + i * 2, true)), [0, 16384, 32767, 32767, -32767, 0]);
});
