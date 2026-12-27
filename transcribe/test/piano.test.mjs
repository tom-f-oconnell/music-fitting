import test from "node:test";
import assert from "node:assert/strict";
import { splitHands } from "../src/piano.js";

const line = (pitches, { start = 0, step = 2, dur = 2 } = {}) => pitches.map((pitch, i) => ({ slot: start + i * step, dur, pitch }));
const pitchesOf = (ns) => ns.map((n) => n.pitch).sort((a, b) => a - b);

test("a melody that dips below middle C stays in the right hand", () => {
  const melody = line([64, 62, 60, 59, 57, 55, 57, 59, 60, 62, 64, 67, 64, 60, 57, 55]);
  const bass = line([36, 43, 36, 43, 41, 48, 41, 48], { step: 4, dur: 4 });
  const { right, left } = splitHands([...melody, ...bass]);
  assert.deepEqual(pitchesOf(right), pitchesOf(melody));
  assert.deepEqual(pitchesOf(left), pitchesOf(bass));
});

test("a left-hand figure that climbs past middle C stays in the left hand", () => {
  const figure = line([48, 52, 55, 60, 64, 60, 55, 52, 48, 52, 55, 60, 64, 60, 55, 52]);
  const melody = line([79, 81, 83, 84, 86, 84, 83, 79], { step: 4, dur: 4 });
  const { right, left } = splitHands([...figure, ...melody]);
  assert.deepEqual(pitchesOf(left), pitchesOf(figure));
  assert.deepEqual(pitchesOf(right), pitchesOf(melody));
});

test("a chord too wide for one hand is shared between the hands", () => {
  const chord = [36, 48, 52, 64, 67, 72].map((pitch) => ({ slot: 0, dur: 8, pitch }));
  const { right, left } = splitHands(chord);
  const span = (ns) => Math.max(...ns.map((n) => n.pitch)) - Math.min(...ns.map((n) => n.pitch));
  assert.ok(left.length && right.length);
  assert.ok(span(left) <= 16 && span(right) <= 16, `left ${pitchesOf(left)}, right ${pitchesOf(right)}`);
});

test("every note goes to exactly one hand, and the hands do not cross within a chord", () => {
  let seed = 7;
  const rnd = (n) => (seed = (seed * 16807) % 2147483647) % n;
  const notes = [];
  for (let slot = 0; slot < 200; slot += 1 + rnd(3)) {
    for (let j = 0, n = 1 + rnd(5); j < n; j++) notes.push({ slot, dur: 1 + rnd(6), pitch: 30 + rnd(60) + j });
  }
  const { right, left } = splitHands(notes);
  assert.equal(right.length + left.length, notes.length);
  assert.equal(new Set([...right, ...left]).size, notes.length);
  for (const n of left) {
    const lowestRight = Math.min(Infinity, ...right.filter((m) => m.slot === n.slot).map((m) => m.pitch));
    assert.ok(n.pitch <= lowestRight);
  }
});

test("no notes gives two empty hands", () => {
  assert.deepEqual(splitHands([]), { right: [], left: [] });
});
