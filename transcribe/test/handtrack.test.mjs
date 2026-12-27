import test from "node:test";
import assert from "node:assert/strict";
import { trackFromFrames } from "../src/handtrack.js";
import { fretHints, positionsAt } from "../src/handpos.js";
import { fingerPiece } from "../src/guitar.js";

const hand = (x, y, label, palm = 60) => ({ centre: { x, y }, fingers: { x, y: y - 20 }, palm, label });
const along = (fret) => 1 - 2 ** (-fret / 12);

// A guitar lying across the picture: nut at x = 1000, bridge at x = 400
// (scale 600 px), the picking hand near x = 500.
const NUT = 1000, SCALE = 600;
const xOf = (fret) => NUT - SCALE * along(fret);

test("two hands: the one that travels is the fretting hand", () => {
  const frames = [];
  for (let i = 0; i < 40; i++) {
    const fret = i < 20 ? 3 : 9;
    frames.push({ t: i * 0.25, hands: [hand(500 + (i % 2) * 6, 300, "Left"), hand(xOf(fret), 260, "Right")] });
  }
  const track = trackFromFrames(frames);
  assert.equal(track.hands, 2);
  assert.equal(track.samples.length, 40);
  // The fretting hand is further from the picking hand at fret 3 than at fret 9.
  const d = (s) => Math.abs(s.x - track.pick);
  assert.ok(d(track.samples[0]) > d(track.samples[39]));
  assert.ok(Math.abs(d(track.samples[0]) - d(track.samples[39]) - (xOf(3) - xOf(9))) < 5);
});

test("one moving hand gives a track, a still one does not", () => {
  const moving = Array.from({ length: 30 }, (_, i) => ({ t: i * 0.25, hands: [hand(xOf(i % 10 < 5 ? 2 : 8), 260, "Right")] }));
  const track = trackFromFrames(moving);
  assert.equal(track.hands, 1);
  assert.equal(track.pick, null);
  const still = Array.from({ length: 30 }, (_, i) => ({ t: i * 0.25, hands: [hand(700 + (i % 3), 260, "Right")] }));
  assert.equal(trackFromFrames(still), null);
  assert.equal(trackFromFrames(moving.slice(0, 5)), null);
});

test("positionsAt takes the median near each time", () => {
  const samples = [{ t: 0, x: 1 }, { t: 0.25, x: 2 }, { t: 0.5, x: 30 }, { t: 3, x: 9 }];
  assert.deepEqual(positionsAt(samples, [0.25, 1.5, 3.1]), [2, null, 9]);
});

test("a hand track moves a phrase to where the hand was", () => {
  // The same eight notes, played first around fret 2 and then around fret 7.
  const phrase = [57, 60, 62, 65, 62, 60, 57, 60]; // none of these is an open string
  const chords = [...phrase, ...phrase].map((p) => [p]);
  const times = chords.map((_, i) => i * 0.5);
  const frames = times.flatMap((t, i) => [0, 0.25].map((dt) => ({
    t: t + dt, hands: [hand(500, 300, "Left", 74), hand(xOf(i < 8 ? 2 : 7), 260, "Right", 74)],
  })));
  const track = trackFromFrames(frames);
  const found = fretHints(track, chords, times);
  assert.ok(found, "calibrated");
  assert.equal(found.seen, 1);
  const frets = fingerPiece(chords, { hints: found.hints }).fingering.map((f) => f[0].fret);
  const mean = (xs) => xs.reduce((a, b) => a + b) / xs.length;
  assert.ok(mean(frets.slice(8)) - mean(frets.slice(0, 8)) > 3, `frets ${frets}`);
  // Without the track, both halves are fingered alike.
  const plain = fingerPiece(chords).fingering.map((f) => f[0].fret);
  assert.deepEqual(plain.slice(0, 8), plain.slice(8));
});

test("too few sightings of the hand give no hints", () => {
  const chords = Array.from({ length: 40 }, () => [60]);
  const times = chords.map((_, i) => i);
  assert.equal(fretHints({ samples: [{ t: 0, x: 5 }, { t: 1, x: 6 }], palm: 60, pick: null }, chords, times), null);
});
