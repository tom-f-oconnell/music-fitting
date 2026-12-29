import test from "node:test";
import assert from "node:assert/strict";
import { attackStrength, glides, markLegato, LEGATO_ATTACK } from "../src/legato.js";
import { toMusicXml } from "../src/musicxml.js";

const SR = 16000, hz = (p) => 440 * 2 ** ((p - 69) / 12);

/**
 * A plucked string (Karplus-Strong). events: [{t, pitch, how}] where how is
 * "pick" (the string is struck again), "legato" (only its length changes, as
 * in a hammer-on or pull-off) or "slide" (the length changes gradually over
 * 80 ms). Returns mono samples.
 */
function string(events, seconds) {
  const out = new Float32Array(Math.round(seconds * SR)), line = new Float32Array(2048);
  let w = 0, len = SR / hz(events[0].pitch), from = len, to = len, glideStart = 0, glideEnd = 0, seed = 7, last = 0;
  const rand = () => ((seed = (seed * 1103515245 + 12345) & 0x7fffffff) / 0x3fffffff) - 1;
  let next = 0;
  for (let i = 0; i < out.length; i++) {
    while (next < events.length && i >= events[next].t * SR) {
      const e = events[next++], target = SR / hz(e.pitch);
      if (e.how === "pick") { len = from = to = target; for (let k = 0; k < line.length; k++) line[k] = 0; for (let k = 0; k < Math.ceil(target); k++) line[(w - 1 - k + 4096) % 2048] = rand(); }
      else if (e.how === "legato") { len = from = to = target; }
      else { from = len; to = target; glideStart = i; glideEnd = i + 0.08 * SR; }
    }
    if (i < glideEnd) len = from + ((to - from) * (i - glideStart)) / (glideEnd - glideStart); else len = to;
    const pos = (w - len + 4096) % 2048, a = Math.floor(pos), frac = pos - a;
    const x = line[a % 2048] * (1 - frac) + line[(a + 1) % 2048] * frac;
    const y = 0.996 * 0.5 * (x + last); last = x;
    line[w] = y; out[i] = y; w = (w + 1) % 2048;
  }
  return out;
}

test("a picked note has a strong attack; a hammered one does not", () => {
  const audio = string([{ t: 0.2, pitch: 64, how: "pick" }, { t: 0.6, pitch: 66, how: "legato" }, { t: 1.0, pitch: 67, how: "pick" }], 1.6);
  const picked = attackStrength(audio, SR, 1.0), hammered = attackStrength(audio, SR, 0.6);
  assert.ok(picked > 2 * LEGATO_ATTACK, `picked ${picked}`);
  assert.ok(hammered < LEGATO_ATTACK, `hammered ${hammered}`);
  assert.equal(attackStrength(audio, SR, 0.01), null);
});

test("a slide glides between the notes; a hammer-on jumps", () => {
  const slide = string([{ t: 0.2, pitch: 62, how: "pick" }, { t: 0.6, pitch: 66, how: "slide" }], 1.2);
  const hammer = string([{ t: 0.2, pitch: 62, how: "pick" }, { t: 0.6, pitch: 66, how: "legato" }], 1.2);
  assert.equal(glides(slide, SR, 0.66, hz(62), hz(66)), true);
  assert.equal(glides(hammer, SR, 0.6, hz(62), hz(66)), false);
});

test("markLegato marks the hammer-on, pull-off and slide, and no picked note", () => {
  const samples = string([
    { t: 0.2, pitch: 64, how: "pick" }, { t: 0.6, pitch: 66, how: "legato" }, // hammer-on, frets 5 to 7 on the B string
    { t: 1.0, pitch: 64, how: "legato" }, // pull-off back
    { t: 1.4, pitch: 64, how: "pick" }, { t: 1.8, pitch: 68, how: "slide" }, // slide, frets 5 to 9
    { t: 2.4, pitch: 66, how: "pick" }, { t: 2.8, pitch: 64, how: "pick" }, // both picked
  ], 3.4);
  const fret = (p) => p - 59;
  const times = [0.2, 0.6, 1.0, 1.4, 1.86, 2.4, 2.8], pitches = [64, 66, 64, 64, 68, 66, 64];
  const chords = pitches.map((p, i) => ({ slot: i * 4, dur: 4, time: times[i], notes: [{ pitch: p, string: 2, fret: fret(p) }] }));
  const found = markLegato(chords, { samples, sampleRate: SR });
  assert.deepEqual(found, { hammer: 1, pull: 1, slide: 1 });
  assert.deepEqual(chords.map((c) => c.notes[0].legato ?? "-"), ["hammer", "pull", "-", "slide", "-", "-", "-"]);
  assert.deepEqual(chords.map((c) => c.notes[0].legatoFrom ?? "-"), ["-", "hammer", "pull", "-", "slide", "-", "-"]);

  const xml = toMusicXml([{ chords, clef: "treble8vb" }], { tuning: [64, 59, 55, 50, 45, 40] });
  assert.equal((xml.match(/<hammer-on number="1" type="start">H<\/hammer-on>/g) ?? []).length, 1);
  assert.equal((xml.match(/<hammer-on number="1" type="stop">/g) ?? []).length, 1);
  assert.equal((xml.match(/<pull-off number="1" type="start">P<\/pull-off>/g) ?? []).length, 1);
  assert.equal((xml.match(/<slide [^>]*type="start"/g) ?? []).length, 1);
  assert.equal((xml.match(/<slide [^>]*type="stop"/g) ?? []).length, 1);
});

test("a note on another string, or after a gap, is never marked", () => {
  const samples = string([{ t: 0.2, pitch: 64, how: "pick" }, { t: 0.6, pitch: 66, how: "legato" }], 1.2);
  const other = [{ slot: 0, dur: 4, time: 0.2, notes: [{ pitch: 64, string: 2, fret: 5 }] }, { slot: 4, dur: 4, time: 0.6, notes: [{ pitch: 66, string: 1, fret: 2 }] }];
  assert.deepEqual(markLegato(other, { samples, sampleRate: SR }), { hammer: 0, pull: 0, slide: 0 });
  const gap = [{ slot: 0, dur: 2, time: 0.2, notes: [{ pitch: 64, string: 2, fret: 5 }] }, { slot: 4, dur: 4, time: 0.6, notes: [{ pitch: 66, string: 2, fret: 7 }] }];
  assert.deepEqual(markLegato(gap, { samples, sampleRate: SR }), { hammer: 0, pull: 0, slide: 0 });
});
