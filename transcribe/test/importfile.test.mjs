import test from "node:test";
import assert from "node:assert/strict";
import midiPkg from "@tonejs/midi";
import { kindOf, isXmlText, capoIn, readMidi } from "../src/importfile.js";
import { notesToScore } from "../src/pipeline.js";

test("files are told apart by name", () => {
  assert.equal(kindOf("song.musicxml"), "score");
  assert.equal(kindOf("Song.XML"), "score");
  assert.equal(kindOf("riff.gp5"), "score");
  assert.equal(kindOf("take 2.mid"), "midi");
  assert.equal(kindOf("take.MIDI"), "midi");
  assert.equal(kindOf("clip.mp4"), "audio");
  assert.equal(kindOf("Op. 9 No. 2.wav"), "audio");
  assert.ok(isXmlText("a.musicxml") && !isXmlText("a.mxl") && !isXmlText("a.gp"));
});

test("the capo is read from MusicXML", () => {
  assert.equal(capoIn("<staff-details><capo>3</capo></staff-details>"), 3);
  assert.equal(capoIn("<staff-details></staff-details>"), 0);
});

function gridMidi({ program = 25, bpm = 90, sig = [3, 4] } = {}) {
  const midi = new midiPkg.Midi();
  midi.header.setTempo(bpm);
  midi.header.timeSignatures.push({ ticks: 0, timeSignature: sig });
  const track = midi.addTrack();
  track.instrument.number = program;
  const ppq = midi.header.ppq;
  [52, 55, 59, 64, 59, 55, 52, 55, 59, 64, 59, 55].forEach((p, i) => track.addNote({ midi: p, ticks: i * ppq / 2, durationTicks: ppq / 2, velocity: 0.7 }));
  const drums = midi.addTrack(); drums.channel = 9;
  drums.addNote({ midi: 36, ticks: 0, durationTicks: 60 });
  return midi.toArray();
}

test("a MIDI file written from notation keeps its own bars", () => {
  const m = readMidi(gridMidi());
  assert.equal(m.notes.length, 12, "the drum track is left out");
  assert.equal(m.instrument, "guitar");
  assert.equal(Math.round(m.bpm), 90);
  assert.ok(m.beatInfo);
  const beat = 60 / 90;
  assert.ok(Math.abs(m.beatInfo.beats[1] - beat) < 1e-4);
  assert.ok(Math.abs(m.beatInfo.downbeats[1] - 3 * beat) < 1e-4, "bars of three beats");
  const res = notesToScore(m.notes, m.onsets, m.fps, { instrument: "guitar", beatInfo: m.beatInfo });
  assert.equal(res.beatsPerBar, 3);
  assert.equal(Math.round(res.bpm), 90);
  // Eighth notes land two 16ths apart, starting on a bar line.
  const slots = res.quantized.map((n) => n.slot);
  assert.equal(slots[0], 0);
  for (let i = 1; i < slots.length; i++) assert.equal(slots[i] - slots[i - 1], 2);
});

test("a MIDI file played in by hand has its beats found from the notes", () => {
  const midi = new midiPkg.Midi();
  midi.header.setTempo(100);
  const track = midi.addTrack();
  track.instrument.number = 0;
  let seed = 5;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.04;
  for (let i = 0; i < 32; i++) track.addNote({ midi: 60 + (i % 5), time: 0.37 + i * 0.3 + rnd(), duration: 0.25, velocity: 0.8 });
  const m = readMidi(midi.toArray());
  assert.equal(m.beatInfo, null);
  assert.equal(m.instrument, "piano");
  assert.equal(m.onsets.length, Math.ceil((m.notes.at(-1).end + 1) * m.fps));
  const res = notesToScore(m.notes, m.onsets, m.fps, { instrument: "piano", bpm: m.bpm });
  assert.equal(res.notes.length, 32);
  assert.match(res.xml, /<score-partwise/);
});

test("a MIDI file without notes is refused", () => {
  const midi = new midiPkg.Midi();
  midi.addTrack();
  assert.throws(() => readMidi(midi.toArray()), /no notes/);
});
