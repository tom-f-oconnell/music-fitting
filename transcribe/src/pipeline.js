// From model output (notes in seconds plus the onset activations) to MusicXML.

import { onsetEnvelope, trackBeats, quantize, toChords } from "./rhythm.js";
import { assignFingering, STANDARD_TUNING } from "./guitar.js";
import { estimateKey } from "./key.js";
import { toMusicXml } from "./musicxml.js";
import { mergeSplitNotes, dropOvertones } from "./cleanup.js";
import { metre } from "./beatthis.js";

export const INSTRUMENTS = {
  guitar: { minPitch: 40, maxPitch: 88 },
  piano: { minPitch: 21, maxPitch: 108 },
};

/**
 * notes: [{start, end, pitch, velocity}] (seconds)
 * onsets: per-frame onset activations from the model, at `fps` frames/s
 * opts: {instrument, bpm (null = detect), title, splitPitch (piano), subdiv,
 *        frameToTime (the model's own frame-to-seconds mapping),
 *        beatInfo ({beats, downbeats} in seconds from the beat tracker; without
 *        it, or when bpm is given, beats come from the onset activations)}
 */
export function notesToScore(notes, onsets, fps, opts = {}) {
  const { instrument = "guitar", bpm = null, title = "Transcription", splitPitch = 60, subdiv = 4, frameToTime, cleanup = true, beatInfo = null } = opts;
  const range = INSTRUMENTS[instrument];
  notes = notes.filter((n) => n.pitch >= range.minPitch && n.pitch <= range.maxPitch);
  if (cleanup) notes = dropOvertones(mergeSplitNotes(notes));
  let beats, tempo, bar = {}, beatSource;
  if (beatInfo && beatInfo.beats.length >= 4 && !bpm) {
    const m = metre(beatInfo);
    ({ beats } = beatInfo);
    tempo = m.bpm;
    bar = { beatsPerBar: m.beatsPerBar, downbeat: m.downbeat };
    beatSource = "model";
  } else {
    ({ beats, bpm: tempo } = trackBeats(onsetEnvelope(onsets), fps, { bpm, frameToTime }));
    beatSource = bpm ? "set" : "onsets";
  }
  const { notes: q, slotsPerBar, downbeat } = quantize(notes, beats, { subdiv, ...bar });
  const beatsPerBar = slotsPerBar / subdiv;
  const downbeats = beats.filter((_, i) => i % beatsPerBar === downbeat);
  const key = estimateKey(q);
  let staves;
  if (instrument === "guitar") {
    const chords = toChords(q);
    const fingering = assignFingering(chords.map((c) => c.notes.map((n) => n.pitch)));
    chords.forEach((c, i) => { c.notes = fingering[i]; });
    staves = [{ chords: chords.filter((c) => c.notes.length), clef: "treble8vb" }];
  } else {
    // Two hands: a fixed split point. Crude, but readable for simple pieces.
    staves = [
      { chords: toChords(q.filter((n) => n.pitch >= splitPitch)), clef: "treble" },
      { chords: toChords(q.filter((n) => n.pitch < splitPitch)), clef: "bass" },
    ];
  }
  const xml = toMusicXml(staves, {
    title, bpm: tempo, fifths: key.fifths, slotsPerBar,
    partName: instrument === "guitar" ? "Guitar" : "Piano",
    tuning: instrument === "guitar" ? STANDARD_TUNING : null,
  });
  return { xml, bpm: tempo, beats, downbeats, beatSource, beatsPerBar, key, notes, quantized: q, staves };
}
