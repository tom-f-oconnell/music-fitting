// From model output (notes in seconds plus the onset activations) to MusicXML.

import { onsetEnvelope, trackBeats, quantize, toChords } from "./rhythm.js";
import { assignFingering, STANDARD_TUNING } from "./guitar.js";
import { estimateKey } from "./key.js";
import { toMusicXml } from "./musicxml.js";
import { mergeSplitNotes, dropOvertones } from "./cleanup.js";

export const INSTRUMENTS = {
  guitar: { minPitch: 40, maxPitch: 88 },
  piano: { minPitch: 21, maxPitch: 108 },
};

/**
 * notes: [{start, end, pitch, velocity}] (seconds)
 * onsets: per-frame onset activations from the model, at `fps` frames/s
 * opts: {instrument, bpm (null = detect), title, splitPitch (piano), subdiv,
 *        frameToTime (the model's own frame-to-seconds mapping)}
 */
export function notesToScore(notes, onsets, fps, opts = {}) {
  const { instrument = "guitar", bpm = null, title = "Transcription", splitPitch = 60, subdiv = 4, frameToTime, cleanup = true } = opts;
  const range = INSTRUMENTS[instrument];
  notes = notes.filter((n) => n.pitch >= range.minPitch && n.pitch <= range.maxPitch);
  if (cleanup) notes = dropOvertones(mergeSplitNotes(notes));
  const env = onsetEnvelope(onsets);
  const { beats, bpm: tempo } = trackBeats(env, fps, { bpm, frameToTime });
  const { notes: q, slotsPerBar } = quantize(notes, beats, { subdiv });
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
  return { xml, bpm: tempo, beats, key, notes, quantized: q, staves };
}
