// From model output (notes in seconds plus the onset activations) to MusicXML.

import { onsetEnvelope, trackBeats, quantize, toChords } from "./rhythm.js";
import { markLegato, unpicked } from "./legato.js";
import { assignFingering, suggestTuning, tuningById, LOWEST_PITCH } from "./guitar.js";
import { splitHands } from "./piano.js";
import { fretHints } from "./handpos.js";
import { estimateKey } from "./key.js";
import { toMusicXml } from "./musicxml.js";
import { mergeSplitNotes, dropOvertones } from "./cleanup.js";
import { metre } from "./beatthis.js";

export const INSTRUMENTS = {
  guitar: { minPitch: LOWEST_PITCH, maxPitch: 88 },
  piano: { minPitch: 21, maxPitch: 108 },
};

/**
 * notes: [{start, end, pitch, velocity}] (seconds)
 * onsets: per-frame onset activations from the model, at `fps` frames/s
 * opts: {instrument, bpm (null = detect), title, subdiv,
 *        tuning (guitar: a tuning id, or null to guess it from the notes),
 *        capo (guitar: the fret the capo is on, 0 = none),
 *        audio (guitar: {samples, sampleRate}, the sound the notes were found
 *        in, to mark hammer-ons, pull-offs and slides; without it none are marked),
 *        handTrack (guitar: the fretting hand's track from a video, as
 *        trackFromFrames() in handtrack.js gives it, or null),
 *        frameToTime (the model's own frame-to-seconds mapping),
 *        beatInfo ({beats, downbeats} in seconds from the beat tracker; without
 *        it, or when bpm is given, beats come from the onset activations)}
 */
export function notesToScore(notes, onsets, fps, opts = {}) {
  const { instrument = "guitar", bpm = null, title = "Transcription", subdiv = 4, tuning = null, capo = 0, handTrack = null, audio = null, frameToTime, cleanup = true, beatInfo = null } = opts;
  const range = INSTRUMENTS[instrument];
  notes = notes.filter((n) => n.pitch >= range.minPitch && n.pitch <= range.maxPitch);
  let setup = null;
  if (instrument === "guitar") {
    // Settle the tuning before anything else, so that notes the guitar
    // cannot play (below its lowest open string) are left out as stray.
    const id = tuning ?? suggestTuning(notes.map((n) => n.pitch));
    const open = tuningById(id).pitches;
    setup = { tuning: tuningById(id).id, guessed: tuning == null, capo, open };
    const lowest = Math.min(...open) + capo;
    notes = notes.filter((n) => n.pitch >= lowest);
  }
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
    const pitches = chords.map((c) => c.notes.map((n) => n.pitch));
    // With the hand followed in a video, tell the search where on the neck it was.
    for (const c of chords) c.time = Math.min(...c.notes.map((n) => n.start));
    const seen = handTrack && fretHints(handTrack, pitches, chords.map((c) => c.time), { tuning: setup.open, capo });
    setup.hand = seen ? { ...seen, hands: handTrack.hands } : null;
    // A note that starts without being picked belongs on the string already sounding.
    const soft = audio ? unpicked(chords, audio) : null;
    const fingering = assignFingering(pitches, { tuning: setup.open, capo, hints: seen ? seen.hints : null, unpicked: soft });
    chords.forEach((c, i) => { c.notes = fingering[i]; });
    staves = [{ chords: chords.filter((c) => c.notes.length), clef: "treble8vb" }];
    // With the sound at hand, mark the notes that were not picked.
    setup.legato = audio ? markLegato(staves[0].chords, audio) : null;
  } else {
    // Two hands, split by what each hand can reach.
    const { right, left } = splitHands(q);
    staves = [
      { chords: toChords(right), clef: "treble" },
      { chords: toChords(left), clef: "bass" },
    ];
  }
  const xml = toMusicXml(staves, {
    title, bpm: tempo, fifths: key.fifths, slotsPerBar,
    partName: instrument === "guitar" ? "Guitar" : "Piano",
    tuning: setup ? setup.open : null, capo: setup ? capo : 0,
  });
  return { xml, bpm: tempo, beats, downbeats, beatSource, beatsPerBar, key, notes, quantized: q, staves, setup };
}
