// Opening a file that is already notes, not sound: a score (MusicXML or
// Guitar Pro, shown as written) or a MIDI file (laid out as tab or sheet
// music by the same steps that follow note detection).

import midiPkg from "@tonejs/midi";

const SCORE = /\.(musicxml|xml|mxl|gp|gp3|gp4|gp5|gpx)$/i;
const MIDI = /\.(mid|midi)$/i;
const FPS = 50; // the rate of the made-up onset curve, frames a second

/** "score", "midi" or "audio", by the file's name. */
export function kindOf(name) {
  return SCORE.test(name) ? "score" : MIDI.test(name) ? "midi" : "audio";
}

/** Whether a score file is MusicXML as text, which can be downloaded or copied again as it is. */
export const isXmlText = (name) => /\.(musicxml|xml)$/i.test(name);

/** The capo written in a MusicXML file, or 0. */
export function capoIn(xml) {
  const m = /<capo>\s*(\d+)\s*<\/capo>/.exec(xml);
  return m ? Number(m[1]) : 0;
}

/**
 * Read a MIDI file.
 * Returns {notes: [{start, end, pitch, velocity}] in seconds, all pitched
 * tracks together; instrument: "guitar", "piano" or null, from the first
 * track's program; bpm: the file's first tempo, or null if it sets none;
 * beatInfo: {beats, downbeats} in seconds from the file's own bars, when the
 * notes sit on that grid (a file written from notation), else null (a
 * recorded performance, whose beats have to be found from the notes);
 * onsets, fps: an onset curve for finding those beats}.
 */
export function readMidi(bytes) {
  const midi = new midiPkg.Midi(bytes);
  const tracks = midi.tracks.filter((t) => !t.instrument?.percussion && t.channel !== 9 && t.notes.length);
  const raw = tracks.flatMap((t) => t.notes);
  if (!raw.length) throw new Error("This MIDI file has no notes.");
  const notes = raw.map((n) => ({ start: n.time, end: n.time + Math.max(n.duration, 0.03), pitch: n.midi, velocity: n.velocity || 0.8 }))
    .sort((a, b) => a.start - b.start || a.pitch - b.pitch);
  const program = tracks[0].instrument?.number ?? -1;
  const instrument = program >= 24 && program <= 31 ? "guitar" : program >= 0 && program <= 7 ? "piano" : null;
  const bpm = midi.header.tempos.length ? midi.header.tempos[0].bpm : null;

  // Do the notes start on the file's 16th-note grid? Then its bars are the beats.
  const ppq = midi.header.ppq, sixteenth = ppq / 4;
  const off = raw.map((n) => { const r = n.ticks % sixteenth; return Math.min(r, sixteenth - r) / sixteenth; }).sort((a, b) => a - b);
  const onGrid = off[Math.floor(off.length * 0.8)] < 0.1;
  let beatInfo = null;
  if (onGrid) {
    const endTick = Math.max(...raw.map((n) => n.ticks + n.durationTicks));
    const sigs = midi.header.timeSignatures.length ? midi.header.timeSignatures : [{ ticks: 0, timeSignature: [4, 4] }];
    const beats = [], downbeats = [];
    sigs.forEach((sig, i) => {
      const [num, den] = sig.timeSignature;
      const beatTicks = ppq * 4 / den;
      const until = i + 1 < sigs.length ? sigs[i + 1].ticks : endTick + beatTicks * num;
      for (let tick = i === 0 ? 0 : sig.ticks, k = 0; tick < until; tick += beatTicks, k++) {
        const t = midi.header.ticksToSeconds(tick);
        beats.push(t);
        if (k % num === 0) downbeats.push(t);
      }
    });
    if (beats.length >= 4) beatInfo = { beats, downbeats };
  }

  const nFrames = Math.ceil((notes.at(-1).end + 1) * FPS);
  const onsets = Array.from({ length: nFrames }, () => new Float32Array(88));
  for (const n of notes) if (n.pitch >= 21 && n.pitch <= 108) onsets[Math.round(n.start * FPS)][n.pitch - 21] = n.velocity;
  return { notes, instrument, bpm, beatInfo, onsets, fps: FPS };
}
