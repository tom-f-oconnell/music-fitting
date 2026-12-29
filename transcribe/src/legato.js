// Hammer-ons, pull-offs and slides: notes the fretting hand starts on a string
// that is already sounding, without the string being picked again.
//
// The note model only says that a note began. What tells these notes apart is
// in the sound: a picked note starts with a burst across the spectrum, and one
// that is hammered, pulled off or slid to starts with little more than a
// change of pitch. A slide also passes through the pitches in between.
//
// Experimental: the threshold comes from how the attacks of surely picked
// notes are spread in GuitarSet recordings, which do not label techniques.

import { fft } from "./beatthis.js";

/** Below this attack strength a note was probably not picked. */
export const LEGATO_ATTACK = 0.3;

const pow2 = (n) => { let p = 1; while (p < n) p <<= 1; return p; };

/**
 * How strongly a note is attacked: the largest rise in the spectrum (below
 * 8 kHz) within 30 ms of `time`, against the level of the sound just after.
 * Picked notes mostly give 0.45 to 1.4. Returns null too near the ends.
 */
export function attackStrength(samples, sampleRate, time) {
  const n = Math.round(0.012 * sampleRate), hop = Math.round(0.004 * sampleRate), size = pow2(2 * n);
  const bins = Math.min(size / 2, Math.floor((8000 * size) / sampleRate));
  const first = Math.round((time - 0.03) * sampleRate), frames = Math.floor((0.09 * sampleRate) / hop);
  if (first < 0 || first + (frames - 1) * hop + n > samples.length) return null;
  const re = new Float32Array(size), im = new Float32Array(size);
  let prev = null, rise = 0;
  const levels = [];
  for (let f = 0; f < frames; f++) {
    re.fill(0); im.fill(0);
    for (let i = 0; i < n; i++) re[i] = samples[first + f * hop + i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)));
    fft(re, im);
    const mag = new Float32Array(bins);
    let level = 0, up = 0;
    for (let k = 0; k < bins; k++) {
      mag[k] = Math.hypot(re[k], im[k]);
      level += mag[k];
      if (prev && mag[k] > prev[k]) up += mag[k] - prev[k];
    }
    rise = Math.max(rise, up);
    levels.push(level);
    prev = mag;
  }
  const after = levels.slice(-6).reduce((a, b) => a + b, 0) / 6;
  return after > 1e-6 ? rise / after : null;
}

/**
 * Whether the pitch glides from one note to the next, as in a slide, around
 * `time`, when the second note starts: true when for 15 ms or more the pitch
 * heard is clearly between the two.
 */
export function glides(samples, sampleRate, time, fromHz, toHz) {
  const lo = Math.min(fromHz, toHz) / 1.06, hi = Math.max(fromHz, toHz) * 1.06;
  const minLag = Math.floor(sampleRate / hi), maxLag = Math.ceil(sampleRate / lo);
  const n = Math.max(Math.round(0.03 * sampleRate), 3 * maxLag), hop = Math.round(0.005 * sampleRate);
  let run = 0, best = 0;
  for (let start = Math.round((time - 0.1) * sampleRate); start <= (time + 0.06) * sampleRate; start += hop) {
    if (start < 0 || start + n + maxLag + 1 > samples.length) continue;
    // normalised autocorrelation over the lags between the two notes
    let top = -1, at = 0;
    const r = new Float64Array(maxLag - minLag + 3);
    for (let lag = minLag - 1; lag <= maxLag + 1; lag++) {
      let xy = 0, xx = 0, yy = 0;
      for (let i = 0; i < n; i++) { const a = samples[start + i], b = samples[start + i + lag]; xy += a * b; xx += a * a; yy += b * b; }
      const v = xy / (Math.sqrt(xx * yy) + 1e-12);
      r[lag - minLag + 1] = v;
      if (lag >= minLag && lag <= maxLag && v > top) { top = v; at = lag; }
    }
    const i = at - minLag + 1, den = r[i - 1] - 2 * r[i] + r[i + 1];
    const lag = at + (den < 0 ? (0.5 * (r[i - 1] - r[i + 1])) / den : 0);
    const u = Math.log(sampleRate / lag / fromHz) / Math.log(toHz / fromHz); // 0 at the first note, 1 at the second
    run = top > 0.6 && u > 0.2 && u < 0.8 ? run + 1 : 0;
    best = Math.max(best, run);
  }
  return best >= 3;
}

const hz = (pitch) => 440 * 2 ** ((pitch - 69) / 12);

/**
 * Which chords start without the attack of a picked note: single notes that
 * follow straight on from the chord before. chords: [{slot, dur, time,
 * notes}] in time order, fingered or not. Returns a boolean for each chord.
 * The fingering search is told about these, since such a note has to be on a
 * string that was already sounding.
 */
export function unpicked(chords, audio, { threshold = LEGATO_ATTACK, maxGap = 0.75 } = {}) {
  return chords.map((b, i) => {
    const a = chords[i - 1];
    if (!a || b.notes.length !== 1 || a.slot + a.dur !== b.slot || b.time - a.time > maxGap) return false;
    const attack = attackStrength(audio.samples, audio.sampleRate, b.time);
    return attack !== null && attack < threshold;
  });
}

/**
 * Mark the notes that were hammered on, pulled off or slid to.
 * chords: one staff's chords in time order, [{slot, dur, time (seconds),
 * notes: [{pitch, string, fret}]}], already fingered.
 * audio: {samples, sampleRate}, mono, on the same clock as the chords' times.
 *
 * A note is marked when it is played alone, on the string and straight after
 * a note of another fret that lasts up to it, and it starts without the
 * attack of a picked note. It is a slide when the pitch glides there over
 * three frets or more (over fewer, a glide cannot be told from a jump), else a hammer-on going up and a pull-off going down.
 * Sets `legato` ("hammer", "pull" or "slide") on the note it starts from and
 * `legatoFrom` on the note it arrives at. Returns how many of each it found.
 */
export function markLegato(chords, audio, { threshold = LEGATO_ATTACK, maxFrets = 5, maxGap = 0.75 } = {}) {
  const found = { hammer: 0, pull: 0, slide: 0 };
  const soft = unpicked(chords, audio, { threshold, maxGap });
  for (let i = 1; i < chords.length; i++) {
    const a = chords[i - 1], b = chords[i];
    if (!soft[i]) continue;
    const to = b.notes[0], from = a.notes.find((n) => n.string === to.string);
    if (!from || from.fret === to.fret || Math.abs(from.fret - to.fret) > maxFrets || from.legato || a.notes.some((n) => n.legatoFrom && n !== from)) continue;
    const slid = from.fret > 0 && to.fret > 0 && Math.abs(from.fret - to.fret) >= 3
      && glides(audio.samples, audio.sampleRate, b.time, hz(from.pitch), hz(to.pitch));
    const kind = slid ? "slide" : to.fret > from.fret ? "hammer" : "pull";
    from.legato = kind; to.legatoFrom = kind;
    found[kind]++;
  }
  return found;
}
