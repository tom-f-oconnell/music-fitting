// Beat tracking and rhythm quantization.
//
// Beat tracking is the dynamic-programming tracker of Ellis (2007), run on an
// onset-strength curve. The curve comes from the transcription model's onset
// output, so no separate audio analysis is needed.

/** Sum the per-pitch onset activations into one onset-strength curve. */
export function onsetEnvelope(onsets) {
  const env = new Float32Array(onsets.length);
  for (let t = 0; t < onsets.length; t++) {
    let s = 0;
    for (const v of onsets[t]) s += v;
    env[t] = s;
  }
  // Keep only rises, so a held activation does not count as many onsets.
  const out = new Float32Array(env.length);
  for (let t = 1; t < env.length; t++) out[t] = Math.max(0, env[t] - env[t - 1]);
  const max = out.reduce((a, b) => Math.max(a, b), 1e-9);
  for (let t = 0; t < out.length; t++) out[t] /= max;
  return out;
}

/** Estimate the beat period in frames from the onset curve's autocorrelation. */
export function estimatePeriod(env, fps, { minBpm = 50, maxBpm = 200, priorBpm = 110 } = {}) {
  const minLag = Math.floor((60 / maxBpm) * fps);
  const maxLag = Math.ceil((60 / minBpm) * fps);
  let best = minLag, bestScore = -Infinity;
  const mean = env.reduce((a, b) => a + b, 0) / Math.max(1, env.length);
  for (let lag = minLag; lag <= maxLag; lag++) {
    let ac = 0;
    for (let t = lag; t < env.length; t++) ac += (env[t] - mean) * (env[t - lag] - mean);
    ac /= env.length - lag;
    const bpm = (60 * fps) / lag;
    // Log-Gaussian tempo prior, one octave wide, so the tracker prefers
    // ordinary tempi over half or double time when the evidence is equal.
    const w = Math.exp(-0.5 * Math.log2(bpm / priorBpm) ** 2);
    const score = ac * w;
    if (score > bestScore) { bestScore = score; best = lag; }
  }
  return best;
}

/** Ellis-style DP beat tracker. Returns beat times in seconds. */
export function trackBeats(env, fps, { bpm = null, tightness = 100, frameToTime = (f) => f / fps } = {}) {
  const period = bpm ? (60 * fps) / bpm : estimatePeriod(env, fps);
  const n = env.length;
  const score = new Float32Array(n);
  const back = new Int32Array(n).fill(-1);
  const lo = Math.round(period / 2), hi = Math.round(period * 2);
  for (let t = 0; t < n; t++) {
    let bestVal = 0, bestP = -1;
    for (let p = t - hi; p <= t - lo; p++) {
      if (p < 0) continue;
      const pen = -tightness * Math.log((t - p) / period) ** 2;
      const v = score[p] + pen;
      if (bestP < 0 || v > bestVal) { bestVal = v; bestP = p; }
    }
    score[t] = env[t] + (bestP >= 0 ? bestVal : 0);
    back[t] = bestP;
  }
  // Start the backtrace at the best-scoring frame in the last period.
  let t = n - 1, bestEnd = -Infinity;
  for (let k = Math.max(0, n - Math.round(period)); k < n; k++) {
    if (score[k] > bestEnd) { bestEnd = score[k]; t = k; }
  }
  const beats = [];
  while (t >= 0) { beats.push(t); t = back[t]; }
  beats.reverse();
  return { beats: beats.map(frameToTime), bpm: (60 * fps) / period };
}

/** Map a time in seconds to a fractional beat index, extrapolating at the ends. */
export function timeToBeat(time, beats) {
  if (beats.length < 2) return time;
  if (time <= beats[0]) {
    const p = beats[1] - beats[0];
    return (time - beats[0]) / p;
  }
  const last = beats.length - 1;
  if (time >= beats[last]) {
    const p = beats[last] - beats[last - 1];
    return last + (time - beats[last]) / p;
  }
  let lo = 0, hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (beats[mid] <= time) lo = mid; else hi = mid;
  }
  return lo + (time - beats[lo]) / (beats[hi] - beats[lo]);
}

/**
 * Snap notes to a grid of `subdiv` slots per beat.
 * notes: [{start, end, pitch, velocity}] in seconds.
 * Returns {notes: [{slot, dur, pitch, velocity}], slotsPerBar, downbeat} with
 * slot 0 on a downbeat; `downbeat` is the index into `beats`, modulo
 * beatsPerBar, of the beats that start a bar. Without `downbeat` it is guessed from where the bass notes fall.
 */
export function quantize(notes, beats, { subdiv = 4, beatsPerBar = 4, downbeat = null } = {}) {
  const q = notes.map((n) => {
    const s = Math.round(timeToBeat(n.start, beats) * subdiv);
    const e = Math.round(timeToBeat(n.end, beats) * subdiv);
    return { slot: s, dur: Math.max(1, e - s), pitch: n.pitch, velocity: n.velocity ?? 0.8, start: n.start };
  });
  if (!q.length) return { notes: q, slotsPerBar: subdiv * beatsPerBar, downbeat: downbeat ?? 0 };
  const slotsPerBar = subdiv * beatsPerBar;
  // Choose which beat is the downbeat: the one carrying the most (and lowest)
  // note onsets.
  // Only the lowest note of each slot counts, so chords and overtones do not
  // outweigh the bass.
  const lowest = new Map();
  for (const n of q) if (!lowest.has(n.slot) || lowest.get(n.slot).pitch > n.pitch) lowest.set(n.slot, n);
  const scores = new Array(beatsPerBar).fill(0);
  const beatOf = (slot) => (((Math.floor(slot / subdiv)) % beatsPerBar) + beatsPerBar) % beatsPerBar;
  for (const n of lowest.values()) {
    if (n.slot % subdiv !== 0) continue;
    scores[beatOf(n.slot)] += n.velocity * (1 + Math.max(0, 64 - n.pitch) / 12);
  }
  const first = Math.min(...q.map((n) => n.slot));
  // Recordings usually start on a downbeat, so give the first note's beat a head start.
  scores[beatOf(first)] += 0.25 * Math.max(...scores);
  // A known downbeat (an index into `beats`, modulo beatsPerBar) overrides the guess.
  const down = downbeat ?? scores.indexOf(Math.max(...scores));
  // Shift so the downbeat lands on slot 0 and the first bar is the one
  // holding the first note.
  let shift = -down * subdiv;
  const firstBar = Math.floor((first + shift) / slotsPerBar);
  shift -= firstBar * slotsPerBar;
  for (const n of q) n.slot += shift;
  return { notes: q, slotsPerBar, downbeat: down };
}

/**
 * Collapse notes into one voice of chords: notes starting on the same slot
 * form a chord, which lasts until its longest note ends or the next chord
 * starts, whichever is first.
 */
export function toChords(qnotes) {
  const bySlot = new Map();
  for (const n of qnotes) {
    if (!bySlot.has(n.slot)) bySlot.set(n.slot, []);
    const c = bySlot.get(n.slot);
    if (!c.some((m) => m.pitch === n.pitch)) c.push(n);
  }
  const slots = [...bySlot.keys()].sort((a, b) => a - b);
  return slots.map((s, i) => {
    const notes = bySlot.get(s).sort((a, b) => a.pitch - b.pitch);
    const want = Math.max(...notes.map((n) => n.dur));
    const next = i + 1 < slots.length ? slots[i + 1] - s : Infinity;
    return { slot: s, dur: Math.min(want, next), notes };
  });
}
