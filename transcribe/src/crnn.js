// The dedicated guitar and piano models: the high-resolution CRNN of Kong et
// al. (2021), and the guitar model of Riley et al. (2024) that shares its
// architecture. Each takes 10 s of 16 kHz audio and returns, at 100 frames/s
// for 88 pitches, onset and offset "regression" curves (a peak at each
// onset), a frame activation and a velocity.
//
// This file is the windowing and the note decoding, following
// piano_transcription_inference's RegressionPostProcessor. It does not depend
// on the ONNX runtime: `run` is any function from a window of samples to the
// four outputs.

export const SAMPLE_RATE = 16000;
export const FPS = 100;
export const N_PITCHES = 88;
export const MIDI_OFFSET = 21;
const SEGMENT = 10 * SAMPLE_RATE;
const SEG_FRAMES = 10 * FPS; // the model returns one extra frame, which is dropped

export const OUTPUTS = ["reg_onset_output", "reg_offset_output", "frame_output", "velocity_output"];

/**
 * Run the model over overlapping 10 s windows (5 s hop) and stitch the
 * outputs, keeping the middle half of each window.
 * run(Float32Array(160000)) -> {reg_onset_output: Float32Array(1001*88), ...}
 * Returns {onset, offset, frame, velocity, nFrames}, each Float32Array(nFrames*88).
 */
export async function runWindows(samples, run, onProgress = () => {}) {
  const hop = SEGMENT / 2;
  const nSeg = Math.max(1, Math.ceil((samples.length - SEGMENT) / hop) + 1);
  const padded = new Float32Array((nSeg - 1) * hop + SEGMENT);
  padded.set(samples);
  const total = ((nSeg - 1) * SEG_FRAMES) / 2 + SEG_FRAMES;
  const out = Object.fromEntries(OUTPUTS.map((k) => [k, new Float32Array(total * N_PITCHES)]));
  for (let s = 0; s < nSeg; s++) {
    const res = await run(padded.subarray(s * hop, s * hop + SEGMENT));
    // First window: its first 75%. Last: its last 75%. Others: the middle 50%.
    const from = s === 0 ? 0 : SEG_FRAMES / 4;
    const to = s === nSeg - 1 ? SEG_FRAMES : (SEG_FRAMES * 3) / 4;
    const dst = (s * SEG_FRAMES) / 2;
    for (const k of OUTPUTS) {
      out[k].set(res[k].subarray(from * N_PITCHES, to * N_PITCHES), (dst + from) * N_PITCHES);
    }
    onProgress((s + 1) / nSeg);
  }
  const nFrames = Math.min(total, Math.ceil((samples.length / SAMPLE_RATE) * FPS));
  return {
    onset: out.reg_onset_output, offset: out.reg_offset_output,
    frame: out.frame_output, velocity: out.velocity_output, nFrames,
  };
}

/**
 * Find the peaks of one pitch's regression curve: frames above `threshold`
 * that are a local maximum over two neighbours on each side. Returns
 * [{frame, shift}], where shift is the sub-frame position of the true peak.
 */
function peaks(x, nFrames, pitch, threshold, neighbour = 2) {
  const at = (n) => x[n * N_PITCHES + pitch];
  const found = [];
  for (let n = neighbour; n < nFrames - neighbour; n++) {
    const v = at(n);
    if (v <= threshold) continue;
    let mono = true;
    for (let i = 0; i < neighbour && mono; i++) {
      if (at(n - i) < at(n - i - 1) || at(n + i) < at(n + i + 1)) mono = false;
    }
    if (!mono) continue;
    const a = at(n - 1), b = at(n + 1);
    const denom = a > b ? v - b : v - a;
    found.push({ frame: n, shift: denom > 0 ? (b - a) / denom / 2 : 0 });
  }
  return found;
}

/**
 * Decode notes from the stitched outputs.
 * Returns [{start, end, pitch, velocity, onset}] in seconds, sorted by start.
 * `onset` is the height of the onset peak, a confidence.
 */
export function decodeNotes(out, { onsetThreshold = 0.3, offsetThreshold = 0.3, frameThreshold = 0.1, maxFrames = 600 } = {}) {
  const { onset, offset, frame, velocity, nFrames } = out;
  const notes = [];
  for (let p = 0; p < N_PITCHES; p++) {
    const ons = peaks(onset, nFrames, p, onsetThreshold);
    if (!ons.length) continue;
    const offs = peaks(offset, nFrames, p, offsetThreshold);
    let oi = 0;
    for (let k = 0; k < ons.length; k++) {
      const bgn = ons[k].frame;
      const nextOnset = k + 1 < ons.length ? ons[k + 1].frame : Infinity;
      const limit = Math.min(nFrames - 1, bgn + maxFrames, nextOnset - 1);
      while (oi < offs.length && offs[oi].frame <= bgn) oi++;
      const offsetOccur = oi < offs.length && offs[oi].frame <= limit ? offs[oi] : null;
      let disappear = null;
      for (let i = bgn + 1; i <= limit; i++) {
        if (frame[i * N_PITCHES + p] <= frameThreshold) { disappear = i; break; }
      }
      // The note ends where the frame activation dies. A detected offset
      // before that wins when it is nearer the end than the start.
      let fin = limit, shift = 0;
      if (disappear !== null) {
        fin = disappear;
        if (offsetOccur && offsetOccur.frame <= disappear && offsetOccur.frame - bgn > disappear - offsetOccur.frame) {
          fin = offsetOccur.frame; shift = offsetOccur.shift;
        }
      }
      const start = (bgn + ons[k].shift) / FPS;
      notes.push({
        start, end: Math.max(start + 0.02, (fin + shift) / FPS), pitch: p + MIDI_OFFSET,
        velocity: velocity[bgn * N_PITCHES + p], onset: onset[bgn * N_PITCHES + p],
      });
    }
  }
  return notes.sort((a, b) => a.start - b.start || a.pitch - b.pitch);
}

/** The onset curve as per-frame rows, the shape the beat tracker takes. */
export function onsetRows(out) {
  const rows = new Array(out.nFrames);
  for (let t = 0; t < out.nFrames; t++) rows[t] = out.onset.subarray(t * N_PITCHES, (t + 1) * N_PITCHES);
  return rows;
}
