// Beat This! (Foscarin, Schlüter and Widmer, ISMIR 2024): a beat and downbeat
// tracker. This file is its audio front end (a log-mel spectrogram matching
// the one it was trained on), the chunking of long pieces, and the peak
// picking that turns its outputs into beat times. It does not depend on the
// ONNX runtime: `run` is any function from a spectrogram to the two outputs.

export const SAMPLE_RATE = 22050;
export const FPS = 50;
export const N_MELS = 128;
const N_FFT = 1024, HOP = 441, F_MIN = 30, F_MAX = 11000, LOG_MULTIPLIER = 1000;
const CHUNK = 1500, BORDER = 6;

/** In-place radix-2 FFT of real and imaginary arrays whose length is a power of two. */
export function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const xr = re[b] * cr - im[b] * ci, xi = re[b] * ci + im[b] * cr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
      }
    }
  }
}

const hzToMel = (f) => (f < 1000 ? (f * 3) / 200 : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27));
const melToHz = (m) => (m < 15 ? (m * 200) / 3 : 1000 * Math.exp((Math.log(6.4) / 27) * (m - 15)));

/**
 * Triangular mel filters on the Slaney scale, without area normalization
 * (torchaudio's melscale_fbanks with mel_scale="slaney", norm=None).
 * Returns for each mel band the list of [fftBin, weight] it sums.
 */
export function melFilters() {
  const nFreqs = N_FFT / 2 + 1;
  const lo = hzToMel(F_MIN), hi = hzToMel(F_MAX);
  const pts = Array.from({ length: N_MELS + 2 }, (_, i) => melToHz(lo + ((hi - lo) * i) / (N_MELS + 1)));
  const filters = [];
  for (let m = 0; m < N_MELS; m++) {
    const taps = [];
    for (let k = 0; k < nFreqs; k++) {
      const f = (k * (SAMPLE_RATE / 2)) / (nFreqs - 1);
      const w = Math.min((f - pts[m]) / (pts[m + 1] - pts[m]), (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]));
      if (w > 0) taps.push([k, w]);
    }
    filters.push(taps);
  }
  return filters;
}

/**
 * log(1 + 1000 * mel magnitude spectrogram) of 22.05 kHz mono samples, at 50
 * frames/s: a periodic Hann window of 1024, centred frames with reflected
 * edges, magnitudes divided by sqrt(1024).
 * Returns {data: Float32Array(nFrames * 128), nFrames}.
 */
export function logMel(samples) {
  const nFrames = Math.floor(samples.length / HOP) + 1;
  const window = Float32Array.from({ length: N_FFT }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / N_FFT));
  const filters = melFilters();
  const data = new Float32Array(nFrames * N_MELS);
  const re = new Float64Array(N_FFT), im = new Float64Array(N_FFT), mag = new Float64Array(N_FFT / 2 + 1);
  const n = samples.length, norm = 1 / Math.sqrt(N_FFT);
  for (let t = 0; t < nFrames; t++) {
    const start = t * HOP - N_FFT / 2;
    for (let i = 0; i < N_FFT; i++) {
      let j = start + i;
      if (j < 0) j = -j; // reflect at the edges
      if (j >= n) j = 2 * (n - 1) - j;
      re[i] = (j >= 0 && j < n ? samples[j] : 0) * window[i];
      im[i] = 0;
    }
    fft(re, im);
    for (let k = 0; k <= N_FFT / 2; k++) mag[k] = Math.hypot(re[k], im[k]) * norm;
    for (let m = 0; m < N_MELS; m++) {
      let s = 0;
      for (const [k, w] of filters[m]) s += mag[k] * w;
      data[t * N_MELS + m] = Math.log1p(LOG_MULTIPLIER * s);
    }
  }
  return { data, nFrames };
}

/**
 * Run the model over the spectrogram in chunks of 30 s that overlap by a few
 * frames, dropping the frames at each chunk's edges.
 * run(Float32Array(frames * 128), frames) -> {beat: Float32Array(frames), downbeat: ...}
 * Returns {beat, downbeat}: logits per frame.
 */
export async function runChunks(spect, run, onProgress = () => {}) {
  const { data, nFrames } = spect;
  const beat = new Float32Array(nFrames).fill(-1000), downbeat = new Float32Array(nFrames).fill(-1000);
  const starts = [];
  for (let s = -BORDER; s < nFrames - BORDER; s += CHUNK - 2 * BORDER) starts.push(s);
  // Move a short last chunk back so that it is full length, as the reference does.
  if (nFrames > CHUNK - 2 * BORDER) starts[starts.length - 1] = nFrames - (CHUNK - BORDER);
  // Later chunks first, so that earlier chunks win where they overlap.
  for (let c = starts.length - 1; c >= 0; c--) {
    const s = starts[c];
    const len = Math.min(CHUNK, nFrames + BORDER - s);
    const chunk = new Float32Array(len * N_MELS); // zero padded beyond the piece
    const from = Math.max(0, s), to = Math.min(nFrames, s + len);
    chunk.set(data.subarray(from * N_MELS, to * N_MELS), (from - s) * N_MELS);
    const out = await run(chunk, len);
    for (let i = BORDER; i < len - BORDER; i++) {
      const f = s + i;
      if (f >= 0 && f < nFrames) { beat[f] = out.beat[i]; downbeat[f] = out.downbeat[i]; }
    }
    onProgress((starts.length - c) / starts.length);
  }
  return { beat, downbeat };
}

/** Frames whose logit is positive and the largest within 3 frames either side; adjacent picks are averaged. */
export function pickPeaks(logits) {
  const picks = [];
  for (let t = 0; t < logits.length; t++) {
    if (logits[t] <= 0) continue;
    let isMax = true;
    for (let k = Math.max(0, t - 3); k <= Math.min(logits.length - 1, t + 3) && isMax; k++) if (logits[k] > logits[t]) isMax = false;
    if (isMax) picks.push(t);
  }
  const out = [];
  for (let i = 0; i < picks.length;) {
    let j = i;
    while (j + 1 < picks.length && picks[j + 1] - picks[j] <= 1) j++;
    out.push((picks[i] + picks[j]) / 2);
    i = j + 1;
  }
  return out;
}

/** Beat and downbeat times in seconds. Each downbeat is moved onto its nearest beat. */
export function decodeBeats({ beat, downbeat }) {
  const beats = pickPeaks(beat).map((f) => f / FPS);
  const downbeats = [...new Set(pickPeaks(downbeat).map((f) => f / FPS).map((d) =>
    beats.reduce((best, b) => (Math.abs(b - d) < Math.abs(best - d) ? b : best), beats[0] ?? d)))];
  return { beats, downbeats };
}

/**
 * The metre the beats imply: tempo, beats per bar, and which beat (index into
 * `beats`, modulo beatsPerBar) is a downbeat.
 *
 * Bars are taken to have 4 beats unless the detected downbeats clearly fall
 * every 3. On sparse playing the model often marks a downbeat every 2 beats,
 * or irregularly; this reads those as 4.
 */
export function metre({ beats, downbeats }) {
  const gaps = beats.slice(1).map((b, i) => b - beats[i]).sort((a, b) => a - b);
  const bpm = gaps.length ? 60 / gaps[gaps.length >> 1] : 120;
  const idx = downbeats.map((d) => beats.indexOf(d)).filter((i) => i >= 0);
  // For 3 and for 4 beats per bar: the best downbeat phase, and the share of
  // bars whose downbeat the model marked at that phase.
  const fit = (n) => {
    const votes = new Array(n).fill(0);
    for (const i of idx) votes[i % n]++;
    const top = Math.max(...votes);
    return { beatsPerBar: n, downbeat: votes.indexOf(top), share: idx.length ? top / Math.max(idx.length, beats.length / n) : 0 };
  };
  const four = fit(4), three = fit(3);
  // Real triple time scores near 1 for 3 and near 0.25 for 4.
  const best = three.share >= 0.6 && three.share > 1.5 * four.share ? three : four;
  return { bpm, beatsPerBar: best.beatsPerBar, downbeat: best.downbeat };
}
