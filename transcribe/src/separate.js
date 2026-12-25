// Source separation with HT Demucs' 6-stem model (Rouard, Massa and Défossez,
// 2023), to pull the guitar or the piano out of a full song before
// transcribing it. The model takes 7.8 s of 44.1 kHz stereo and returns six
// stems. This file is the windowing around it and does not depend on the
// ONNX runtime: `run` is any function from one window to its stems.

export const SAMPLE_RATE = 44100;
export const SEGMENT = 343980; // 7.8 s
export const STEMS = ["drums", "bass", "other", "vocals", "guitar", "piano"];

// Which stems to keep for each instrument. The model's piano stem loses many
// piano notes to "other", so for piano the two are added back together; on
// test mixes that found more right notes than the piano stem alone.
export const KEEP = { guitar: ["guitar"], piano: ["piano", "other"] };

/**
 * Separate one stem, or the sum of several, from a stereo signal.
 * left, right: Float32Array at 44.1 kHz.
 * run(Float32Array(2 * SEGMENT)) -> Float32Array(6 * 2 * SEGMENT), laid out [stem][channel][sample]
 * stems: a stem name or a list of names to add together.
 * Returns [left, right].
 *
 * Windows overlap by a quarter and are cross-faded. As in Demucs, the mix is
 * first normalized by the mean and deviation of its mono sum.
 */
export async function separateStem(left, right, stems, run, onProgress = () => {}) {
  const wanted = [stems].flat().map((name) => {
    const s = STEMS.indexOf(name);
    if (s < 0) throw new Error(`Unknown stem "${name}"`);
    return s;
  });
  const n = left.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += (left[i] + right[i]) / 2;
  mean /= Math.max(1, n);
  let dev = 0;
  for (let i = 0; i < n; i++) dev += ((left[i] + right[i]) / 2 - mean) ** 2;
  dev = Math.sqrt(dev / Math.max(1, n)) || 1;

  const overlap = SEGMENT >> 2, stride = SEGMENT - overlap;
  const nSeg = Math.max(1, Math.ceil((n - overlap) / stride));
  const outL = new Float32Array(n), outR = new Float32Array(n), weight = new Float32Array(n);
  for (let k = 0; k < nSeg; k++) {
    const start = k * stride, len = Math.min(SEGMENT, n - start);
    const input = new Float32Array(2 * SEGMENT); // zero padded past the end
    for (let i = 0; i < len; i++) {
      input[i] = (left[start + i] - mean) / dev;
      input[SEGMENT + i] = (right[start + i] - mean) / dev;
    }
    const out = await run(input);
    for (let i = 0; i < len; i++) {
      // Fade in over the overlap with the window before, and out into the next.
      let w = 1;
      if (k > 0 && i < overlap) w = (i + 1) / (overlap + 1);
      if (k < nSeg - 1 && i >= SEGMENT - overlap) w = (SEGMENT - i) / (overlap + 1);
      for (const s of wanted) {
        outL[start + i] += w * out[s * 2 * SEGMENT + i];
        outR[start + i] += w * out[s * 2 * SEGMENT + SEGMENT + i];
      }
      weight[start + i] += w;
    }
    onProgress((k + 1) / nSeg);
  }
  for (let i = 0; i < n; i++) {
    const w = weight[i] || 1;
    outL[i] = (outL[i] / w) * dev + mean;
    outR[i] = (outR[i] / w) * dev + mean;
  }
  return [outL, outR];
}

/** A 16-bit WAV file of the given channels, for listening to or saving the stem. */
export function wavBytes(channels, sampleRate) {
  const n = channels[0].length, nc = channels.length;
  const buf = new ArrayBuffer(44 + n * nc * 2), v = new DataView(buf);
  const text = (o, t) => { for (let i = 0; i < t.length; i++) v.setUint8(o + i, t.charCodeAt(i)); };
  text(0, "RIFF"); v.setUint32(4, 36 + n * nc * 2, true); text(8, "WAVEfmt ");
  v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, nc, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * nc * 2, true);
  v.setUint16(32, nc * 2, true); v.setUint16(34, 16, true); text(36, "data"); v.setUint32(40, n * nc * 2, true);
  let o = 44;
  for (let i = 0; i < n; i++) for (let c = 0; c < nc; c++, o += 2) {
    v.setInt16(o, Math.round(Math.max(-1, Math.min(1, channels[c][i])) * 32767), true);
  }
  return new Uint8Array(buf);
}
