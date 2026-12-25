// Key estimation (Krumhansl-Kessler profiles) and note spelling.

const MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR = [6.33, 2.68, 3.52, 5.38, 2.6, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];
// Key-signature fifths for each major tonic pitch class (prefer the common spelling).
const MAJOR_FIFTHS = [0, -5, 2, -3, 4, -1, 6, 1, -4, 3, -2, 5];

function corr(a, b) {
  const ma = a.reduce((x, y) => x + y) / 12, mb = b.reduce((x, y) => x + y) / 12;
  let n = 0, da = 0, db = 0;
  for (let i = 0; i < 12; i++) { n += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; }
  return n / Math.sqrt(da * db + 1e-12);
}

/** notes: [{pitch, dur}] -> {fifths, name} */
export function estimateKey(notes) {
  const h = new Array(12).fill(0);
  for (const n of notes) h[n.pitch % 12] += n.dur ?? 1;
  let best = { r: -Infinity };
  for (let t = 0; t < 12; t++) {
    const rot = (p) => p.map((_, i) => p[(i - t + 12) % 12]);
    const rM = corr(h, rot(MAJOR)), rm = corr(h, rot(MINOR));
    if (rM > best.r) best = { r: rM, fifths: MAJOR_FIFTHS[t], tonic: t, mode: "major" };
    if (rm > best.r) best = { r: rm, fifths: MAJOR_FIFTHS[(t + 3) % 12], tonic: t, mode: "minor" };
  }
  const names = best.fifths < 0
    ? ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
    : ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  return { fifths: best.fifths, name: `${names[best.tonic]} ${best.mode}` };
}

const SHARP = [["C", 0], ["C", 1], ["D", 0], ["D", 1], ["E", 0], ["F", 0], ["F", 1], ["G", 0], ["G", 1], ["A", 0], ["A", 1], ["B", 0]];
const FLAT = [["C", 0], ["D", -1], ["D", 0], ["E", -1], ["E", 0], ["F", 0], ["G", -1], ["G", 0], ["A", -1], ["A", 0], ["B", -1], ["B", 0]];

/** MIDI pitch -> {step, alter, octave}, using flats in flat keys. */
export function spell(pitch, fifths = 0) {
  const [step, alter] = (fifths < 0 ? FLAT : SHARP)[pitch % 12];
  return { step, alter, octave: Math.floor(pitch / 12) - 1 };
}
