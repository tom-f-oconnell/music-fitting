// Turn a track of the fretting hand's position in a video into a fret for
// each chord, so the fingering search knows where on the neck the hand was.
//
// The video gives the hand's position along the neck in pixels, and the
// hand's width as a ruler. It does not show where the nut is, so that is
// found from the music: of the placements of the fretboard that the ruler
// allows, the one under which the notes are easiest to finger is kept.

import { fingerPiece, STANDARD_TUNING } from "./guitar.js";

// The scale length (nut to bridge, about 65 cm) in palm widths (the knuckle
// of the index finger to the knuckle of the little finger, about 8 cm), with
// room for hand size, guitar size and the camera's angle.
const SCALE_IN_PALMS = [5.5, 12];
const MAX_FRET = 20;

/** A fret's distance from the nut, as a fraction of the scale length. */
const along = (fret) => 1 - 2 ** (-fret / 12);
/** The fret at a fraction of the scale length from the nut (can be fractional or below 0). */
const fretAt = (d) => (d >= 0.999 ? 200 : -12 * Math.log2(1 - d));

function median(xs) {
  const s = xs.slice().sort((a, b) => a - b);
  return s.length ? s[Math.floor(s.length / 2)] : null;
}

/**
 * The hand's position at each of `times`, from samples [{t, x}] sorted by t:
 * the median of the samples within `window` seconds, or null where there are none.
 */
export function positionsAt(samples, times, window = 0.4) {
  let lo = 0;
  return times.map((t) => {
    while (lo < samples.length && samples[lo].t < t - window) lo++;
    const near = [];
    for (let i = lo; i < samples.length && samples[i].t <= t + window; i++) near.push(samples[i].x);
    return median(near);
  });
}

/**
 * track: {samples: [{t, x}] (seconds; x = the fretting hand's position along
 *         the neck, in pixels), palm: the palm's width in pixels,
 *         pick: the picking hand's position on the same axis, or null}
 * chords: [[pitch, ...], ...], times: each chord's time in seconds.
 * Returns null when the hand was seen at too few chords, else
 * {hints: a fret per chord or null, scale: pixels, nut: x of the nut,
 *  direction: +1 if x grows toward the bridge, seen: share of chords with a position}.
 */
export function fretHints(track, chords, times, { tuning = STANDARD_TUNING, capo = 0 } = {}) {
  const xs = positionsAt(track.samples, times);
  const known = xs.map((x, i) => (x === null ? -1 : i)).filter((i) => i >= 0);
  if (known.length < Math.max(4, 0.2 * chords.length)) return null;
  // Calibrate on at most a few hundred chords, evenly spread.
  const step = Math.max(1, Math.floor(known.length / 250));
  const use = known.filter((_, i) => i % step === 0);
  const sub = use.map((i) => chords[i]);
  const lo = Math.min(...use.map((i) => xs[i])), hi = Math.max(...use.map((i) => xs[i]));
  const directions = track.pick == null ? [1, -1] : [Math.sign(track.pick - (lo + hi) / 2) || 1];
  let best = null;
  for (const direction of directions) {
    for (let k = 0; k < 9; k++) {
      const scale = track.palm * SCALE_IN_PALMS[0] * (SCALE_IN_PALMS[1] / SCALE_IN_PALMS[0]) ** (k / 8);
      // The nut is somewhere that keeps every position on the fretboard:
      // d = direction * (x - nut) / scale must lie between fret -1 and the top fret.
      const dMax = along(MAX_FRET), dMin = along(-1);
      const [a, b] = direction > 0 ? [hi - dMax * scale, lo - dMin * scale] : [lo + dMin * scale, hi + dMax * scale];
      if (a > b) continue; // the hand moved further than this scale's fretboard is long
      // With the picking hand in view, the nut is also 0.7 to 1.0 of the scale away from it.
      let from = a, to = b;
      if (track.pick != null) {
        const [p1, p2] = [track.pick - direction * 1.0 * scale, track.pick - direction * 0.7 * scale].sort((u, v) => u - v);
        from = Math.max(from, p1); to = Math.min(to, p2);
        if (from > to) continue;
      }
      const stepPx = scale * along(1) / 2; // half the first fret
      for (let nut = from; nut <= to + 1e-9; nut += stepPx) {
        const hints = use.map((i) => fretAt(direction * (xs[i] - nut) / scale));
        const { cost, lost } = fingerPiece(sub, { tuning, capo, hints, beam: 6 });
        const score = cost + 8 * lost;
        if (!best || score < best.score) best = { score, scale, nut, direction };
      }
    }
  }
  if (!best) return null;
  const hints = xs.map((x) => (x === null ? null : Math.max(0, Math.min(MAX_FRET + 2, fretAt(best.direction * (x - best.nut) / best.scale)))));
  return { hints, scale: best.scale, nut: best.nut, direction: best.direction, seen: known.length / chords.length };
}
