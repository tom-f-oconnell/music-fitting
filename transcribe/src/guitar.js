// Assign each note to a string and fret, choosing the fingering that is
// easiest to play across the whole piece (a Viterbi search over fingerings),
// for a chosen tuning and capo.

export const STANDARD_TUNING = [64, 59, 55, 50, 45, 40]; // strings 1..6, high E to low E

/** Tunings on offer, most common first. Pitches are strings 1..6. */
export const TUNINGS = [
  { id: "standard", label: "Standard (E A D G B E)", pitches: STANDARD_TUNING },
  { id: "dropD", label: "Drop D (D A D G B E)", pitches: [64, 59, 55, 50, 45, 38] },
  { id: "halfDown", label: "Half step down (E♭ A♭ D♭ G♭ B♭ E♭)", pitches: [63, 58, 54, 49, 44, 39] },
  { id: "fullDown", label: "Whole step down (D G C F A D)", pitches: [62, 57, 53, 48, 43, 38] },
  { id: "doubleDropD", label: "Double drop D (D A D G B D)", pitches: [62, 59, 55, 50, 45, 38] },
  { id: "dadgad", label: "DADGAD", pitches: [62, 57, 55, 50, 45, 38] },
  { id: "openG", label: "Open G (D G D G B D)", pitches: [62, 59, 55, 50, 43, 38] },
  { id: "openD", label: "Open D (D A D F♯ A D)", pitches: [62, 57, 54, 50, 45, 38] },
  { id: "dropC", label: "Drop C (C G C F A D)", pitches: [62, 57, 53, 48, 43, 36] },
];
export const MAX_CAPO = 9;
/** The lowest pitch any tuning on offer can play. */
export const LOWEST_PITCH = Math.min(...TUNINGS.flatMap((t) => t.pitches));

export const tuningById = (id) => TUNINGS.find((t) => t.id === id) ?? TUNINGS[0];

function candidates(pitches, tuning, maxFret) {
  const out = [];
  const used = new Array(tuning.length).fill(false);
  const cur = [];
  (function rec(i) {
    if (i === pitches.length) { out.push(cur.slice()); return; }
    for (let s = 0; s < tuning.length; s++) {
      const fret = pitches[i] - tuning[s];
      if (used[s] || fret < 0 || fret > maxFret) continue;
      used[s] = true; cur.push({ pitch: pitches[i], string: s + 1, fret });
      rec(i + 1);
      used[s] = false; cur.pop();
    }
  })(0);
  return out;
}

function shapeCost(f) {
  const fretted = f.filter((n) => n.fret > 0).map((n) => n.fret);
  if (!fretted.length) return 0;
  const span = Math.max(...fretted) - Math.min(...fretted);
  let c = span <= 3 ? span * 0.3 : 1 + (span - 3) * 3;
  if (span > 5) c += 50; // not playable by an ordinary hand
  c += fretted.reduce((a, b) => a + b, 0) * 0.02 / fretted.length; // prefer low positions
  if (Math.max(...fretted) > 15) c += 1;
  return c;
}

/**
 * How badly a fingering fits a hand known to be at `at` (a fret, counted
 * from the capo): the mean, over its notes, of the frets beyond a finger's
 * reach either side. An open string costs a little, since with the hand
 * placed the note is more likely fretted.
 */
function hintCost(f, at) {
  let sum = 0;
  for (const n of f) sum += n.fret === 0 ? 0.5 : Math.max(0, Math.abs(n.fret - at) - 1.5);
  return sum / f.length;
}

/** How many frets the hand covers without moving: one finger to a fret. */
const HAND = 4;

/**
 * Where the hand (its first finger, as a fret) can be to play a fingering
 * without stretching or moving: [lowest, highest] position, or null when
 * every note is on an open string, which any position allows. A shape wider
 * than the hand is played from its lowest fret.
 */
function positions(f) {
  const fretted = f.filter((n) => n.fret > 0).map((n) => n.fret);
  if (!fretted.length) return null;
  const lo = Math.min(...fretted), hi = Math.max(...fretted);
  return [Math.min(lo, Math.max(1, hi - HAND + 1)), lo];
}

/** Bring pitches into the guitar's range and keep at most one note per string. */
export function fitToGuitar(pitches, tuning = STANDARD_TUNING, maxFret = 20) {
  const low = Math.min(...tuning), high = Math.max(...tuning) + maxFret;
  let ps = [...new Set(pitches.map((p) => {
    while (p < low) p += 12;
    while (p > high) p -= 12;
    return p;
  }))].sort((a, b) => a - b);
  // Too many notes for six strings: keep the bass and the top, drop inner ones.
  while (ps.length > tuning.length) ps.splice(Math.floor(ps.length / 2), 1);
  return ps;
}

/**
 * chords: [[pitch, ...], ...] in time order.
 * tuning: the open strings without a capo; capo: the fret it is on (0 = none).
 * Frets are counted from the capo, as tab is written.
 * hints: for each chord, the fret the hand is at (counted from the nut, so
 * not from the capo) when that is known, say from video, else null. A note
 * is charged for each fret it lies beyond easy reach of that position.
 * unpicked: for each chord, whether it is a note that starts without being
 * picked (see legato.js). Such a note is charged unless it is on a string
 * that the chord before left sounding at another fret, up to five away.
 * Returns {fingering: for each chord [{pitch, string, fret}], cost: of the
 * whole path, lost: notes that had to be moved an octave or left out}.
 */
export function fingerPiece(chords, { tuning = STANDARD_TUNING, capo = 0, maxFret = 20, moveWeight = 0.4, beam = 40, hints = null, hintWeight = 1.5, unpicked = null, unpickedWeight = 1.5 } = {}) {
  const open = tuning.map((p) => p + capo);
  const top = maxFret - capo;
  const low = Math.min(...open), high = Math.max(...open) + top;
  let lost = 0;
  let states = [{ cost: 0, at: null, prev: null }];
  for (let i = 0; i < chords.length; i++) {
    const raw = chords[i];
    const hint = hints?.[i] ?? null;
    const wanted = new Set(raw);
    lost += [...wanted].filter((p) => p < low || p > high).length;
    let ps = fitToGuitar(raw, open, top);
    let cands = candidates(ps, open, top);
    // If no assignment exists (e.g. two notes only playable on one string), drop notes until one does.
    while (!cands.length && ps.length > 1) { ps = ps.slice(1); cands = candidates(ps, open, top); }
    lost += Math.max(0, [...wanted].filter((p) => p >= low && p <= high).length - (cands.length ? ps.length : 0));
    const next = [];
    for (const f of cands) {
      let sc = shapeCost(f);
      const at = positions(f);
      if (hint !== null && f.length) sc += hintWeight * hintCost(f, hint - capo);
      let best = null;
      for (const s of states) {
        // The hand moves only as far as it must: notes within its reach
        // where it already is cost nothing, so going back and forth between
        // frets 1 and 3, say, is not charged as a move. Where it is exactly
        // is left open (s.at is a range) until later notes pin it down.
        let now = s.at, move = 0;
        if (at !== null) {
          if (s.at === null) now = at;
          else if (at[1] < s.at[0]) { move = s.at[0] - at[1]; now = [at[1], at[1]]; }
          else if (at[0] > s.at[1]) { move = at[0] - s.at[1]; now = [at[0], at[0]]; }
          else now = [Math.max(at[0], s.at[0]), Math.min(at[1], s.at[1])];
        }
        let cost = s.cost + sc + moveWeight * move;
        if (unpicked?.[i] && f.length === 1 && s.f
          && !s.f.some((n) => n.string === f[0].string && n.fret !== f[0].fret && Math.abs(n.fret - f[0].fret) <= 5)) cost += unpickedWeight;
        if (!best || cost < best.cost) best = { cost, at: now, prev: s, f };
      }
      next.push(best);
    }
    next.sort((a, b) => a.cost - b.cost);
    // A chord with no playable notes left becomes an empty fingering.
    states = next.length ? next.slice(0, beam) : [{ cost: states[0].cost, at: states[0].at, prev: states[0], f: [] }];
  }
  // Backtrace.
  const out = [];
  const cost = states[0].cost;
  let s = states[0];
  while (s && s.prev) { out.push(s.f); s = s.prev; }
  out.reverse();
  return { fingering: out.map((f) => f.sort((a, b) => a.string - b.string)), cost, lost };
}

/** As fingerPiece, returning only the fingering. */
export function assignFingering(chords, opts = {}) {
  return fingerPiece(chords, opts).fingering;
}

/**
 * Guess the tuning from the notes: only from notes below standard tuning's
 * low E, which is the one clue that does not depend on how the player chose
 * to finger the piece. pitches: every note's MIDI pitch.
 * Returns the id of the most common tuning whose bottom string is just low
 * enough for the lowest note that is played more than in passing, or
 * "standard". Tunings that share a bottom string cannot be told apart this way.
 *
 * A capo is not guessed. Judged by ease of fingering, a capo "fitted" five of
 * six GuitarSet recordings that were played without one, so it is left to
 * the player to set.
 */
export function suggestTuning(pitches) {
  const E = STANDARD_TUNING[5];
  const below = pitches.filter((p) => p < E && p >= LOWEST_PITCH);
  // A few stray low notes are more likely detection errors than a low string.
  if (below.length < Math.max(3, 0.01 * pitches.length)) return "standard";
  const counts = new Map();
  for (const p of below) counts.set(p, (counts.get(p) ?? 0) + 1);
  const solid = [...counts].filter(([, n]) => n >= 2).map(([p]) => p);
  if (!solid.length) return "standard";
  const lowest = Math.min(...solid);
  // The tuning that lowers the bottom string no further than needed; of
  // those, the most common.
  const reach = TUNINGS.filter((t) => Math.min(...t.pitches) <= lowest);
  const least = Math.max(...reach.map((t) => Math.min(...t.pitches)));
  return reach.find((t) => Math.min(...t.pitches) === least).id;
}
