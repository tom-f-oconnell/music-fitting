// Assign each note to a string and fret, choosing the fingering that is
// easiest to play across the whole piece (a Viterbi search over fingerings).

export const STANDARD_TUNING = [64, 59, 55, 50, 45, 40]; // strings 1..6, high E to low E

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

function centre(f) {
  const fretted = f.filter((n) => n.fret > 0).map((n) => n.fret);
  return fretted.length ? fretted.reduce((a, b) => a + b, 0) / fretted.length : null;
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
 * Returns, for each chord, [{pitch, string, fret}].
 */
export function assignFingering(chords, { tuning = STANDARD_TUNING, maxFret = 20, moveWeight = 0.4, beam = 40 } = {}) {
  let states = [{ cost: 0, centre: null, prev: null }];
  for (const raw of chords) {
    let ps = fitToGuitar(raw, tuning, maxFret);
    let cands = candidates(ps, tuning, maxFret);
    // If no assignment exists (e.g. two notes only playable on one string), drop notes until one does.
    while (!cands.length && ps.length > 1) { ps = ps.slice(1); cands = candidates(ps, tuning, maxFret); }
    const next = [];
    for (const f of cands) {
      const sc = shapeCost(f), c = centre(f);
      let best = null;
      for (const s of states) {
        const move = c === null || s.centre === null ? 0 : Math.abs(c - s.centre);
        const cost = s.cost + sc + moveWeight * move;
        if (!best || cost < best.cost) best = { cost, centre: c ?? s.centre, prev: s, f };
      }
      next.push(best);
    }
    next.sort((a, b) => a.cost - b.cost);
    // A chord with no playable notes left becomes an empty fingering.
    states = next.length ? next.slice(0, beam) : [{ cost: states[0].cost, centre: states[0].centre, prev: states[0], f: [] }];
  }
  // Backtrace.
  const out = [];
  let s = states[0];
  while (s && s.prev) { out.push(s.f); s = s.prev; }
  out.reverse();
  return out.map((f) => f.sort((a, b) => a.string - b.string));
}
