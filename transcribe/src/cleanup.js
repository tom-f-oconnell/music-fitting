// Clean up the raw note list before notation.

/**
 * Join a note to the same pitch that ended just before it. Basic Pitch often
 * splits one ringing note into two at the next note's onset. A note whose
 * own onset activation (`onset`, when given) is strong was re-picked and is
 * kept. On test clips, re-picked notes scored 0.95 or more and split notes
 * 0.85 or less.
 */
export function mergeSplitNotes(notes, { maxGap = 0.03, maxOnset = 0.9 } = {}) {
  const out = [];
  const lastByPitch = new Map();
  for (const n of [...notes].sort((a, b) => a.start - b.start)) {
    const prev = lastByPitch.get(n.pitch);
    if (prev && n.start - prev.end <= maxGap && n.velocity <= prev.velocity * 1.1 && !(n.onset > maxOnset)) {
      prev.end = Math.max(prev.end, n.end);
      continue;
    }
    const c = { ...n };
    out.push(c);
    lastByPitch.set(n.pitch, c);
  }
  return out;
}

/**
 * Drop quiet notes that start together with a louder note an octave, an
 * octave and a fifth, two octaves, or the 5th or 6th harmonic below: these
 * are usually overtones.
 */
export function dropOvertones(notes, { window = 0.05, ratio = 1.4, maxVelocity = 0.55 } = {}) {
  return notes.filter((n) => {
    if (n.velocity > maxVelocity) return true;
    return !notes.some((m) => [12, 19, 24, 28, 31].includes(n.pitch - m.pitch) &&
      Math.abs(m.start - n.start) < window && m.velocity >= n.velocity * ratio);
  });
}
