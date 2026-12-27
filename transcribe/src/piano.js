// Split piano notes between the two hands by what each hand can reach,
// choosing the split that is easiest to play across the whole piece (a beam
// search, like the guitar fingering).
//
// At each moment the notes that start together are divided at some point:
// the lower ones to the left hand, the rest to the right. A split is costed
// by how far each hand has to stretch (counting notes it is still holding),
// how far it has to jump from where it last played, and, weakly, by how far
// the notes are from that hand's usual side of middle C.

const MIDDLE_C = 60;
const COMFORT = 12, REACH = 16;      // semitones: an octave is easy, a tenth is the limit
const HOLD = 8;                      // 16ths: longer notes are taken to be held by the pedal
const MOVE = 0.08, SIDE = 0.04, CROSS = 4, CROWD = 3, BEAM = 24;

function stretchCost(pitches) {
  if (pitches.length < 2) return 0;
  const span = Math.max(...pitches) - Math.min(...pitches);
  if (span <= COMFORT) return 0;
  if (span <= REACH) return (span - COMFORT) * 0.5;
  return 2 + (span - REACH) * 3;
}

/** One hand's cost of playing `ps` at `slot`, and the hand's state afterwards. */
function play(hand, ps, slot, side) {
  const held = hand.held.filter((h) => h.end > slot);
  if (!ps.length) return { cost: 0, hand: { ...hand, held } };
  const pitches = ps.map((n) => n.pitch);
  let cost = stretchCost([...held.map((h) => h.pitch), ...pitches]);
  cost += Math.max(0, pitches.length - 5) * CROWD;
  const centre = pitches.reduce((a, b) => a + b, 0) / pitches.length;
  // Each note is charged its distance from where the hand last was, so a note
  // goes to the nearer hand. A jump costs less the longer the hand has had to make it.
  const ease = 1 + (slot - hand.last) / 16;
  for (const p of pitches) cost += MOVE * Math.abs(p - hand.centre) / ease + SIDE * Math.max(0, side * (MIDDLE_C - p));
  return {
    cost,
    hand: { centre, last: slot, held: [...held, ...ps.map((n) => ({ pitch: n.pitch, end: slot + Math.min(n.dur, HOLD) }))] },
  };
}

/**
 * notes: [{slot, dur, pitch, ...}] (quantized, any order).
 * Returns {right: [...], left: [...]}: the same note objects, divided.
 */
export function splitHands(notes) {
  const bySlot = new Map();
  for (const n of notes) {
    if (!bySlot.has(n.slot)) bySlot.set(n.slot, []);
    bySlot.get(n.slot).push(n);
  }
  const slots = [...bySlot.keys()].sort((a, b) => a - b);
  if (!slots.length) return { right: [], left: [] };
  const idle = (centre) => ({ centre, last: slots[0] - 64, held: [] });
  let states = [{ cost: 0, L: idle(43), R: idle(72), prev: null, k: 0 }];
  for (const slot of slots) {
    const ps = bySlot.get(slot).sort((a, b) => a.pitch - b.pitch);
    const next = [];
    for (const s of states) {
      for (let k = 0; k <= ps.length; k++) {
        const l = play(s.L, ps.slice(0, k), slot, -1);
        const r = play(s.R, ps.slice(k), slot, 1);
        let cost = s.cost + l.cost + r.cost;
        // Hands crossed: the left holding something above the right's lowest note.
        const top = Math.max(-Infinity, ...l.hand.held.map((h) => h.pitch));
        const bottom = Math.min(Infinity, ...r.hand.held.map((h) => h.pitch));
        if (top > bottom) cost += CROSS;
        next.push({ cost, L: l.hand, R: r.hand, prev: s, k });
      }
    }
    next.sort((a, b) => a.cost - b.cost);
    states = next.slice(0, BEAM);
  }
  const ks = [];
  for (let s = states[0]; s.prev; s = s.prev) ks.push(s.k);
  ks.reverse();
  const right = [], left = [];
  slots.forEach((slot, i) => {
    const ps = bySlot.get(slot);
    left.push(...ps.slice(0, ks[i]));
    right.push(...ps.slice(ks[i]));
  });
  return { right, left };
}
