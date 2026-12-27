// Follow the fretting hand through a video: turn what the hand tracker saw
// in each frame (src/handvideo.js) into the hand's position along the neck,
// which src/handpos.js then turns into frets.

// MediaPipe hand landmarks: knuckles and fingertips of the four fingers.
const KNUCKLES = [5, 9, 13, 17], TIPS = [8, 12, 16, 20];

const mean = (pts) => ({ x: pts.reduce((a, p) => a + p.x, 0) / pts.length, y: pts.reduce((a, p) => a + p.y, 0) / pts.length });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const median = (xs) => xs.slice().sort((a, b) => a - b)[Math.floor(xs.length / 2)];
const spread = (xs) => { const s = xs.slice().sort((a, b) => a - b); return s[Math.floor(s.length * 0.9)] - s[Math.floor(s.length * 0.1)]; };

/** What is kept of one detected hand: positions in pixels. */
export function summarize(landmarks, width, height, label) {
  const px = landmarks.map((p) => ({ x: p.x * width, y: p.y * height }));
  return {
    centre: mean(KNUCKLES.map((i) => px[i])),      // the palm, steady
    fingers: mean(TIPS.map((i) => px[i])),          // where the fingers press
    palm: dist(px[5], px[17]),                      // palm width, the ruler
    label,
  };
}

/**
 * frames: [{t, hands: [summarize() results]}].
 * Returns null if too little was seen, else {samples: [{t, x}], palm, pick,
 * hands: 1 or 2, seen: share of frames with the fretting hand}.
 * x runs along the neck; its origin and direction are arbitrary (pick, the
 * picking hand's x, tells the direction when both hands are in view).
 */
export function trackFromFrames(frames) {
  const withHands = frames.filter((f) => f.hands.length);
  if (withHands.length < 8) return null;
  const both = withHands.filter((f) => f.hands.length >= 2);
  if (both.length >= 0.3 * withHands.length) {
    // Two hands: split every detection between two places in the picture.
    let a = mean(both.map((f) => (f.hands[0].centre.x < f.hands[1].centre.x ? f.hands[0] : f.hands[1]).centre));
    let b = mean(both.map((f) => (f.hands[0].centre.x < f.hands[1].centre.x ? f.hands[1] : f.hands[0]).centre));
    let groups;
    for (let pass = 0; pass < 5; pass++) {
      groups = [[], []];
      for (const f of withHands) {
        if (f.hands.length >= 2) {
          // The two hands of one frame go one to each place.
          const [h0, h1] = f.hands;
          const straight = dist(h0.centre, a) + dist(h1.centre, b) <= dist(h0.centre, b) + dist(h1.centre, a);
          groups[0].push({ t: f.t, h: straight ? h0 : h1 });
          groups[1].push({ t: f.t, h: straight ? h1 : h0 });
        } else {
          const h = f.hands[0];
          groups[dist(h.centre, a) <= dist(h.centre, b) ? 0 : 1].push({ t: f.t, h });
        }
      }
      if (!groups[0].length || !groups[1].length) break;
      a = mean(groups[0].map((g) => g.h.centre));
      b = mean(groups[1].map((g) => g.h.centre));
    }
    if (groups[0].length >= 4 && groups[1].length >= 4) {
      const len = dist(a, b) || 1;
      const axis = { x: (b.x - a.x) / len, y: (b.y - a.y) / len };
      const on = (p) => (p.x - a.x) * axis.x + (p.y - a.y) * axis.y;
      // The fretting hand is the one that travels along the neck. When
      // neither travels much, go by which hand it is: a right-handed player
      // frets with the left, which the tracker (it assumes a mirrored
      // picture) calls "Right".
      const travel = groups.map((g) => spread(g.map((d) => on(d.h.fingers))));
      let fret;
      if (travel[0] > 1.5 * travel[1]) fret = 0;
      else if (travel[1] > 1.5 * travel[0]) fret = 1;
      else {
        const rightShare = groups.map((g) => g.filter((d) => d.h.label === "Right").length / g.length);
        fret = rightShare[0] >= rightShare[1] ? 0 : 1;
      }
      const g = groups[fret], other = groups[1 - fret];
      return {
        samples: g.map((d) => ({ t: d.t, x: on(d.h.fingers) })),
        palm: Math.max(median(g.map((d) => d.h.palm)), median(other.map((d) => d.h.palm))),
        pick: median(other.map((d) => on(d.h.centre))),
        hands: 2, seen: g.length / frames.length,
      };
    }
  }
  // One hand: the neck runs along the direction the hand moves in.
  const pts = withHands.map((f) => ({ t: f.t, h: f.hands.reduce((p, q) => (q.palm > p.palm ? q : p)) }));
  const c = mean(pts.map((p) => p.h.fingers));
  let sxx = 0, sxy = 0, syy = 0;
  for (const p of pts) { const dx = p.h.fingers.x - c.x, dy = p.h.fingers.y - c.y; sxx += dx * dx; sxy += dx * dy; syy += dy * dy; }
  const angle = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const axis = { x: Math.cos(angle), y: Math.sin(angle) };
  const samples = pts.map((p) => ({ t: p.t, x: (p.h.fingers.x - c.x) * axis.x + (p.h.fingers.y - c.y) * axis.y }));
  const palm = median(pts.map((p) => p.h.palm));
  // A hand that stays put gives no direction to measure along.
  if (spread(samples.map((s) => s.x)) < 0.6 * palm) return null;
  return { samples, palm, pick: null, hands: 1, seen: pts.length / frames.length };
}
