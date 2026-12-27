// Times typed by a person, and the part of a recording they pick with them.

/** Seconds from "83", "83.5", "1:23" or "1:02:03.5"; null when empty; NaN when not a time. */
export function parseTime(text) {
  const s = String(text ?? "").trim();
  if (!s) return null;
  if (!/^\d*(:\d{1,2}){0,2}(\.\d*)?$/.test(s) || !/\d/.test(s)) return NaN;
  return s.split(":").reduce((total, part) => total * 60 + (parseFloat(part) || 0), 0);
}

/** Seconds as "m:ss", or "h:mm:ss" from an hour up. */
export function formatTime(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0)), two = (n) => String(n).padStart(2, "0");
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h}:${two(m)}:${two(s % 60)}` : `${m}:${two(s % 60)}`;
}

/**
 * The part of a recording of the given length between two typed times, either
 * of which may be empty. Returns {start, end, whole}; throws an Error that
 * says what is wrong with the times otherwise.
 */
export function clipRange(startText, endText, duration) {
  const from = parseTime(startText), to = parseTime(endText);
  if (Number.isNaN(from)) throw new Error(`The start time "${String(startText).trim()}" is not a time. Use seconds, or minutes:seconds such as 1:30.`);
  if (Number.isNaN(to)) throw new Error(`The stop time "${String(endText).trim()}" is not a time. Use seconds, or minutes:seconds such as 1:30.`);
  const start = from ?? 0, end = Math.min(to ?? duration, duration);
  if (start >= duration) throw new Error(`The start time is past the end of the recording, which is ${formatTime(duration)} long.`);
  if (end <= start) throw new Error("The stop time has to be after the start time.");
  return { start, end, whole: start === 0 && end === duration };
}
