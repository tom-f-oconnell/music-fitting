// Write quantized chords as MusicXML: a guitar part (standard notation with
// string and fret on each note, which renders as tab) or a two-staff piano part.

import { spell } from "./key.js";

// Durations in 16th notes that can be written as one note, longest first.
const VALUES = [
  [16, "whole", 0], [12, "half", 1], [8, "half", 0], [6, "quarter", 1],
  [4, "quarter", 0], [3, "eighth", 1], [2, "eighth", 0], [1, "16th", 0],
];

/** Split a span starting at `pos` (16ths into the bar) into writable notes. */
export function splitDuration(pos, len) {
  const out = [];
  while (len > 0) {
    let pick = VALUES[VALUES.length - 1];
    for (const v of VALUES) {
      const [d] = v;
      if (d > len) continue;
      // Start longer notes on a matching boundary so beats stay visible:
      // halves on beats 1 or 3, quarters on a beat, eighths on an eighth.
      const align = d >= 8 ? 8 : d >= 4 ? 4 : d >= 2 ? 2 : 1;
      const dotted = v[2] === 1;
      if (!dotted && pos % align !== 0) continue;
      if (dotted && pos % (d === 12 ? 16 : 4) !== 0) continue;
      pick = v; break;
    }
    out.push(pick);
    pos += pick[0]; len -= pick[0];
  }
  return out;
}

/**
 * chords: [{slot, dur, notes: [{pitch, string?, fret?}]}] for one staff, one voice.
 * Returns per-bar lists of events {pos, len, notes|null}, split at bar lines.
 */
function toBars(chords, nBars, slotsPerBar) {
  const bars = Array.from({ length: nBars }, () => []);
  let cursor = 0;
  const push = (start, len, notes) => {
    while (len > 0) {
      const bar = Math.floor(start / slotsPerBar), pos = start % slotsPerBar;
      const take = Math.min(len, slotsPerBar - pos);
      if (bar < nBars) bars[bar].push({ pos, len: take, notes, tieIn: notes && start !== notes._start, tieOut: notes && len > take });
      start += take; len -= take;
    }
  };
  for (const c of chords) {
    if (c.slot > cursor) push(cursor, c.slot - cursor, null);
    const notes = c.notes.slice(); notes._start = c.slot;
    push(c.slot, c.dur, notes);
    cursor = c.slot + c.dur;
  }
  if (cursor < nBars * slotsPerBar) push(cursor, nBars * slotsPerBar - cursor, null);
  return bars;
}

/**
 * A hammer-on, pull-off or slide between two notes, as MusicXML writes it: a
 * start on the note it leaves and a stop on the note it reaches. A note split
 * by ties leaves from its last piece and is reached at its first.
 */
function legatoXml(n, { tieStart, tieStop }) {
  let technical = "", slide = "";
  const add = (kind, type) => {
    if (kind === "slide") slide += `<slide line-type="solid" number="1" type="${type}"/>`;
    else if (kind) technical += kind === "hammer" ? `<hammer-on number="1" type="${type}">${type === "start" ? "H" : ""}</hammer-on>` : `<pull-off number="1" type="${type}">${type === "start" ? "P" : ""}</pull-off>`;
  };
  if (!tieStop) add(n.legatoFrom, "stop");
  if (!tieStart) add(n.legato, "start");
  return { technical, slide };
}

function noteXml(n, { chord, d, type, dotted, tieStart, tieStop, staff, voice, fifths }) {
  const p = spell(n.pitch, fifths);
  const ties = (tieStop ? '<tie type="stop"/>' : "") + (tieStart ? '<tie type="start"/>' : "");
  const tied = (tieStop ? '<tied type="stop"/>' : "") + (tieStart ? '<tied type="start"/>' : "");
  const legato = legatoXml(n, { tieStart, tieStop });
  const tech = n.string ? `<technical><string>${n.string}</string><fret>${n.fret}</fret>${legato.technical}</technical>` : "";
  const notations = tied || tech ? `<notations>${tied}${legato.slide}${tech}</notations>` : "";
  return `<note>${chord ? "<chord/>" : ""}<pitch><step>${p.step}</step>${p.alter ? `<alter>${p.alter}</alter>` : ""}<octave>${p.octave}</octave></pitch>` +
    `<duration>${d}</duration>${ties}<voice>${voice}</voice><type>${type}</type>${dotted ? "<dot/>" : ""}<staff>${staff}</staff>${notations}</note>`;
}

function barXml(events, { staff, voice, fifths, slotsPerBar }) {
  if (events.length === 1 && !events[0].notes) {
    return `<note><rest measure="yes"/><duration>${slotsPerBar}</duration><voice>${voice}</voice><staff>${staff}</staff></note>`;
  }
  let xml = "";
  for (const ev of events) {
    const pieces = splitDuration(ev.pos, ev.len);
    pieces.forEach(([d, type, dotted], i) => {
      if (!ev.notes) {
        xml += `<note><rest/><duration>${d}</duration><voice>${voice}</voice><type>${type}</type>${dotted ? "<dot/>" : ""}<staff>${staff}</staff></note>`;
        return;
      }
      const tieStop = i > 0 || ev.tieIn, tieStart = i < pieces.length - 1 || ev.tieOut;
      ev.notes.forEach((n, j) => {
        xml += noteXml(n, { chord: j > 0, d, type, dotted, tieStart, tieStop, staff, voice, fifths });
      });
    });
  }
  return xml;
}

function esc(s) {
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

/**
 * staves: [{chords, clef: "treble"|"treble8vb"|"bass"}]
 * options: {title, bpm, fifths, slotsPerBar, partName, tuning (MIDI, string 1
 *           first, without the capo), capo (fret; tab frets count from it)}
 */
export function toMusicXml(staves, { title = "Transcription", bpm = 120, fifths = 0, slotsPerBar = 16, partName = "Guitar", tuning = null, capo = 0 } = {}) {
  const end = Math.max(1, ...staves.flatMap((s) => s.chords.map((c) => c.slot + c.dur)));
  const nBars = Math.ceil(end / slotsPerBar);
  const perStaff = staves.map((s) => toBars(s.chords, nBars, slotsPerBar));
  const clefXml = (clef, i) => {
    const num = staves.length > 1 ? ` number="${i + 1}"` : "";
    if (clef === "bass") return `<clef${num}><sign>F</sign><line>4</line></clef>`;
    if (clef === "treble8vb") return `<clef${num}><sign>G</sign><line>2</line><clef-octave-change>-1</clef-octave-change></clef>`;
    return `<clef${num}><sign>G</sign><line>2</line></clef>`;
  };
  let tuningXml = "";
  if (tuning) {
    // MusicXML numbers staff lines from the bottom, so line 1 is the lowest string.
    const lines = tuning.slice().reverse().map((m, i) => {
      const p = spell(m, 0);
      return `<staff-tuning line="${i + 1}"><tuning-step>${p.step}</tuning-step>${p.alter ? `<tuning-alter>${p.alter}</tuning-alter>` : ""}<tuning-octave>${p.octave}</tuning-octave></staff-tuning>`;
    }).join("");
    tuningXml = `<staff-details><staff-lines>${tuning.length}</staff-lines>${lines}${capo ? `<capo>${capo}</capo>` : ""}</staff-details>`;
  }
  let measures = "";
  for (let b = 0; b < nBars; b++) {
    let m = `<measure number="${b + 1}">`;
    if (b === 0) {
      m += `<attributes><divisions>4</divisions><key><fifths>${fifths}</fifths></key><time><beats>${slotsPerBar / 4}</beats><beat-type>4</beat-type></time>` +
        (staves.length > 1 ? `<staves>${staves.length}</staves>` : "") +
        staves.map((s, i) => clefXml(s.clef, i)).join("") + tuningXml + `</attributes>` +
        `<direction placement="above"><direction-type><metronome><beat-unit>quarter</beat-unit><per-minute>${Math.round(bpm)}</per-minute></metronome></direction-type><sound tempo="${Math.round(bpm)}"/></direction>`;
    }
    perStaff.forEach((bars, i) => {
      if (i > 0) m += `<backup><duration>${slotsPerBar}</duration></backup>`;
      m += barXml(bars[b], { staff: i + 1, voice: i + 1, fifths, slotsPerBar });
    });
    measures += m + "</measure>";
  }
  return `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" "http://www.musicxml.org/dtds/partwise.dtd">
<score-partwise version="4.0"><work><work-title>${esc(title)}</work-title></work>` +
    `<part-list><score-part id="P1"><part-name>${esc(partName)}</part-name></score-part></part-list>` +
    `<part id="P1">${measures}</part></score-partwise>`;
}
