// Bug reports: what went wrong, the settings and the source, and the build
// and system, as text for a GitHub issue (or an email) and a zip of files.
// The functions here take plain data so they can be tested in Node; main.js
// gathers that data from the page.

import { buildZip } from "./zip.js";

export const REPO = "tom-f-oconnell/music-fitting";
/** Longest new-issue address to hand the browser; GitHub refuses ones much over 8 KB. */
const MAX_ISSUE_URL = 7500;
/** Mail programs cut long mailto: links short, some at about 2000 characters. */
const MAX_MAILTO = 1900;
/** GitHub's limit for a file attached to an issue. */
export const GITHUB_ATTACH_LIMIT = 25e6;

// Kept from the start of the page so a report can show what went wrong
// even when the page itself did not say.
const LOG_LIMIT = 40;
const log = [];

/** Keep the last console warnings and errors, and errors nothing caught. */
export function captureConsole(target = globalThis) {
  const keep = (level, args) => {
    const text = args.map((a) => (a instanceof Error ? `${a.message}${a.stack ? `\n${a.stack}` : ""}` : typeof a === "string" ? a : safeJson(a))).join(" ");
    log.push(`${new Date().toISOString().slice(11, 19)} ${level}: ${text.slice(0, 2000)}`);
    if (log.length > LOG_LIMIT) log.shift();
  };
  for (const level of ["error", "warn"]) {
    const orig = target.console[level].bind(target.console);
    target.console[level] = (...args) => { keep(level, args); orig(...args); };
  }
  target.addEventListener?.("error", (e) => keep("uncaught", [e.error ?? e.message]));
  target.addEventListener?.("unhandledrejection", (e) => keep("unhandled rejection", [e.reason]));
}

export const recentLog = () => [...log];

function safeJson(v) {
  try { return JSON.stringify(v); } catch { return String(v); }
}

/**
 * A YouTube link reduced to the video it points at, or null. The same rule
 * as youtubeUrl() in scripts/link-helper.mjs, which cannot be loaded here.
 */
export function cleanYoutubeLink(text) {
  let u;
  try { u = new URL(String(text).trim()); } catch { return null; }
  const host = u.hostname.toLowerCase().replace(/^(www|m|music)\./, "");
  const parts = u.pathname.split("/").filter(Boolean);
  let id = null;
  if (host === "youtu.be") id = parts[0];
  else if (host === "youtube.com") id = parts[0] === "watch" ? u.searchParams.get("v") : ["shorts", "live", "embed", "v"].includes(parts[0]) ? parts[1] : null;
  return id && /^[A-Za-z0-9_-]{11}$/.test(id) ? `https://www.youtube.com/watch?v=${id}` : null;
}

export function formatBytes(n) {
  if (n == null) return "unknown size";
  if (n < 1e3) return `${n} B`;
  if (n < 1e6) return `${(n / 1e3).toFixed(1)} KB`;
  return `${(n / 1e6).toFixed(1)} MB`;
}

const line = (k, v) => (v === undefined || v === null || v === "" ? null : `- **${k}:** ${v}`);
const section = (title, lines) => {
  const kept = lines.filter(Boolean);
  return kept.length ? `### ${title}\n${kept.join("\n")}` : null;
};

/**
 * The report as Markdown.
 * @param {object} r  {description, source, result, settings, build, system, log}
 * @param {object} [opts]  {attached: file names in the zip, withLog: include the log}
 */
export function reportText(r, { attached = null, withLog = true } = {}) {
  const s = r.source ?? {};
  const parts = [
    `### What went wrong\n${r.description?.trim() || "_(not described)_"}`,
    section("Source", [
      line("File", s.name ? `${s.name} (${formatBytes(s.size)}${s.type ? `, ${s.type}` : ""})` : "none chosen"),
      line("Kind", s.kind),
      line("Length", s.duration != null ? `${s.duration.toFixed(1)} s` : null),
      line("YouTube link", s.link),
      line("Part transcribed", s.part),
    ]),
    section("Result", [
      line("Status", r.result?.status),
      line("Summary", r.result?.info),
      line("Model used", r.result?.model),
    ]),
    section("Settings", Object.entries(r.settings ?? {}).map(([k, v]) => line(k, typeof v === "boolean" ? (v ? "yes" : "no") : v))),
    section("Build", Object.entries(r.build ?? {}).map(([k, v]) => line(k, v))),
    section("System", Object.entries(r.system ?? {}).map(([k, v]) => line(k, v))),
  ];
  if (attached) {
    parts.push(attached.length
      ? `### Files\nThe zip of this report holds: ${attached.join(", ")}. _If it is not attached below yet, drag it into this box._`
      : null);
  }
  if (withLog && r.log?.length) parts.push(`### Recent warnings and errors\n\`\`\`\n${r.log.join("\n")}\n\`\`\``);
  return parts.filter(Boolean).join("\n\n");
}

/** A title for the issue: the first line of the description, or the file. */
export function reportTitle(r) {
  const first = r.description?.trim().split(/\r?\n/)[0]?.trim();
  const base = first || (r.source?.name ? `Problem with ${r.source.name}` : "Problem report");
  return `Transcribe: ${base.length > 90 ? `${base.slice(0, 87)}…` : base}`;
}

/** Cut text to fit `fits`, from the end, saying so. */
function fitText(text, fits) {
  if (fits(text)) return text;
  const note = "\n\n_(cut short to fit; the full report is report.md in the zip)_";
  let lo = 0, hi = text.length;
  while (lo < hi) {
    const mid = Math.ceil((lo + hi) / 2);
    if (fits(text.slice(0, mid) + note)) lo = mid; else hi = mid - 1;
  }
  return text.slice(0, lo) + note;
}

/** The address of a new GitHub issue with the title and report filled in. */
export function issueUrl(r, attached) {
  const make = (body) => `https://github.com/${REPO}/issues/new?${new URLSearchParams({ title: reportTitle(r), body, labels: "bug" })}`;
  // The log is the first thing to go when the address would be too long.
  let body = reportText(r, { attached });
  if (make(body).length > MAX_ISSUE_URL) body = reportText(r, { attached, withLog: false });
  return make(fitText(body, (b) => make(b).length <= MAX_ISSUE_URL));
}

/** A mailto: link with the report, for people without a GitHub account. */
export function mailtoUrl(address, r, attached) {
  const subject = reportTitle(r);
  const intro = attached?.length ? "Please attach the report zip that was just saved (Transcribe bug report ….zip).\n\n" : "";
  // Mail is plain text: leave out the Markdown bold.
  const text = intro + reportText(r, { withLog: false }).replace(/\*\*/g, "");
  const make = (body) => `mailto:${address}?subject=${encodeURIComponent(subject)}&body=${encodeURIComponent(body)}`;
  return make(fitText(text, (b) => make(b).length <= MAX_MAILTO));
}

/** File name for the zip: the source's name and the time, safe on every system. */
export function zipName(r, date = new Date()) {
  const stamp = date.toISOString().slice(0, 16).replace("T", " ").replace(":", "-");
  const base = (r.source?.name ?? "").replace(/[\\/:*?"<>|\u0000-\u001f]+/g, "_").slice(0, 60).trim();
  return `Transcribe bug report${base ? ` - ${base}` : ""} - ${stamp}.zip`;
}

/**
 * The zip: report.md, report.json, and whichever files were chosen.
 * @param {object} r  the report data
 * @param {{name: string, data: Uint8Array|string}[]} files
 */
export function reportZip(r, files) {
  const names = files.map((f) => f.name);
  return buildZip([
    { name: "report.md", data: reportText(r, { attached: null }) + (names.length ? `\n\n### Files\n${names.join("\n")}\n` : "\n") },
    { name: "report.json", data: JSON.stringify({ ...r, files: names }, null, 2) },
    ...files,
  ]);
}
