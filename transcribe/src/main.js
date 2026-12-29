// Page logic: decode the upload, run a note model, turn notes into notation,
// and show it with alphaTab.

import { Midi } from "@tonejs/midi";
import * as alphaTab from "./alphatab/alphaTab.mjs";
import { notesToScore } from "./pipeline.js";
import { TUNINGS, MAX_CAPO, LOWEST_PITCH, tuningById } from "./guitar.js";
import { MODELS, BEATS, SEPARATOR } from "./models.js";
import { modelMB } from "./modelstore.js";
import { renderPages, pagesToPdf, printPages } from "./print.js";
import { wavBytes, KEEP } from "./separate.js";
import { findHands } from "./handvideo.js";
import { trackFromFrames } from "./handtrack.js";
import { kindOf, isXmlText, capoIn, readMidi } from "./importfile.js";
import { modelState } from "./modelstore.js";
import { clipRange, formatTime } from "./clip.js";
import { captureConsole, recentLog, cleanYoutubeLink, formatBytes, issueUrl, mailtoUrl, reportText, reportZip, zipName, GITHUB_ATTACH_LIMIT } from "./report.js";

captureConsole();
/* global __BUILD__ */
const BUILD = typeof __BUILD__ === "undefined" ? {} : __BUILD__;

const $ = (id) => document.getElementById(id);
// `out` is the model's raw output for `file`, kept so thresholds, tempo and
// instrument can change without running the model again.
const state = {
  file: null, doneFile: null, doneKey: null, name: "", model: null, out: null, beatInfo: null, result: null, busy: false, again: false,
  decoded: null, // {file, audio}: the file as decoded, at its own sample rate
  stem: null, // {file, instrument, audio}: the isolated instrument, 44.1 kHz stereo
  hand: null, // {file, track, note}: the fretting hand followed through the file's video
  score: null, // {bytes, xml, capo}: a score file opened as written, in place of a transcription
  midi: null, // what readMidi() gave for the MIDI file that is open
  link: null, // the YouTube link the file came from, if it did
};
const have = {}; // model id -> downloaded?
let api = null;

function status(msg, pct = null) {
  $("status").textContent = msg;
  $("bar").style.width = pct === null ? "0" : `${Math.round(pct * 100)}%`;
}

/** Decode an audio or video file, at its own sample rate and channel count. */
async function decodeFile(file) {
  if (state.decoded?.file === file) return state.decoded.audio;
  const ctx = new AudioContext();
  try {
    const audio = await ctx.decodeAudioData(await file.arrayBuffer());
    state.decoded = { file, audio };
    return audio;
  } catch (e) {
    throw new Error(`Could not read this file (${e.message || e}). Videos need a format your browser plays, such as MP4 or WebM.`);
  } finally {
    ctx.close();
  }
}

/** Resample an AudioBuffer, mixing it to the given number of channels. */
function resample(audio, sampleRate, channels = 1) {
  const off = new OfflineAudioContext(channels, Math.ceil(audio.duration * sampleRate), sampleRate);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  return off.startRendering();
}

/** Whether to pull the instrument out of a full mix first. */
const isolating = () => $("isolate").checked && have.separator;

/** What a finished run depends on besides the file: rerun when this changes. */
/** What a finished run depended on: for a score or MIDI file only the file, so no setting reruns it. */
const fileKey = () => (state.file && kindOf(state.file.name) !== "audio" ? "file" : runKey());
const runKey = () => `${chosenModel().id}|${isolating() ? $("instrument").value : ""}|${trimKey()}`;

/** The start and stop times as typed: the part of the recording to transcribe. */
const trimKey = () => `${$("trimStart").value.trim()}-${$("trimEnd").value.trim()}`;

/** The part of a decoded recording between two times, as a buffer of its own. */
function slice(audio, start, end) {
  const a = Math.round(start * audio.sampleRate), b = Math.min(audio.length, Math.round(end * audio.sampleRate));
  const part = new AudioBuffer({ numberOfChannels: audio.numberOfChannels, length: b - a, sampleRate: audio.sampleRate });
  for (let c = 0; c < audio.numberOfChannels; c++) part.copyToChannel(audio.getChannelData(c).subarray(a, b), c);
  return part;
}

/** The instrument isolated from the mix, found once for each file and instrument. */
async function isolate(file, audio, instrument, trim) {
  if (state.stem?.file === file && state.stem.instrument === instrument && state.stem.trim === trim) return state.stem.audio;
  status(`Isolating the ${instrument}…`, 0);
  const mix = await resample(audio, SEPARATOR.sampleRate, 2);
  const [left, right] = await SEPARATOR.run(mix, KEEP[instrument],
    (p) => status(`Isolating the ${instrument}… ${Math.round(p * 100)}%`, p), (msg) => status(msg));
  const stem = new AudioBuffer({ numberOfChannels: 2, length: left.length, sampleRate: SEPARATOR.sampleRate });
  stem.copyToChannel(left, 0);
  stem.copyToChannel(right, 1);
  state.stem = { file, instrument, trim, audio: stem };
  const player = $("stemAudio");
  if (player.src) URL.revokeObjectURL(player.src);
  player.src = URL.createObjectURL(new Blob([wavBytes([left, right], SEPARATOR.sampleRate)], { type: "audio/wav" }));
  $("stemLabel").textContent = `Isolated ${instrument}:`;
  return stem;
}

const usingVideo = () => $("instrument").value === "guitar" && $("useVideo").checked && !$("useVideo").disabled
  && !!state.file && kindOf(state.file.name) === "audio";

/** Follow the fretting hand through the file's video, once for each file. Never fails the run. */
async function followHand(file) {
  if (state.hand?.file === file) return;
  let track = null, note;
  try {
    status("Looking for hands in the video…", 0);
    const frames = await findHands(file, (p) => status(`Looking for hands in the video… ${Math.round(p * 100)}%`, p), (msg) => status(msg));
    if (!frames) note = "this file has no video";
    else {
      track = trackFromFrames(frames);
      if (!track) note = "the hands were not seen clearly enough in the video";
    }
  } catch (e) {
    console.warn("Hand tracking failed:", e);
    note = "the video could not be read for hand tracking";
  }
  state.hand = { file, track, note };
}

/** The model to use: the one picked, or on "auto" the instrument's own if downloaded. */
function chosenModel() {
  const pick = $("model").value, inst = $("instrument").value;
  if (pick !== "auto") return MODELS[pick];
  return have[inst] ? MODELS[inst] : MODELS["basic-pitch"];
}

function setThresholds(model) {
  for (const k of ["onset", "frame"]) {
    $(k).value = model.thresholds[k];
    $(`${k}Val`).textContent = model.thresholds[k];
  }
}

/** A MIDI file's notes take the place of a model's output; this takes the place of the model. */
const MIDI_FILE = {
  id: "midi-file", label: "the MIDI file's notes", fps: 50, cleanup: false,
  decode: (out, { instrument }) => {
    const [lo, hi] = instrument === "guitar" ? [LOWEST_PITCH, 88] : [21, 108];
    return out.notes.filter((n) => n.pitch >= lo && n.pitch <= hi);
  },
  onsetRows: (out) => out.onsets,
};

/** Show a score file as it was written. */
function renderScoreFile() {
  updateTabBox();
  const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(state.score.bytes, api.settings);
  showStaves(score);
  const bars = score.masterBars.length, tracks = score.tracks.length;
  $("info").textContent = `Opened as written: ${bars} bar${bars === 1 ? "" : "s"}${tracks > 1 ? `, the first of ${tracks} parts` : ""}. Instrument, tuning, capo and tempo settings apply only to recordings and MIDI files.`;
  api.renderScore(score, [0]);
  $("dlMidi").hidden = true;
  $("dlXml").hidden = $("copyXml").hidden = !state.score.xml;
  $("stemRow").hidden = true;
  $("results").hidden = false;
}

const MIDI_OPENED = "Laid out from a MIDI file, which is approximate: MIDI carries no bar lines, tuning, capo or string choices, so bars and tab can differ from the original. If you have the MusicXML of this piece, open that instead.";
const MIDI_SAVED = "MIDI saved. It keeps the notes only: no bar lines, tuning, capo or tab, so opening it here again gives an approximate layout. To get this transcription back as it is, save MusicXML too.";

/** Show or clear the caution under the buttons. */
function formatNote(text) {
  $("formatNote").textContent = text ?? "";
  $("formatNote").hidden = !text;
}

/** The hand's track with its times counted from the start of the chosen part, as the notes are. */
function handInClip() {
  const track = state.hand.track, start = state.clip?.start ?? 0;
  return track && start ? { ...track, samples: track.samples.map((p) => ({ ...p, t: p.t - start })) } : track;
}

function render() {
  formatNote(state.midi && !state.score ? MIDI_OPENED : null);
  if (state.score) { renderScoreFile(); return; }
  if (!state.out) return;
  $("dlMidi").hidden = $("dlXml").hidden = $("copyXml").hidden = false;
  const inst = $("instrument").value, model = state.model;
  updateTabBox();
  // A MIDI file played in by hand keeps its own tempo unless one is typed.
  const bpmIn = $("bpm").value.trim() || (state.midi && !state.beatInfo && state.midi.bpm ? String(state.midi.bpm) : "");
  const notes = model.decode(state.out, { onset: +$("onset").value, frame: +$("frame").value, instrument: inst });
  const res = notesToScore(notes, model.onsetRows(state.out), model.fps, {
    instrument: inst, bpm: bpmIn ? +bpmIn : null, title: state.name, frameToTime: model.frameToTime,
    cleanup: model.cleanup && $("cleanup").checked, beatInfo: state.beatInfo,
    tuning: $("tuning").value === "auto" ? null : $("tuning").value, capo: +$("capo").value,
    handTrack: usingVideo() && state.hand?.file === state.doneFile ? handInClip() : null,
    audio: $("legato").checked && !state.midi ? state.heard : null,
  });
  state.result = res;
  let setup = "";
  if (res.setup) {
    const name = tuningById(res.setup.tuning).label.replace(/ \(.*/, "");
    setup = ` · ${name} tuning${res.setup.guessed && res.setup.tuning !== "standard" ? " (guessed from the low notes)" : ""}${res.setup.capo ? `, capo ${res.setup.capo}` : ""}`;
    const lg = res.setup.legato, count = (n, word) => (n ? [`${n} ${word}${n > 1 ? "s" : ""}`] : []);
    const marks = lg ? [...count(lg.hammer, "hammer-on"), ...count(lg.pull, "pull-off"), ...count(lg.slide, "slide")] : [];
    if (marks.length) setup += ` · ${marks.join(", ")}`;
    if (usingVideo() && state.hand?.file === state.doneFile) {
      setup += res.setup.hand
        ? ` · hand followed in the video for ${Math.round(res.setup.hand.seen * 100)}% of the notes`
        : ` · video not used: ${state.hand.note ?? "the hand was seen at too few of the notes"}`;
    }
  }
  $("info").textContent = `${res.notes.length} notes · ${Math.round(res.bpm)} BPM (${state.midi && !$("bpm").value.trim() ? (res.beatSource === "onsets" ? "estimated from note onsets" : "from the file") : { set: "set", model: "beat tracker", onsets: "estimated from note onsets" }[res.beatSource]}) · ${res.beatsPerBar}/4 · key ${res.key.name}${setup}`;
  const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new TextEncoder().encode(res.xml), api.settings);
  showStaves(score);
  api.renderScore(score, [0]);
  $("results").hidden = false;
}

async function transcribe() {
  if (!state.file) return;
  // A file or model chosen while another run is going is picked up when it ends.
  if (state.busy) { state.again = true; return; }
  state.busy = true;
  const model = chosenModel(), file = state.file, key = runKey(), trim = trimKey(), instrument = $("instrument").value, isolated = isolating();
  try {
    status("Reading audio…");
    const whole = await decodeFile(file);
    const clip = clipRange($("trimStart").value, $("trimEnd").value, whole.duration);
    const original = clip.whole ? whole : slice(whole, clip.start, clip.end);
    const t0 = performance.now();
    const source = isolated ? await isolate(file, original, instrument, trim) : original;
    $("stemRow").hidden = !isolating();
    const audio = await resample(source, model.sampleRate);
    status(`Finding notes in ${audio.duration.toFixed(1)} s of audio…`, 0);
    const out = await model.run(audio,
      (p) => status(`Finding notes… ${Math.round(p * 100)}%`, p),
      (msg) => status(msg));
    // Beats depend only on the file, so they are found once for each file,
    // and from the whole mix, where drums and bass make them clearer.
    let beatInfo = state.doneFile === file && state.doneTrim === trim ? state.beatInfo : null;
    if (!beatInfo && have.beats) {
      status("Finding beats…", 0);
      try {
        beatInfo = await BEATS.run(await resample(original, BEATS.sampleRate), (p) => status(`Finding beats… ${Math.round(p * 100)}%`, p), (msg) => status(msg));
      } catch (e) {
        // A beat tracker that still has to be downloaded, and cannot be right
        // now, is not worth losing the notes over: estimate the tempo instead.
        if (have.beats !== "remote") throw e;
        console.warn("Beat tracker unavailable:", e);
      }
    }
    if (usingVideo()) await followHand(file);
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    if (state.model !== model) setThresholds(model);
    // The sound the notes were found in, kept to tell picked notes from hammered ones.
    state.heard = { samples: audio.getChannelData(0), sampleRate: audio.sampleRate };
    Object.assign(state, { model, out, beatInfo, doneFile: file, doneKey: key, doneTrim: trim, clip, score: null, midi: null });
    render();
    const part = clip.whole ? "" : ` for ${formatTime(clip.start)} to ${formatTime(clip.end)} of the recording`;
    status(`Done in ${secs} s${part} with ${model.label}${isolated ? `, after isolating the ${instrument}` : ""} (${out.backend}).`, 1);
  } catch (e) {
    console.error(e);
    status(`Failed: ${e.message || e}`);
  } finally {
    state.busy = false;
    if (state.again) {
      state.again = false;
      if (state.file !== state.doneFile || fileKey() !== state.doneKey) start();
    }
  }
}

/**
 * On a hosted copy of the page (not the local server or the desktop app,
 * which need neither), a service worker makes it installable and usable
 * offline, and adds the headers that let the models use several CPU cores.
 * Those headers only take effect on a page the worker served, so the first
 * visit reloads once.
 */
async function registerServiceWorker() {
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) && !new URLSearchParams(location.search).has("sw");
  if (!("serviceWorker" in navigator) || local || !window.isSecureContext) return;
  try {
    await navigator.serviceWorker.register("./sw.js");
    await navigator.serviceWorker.ready;
    if (!window.crossOriginIsolated && !sessionStorage.getItem("sw-reloaded")) {
      sessionStorage.setItem("sw-reloaded", "1");
      location.reload();
    }
  } catch (e) { console.warn("Service worker not registered:", e); }
}

// In the desktop app (desktop/main.mjs) downloads are menu items, not npm commands.
const DESKTOP = /\bElectron\//.test(navigator.userAgent);

/** Ask the local server whether it can download links, and show the link box if so. */
async function findLinkHelper() {
  try {
    const res = await fetch("./api/link");
    const info = res.ok && res.headers.get("content-type")?.includes("json") ? await res.json() : null;
    if (!info) return; // a plain static server: no helper
    $("linkRow").hidden = false;
    if (!info.available) {
      $("link").disabled = $("linkGo").disabled = true;
      $("link").placeholder = DESKTOP ? 'Choose "Install or update YouTube support" in the Transcribe menu' : 'Run "npm run ytdlp", then restart the server';
    }
  } catch { /* no helper */ }
}

/** Have the local server download a link's audio, then transcribe it like a dropped file. */
async function handleLink(link) {
  if (!link || state.busy) return;
  $("linkGo").disabled = true;
  status("Downloading the audio… (this can take a minute)");
  try {
    const res = await fetch(`./api/link?url=${encodeURIComponent(link)}`);
    if (!res.ok) throw new Error((await res.json().catch(() => ({}))).error || `The server answered ${res.status}.`);
    const title = decodeURIComponent(res.headers.get("x-title") || "audio");
    const blob = await res.blob();
    handleFile(new File([blob], title, { type: blob.type }), cleanYoutubeLink(link) ?? link);
  } catch (e) {
    status(`Failed: ${e.message || e}`);
  } finally {
    $("linkGo").disabled = false;
  }
}

function handleFile(file, link = null) {
  if (!file) return;
  // Tuning and capo stay as chosen, whether that was before the file or
  // after: they only decide the fingering. Start and stop times typed before
  // the first file are kept too, but those of one recording are not carried
  // over to the next.
  if (state.file) $("trimStart").value = $("trimEnd").value = "";
  state.file = file;
  state.link = link;
  // Drop a file extension, but not the end of a title such as "Op. 9 No. 2".
  state.name = file.name.replace(/\.[A-Za-z0-9]{2,5}$/, "");
  start();
}

/** Deal with the chosen file: transcribe a recording, or open a score or MIDI file. */
function start() {
  const kind = kindOf(state.file.name);
  $("trimStart").disabled = $("trimEnd").disabled = kind !== "audio"; // a score or MIDI file is opened whole
  if (kind === "audio") { transcribe(); return; }
  // A file chosen while a run is going is picked up when the run ends.
  if (state.busy) { state.again = true; return; }
  openNotesFile(state.file, kind);
}

async function openNotesFile(file, kind) {
  state.busy = true;
  try {
    status("Opening the file…");
    const bytes = new Uint8Array(await file.arrayBuffer());
    if (kind === "score") {
      const xml = isXmlText(file.name) ? new TextDecoder().decode(bytes) : null;
      try {
        alphaTab.importer.ScoreLoader.loadScoreFromBytes(bytes, api.settings);
      } catch (e) {
        throw new Error(`this does not look like a MusicXML or Guitar Pro file (${e.message || e})`);
      }
      Object.assign(state, { score: { bytes, xml, capo: xml ? capoIn(xml) : 0 }, midi: null, out: null, result: null, beatInfo: null, doneFile: file, doneKey: fileKey() });
    } else {
      const midi = readMidi(bytes);
      if (midi.instrument) { $("instrument").value = midi.instrument; }
      $("bpm").value = ""; // a tempo typed for the last file does not belong to this one
      Object.assign(state, { score: null, midi, model: MIDI_FILE, out: midi, beatInfo: midi.beatInfo, doneFile: file, doneKey: fileKey() });
    }
    render();
    status(kind === "score" ? "Opened the score." : "Opened the MIDI file and laid out its notes.", 1);
  } catch (e) {
    console.error(e);
    status(`Failed: ${e.message || e}`);
  } finally {
    state.busy = false;
    if (state.again) { state.again = false; if (state.file !== state.doneFile) start(); }
  }
}

// ---- Settings that are remembered between visits ---------------------------
// Kept in the browser's storage for this page, which the installed web app
// and the desktop app also have.
const SETTINGS_KEY = "transcribe-settings-v1";
let wantTab = true; // the "Show tab" choice for guitar; piano never shows tab

function savedSettings() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY)) || {}; } catch { return {}; }
}

function saveSettings() {
  try {
    localStorage.setItem(SETTINGS_KEY, JSON.stringify({
      instrument: $("instrument").value, model: $("model").value,
      isolate: $("isolate").checked, showTab: wantTab, cleanup: $("cleanup").checked,
      useVideo: $("useVideo").checked, legato: $("legato").checked,
    }));
  } catch { /* storage is off or full: settings just are not remembered */ }
}

/** Put the saved settings back. Called once the model list is known. */
function restoreSettings() {
  const saved = savedSettings();
  if ([...$("instrument").options].some((o) => o.value === saved.instrument)) $("instrument").value = saved.instrument;
  // A model that is no longer available falls back to Auto.
  const model = [...$("model").options].find((o) => o.value === saved.model);
  if (model && !model.disabled) $("model").value = saved.model;
  if (typeof saved.isolate === "boolean") $("isolate").checked = saved.isolate && !$("isolate").disabled;
  if (typeof saved.showTab === "boolean") wantTab = saved.showTab;
  if (typeof saved.cleanup === "boolean") $("cleanup").checked = saved.cleanup;
  if (typeof saved.useVideo === "boolean") $("useVideo").checked = saved.useVideo && !$("useVideo").disabled;
  if (typeof saved.legato === "boolean") $("legato").checked = saved.legato;
  updateTabBox();
}

/** "Show tab" applies to guitar only: for piano it is greyed out and off. */
function updateTabBox() {
  const piano = $("instrument").value !== "guitar";
  $("showTab").disabled = piano;
  $("showTab").checked = !piano && wantTab;
  $("showTabLabel").classList.toggle("off", piano);
  $("showTabLabel").title = piano ? "Tab is only for guitar. Piano is always shown as sheet music." : "Show guitar tab under the notes.";
  $("guitarRow").hidden = piano;
}

/** After a change of instrument, model or isolation: rerun only if the run would differ. */
function modelMaybeChanged() {
  if (state.file && fileKey() !== state.doneKey) transcribe();
  else if (!state.busy) render();
}

/** Which staves the score shows: standard notation, and tab for guitar if ticked. */
const STEEL_GUITAR = 25; // General MIDI program: acoustic guitar (steel)

function showStaves(score) {
  const track = score.tracks[0];
  // A transcription of a guitar plays back as one. A score file keeps its own
  // sound, unless it is tab that names none (program 0, a piano).
  const guitar = state.score ? track.playbackInfo.program === 0 && track.staves.some((st) => st.stringTuning?.tunings?.length > 0) : $("instrument").value === "guitar";
  if (guitar) track.playbackInfo.program = STEEL_GUITAR;
  for (const st of track.staves) {
    st.showStandardNotation = true;
    // A score file shows tab on the staves that have strings; a transcription, for guitar.
    st.showTablature = wantTab && (state.score ? st.stringTuning?.tunings?.length > 0 : $("instrument").value === "guitar");
    // The MusicXML carries the capo, but alphaTab does not read it from there.
    st.capo = state.score ? state.score.capo || st.capo : state.result?.setup?.capo ?? 0;
  }
}

/** Lay the current score out as paper pages and hand them to `use`. */
async function withPages(buttonId, use, forPrint = false) {
  if (!state.result && !state.score) return;
  const button = $(buttonId), label = button.textContent;
  button.disabled = true; button.textContent = "Preparing…";
  try {
    await use(await renderPages(alphaTab, state.score ? state.score.bytes : state.result.xml, { prepare: showStaves, fontDirectory: api.settings.core.fontDirectory, forPrint }));
  } catch (e) {
    console.error(e);
    status(`Failed: ${e.message || e}`);
  } finally {
    button.disabled = false; button.textContent = label;
  }
}

function download(name, data, type) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([data], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

function midiBytes() {
  const midi = new Midi();
  midi.header.setTempo(state.result.bpm);
  const track = midi.addTrack();
  track.instrument.number = $("instrument").value === "guitar" ? 25 : 0;
  for (const n of state.result.notes) track.addNote({ midi: n.pitch, time: n.start, duration: n.end - n.start, velocity: Math.min(1, n.velocity) });
  return midi.toArray();
}

async function listModels() {
  const sel = $("model");
  for (const m of Object.values(MODELS)) {
    have[m.id] = await m.available();
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = !have[m.id] ? `${m.label}: not downloaded`
      : have[m.id] === "remote" ? `${m.label}: ${modelMB(m.id)} MB download on first use` : m.label;
    opt.disabled = !have[m.id];
    sel.append(opt);
  }
  have.beats = await BEATS.available();
  have.separator = await SEPARATOR.available();
  $("isolate").disabled = !have.separator;
  have.hands = await modelState("hands");
  $("useVideo").disabled = !have.hands;
  $("useVideoLabel").classList.toggle("off", !have.hands);
  const missing = ["guitar", "piano"].filter((id) => !have[id]);
  const hints = [missing.length
    ? `The ${missing.join(" and ")} model${missing.length > 1 ? "s are" : " is"} not downloaded, so Basic Pitch is used instead.`
    : "Auto uses the guitar or piano model to match the instrument."];
  if (!have.beats) hints.push("The beat tracker is not downloaded, so tempo is estimated from note onsets, which is often wrong.");
  if (!have.separator) hints.push("The separation model is not downloaded, so full songs cannot be split.");
  if (missing.length || !have.beats || !have.separator) hints.push(DESKTOP ? 'Choose "Download models" in the Transcribe menu to get what is missing.' : 'Run "npm run models" in transcribe/ to get what is missing.');
  // A hosted copy of the page fetches each model itself, the first time it is used.
  const toFetch = ["guitar", "piano", "beats", "separator"].filter((id) => have[id] === "remote");
  if (toFetch.length) {
    const names = { guitar: "guitar", piano: "piano", beats: "beat tracker", separator: "instrument isolation" };
    hints.push(`Models are downloaded the first time they are used and kept on this device: ${toFetch.map((id) => `${names[id]} ${modelMB(id)} MB`).join(", ")}. Use Wi-Fi.`);
  }
  $("modelHint").textContent = hints.join(" ");
}

function init() {
  api = new alphaTab.AlphaTabApi($("score"), {
    core: { fontDirectory: "./alphatab/font/", file: null },
    display: { scale: 0.9 },
    player: { enablePlayer: true, soundFont: "./alphatab/soundfont/sonivox.sf3", scrollElement: $("scoreWrap") },
  });
  api.playerStateChanged.on((e) => { $("play").textContent = e.state === 1 ? "Pause" : "Play"; });
  // Where playback is: a bar to drag, and the time beside it. The line and
  // shading in the music itself are alphaTab's cursors, styled in style.css.
  const seek = $("seek");
  let dragging = false;
  const showTime = (ms, endMs) => { $("time").textContent = `${formatTime(ms / 1000)} / ${formatTime(endMs / 1000)}`; };
  api.playerPositionChanged.on((e) => {
    seek.max = Math.max(1, Math.round(e.endTime));
    seek.disabled = false;
    if (dragging) return;
    seek.value = Math.round(e.currentTime);
    showTime(e.currentTime, e.endTime);
  });
  seek.addEventListener("input", () => { dragging = true; showTime(+seek.value, +seek.max); });
  seek.addEventListener("change", () => { dragging = false; api.timePosition = +seek.value; });
  window.alphaTabApi = api; // these two are handy for debugging and tests
  window.transcribeState = state;

  registerServiceWorker();
  for (const t of TUNINGS) $("tuning").add(new Option(t.label, t.id));
  for (let c = 1; c <= MAX_CAPO; c++) $("capo").add(new Option(`Fret ${c}`, String(c)));
  const ready = listModels().then(restoreSettings);
  findLinkHelper();
  $("linkRow").addEventListener("submit", async (e) => { e.preventDefault(); await ready; handleLink($("link").value.trim()); });
  $("file").addEventListener("change", async (e) => { await ready; handleFile(e.target.files[0]); });
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", async (e) => { e.preventDefault(); drop.classList.remove("over"); await ready; handleFile(e.dataTransfer.files[0]); });
  $("showTab").addEventListener("change", () => { wantTab = $("showTab").checked; });
  $("instrument").addEventListener("change", updateTabBox);
  for (const id of ["instrument", "model", "isolate", "showTab", "cleanup", "useVideo", "legato"]) $(id).addEventListener("change", saveSettings);
  // Ticking the box for a file already transcribed only needs the hand followed, not the notes found again.
  $("useVideo").addEventListener("change", async () => {
    if (usingVideo() && state.doneFile && !state.busy) {
      state.busy = true;
      try { await followHand(state.doneFile); status("Done.", 1); } finally { state.busy = false; }
    }
    render();
  });
  for (const id of ["instrument", "model", "isolate", "trimStart", "trimEnd"]) $(id).addEventListener("change", modelMaybeChanged);
  for (const id of ["bpm", "onset", "frame", "showTab", "cleanup", "tuning", "capo", "legato"]) $(id).addEventListener("change", render);
  for (const id of ["onset", "frame"]) $(id).addEventListener("input", () => { $(`${id}Val`).textContent = $(id).value; });
  $("play").addEventListener("click", () => api.playPause());
  $("dlXml").addEventListener("click", () => download(`${state.name}.musicxml`, state.score?.xml ?? state.result.xml, "application/vnd.recordare.musicxml+xml"));
  $("dlPdf").addEventListener("click", () => withPages("dlPdf", async (pages) => download(`${state.name}.pdf`, await pagesToPdf(pages, state.name), "application/pdf")));
  $("print").addEventListener("click", () => withPages("print", (pages) => printPages(pages, $("printPages")), true));
  $("copyXml").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(state.score?.xml ?? state.result.xml); $("copyXml").textContent = "Copied"; }
    catch { $("copyXml").textContent = "Copy failed"; }
    setTimeout(() => { $("copyXml").textContent = "Copy MusicXML"; }, 1500);
  });
  $("dlMidi").addEventListener("click", () => {
    download(`${state.name}.mid`, midiBytes(), "audio/midi");
    formatNote(MIDI_SAVED);
  });
}

// ---- Bug reports -------------------------------------------------------------

/** The settings as shown on the page, by the names a person sees. */
function settingsNow() {
  const text = (id) => $(id).selectedOptions?.[0]?.textContent ?? $(id).value;
  const guitar = $("instrument").value === "guitar";
  return {
    Instrument: text("instrument"),
    "Note model": text("model"),
    Tempo: $("bpm").value.trim() ? `${$("bpm").value} BPM` : "auto",
    "Isolate the instrument": $("isolate").checked,
    ...(guitar ? { "Show tab": $("showTab").checked, Tuning: text("tuning"), Capo: text("capo"), "Use the video": $("useVideo").checked } : {}),
    "Onset threshold": $("onset").value,
    "Note threshold": $("frame").value,
    "Merge split notes": $("cleanup").checked,
    "Start at": $("trimStart").value.trim() || "beginning",
    "Stop at": $("trimEnd").value.trim() || "end",
    "Models available": Object.entries(have).map(([k, v]) => `${k} ${v === "remote" ? "(downloads on use)" : v ? "yes" : "no"}`).join(", "),
  };
}

async function systemNow() {
  const nav = navigator, standalone = matchMedia("(display-mode: standalone)").matches;
  const where = DESKTOP ? "desktop app" : standalone ? "installed web app" : ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname) ? "local server (npm run serve)" : `web page (${location.host})`;
  let device = null;
  try {
    const ua = await nav.userAgentData?.getHighEntropyValues(["platform", "platformVersion", "architecture", "model", "fullVersionList"]);
    if (ua) device = [ua.platform, ua.platformVersion, ua.architecture, ua.model, ...(ua.fullVersionList ?? []).filter((b) => !/Not.?A.?Brand/i.test(b.brand)).map((b) => `${b.brand} ${b.version}`)].filter(Boolean).join(", ");
  } catch { /* not offered */ }
  let storage = null;
  try { const est = await nav.storage?.estimate(); if (est) storage = `${formatBytes(est.usage)} used of ${formatBytes(est.quota)}`; } catch { /* not offered */ }
  return {
    "Running as": where,
    Browser: nav.userAgent,
    Device: device,
    "CPU cores": nav.hardwareConcurrency,
    Memory: nav.deviceMemory ? `${nav.deviceMemory} GB or more` : null,
    Screen: `${screen.width}×${screen.height} at ${devicePixelRatio}x, window ${innerWidth}×${innerHeight}`,
    Language: nav.language,
    "Several cores for models": window.crossOriginIsolated ? "yes" : "no (not cross-origin isolated)",
    WebGPU: "gpu" in nav ? "present" : "absent",
    Storage: storage,
  };
}

function buildNow() {
  const b = {};
  if (DESKTOP) b["App version"] = BUILD.version;
  if (BUILD.describe) b["Nearest release"] = BUILD.describe;
  if (BUILD.commit) b.Commit = BUILD.commit.slice(0, 12);
  if (BUILD.built) b.Built = BUILD.built;
  return b;
}

/** Everything a report says, except the files. */
async function reportData() {
  const f = state.file, kind = f ? kindOf(f.name) : null;
  const clip = state.clip && !state.clip.whole ? `${formatTime(state.clip.start)} to ${formatTime(state.clip.end)}` : null;
  return {
    description: $("reportText").value,
    source: f ? {
      name: f.name, size: f.size, type: f.type || null,
      kind: { audio: "recording or video", score: "score file", midi: "MIDI file" }[kind] ?? kind,
      duration: state.decoded?.file === f ? state.decoded.audio.duration : null,
      link: state.link, part: kind === "audio" ? clip : null,
    } : null,
    result: {
      status: $("status").textContent,
      info: $("results").hidden ? null : $("info").textContent,
      model: state.score ? "none (score opened as written)" : state.model?.label ?? null,
    },
    settings: settingsNow(),
    build: buildNow(),
    system: await systemNow(),
    log: recentLog(),
  };
}

const hasMusic = () => !!(state.result || state.score);
const musicXml = () => state.score?.xml ?? state.result?.xml ?? null;

/** The files ticked in the dialog. */
async function reportFiles(say) {
  const files = [], base = state.name || "transcription";
  if ($("repXml").checked && !$("repXml").disabled) {
    if (musicXml()) files.push({ name: `${base}.musicxml`, data: musicXml() });
    else if (state.score) files.push({ name: state.file.name, data: state.score.bytes }); // Guitar Pro: its own bytes
  }
  if ($("repPdf").checked && !$("repPdf").disabled) {
    say("Laying out the PDF…");
    try {
      const pages = await renderPages(alphaTab, state.score ? state.score.bytes : state.result.xml, { prepare: showStaves, fontDirectory: api.settings.core.fontDirectory });
      files.push({ name: `${base}.pdf`, data: await pagesToPdf(pages, state.name) });
    } catch (e) {
      console.error("PDF for the report failed:", e);
      files.push({ name: "pdf-failed.txt", data: `Making the PDF failed: ${e.message || e}` });
    }
  }
  if ($("repSource").checked && state.file && !(state.score && files.some((f) => f.name === state.file.name))) {
    say("Reading the file…");
    files.push({ name: state.file.name, data: new Uint8Array(await state.file.arrayBuffer()) });
  }
  return files;
}

/** Fill in the dialog for what is open now, and show it. */
async function openReport() {
  const f = state.file, kind = f ? kindOf(f.name) : null;
  $("repXml").disabled = $("repPdf").disabled = !hasMusic();
  $("repXmlLabel").textContent = state.score && !state.score.xml ? "The score file you opened" : "The MusicXML of the result";
  if (!hasMusic()) $("repXml").checked = $("repPdf").checked = false;
  else $("repXml").checked = $("repPdf").checked = true;
  $("repSource").disabled = !f;
  // A score or MIDI file is small and says exactly what was opened; a
  // recording can be large, and is someone's music, so it is left to choose.
  $("repSource").checked = !!f && kind !== "audio";
  $("repSourceLabel").textContent = f ? `The file you opened, ${f.name} (${formatBytes(f.size)})` : "The file you opened (none yet)";
  $("repSourceHint").textContent = f && kind === "audio"
    ? `Adding the recording helps most with wrong notes${f.size > GITHUB_ATTACH_LIMIT ? `, but at ${formatBytes(f.size)} it is over GitHub's 25 MB limit for an attachment, so set Start and Stop to a short part, or share it another way` : ""}.`
    : "";
  $("repEmail").hidden = !BUILD.reportEmail;
  $("reportStatus").textContent = "";
  $("reportDialog").showModal();
  updatePreview();
}

async function updatePreview() {
  $("reportPreview").textContent = reportText(await reportData(), { attached: null });
}

/** Save the zip, then open the issue or email; the window is opened first so it is not blocked. */
async function sendReport(how) {
  const say = (t) => { $("reportStatus").textContent = t; };
  const buttons = ["repGithub", "repEmail", "repSave"].map($);
  buttons.forEach((b) => { b.disabled = true; });
  try {
    const data = await reportData();
    const names = ["report.md", "report.json"];
    if ($("repXml").checked && !$("repXml").disabled) names.push(musicXml() ? `${state.name}.musicxml` : state.file.name);
    if ($("repPdf").checked && !$("repPdf").disabled) names.push(`${state.name}.pdf`);
    if ($("repSource").checked && state.file && !names.includes(state.file.name)) names.push(state.file.name);
    // Opened before the slow part, while the click still counts, so a popup blocker lets it through.
    if (how === "github") window.open(issueUrl(data, names), "_blank", "noopener");
    if (how === "email") {
      const mail = mailtoUrl(BUILD.reportEmail, data, names);
      // The desktop app hands mailto: to the mail program itself; a browser does from a link.
      if (DESKTOP) window.open(mail);
      else Object.assign(document.createElement("a"), { href: mail }).click();
    }
    const files = await reportFiles(say);
    say("Making the zip…");
    const zip = await reportZip(data, files);
    download(zipName(data), zip, "application/zip");
    const big = zip.length > GITHUB_ATTACH_LIMIT ? ` It is ${formatBytes(zip.length)}, over GitHub's 25 MB limit: untick the recording, or trim it with Start and Stop.` : "";
    say(how === "save" ? `Saved the zip (${formatBytes(zip.length)}).${big}`
      : how === "github" ? `Saved the zip (${formatBytes(zip.length)}). In the GitHub page that opened, drag the zip into the text box, then submit.${big}`
        : `Saved the zip (${formatBytes(zip.length)}). Attach it to the email that opened, then send it.`);
  } catch (e) {
    console.error(e);
    say(`Could not make the report: ${e.message || e}`);
  } finally {
    buttons.forEach((b) => { b.disabled = false; });
  }
}

function initReport() {
  $("report").addEventListener("click", openReport);
  $("reportText").addEventListener("input", () => { clearTimeout(initReport.t); initReport.t = setTimeout(updatePreview, 300); });
  $("repGithub").addEventListener("click", () => sendReport("github"));
  $("repEmail").addEventListener("click", () => sendReport("email"));
  $("repSave").addEventListener("click", () => sendReport("save"));
}

init();
initReport();
