// Page logic: decode the upload, run a note model, turn notes into notation,
// and show it with alphaTab.

import { Midi } from "@tonejs/midi";
import * as alphaTab from "./alphatab/alphaTab.mjs";
import { notesToScore } from "./pipeline.js";
import { MODELS, BEATS } from "./models.js";

const $ = (id) => document.getElementById(id);
// `out` is the model's raw output for `file`, kept so thresholds, tempo and
// instrument can change without running the model again.
const state = { file: null, doneFile: null, name: "", model: null, out: null, beatInfo: null, result: null, busy: false, again: false };
const have = {}; // model id -> downloaded?
let api = null;

function status(msg, pct = null) {
  $("status").textContent = msg;
  $("bar").style.width = pct === null ? "0" : `${Math.round(pct * 100)}%`;
}

/** Decode an audio or video file to mono at the sample rate the model wants. */
async function decode(file, sampleRate) {
  const buf = await file.arrayBuffer();
  const ctx = new AudioContext();
  let audio;
  try {
    audio = await ctx.decodeAudioData(buf);
  } finally {
    ctx.close();
  }
  const off = new OfflineAudioContext(1, Math.ceil(audio.duration * sampleRate), sampleRate);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  return off.startRendering();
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

function render() {
  if (!state.out) return;
  const inst = $("instrument").value, model = state.model;
  $("showTabLabel").hidden = inst !== "guitar";
  const bpmIn = $("bpm").value.trim();
  const notes = model.decode(state.out, { onset: +$("onset").value, frame: +$("frame").value, instrument: inst });
  const res = notesToScore(notes, model.onsetRows(state.out), model.fps, {
    instrument: inst, bpm: bpmIn ? +bpmIn : null, title: state.name, frameToTime: model.frameToTime,
    cleanup: model.cleanup && $("cleanup").checked, beatInfo: state.beatInfo,
  });
  state.result = res;
  $("info").textContent = `${res.notes.length} notes · ${Math.round(res.bpm)} BPM (${{ set: "set", model: "beat tracker", onsets: "estimated from note onsets" }[res.beatSource]}) · ${res.beatsPerBar}/4 · key ${res.key.name}`;
  const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new TextEncoder().encode(res.xml), api.settings);
  for (const st of score.tracks[0].staves) {
    st.showStandardNotation = true;
    st.showTablature = inst === "guitar" && $("showTab").checked;
  }
  api.renderScore(score, [0]);
  $("results").hidden = false;
}

async function transcribe() {
  if (!state.file) return;
  // A file or model chosen while another run is going is picked up when it ends.
  if (state.busy) { state.again = true; return; }
  state.busy = true;
  const model = chosenModel(), file = state.file;
  try {
    status("Reading audio…");
    let audio;
    try {
      audio = await decode(file, model.sampleRate);
    } catch (e) {
      throw new Error(`Could not read this file (${e.message || e}). Videos need a format your browser plays, such as MP4 or WebM.`);
    }
    status(`Finding notes in ${audio.duration.toFixed(1)} s of audio…`, 0);
    const t0 = performance.now();
    const out = await model.run(audio,
      (p) => status(`Finding notes… ${Math.round(p * 100)}%`, p),
      (msg) => status(msg));
    // Beats depend only on the file, so they are found once for each file.
    let beatInfo = state.doneFile === file ? state.beatInfo : null;
    if (!beatInfo && have.beats) {
      status("Finding beats…", 0);
      const audio22 = audio.sampleRate === BEATS.sampleRate ? audio : await decode(file, BEATS.sampleRate);
      beatInfo = await BEATS.run(audio22, (p) => status(`Finding beats… ${Math.round(p * 100)}%`, p), (msg) => status(msg));
    }
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    if (state.model !== model) setThresholds(model);
    Object.assign(state, { model, out, beatInfo, doneFile: file });
    render();
    status(`Done in ${secs} s with ${model.label} (${out.backend}).`, 1);
  } catch (e) {
    console.error(e);
    status(`Failed: ${e.message || e}`);
  } finally {
    state.busy = false;
    if (state.again) {
      state.again = false;
      if (state.file !== state.doneFile || chosenModel() !== state.model) transcribe();
    }
  }
}

function handleFile(file) {
  if (!file) return;
  state.file = file;
  state.name = file.name.replace(/\.[^.]+$/, "");
  transcribe();
}

/** After a change of instrument or model: rerun only if the model to use changed. */
function modelMaybeChanged() {
  if (state.file && chosenModel() !== state.model) transcribe();
  else if (!state.busy) render();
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
    opt.textContent = have[m.id] ? m.label : `${m.label}: not downloaded`;
    opt.disabled = !have[m.id];
    sel.append(opt);
  }
  have.beats = await BEATS.available();
  const missing = ["guitar", "piano"].filter((id) => !have[id]);
  const hints = [missing.length
    ? `The ${missing.join(" and ")} model${missing.length > 1 ? "s are" : " is"} not downloaded, so Basic Pitch is used instead.`
    : "Auto uses the guitar or piano model to match the instrument."];
  if (!have.beats) hints.push("The beat tracker is not downloaded, so tempo is estimated from note onsets, which is often wrong.");
  if (missing.length || !have.beats) hints.push('Run "npm run models" in transcribe/ to get what is missing.');
  $("modelHint").textContent = hints.join(" ");
}

function init() {
  api = new alphaTab.AlphaTabApi($("score"), {
    core: { fontDirectory: "./alphatab/font/", file: null },
    display: { scale: 0.9 },
    player: { enablePlayer: true, soundFont: "./alphatab/soundfont/sonivox.sf3", scrollElement: $("scoreWrap") },
  });
  api.playerStateChanged.on((e) => { $("play").textContent = e.state === 1 ? "Pause" : "Play"; });
  window.alphaTabApi = api; // these two are handy for debugging and tests
  window.transcribeState = state;

  const ready = listModels();
  $("file").addEventListener("change", async (e) => { await ready; handleFile(e.target.files[0]); });
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", async (e) => { e.preventDefault(); drop.classList.remove("over"); await ready; handleFile(e.dataTransfer.files[0]); });
  for (const id of ["instrument", "model"]) $(id).addEventListener("change", modelMaybeChanged);
  for (const id of ["bpm", "onset", "frame", "showTab", "cleanup"]) $(id).addEventListener("change", render);
  for (const id of ["onset", "frame"]) $(id).addEventListener("input", () => { $(`${id}Val`).textContent = $(id).value; });
  $("play").addEventListener("click", () => api.playPause());
  $("dlXml").addEventListener("click", () => download(`${state.name}.musicxml`, state.result.xml, "application/vnd.recordare.musicxml+xml"));
  $("copyXml").addEventListener("click", async () => {
    try { await navigator.clipboard.writeText(state.result.xml); $("copyXml").textContent = "Copied"; }
    catch { $("copyXml").textContent = "Copy failed"; }
    setTimeout(() => { $("copyXml").textContent = "Copy MusicXML"; }, 1500);
  });
  $("dlMidi").addEventListener("click", () => download(`${state.name}.mid`, midiBytes(), "audio/midi"));
}

init();
