// Page logic: decode the upload, run Basic Pitch, turn notes into notation,
// and show it with alphaTab.

import * as tf from "@tensorflow/tfjs";
import { BasicPitch, outputToNotesPoly, addPitchBendsToNoteEvents, noteFramesToTime } from "@spotify/basic-pitch";
import { Midi } from "@tonejs/midi";
import * as alphaTab from "./alphatab/alphaTab.mjs";
import { notesToScore } from "./pipeline.js";

const SR = 22050, HOP = 256;
const FPS = Math.floor(SR / HOP);
// Basic Pitch's own frame-to-time mapping (it trims an overlap per 2 s window).
const WINDOW_OFFSET = (HOP / SR) * (FPS * 2 - (SR * 2 - HOP) / HOP) + 0.0018;
const frameToTime = (f) => (f * HOP) / SR - WINDOW_OFFSET * Math.floor(f / (FPS * 2));

const $ = (id) => document.getElementById(id);
const state = { frames: null, onsets: null, contours: null, name: "", result: null, notes: null };
let modelPromise = null;
let api = null;

function status(msg, pct = null) {
  $("status").textContent = msg;
  $("bar").style.width = pct === null ? "0" : `${Math.round(pct * 100)}%`;
}

async function decode(file) {
  const buf = await file.arrayBuffer();
  const ctx = new AudioContext();
  let audio;
  try {
    audio = await ctx.decodeAudioData(buf);
  } finally {
    ctx.close();
  }
  // Mix to mono and resample to the 22.05 kHz the model expects.
  const len = Math.ceil(audio.duration * SR);
  const off = new OfflineAudioContext(1, len, SR);
  const src = off.createBufferSource();
  src.buffer = audio;
  src.connect(off.destination);
  src.start();
  return off.startRendering();
}

async function runModel(audio) {
  if (!modelPromise) {
    await tf.ready();
    modelPromise = tf.loadGraphModel("./model/model.json");
  }
  const bp = new BasicPitch(modelPromise);
  const frames = [], onsets = [], contours = [];
  await bp.evaluateModel(audio, (f, o, c) => { frames.push(...f); onsets.push(...o); contours.push(...c); },
    (p) => status(`Finding notes… ${Math.round(p * 100)}%`, p));
  return { frames, onsets, contours };
}

function extractNotes() {
  const inst = $("instrument").value;
  const onsetT = +$("onset").value, frameT = +$("frame").value;
  const [minHz, maxHz] = inst === "guitar" ? [75, 1400] : [26, 4300];
  const raw = outputToNotesPoly(state.frames, state.onsets, onsetT, frameT, 11, true, maxHz, minHz);
  const notes = noteFramesToTime(addPitchBendsToNoteEvents(state.contours, raw));
  // How strongly the model's onset output fired for this note, used to tell a
  // re-picked note from one the decoder split in two.
  const onsetAt = (frame, pitch) => {
    let m = 0;
    for (let f = Math.max(0, frame - 2); f <= Math.min(state.onsets.length - 1, frame + 2); f++) m = Math.max(m, state.onsets[f][pitch - 21]);
    return m;
  };
  const out = notes.map((n, i) => ({
    start: n.startTimeSeconds, end: n.startTimeSeconds + n.durationSeconds, pitch: n.pitchMidi, velocity: n.amplitude,
    onset: onsetAt(raw[i].startFrame, raw[i].pitchMidi),
  })).sort((a, b) => a.start - b.start);
  return out;
}

function render() {
  if (!state.frames) return;
  const inst = $("instrument").value;
  $("showTabLabel").hidden = inst !== "guitar";
  const bpmIn = $("bpm").value.trim();
  state.notes = extractNotes();
  const res = notesToScore(state.notes, state.onsets, FPS, {
    instrument: inst, bpm: bpmIn ? +bpmIn : null, title: state.name, frameToTime, cleanup: $("cleanup").checked,
  });
  state.result = res;
  $("info").textContent = `${res.notes.length} notes · ${Math.round(res.bpm)} BPM${bpmIn ? " (set)" : " (detected)"} · key ${res.key.name}`;
  const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(new TextEncoder().encode(res.xml), api.settings);
  for (const st of score.tracks[0].staves) {
    st.showStandardNotation = true;
    st.showTablature = inst === "guitar" && $("showTab").checked;
  }
  api.renderScore(score, [0]);
  $("results").hidden = false;
}

async function handleFile(file) {
  if (!file) return;
  state.name = file.name.replace(/\.[^.]+$/, "");
  try {
    status("Reading audio…");
    const audio = await decode(file);
    status(`Finding notes in ${audio.duration.toFixed(1)} s of audio…`, 0);
    const t0 = performance.now();
    Object.assign(state, await runModel(audio));
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    render();
    status(`Done in ${secs} s (${tf.getBackend()} backend).`, 1);
  } catch (e) {
    console.error(e);
    status(`Could not read this file: ${e.message || e}. Videos need a format your browser plays (MP4 or WebM).`);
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

function init() {
  api = new alphaTab.AlphaTabApi($("score"), {
    core: { fontDirectory: "./alphatab/font/", file: null },
    display: { scale: 0.9 },
    player: { enablePlayer: true, soundFont: "./alphatab/soundfont/sonivox.sf3", scrollElement: $("scoreWrap") },
  });
  api.playerStateChanged.on((e) => { $("play").textContent = e.state === 1 ? "Pause" : "Play"; });
  window.alphaTabApi = api; // handy for debugging

  $("file").addEventListener("change", (e) => handleFile(e.target.files[0]));
  const drop = $("drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => { e.preventDefault(); drop.classList.remove("over"); handleFile(e.dataTransfer.files[0]); });
  for (const id of ["instrument", "bpm", "onset", "frame", "showTab", "cleanup"]) $(id).addEventListener("change", render);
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
