// The note models the page can run. Each returns raw activations once, and
// decodes them into notes again whenever a threshold changes.

import * as tf from "@tensorflow/tfjs";
import { BasicPitch, outputToNotesPoly, addPitchBendsToNoteEvents, noteFramesToTime } from "@spotify/basic-pitch";
import * as crnn from "./crnn.js";
import * as beatthis from "./beatthis.js";
import * as separate from "./separate.js";

// Basic Pitch's own frame-to-time mapping (it trims an overlap per 2 s window).
const BP_SR = 22050, BP_HOP = 256, BP_FPS = Math.floor(BP_SR / BP_HOP);
const BP_WINDOW_OFFSET = (BP_HOP / BP_SR) * (BP_FPS * 2 - (BP_SR * 2 - BP_HOP) / BP_HOP) + 0.0018;
const bpFrameToTime = (f) => (f * BP_HOP) / BP_SR - BP_WINDOW_OFFSET * Math.floor(f / (BP_FPS * 2));

let bpModel = null;

const basicPitch = {
  id: "basic-pitch",
  label: "Basic Pitch (general, built in)",
  sampleRate: BP_SR,
  fps: BP_FPS,
  frameToTime: bpFrameToTime,
  thresholds: { onset: 0.5, frame: 0.3 },
  cleanup: true, // it splits ringing notes and reports overtones
  async available() { return true; },
  async run(audio, onProgress) {
    if (!bpModel) {
      await tf.ready();
      bpModel = tf.loadGraphModel("./model/model.json");
    }
    const frames = [], onsets = [], contours = [];
    await new BasicPitch(bpModel).evaluateModel(audio,
      (f, o, c) => { frames.push(...f); onsets.push(...o); contours.push(...c); }, onProgress);
    return { frames, onsets, contours, backend: `TensorFlow.js ${tf.getBackend()}` };
  },
  decode(out, { onset, frame, instrument }) {
    const [minHz, maxHz] = instrument === "guitar" ? [75, 1400] : [26, 4300];
    const raw = outputToNotesPoly(out.frames, out.onsets, onset, frame, 11, true, maxHz, minHz);
    const notes = noteFramesToTime(addPitchBendsToNoteEvents(out.contours, raw));
    // How strongly the onset output fired for each note, used to tell a
    // re-picked note from one the decoder split in two.
    const onsetAt = (f, pitch) => {
      let m = 0;
      for (let i = Math.max(0, f - 2); i <= Math.min(out.onsets.length - 1, f + 2); i++) m = Math.max(m, out.onsets[i][pitch - 21]);
      return m;
    };
    return notes.map((n, i) => ({
      start: n.startTimeSeconds, end: n.startTimeSeconds + n.durationSeconds, pitch: n.pitchMidi, velocity: n.amplitude,
      onset: onsetAt(raw[i].startFrame, raw[i].pitchMidi),
    })).sort((a, b) => a.start - b.start);
  },
  onsetRows: (out) => out.onsets,
};

let ort = null;
const sessions = new Map();

async function loadOrt() {
  if (ort) return ort;
  ort = await import("./ort/ort.wasm.min.mjs");
  ort.env.wasm.wasmPaths = new URL("./ort/", document.baseURI).href;
  // Threads need a cross-origin isolated page (COOP and COEP headers), which
  // `npm run serve` and the FastAPI app send. Without them this is one thread.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, navigator.hardwareConcurrency || 4) : 1;
  ort.env.wasm.proxy = true; // run in a worker so the page stays responsive
  return ort;
}

function crnnModel({ id, label, file }) {
  // Absolute, because ONNX Runtime fetches it from a worker in another folder.
  const url = new URL(`./models/${file}`, document.baseURI).href;
  return {
    id, label,
    sampleRate: crnn.SAMPLE_RATE,
    fps: crnn.FPS,
    frameToTime: (f) => f / crnn.FPS,
    thresholds: { onset: 0.3, frame: 0.1 },
    cleanup: false,
    async available() {
      try { return (await fetch(url, { method: "HEAD" })).ok; } catch { return false; }
    },
    async run(audio, onProgress, onStatus = () => {}) {
      const o = await loadOrt();
      if (!sessions.has(id)) {
        onStatus("Loading the model (about 100 MB the first time)…");
        sessions.set(id, await o.InferenceSession.create(url, {
          executionProviders: ["wasm"],
          externalData: [{ path: `${file}.data`, data: `${url}.data` }],
        }));
      }
      const session = sessions.get(id);
      const out = await crnn.runWindows(audio.getChannelData(0), async (win) => {
        // Copy: the proxy worker takes ownership of the buffer it is sent.
        const res = await session.run({ waveform: new o.Tensor("float32", win.slice(), [1, win.length]) });
        return Object.fromEntries(crnn.OUTPUTS.map((k) => [k, res[k].data]));
      }, onProgress);
      return { ...out, backend: `ONNX Runtime wasm, ${o.env.wasm.numThreads} thread${o.env.wasm.numThreads > 1 ? "s" : ""}` };
    },
    decode(out, { onset, frame, instrument }) {
      const [lo, hi] = instrument === "guitar" ? [40, 88] : [21, 108];
      return crnn.decodeNotes(out, { onsetThreshold: onset, frameThreshold: frame })
        .filter((n) => n.pitch >= lo && n.pitch <= hi);
    },
    onsetRows: crnn.onsetRows,
  };
}

export const MODELS = {
  "basic-pitch": basicPitch,
  guitar: crnnModel({ id: "guitar", label: "Guitar model (Riley et al.)", file: "guitar_crnn.onnx" }),
  piano: crnnModel({ id: "piano", label: "Piano model (Kong et al.)", file: "piano_kong.onnx" }),
};

const beatsUrl = new URL("./models/beat_this.onnx", document.baseURI).href;

/** The beat tracker. It runs beside whichever note model is in use. */
export const BEATS = {
  label: "Beat This!",
  sampleRate: beatthis.SAMPLE_RATE,
  async available() {
    try { return (await fetch(beatsUrl, { method: "HEAD" })).ok; } catch { return false; }
  },
  /** audio: an AudioBuffer at 22.05 kHz. Returns {beats, downbeats} in seconds. */
  async run(audio, onProgress, onStatus = () => {}) {
    const o = await loadOrt();
    if (!sessions.has("beats")) {
      onStatus("Loading the beat tracker (about 80 MB the first time)…");
      sessions.set("beats", await o.InferenceSession.create(beatsUrl, { executionProviders: ["wasm"] }));
    }
    const session = sessions.get("beats");
    const spect = beatthis.logMel(audio.getChannelData(0));
    const out = await beatthis.runChunks(spect, async (chunk, frames) => {
      const res = await session.run({ spect: new o.Tensor("float32", chunk, [1, frames, beatthis.N_MELS]) });
      return { beat: res.beat.data, downbeat: res.downbeat.data };
    }, onProgress);
    return beatthis.decodeBeats(out);
  },
};

const separatorUrl = new URL("./models/htdemucs_6s.onnx", document.baseURI).href;

/** HT Demucs, 6 stems: pulls the guitar or the piano out of a full mix. */
export const SEPARATOR = {
  label: "HT Demucs 6-stem",
  sampleRate: separate.SAMPLE_RATE,
  async available() {
    try { return (await fetch(separatorUrl, { method: "HEAD" })).ok; } catch { return false; }
  },
  /** audio: a stereo AudioBuffer at 44.1 kHz. stems: a name or names to sum. Returns [left, right]. */
  async run(audio, stem, onProgress, onStatus = () => {}) {
    const o = await loadOrt();
    if (!sessions.has("separator")) {
      onStatus("Loading the separation model (about 285 MB the first time)…");
      sessions.set("separator", await o.InferenceSession.create(separatorUrl, { executionProviders: ["wasm"] }));
    }
    const session = sessions.get("separator");
    return separate.separateStem(audio.getChannelData(0), audio.getChannelData(1), stem, async (input) => {
      const res = await session.run({ mix: new o.Tensor("float32", input, [1, 2, separate.SEGMENT]) });
      return res.stems.data;
    }, onProgress);
  },
};
