# Transcribe guitar or piano in the browser (proof of concept)

A static page that turns a recording of solo guitar or piano, or a video of
one, into guitar tab or sheet music. Everything runs client side: nothing is
uploaded.

## Setup

Needs Node 18 or newer.

```sh
cd transcribe
npm install
npm run models     # downloads the guitar and piano models, about 200 MB
npm run serve      # http://localhost:8123, rebuilds on change
```

`npm run models` is optional: without it the page uses the small built-in
general model (Basic Pitch), which is much less accurate (see below). It
fetches pinned files from Hugging Face into `models/` and checks each one's
SHA-256. `npm run models guitar` or `piano` fetches one, and
`npm run models -- --check` verifies what is there. The list is in
`scripts/models.json`.

Other commands:

```sh
npm test           # unit tests for the decoding, rhythm, fingering and MusicXML code
npm run build      # writes dist/; the FastAPI app then serves it at /transcribe/
npm run eval -- guitar guitar,basic-pitch clip.wav    # score against known notes, see scripts/eval.mjs
```

## Models

| Model | For | Size | Weights licence |
|---|---|---|---|
| Guitar CRNN, [Riley et al. 2024](https://arxiv.org/abs/2402.15258) (GAPS checkpoint) | guitar | 99 MB | MIT |
| High-resolution piano transcription, [Kong et al. 2021](https://github.com/bytedance/piano_transcription) | piano | 99 MB | CC BY 4.0 |
| [Basic Pitch](https://github.com/spotify/basic-pitch-ts), Spotify | anything | 0.9 MB, bundled | Apache-2.0 |

The first two are ONNX conversions published at
[baroned/musicnote-ondevice-models](https://huggingface.co/baroned/musicnote-ondevice-models)
by a third party, not by the models' authors. The piano conversion leaves out
the pedal part of the model. They run with
[ONNX Runtime Web](https://onnxruntime.ai) (MIT) on WebAssembly. The models
were trained on research datasets (MAESTRO, GAPS, GuitarSet), some of which
are non-commercial; whether that binds the weights is unsettled, so check
before any commercial use.

With "Note model" on Auto, the page uses the model that matches the
instrument if it has been downloaded, and Basic Pitch otherwise.

### Measured accuracy

Note onset F-measure (right pitch, onset within 50 ms) through the page in
headless Chromium, on real recordings:

| Recordings | Dedicated model | Basic Pitch |
|---|---|---|
| 6 GuitarSet clips (player 04, microphone; 3 comping, 3 solo) | 91.6% | 76.9% |
| First 60 s of 2 MAESTRO test-split pieces | 96.5% | 57.4% |

This is a small sample. GuitarSet is not in the guitar model's training data;
the MAESTRO pieces are from the split the piano model was not trained on.

Speed, on 4 CPU cores: about 0.7 s per second of audio for either dedicated
model, and about twice that on one thread. Threads need a cross-origin
isolated page, which `npm run serve` and the FastAPI mount provide by sending
COOP and COEP headers; a plain static server gives one thread.

## Pipeline

1. **Audio.** The browser's own `decodeAudioData` reads the file, which also
   works for the audio track of an MP4 or WebM video. It is mixed to mono and
   resampled with an `OfflineAudioContext` to the rate the model wants.
2. **Notes** (`src/models.js`). The guitar and piano models take 10 s windows
   of 16 kHz audio; `src/crnn.js` overlaps the windows and decodes notes from
   their onset, offset, frame and velocity outputs, as
   `piano_transcription_inference` does. Basic Pitch runs on TensorFlow.js.
   The thresholds can be changed without rerunning the model.
3. **Cleanup** (`src/cleanup.js`, Basic Pitch only). Joins notes the decoder
   split in two and drops quiet notes sitting a harmonic above a louder one.
4. **Beats** (`src/rhythm.js`). An Ellis (2007) dynamic-programming beat
   tracker runs on the model's onset output. The tempo can be set by hand.
   4/4 is assumed; the downbeat is the beat with the most bass onsets.
5. **Quantizing.** Note starts and ends snap to a 16th-note grid laid over the
   tracked beats. Notes that start together become a chord, held until the next
   chord: one voice per staff.
6. **Guitar fingering** (`src/guitar.js`). A Viterbi search over every
   playable string/fret assignment, scoring hand stretch, high positions and
   movement between chords. Standard tuning.
7. **Key** (`src/key.js`). Krumhansl-Kessler key profiles, used for the key
   signature and to choose sharps or flats.
8. **Notation** (`src/musicxml.js`). MusicXML with string and fret on each
   guitar note, or a two-staff piano part split at middle C.
   [alphaTab](https://alphatab.net) (MPL-2.0) renders it as notation and tab and
   plays it back. MusicXML and MIDI can be downloaded.

## Known limits

- The notes are now much better than the notation. The tempo was wrong on 4
  of 12 GuitarSet runs (double time, or 4/3 of the true tempo on swing), and
  a wrong tempo makes the rhythm unreadable. Set the tempo by hand when that
  happens. Beat This! (MIT, also available as ONNX) is the obvious upgrade.
- One voice per staff: a bass note held under a moving melody is cut short.
- 4/4 only, no swing or triplets, no tempo changes beyond what the beat tracker
  follows.
- Piano hands are split at a fixed pitch, and the sustain pedal is not read.
- String and fret choices are not checked against real tabs.
- WebGPU is not tried; the dedicated models run on WebAssembly only.
- Tested in headless Chromium only.
