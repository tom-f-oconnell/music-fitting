# Transcribe guitar or piano in the browser (proof of concept)

A static page that turns a recording of solo guitar or piano, or a video of
one, into guitar tab or sheet music. Everything runs client side: nothing is
uploaded.

```sh
cd transcribe
npm install
npm run serve      # http://localhost:8123, rebuilds on change
npm test           # unit tests for the rhythm, fingering and MusicXML code
npm run build      # writes dist/; the FastAPI app then serves it at /transcribe/
```

## Pipeline

1. **Audio.** The browser's own `decodeAudioData` reads the file, which also
   works for the audio track of an MP4 or WebM video. It is mixed to mono and
   resampled to 22.05 kHz with an `OfflineAudioContext`.
2. **Notes.** [Spotify Basic Pitch](https://github.com/spotify/basic-pitch-ts)
   (Apache-2.0) on TensorFlow.js finds notes and onset activations. The note
   and onset thresholds can be changed without rerunning the model.
3. **Cleanup** (`src/cleanup.js`). Joins notes the decoder split in two and
   drops quiet notes sitting an octave or harmonic above a louder one.
4. **Beats** (`src/rhythm.js`). An Ellis (2007) dynamic-programming beat
   tracker runs on the model's onset activations. The tempo can be set by hand.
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

- Basic Pitch is a general model. On synthetic test clips it found all 32
  notes of a plucked guitar riff (two extra notes), but on piano it added
  overtones. A dedicated piano model (Kong et al., CC BY 4.0) or guitar model
  (Riley et al., MIT) via onnxruntime-web is the obvious upgrade.
- One voice per staff: a bass note held under a moving melody is cut short.
- 4/4 only, no swing or triplets, no tempo changes beyond what the beat tracker
  follows.
- Piano hands are split at a fixed pitch.
- The cleanup thresholds were tuned on synthetic clips, not real recordings.
