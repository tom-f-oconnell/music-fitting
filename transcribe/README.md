# Transcribe guitar or piano in the browser (proof of concept)

A static page that turns a recording of guitar or piano, or a video of one,
into guitar tab or sheet music. It can first isolate the instrument from a
full song with other instruments or singing. Everything runs client side: nothing is
uploaded.

## Install and run

The page is self-contained: it does not need Python or the rest of this
repository. It needs [Node.js](https://nodejs.org) 22 or newer (which includes
`npm`), about 2 GB of disk, and a current Chrome or Edge. Firefox and Safari
are untested.

### 1. Install Node.js

- **Windows:** run the LTS installer from <https://nodejs.org>, or in
  PowerShell: `winget install OpenJS.NodeJS.LTS`. Then open a new PowerShell
  window so `node` and `npm` are on the path.
- **macOS:** run the LTS installer from <https://nodejs.org>, or with
  [Homebrew](https://brew.sh): `brew install node`.
- **Linux:** use [nvm](https://github.com/nvm-sh/nvm) (`nvm install --lts`),
  or your distribution's own package (`sudo apt install nodejs npm`,
  `sudo dnf install nodejs`) if that gives version 22 or newer.

Check with `node --version`; it should print v22 or higher.

### 2. Get the code

With [git](https://git-scm.com/downloads):

```sh
git clone https://github.com/tom-f-oconnell/music-fitting.git
cd music-fitting/transcribe
```

Without git: on the repository's GitHub page choose **Code > Download ZIP**,
unzip it, and open a terminal (PowerShell on Windows) in its `transcribe`
folder.

### 3. Install, download the models, and start

The same three commands work on Windows, macOS and Linux:

```sh
npm install        # the JavaScript libraries, about 470 MB
npm run models     # the models, about 570 MB; safe to rerun if interrupted
npm run serve      # starts the page and keeps running
```

Then open <http://localhost:8123> and drop in an audio or video file (or see
"YouTube links" below). Stop the
server with Ctrl+C. Next time, only `npm run serve` is needed.

`npm run models` fetches pinned files from Hugging Face into `models/` and
checks each one's SHA-256. It is optional, and you can fetch only some:

| Command | Gets | Size | Without it |
|---|---|---|---|
| `npm run models guitar` | guitar note model | 99 MB | the small built-in general model is used, with far more wrong notes |
| `npm run models piano` | piano note model | 99 MB | the same |
| `npm run models beats` | beat tracker | 83 MB | tempo and bar lines are estimated from note onsets and are often wrong |
| `npm run models separator` | instrument isolation | 285 MB | "Full song: isolate the instrument first" is unavailable |

`npm run models -- --check` verifies what is there without downloading. The
list is in `scripts/models.json`.

If port 8123 is taken, or `npm run serve` fails, see Troubleshooting at the
end.

### YouTube links (optional)

A page in a browser cannot fetch YouTube's audio by itself, so `npm run serve`
includes a small helper that downloads it with
[yt-dlp](https://github.com/yt-dlp/yt-dlp) and hands it to the page. Get
yt-dlp once with:

```sh
npm run ytdlp      # yt-dlp's standalone program, about 35 MB, into bin/
```

Then restart `npm run serve`. A "or a YouTube link" box appears above the
settings: paste a link, press "Fetch audio", and it is transcribed like a
dropped file.

- Nothing else needs installing. The download is yt-dlp's own release for
  Windows, macOS or Linux, checked against the release's SHA-256 list, and it
  does not need Python. If you already have yt-dlp on your PATH (`winget
  install yt-dlp`, `brew install yt-dlp`, `pip install yt-dlp`), that is used
  and you can skip this step. `YT_DLP=/path/to/yt-dlp` names another copy.
- Run `npm run ytdlp` again when links start failing. YouTube changes often
  and an old yt-dlp stops working.
- The helper only exists under `npm run serve`. A static copy of `dist/`, or
  the FastAPI mount, has no link box. It listens on your own machine only,
  answers only the page itself, accepts only YouTube addresses, skips videos
  longer than 20 minutes, and deletes the audio once the page has it.
- Any form of a video's link works (`watch?v=`, `youtu.be/`, Shorts, live,
  embed). Only the video's id is used: a playlist, start time or sharing
  code in the link is dropped, so the whole video is fetched. A link to a
  playlist or channel by itself is refused.
- Use it for recordings you are allowed to download, such as your own
  uploads. Downloading other videos can be against YouTube's terms.

### Part of a recording, and playback

- **Start at / Stop at** transcribe only part of a recording. Type seconds, or
  minutes:seconds such as `1:30`; leave either empty for the beginning or the
  end. The sheet music then starts at the start time.
- **Play** shows where it is in the music: a line at the note being played,
  with its bar shaded, and the page scrolls along. The bar beside Play shows
  the time and can be dragged to another place; clicking a note in the music
  moves there too.
- A guitar transcription plays back with a steel-string guitar sound, a piano
  one with a piano.

### Opening a saved file

A file that is already notes opens without transcribing: drop it where a
recording goes.

- **MusicXML** (`.musicxml`, `.xml`), including the one "Download MusicXML"
  saves: shown exactly as written, with its tab, tuning and capo. Play, PDF
  and Print work; the instrument, tuning, capo and tempo settings do not
  apply. This is the format to keep if you want a transcription back as it was.
- **MIDI** (`.mid`, `.midi`): its notes are laid out afresh as tab or sheet
  music, as if they had just been detected, so the instrument, tuning, capo
  and tempo settings all apply. A file written from notation keeps its own
  bars. One played in by hand, which includes the app's own "Download MIDI",
  has its beats estimated from the notes at the file's tempo, so bar lines
  can differ from the original, and a MIDI file does not carry tuning, capo
  or string choices. Drum tracks are left out and other tracks are merged.
- **Guitar Pro** (`.gp`, `.gp3`, `.gp4`, `.gp5`, `.gpx`) and compressed
  MusicXML (`.mxl`) are handed to alphaTab's own readers and were not tested.

### Reporting a problem

"Report a problem", beside the status line, saves a zip and opens a new
GitHub issue with the report filled in; drag the zip into the issue before
submitting it. The zip holds `report.md` (the same text as the issue),
`report.json`, and whichever of these are ticked: the MusicXML, the PDF, and
the file that was opened (off by default for recordings, which can be large;
GitHub takes attachments up to 25 MB). The report always names the file and
the YouTube link it came from, the settings, the version or commit of the
build, the browser and system, and the last warnings and errors in the
console. Nothing is sent anywhere by the page itself.

For people without a GitHub account, the dialog can also offer to email the
report: set the repository variable `TRANSCRIBE_REPORT_EMAIL` (Settings,
Secrets and variables, Actions, Variables) to the address, and the next
GitHub Pages deploy and desktop release show a "Save zip and email it instead"
button. Builds made without it leave that button out.

### Other commands

```sh
npm test           # unit tests
npm run build      # writes dist/; the FastAPI app in this repository then serves it at /transcribe/
npm run eval -- guitar guitar,basic-pitch clip.wav    # score against known notes, see scripts/eval.mjs
```

`dist/` is a plain static site, so any web server can host it. Send the
headers `Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp` so the models can use several
CPU threads; without them it still works at about half the speed.

## On a phone (installable web app)

The page is also published at
<https://tom-f-oconnell.github.io/music-fitting/>, which works on Android,
iPhone and iPad, and on computers, with nothing to install.

- **Add it to the home screen** to get an icon and a full-screen app. On
  Android, in Chrome: the menu, then "Add to Home screen" or "Install app".
  On iPhone or iPad, in Safari: Share, then "Add to Home Screen".
- **Models are downloaded the first time they are used** and kept on the
  device: guitar or piano 100 MB each, the beat tracker 83 MB, instrument
  isolation 285 MB. Use Wi-Fi. After that it works offline.
- **There is no YouTube link box**, because yt-dlp cannot run on a phone.
  Download or record the audio first and choose the file.
- **Expect it to be slower than a laptop**, and instrument isolation may run
  out of memory on phones with little RAM. Clearing the browser's site data
  removes the stored models.

`.github/workflows/transcribe-pages.yml` publishes it on every push to
`main` that touches `transcribe/`. It needs one setting, once: in the
repository's Settings, Pages, set "Source" to "GitHub Actions".

How it works: `web/sw.js` is a service worker that keeps the page's files
for offline use and adds the cross-origin isolation headers that GitHub
Pages cannot send, so the models can use several CPU cores.
`src/modelstore.js` fetches each model from Hugging Face, checks its size
and SHA-256, and stores it with the Cache API. Neither is used by
`npm run serve` or the desktop app.

## Desktop app

The same page also runs as a desktop app (Electron), so people can use it
without Node.js or a terminal. The installers are on the repository's
[Releases page](https://github.com/tom-f-oconnell/music-fitting/releases):

| System | File | What it does |
|---|---|---|
| Windows | `Transcribe-…-win-x64.exe` | installs for the current user, adds a desktop icon and a Start menu entry |
| macOS | `Transcribe-…-mac-arm64.dmg` (Apple silicon) or `…-mac-x64.dmg` (Intel) | drag Transcribe into Applications |
| Linux | `Transcribe-…-linux-x86_64.AppImage` | make it executable and run it |

On first launch the app offers to download the models (about 570 MB, once).
"Download models" and "Install or update YouTube support (yt-dlp)" are in
its Transcribe menu. Models and yt-dlp are kept in the app's data folder
(`%APPDATA%\Transcribe`, `~/Library/Application Support/Transcribe`,
`~/.config/Transcribe`), not inside the app.

**Updates.** On startup the app checks this repository's releases. If a
newer one has an installer for your system it asks "Update now?", with
"Later" and "Skip this version" as the other answers. "Check for updates…"
in the Transcribe menu does the same on request. Accepting downloads the
installer, checks it against the release's size and SHA-256, and then:

- **Windows:** runs the installer, which replaces the app and starts it again.
- **Linux:** replaces the AppImage file and starts it again.
- **macOS:** opens the new disk image; quit the app and drag the new one into
  Applications. Replacing a Mac app in place needs a signed app.

Version 0.1.0 has no update check, so it has to be replaced by hand once.
The web app needs none of this: it loads the newest version whenever it is
opened with a connection.

Until the installers are signed, the systems warn on first launch:

- **Windows:** "Windows protected your PC". Choose "More info", then "Run
  anyway".
- **macOS:** "Transcribe cannot be opened". Open System Settings, Privacy &
  Security, and press "Open Anyway" next to Transcribe.

### Building it yourself

```sh
npm run app        # run the desktop app from this folder
npm run dist       # build the installer for the system you are on, into release/
```

### Making a release

`.github/workflows/transcribe-release.yml` builds all three on GitHub's
machines and publishes them. There are two ways to start it:

- **From GitHub, with no terminal.** Open the repository's Actions tab,
  choose "Transcribe desktop release", press "Run workflow", type the new
  version (such as `0.3.0`) and run it on `main`. It creates the tag
  `transcribe-v0.3.0` and the release itself. This also works from a phone.
- **By pushing a tag:**

  ```sh
  git tag transcribe-v0.3.0
  git push origin transcribe-v0.3.0
  ```

About ten minutes later the installers are on the Releases page under that
version. A version that was already released is refused. To build without
releasing, run the workflow by hand with the version left empty; the
installers are attached to the run.

The release does not wait for the Mac build. GitHub often has no free Mac
machine and cancels it with "The job was not acquired by Runner"; the run
then shows as failed, but Windows and Linux are released anyway. Press
"Re-run failed jobs" on that run to build the Mac installers and add them to
the same release. Until then, Mac users are not offered the update.

### Signing the Mac app

An Apple Developer Program membership (the one used for iPhone apps) covers
this. Add five repository secrets (GitHub: Settings, Secrets and variables,
Actions) and the next release is signed and notarized, so macOS opens it
without a warning. Without them the build still works, unsigned.

1. **Create a "Developer ID Application" certificate.** On a Mac, in Xcode:
   Settings, Accounts, select your team, Manage Certificates, "+",
   "Developer ID Application". Only the account holder can create this type.
2. **Export it.** In Keychain Access, under My Certificates, right-click
   "Developer ID Application: …", Export, save as a `.p12` and choose a
   password.
3. **Encode it:** `base64 -i certificate.p12 | pbcopy` puts the text on the
   clipboard.
4. **Create an app-specific password** at <https://account.apple.com>, under
   Sign-In and Security.
5. **Add the secrets:**

   | Secret | Value |
   |---|---|
   | `MAC_CERT_P12_BASE64` | the text from step 3 |
   | `MAC_CERT_PASSWORD` | the password from step 2 |
   | `APPLE_ID` | the Apple ID's email address |
   | `APPLE_APP_SPECIFIC_PASSWORD` | the password from step 4 |
   | `APPLE_TEAM_ID` | the 10-character Team ID, from <https://developer.apple.com/account> under Membership details |

Windows signing needs a separate code-signing certificate from a
certificate authority and is not set up.

## Models

| Model | For | Size | Weights licence |
|---|---|---|---|
| Guitar CRNN, [Riley et al. 2024](https://arxiv.org/abs/2402.15258) (GAPS checkpoint) | guitar | 99 MB | MIT |
| High-resolution piano transcription, [Kong et al. 2021](https://github.com/bytedance/piano_transcription) | piano | 99 MB | CC BY 4.0 |
| [Beat This!](https://github.com/CPJKU/beat_this), Foscarin, Schlüter and Widmer 2024 (`final0` checkpoint) | beats and bar lines | 83 MB | MIT |
| [HT Demucs](https://github.com/facebookresearch/demucs) 6-stem (`htdemucs_6s`), Rouard, Massa and Défossez 2023 | isolating guitar or piano from a full song | 285 MB | MIT |
| [Basic Pitch](https://github.com/spotify/basic-pitch-ts), Spotify | anything | 0.9 MB, bundled | Apache-2.0 |

The first three are ONNX conversions published at
[baroned/musicnote-ondevice-models](https://huggingface.co/baroned/musicnote-ondevice-models),
and HT Demucs is the conversion at
[kramp/htdemucs-6s-webgpu-onnx](https://huggingface.co/kramp/htdemucs-6s-webgpu-onnx).
Both are by third parties, not by the models' authors. The piano conversion leaves out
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

Beats, on 16 GuitarSet clips (players 00 and 04), with the guitar model's
notes. A beat or bar line counts as right within 70 ms:

| | Beat This! | From note onsets (the fallback) |
|---|---|---|
| Beat F-measure, 8 chord-playing clips | 94% | 33% |
| Beat F-measure, 8 solo clips | 51% | 53% |
| Bar-line F-measure, all 16 | 58% | 19% |
| Tempo right | 13 of 16 | 14 of 16 |

On chord playing the fallback often finds the right tempo but lands on the
off-beats, which Beat This! fixes. Single-line solos, recorded here without
the backing track they were played to, remain hard for both, and all three
of Beat This!'s tempo errors are half tempo. The log-mel front end in
`src/beatthis.js` matches torchaudio's to 1e-4.

Isolating the instrument first, on mixes I made from the recordings above:
each of three GuitarSet clips and three MAESTRO excerpts mixed, at equal
loudness, once with vocals, drums and bass from MUSDB18 test-set songs, and
once with each other. Note onset F-measure:

| Mixed with | Instrument | Not isolated | Isolated |
|---|---|---|---|
| vocals, drums, bass | guitar | 65% | 86% |
| piano | guitar | 45% | 74% |
| vocals, drums, bass | piano | 61% | 70% |
| guitar | piano | 74% | 68% |

Isolation helps guitar a lot. For piano the gain is small and it can hurt:
the model's piano stem is its weakest, and the piano note model already
ignores much of what is not a piano. These are artificial mixes of real
recordings, three per row, so treat the numbers as a rough guide.

Speed, on 4 CPU cores: about 0.7 s per second of audio for a note model plus
the beat tracker, and about twice that on one thread. Isolation adds about
0.8 s per second of audio. Threads need a cross-origin
isolated page, which `npm run serve` and the FastAPI mount provide by sending
COOP and COEP headers; a plain static server gives one thread.

## Pipeline

1. **Audio.** The browser's own `decodeAudioData` reads the file, which also
   works for the audio track of an MP4 or WebM video. It is mixed to mono and
   resampled with an `OfflineAudioContext` to the rate the model wants.
2. **Isolation** (`src/separate.js`, optional). With "Full song: isolate the
   instrument first" ticked, HT Demucs splits the 44.1 kHz stereo mix into
   six stems in overlapping 7.8 s windows. Guitar uses the guitar stem;
   piano uses the piano and "other" stems together. The result can be played
   on the page. Beats are still found from the whole mix.
3. **Notes** (`src/models.js`). The guitar and piano models take 10 s windows
   of 16 kHz audio; `src/crnn.js` overlaps the windows and decodes notes from
   their onset, offset, frame and velocity outputs, as
   `piano_transcription_inference` does. Basic Pitch runs on TensorFlow.js.
   The thresholds can be changed without rerunning the model.
4. **Cleanup** (`src/cleanup.js`, Basic Pitch only). Joins notes the decoder
   split in two and drops quiet notes sitting a harmonic above a louder one.
5. **Beats** (`src/beatthis.js`). Beat This! gives beats and downbeats from a
   log-mel spectrogram. The tempo is the median beat gap; bars have 4 beats
   unless the downbeats clearly fall every 3, and start where most downbeats
   agree. If the model is not downloaded, or a tempo is typed in, an Ellis
   (2007) dynamic-programming tracker on the note model's onset output is
   used instead (`src/rhythm.js`), with 4/4 assumed and the downbeat guessed
   from where bass notes fall.
6. **Quantizing.** Note starts and ends snap to a 16th-note grid laid over the
   tracked beats. Notes that start together become a chord, held until the next
   chord: one voice per staff.
7. **Guitar fingering** (`src/guitar.js`). A Viterbi search over every
   playable string/fret assignment, scoring hand stretch, high positions and
   movement between chords, for the tuning and capo chosen on the page. The hand
   is taken to cover four frets where it is, so only notes outside that reach
   count as a move. With
   Tuning on Auto, a lowered tuning is picked only when notes below the low E
   string are found: drop D for a low D, half step down for a low E♭, drop C
   below that. Tunings that share a bottom string cannot be told apart, and a
   capo is not detected, so set those by hand. Tab frets count from the capo.
   **Hammer-ons, pull-offs and slides** (experimental; `src/legato.js`). A
   note played alone, straight after another on the same string, is marked
   when it starts without the burst of a picked note: an arc with H or P in
   the tab, or a line for a slide when the pitch glides over three frets or
   more. The fingering search is told about such notes so that it keeps them
   on the string already sounding. On six GuitarSet clips, 21 of the 22 marks
   it made on the true notes joined two notes that the player really had on
   one string, and three chord-playing clips got 2 marks in 400 notes.
   GuitarSet does not label techniques, so how many real ones are missed is
   not known, and no slide has been confirmed on a real recording. Untick
   "Mark hammer-ons, pull-offs and slides" to leave them out.
   **Hand position from video** (experimental; `src/handvideo.js`,
   `src/handtrack.js`, `src/handpos.js`). With "Use the video to place the
   hand on the neck" ticked and a video that shows the player's hands,
   MediaPipe's hand tracker (Apache-2.0, an 8 MB model) looks at four frames a
   second. The fretting hand's position along the neck is measured in pixels,
   with the hand's own width as a ruler for the length of the strings. Where
   the nut is cannot be seen, so it is found from the music: of the
   placements the ruler allows, the one under which the notes are easiest to
   finger is kept. Each chord then gets the fret the hand was at, and the
   fingering search is charged for notes out of reach of it.
   **Piano hands** (`src/piano.js`). The same kind of search divides the notes
   between the hands: each hand is kept within a tenth, counting notes it is
   still holding, and a note goes to the hand that is nearer.
8. **Key** (`src/key.js`). Krumhansl-Kessler key profiles, used for the key
   signature and to choose sharps or flats.
9. **Notation** (`src/musicxml.js`). MusicXML with string and fret on each
   guitar note, or a two-staff piano part, one staff per hand.
   [alphaTab](https://alphatab.net) (MPL-2.0) renders it as notation and tab and
   plays it back. MusicXML and MIDI can be downloaded.

## Known limits

- Rhythm is still the weakest part. Beats are reliable on strummed or
  chordal playing and unreliable on sparse single-line playing; when they are
  wrong the notation is hard to read. Typing a tempo helps only if the
  playing is steady.
- Isolation was measured only on artificial mixes, not on commercial
  recordings, and a song with two guitars comes out as one part.
- One voice per staff: a bass note held under a moving melody is cut short.
- 3/4 or 4/4 only, one metre for the whole piece, no swing or triplets.
- The piano hand split is judged by reach and distance only. It was not
  checked against real hand assignments, and the sustain pedal is not read.
- String choices are often not the player's. On six GuitarSet recordings,
  which record the string of every note, between 19% and 54% of notes were
  put on the string the player used. The search prefers open strings and low
  positions, and those players mostly played higher up the neck. The notes
  are still right; only where they sit on the neck differs.
- Hand position from video is an experiment. In a simulation from GuitarSet's
  true positions (noise of about a fret, the hand's width off by up to 15%)
  it raised the share of notes on the player's string from 39% to between
  86% and 92%. On one real video, a classical guitarist filmed from the
  front, the hand was followed at 66% of the notes and the positions it
  gave agreed by eye with frames where the hand was near the nut, mid-neck
  and by the body; there was no true tab to score against. It assumes a
  steady camera, a neck roughly side-on, and a right-handed player when
  neither hand travels much. It adds about half the video's length to the
  run.
- A capo cannot be detected from the notes: judged by ease of fingering, a
  capo "fitted" five of those six recordings, none of which used one.
- WebGPU is not tried; the dedicated models run on WebAssembly only.
- Tested in headless Chromium only.

## Troubleshooting

- **`node` or `npm` is not recognized / command not found.** Node.js is not
  installed or the terminal was opened before installing it. Open a new
  terminal and run `node --version`.
- **`npm run serve` says the port is in use.** Run
  `npm run serve -- --port 9000` and open <http://localhost:9000>.
- **PowerShell says running scripts is disabled.** Use `npm.cmd` in place of
  `npm` (for example `npm.cmd run serve`), or use Command Prompt.
- **`npm run models` fails part way.** Run it again; files already downloaded
  and verified are skipped. Behind a proxy, Node needs
  `NODE_USE_ENV_PROXY=1` set alongside `HTTPS_PROXY`.
- **The page says a model is not downloaded.** Run `npm run models`, then
  stop and restart `npm run serve`, which copies the models into `dist/`.
- **Printing or the PDF.** "Download PDF" lays the score out on Letter paper
  where that is the norm and A4 elsewhere, going by the browser's language,
  with half-inch margins. "Print" sends only the music and lets the printer
  or the print dialog set the paper and margins, so nothing is cut off; it
  asks for half an inch. The pages are images at about 240 dots per inch,
  so the text in the PDF cannot be selected. For another size, use
  "Download MusicXML" and open it in a notation program.
- **It is slow.** Everything runs on the CPU through WebAssembly. Expect about
  0.7 s per second of audio, and about 1.5 s per second with instrument
  isolation, on 4 cores. The first run of each model also loads it, which
  takes a few seconds.
- **A YouTube link fails.** The message under the box is yt-dlp's own. Run
  `npm run ytdlp` to update it and restart `npm run serve`. Age-restricted
  and private videos need a sign-in and will not work.
- **A video will not open.** The browser must be able to play it; MP4 (H.264
  with AAC) and WebM work. Convert others with ffmpeg first.

