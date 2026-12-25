# musicfit

Fits a small differentiable synthesizer *and* a MIDI-like note sequence to a
short clip of electronic music by gradient descent, so you get back the notes
and a synth patch that (approximately) re-create it. Comes with a web app for
fitting a clip and tweaking the fitted patch by ear, and a tool that builds a
training set of audio from YouTube (Aphex Twin as the example).

## Using the web app

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org/download.html).
In a terminal, in this folder:

```
python3 -m venv venv
venv/bin/pip install -r requirements.txt
venv/bin/uvicorn musicfit.web.app:app --port 43153
```

Then open http://localhost:43153.

* **Fit a clip:** under *Audio*, pick an example or a track you've downloaded, or
  upload a file (anything ffmpeg can read). Choose where the clip starts and how
  long it is (up to 2 minutes), how many voices (synth patches) to fit, and a preset
  (Standard, or Quick, which leaves slightly more spurious notes). Or click **Run
  demo fit** to fit a random synthetic melody whose true notes and patch are shown
  for comparison.
* **Drums:** *Fit* chooses notes and drums (the default), notes only, or drums only.
  Tick the *Drum kits* to fit with: drum machines made from scratch (TR-808, TR-909,
  TR-606, CR-78, and imitations of the LinnDrum, Oberheim DMX and TR-707, which played
  recordings that can't be shipped), recorded acoustic kits once downloaded from the
  **Data** menu (Salamander, DRSKit), or the *generic* sounds the fit shapes itself,
  which find hits but don't say which drum they are. With several ticked (the seven
  machines are, to begin with), each drum plays whichever kit's version fits it best; with *Compare the kits*, each kit is
  fitted to the drums on its own instead, the fit keeps the best, and the *Drums* box
  lists how each did, to listen to. Hover over a kit to see what it has. Fitting notes
  and drums together favours the notes, so it finds fewer drums than fitting drums
  only. With Demucs installed (below), drums-only fits split the drums off first,
  which finds them far better, and ticking *Split off the drums first* does the same
  for notes and drums. The *Drums* example is a song's drums on their own.
* **Listen and compare:** spectrograms of the original and the fit, a piano
  roll with a row of lanes for each voice and one for the drums (a row per drum
  that was hit), and playback of original / fit / your tweaked version, switching
  at the same position (space plays and stops).
* **Tweak:** every patch parameter has a slider, which marks the fitted
  value; hover over it to see what it does, and double-click to reset it.
  Changes re-render within a second. Click a note or a drum hit to mute it.
  The *Drums* box below has the same for each drum that was hit: which kit's
  version it plays, its level, tuning and decay (the generic sounds have their
  own). The drums stay in every re-render unless you tick *Mute drums & noise*.
* **Mono lead or acid line:** under Advanced, this also fits slides between
  notes and more harmonics, and takes about two-thirds longer.
* **Play:** the box below the patch plays it live, with the mouse or your computer
  keyboard, laid out like Ableton Live's: A to ' are the white keys, W E T Y U O P
  the black ones, Z/X change the octave, C/V the velocity, and M turns it off. The
  line under the keys shows what's held, why a key didn't play if it didn't, and
  whether there is sound. Keys don't play while you're typing in a text box.
* **Get more audio:** the **Data** menu downloads the datasets this was developed
  on, or similar ones: an artist's albums, a YouTube search or playlist, or a
  Zenodo record. Downloads are kept on disk, can be stopped and resumed, and appear
  under *Audio*. It also downloads two freely licensed recorded drum kits, which then
  appear among the *Drum kits*: the [Salamander Drumkit](https://archive.org/details/SalamanderDrumkit)
  (CC BY-SA 3.0, 388 MB) and [DRSKit](https://drumgizmo.org/wiki/doku.php?id=kits:drskit)
  (CC BY 4.0, 478 MB); credit them if you publish what you make with them. Downloading copyrighted music is subject to YouTube's terms and
  local law; this is for personal research use.
* **Export:** patch JSON (re-importable), MIDI (drums on channel 10, as General
  MIDI drum notes), notes JSON, and the WAV.
* **Jobs:** every fit is kept in the *Jobs* list until you delete it with its ×,
  which also stops it if it's still running.

It works best on short, sparse synth lines. On its own it finds few of the
notes in busy music, so for anything dense install the two optional helpers
below and tick *Start from an automatic transcription* under Advanced (see
[design.md](design.md#real-recordings) for measurements). A fit takes about a
minute on an NVIDIA GPU, which is used automatically, and several minutes on
a CPU. There is no login, and anyone who can reach the app can also start downloads
onto your disk, so only run it on your own machine.

**Optional helpers for busy music** (Advanced shows their checkboxes once they
are installed; Demucs downloads its model the first time it runs):

```
venv/bin/pip install -r requirements-tools.txt
venv/bin/pip install --no-deps basic-pitch
```

## Transcribing guitar or piano in the browser

`transcribe/` is a separate, client-side page that turns a recording (or video)
of solo guitar or piano into tab or sheet music, with dedicated guitar,
piano, beat-tracking and source-separation models on ONNX Runtime Web (downloaded by `npm run models`) and alphaTab.
It needs Node, not Python, or can be installed as a desktop app with no
setup; see [transcribe/README.md](transcribe/README.md). Once built, the web app above also
serves it at `/transcribe/`.

## Command line and configuration

```
python scripts/fit_audio.py clip.opus --offset 10 --duration 4 --voices 2 --out fits/clip
python scripts/demo_fit_synthetic.py --out demo_out      # synthetic target, prints note P/R and patch
python scripts/eval_synthetic.py --seeds 1-24 --out eval_out/base.json                # 24 targets, mean P/R/F1
python scripts/eval_synthetic.py --set prune_tol=0.005 --compare eval_out/base.json   # paired comparison
python scripts/eval_slakh.py --source mix --out eval_out/slakh_mix.json               # scored against real notes
```

`fit_audio.py` writes `target.wav`, `fit.wav`, `noise.wav` (the fitted drums
alone), `notes.mid` (drums on channel 10), `notes.json` and `params.json` (patches,
the estimated tuning, the drums' kit, level, tuning and decay, and the drum hits).
Options: `--sr`, `--pitch-min/--pitch-max` (MIDI),
`--roll-steps`, `--note-steps`, `--sparsity` (stage-1 penalty: raise for fewer
spurious notes, lower if notes go missing), `--drum-kit` (default as the web app: one
or more of `808`, `909`, `606`, `cr78`, `linndrum`, `dmx`, `707`, a downloaded kit
(`salamander`, `drskit`) or a folder of your own samples, comma-separated, each file
named after its drum, like `BD kick.wav`, `snare 2.wav`, `CH.wav`, `ride.wav`, `tamb.wav`;
a folder under `data/drumkits/` can be given by its name; or `noise` for the generic
sounds), `--compare-kits` (fit each of those kits on its own and keep the best; writes
`drum_kits.json` and each kit's drums as `kit_<kit>.wav`), `--drums-only` (best with
`--separate`), `--drum-kinds 0` (no drums; with `--drum-kit
noise`, how many sounds), `--noise-floor`, `--seed`, `--device` (`auto`,
`cpu`, `cuda`, ...), `--lead` (for a mono lead or acid line: fit slides between
notes, with 128 harmonics). With the optional helpers: `--basic-pitch` starts
from a transcription instead of finding notes itself, and keeps all its notes,
and `--separate` splits off the drums with Demucs and fits notes and drums each
to their own stem. `--memory-mode full` uses the older way of fitting, which renders
everything at once and needs far more memory (about 8 GB of GPU memory at 8 s). The
recording's tuning offset from A440 is estimated automatically.
`eval_synthetic.py` fits many synthetic targets (in parallel on a GPU, ~5 min
for 24) with any `FitConfig` overrides (`--set field=value`), optionally with
things real recordings have and the synth can't make (`--mismatch
tuning=25`, `unison`, `noise`, `drums`, `codec`) or on a 303-style line
(`--target acid`); use it rather than single fits to judge a change (see
[design.md](design.md#evaluation-on-synthetic-targets)).
`eval_slakh.py` scores against the true notes of
[BabySlakh](https://zenodo.org/records/4603870) (20 songs rendered from MIDI, 883
MB; its docstring has the download), on mixes or one instrument (`--source`),
with `--method fit`, `basic-pitch` or `fit+basic-pitch`, and `--separate`; `--drums`
also scores the drum hits, and `--drum-stem` fits the true drum stem alone.
From Python, `musicfit.fit.fit(audio_tensor, FitConfig(...))`; `FitConfig`
documents every knob.

**Web app:** `MUSICFIT_JOBS=/path` sets where jobs are stored (default
`./web_jobs`), `MUSICFIT_DATA=/path` where datasets are cached (default `./data`,
where `build_aphex_twin_dataset.py` and any folder of audio files also show up),
`MUSICFIT_YT_COOKIES=/path/to/cookies.txt` gives downloads browser cookies if YouTube
asks you to sign in, and `MUSICFIT_MAX_DOWNLOAD_GB` limits a Zenodo record (default
10). YouTube searches and playlists skip videos over 20 minutes. Every request that changes
something is logged with its time and client address to `requests.log` in the jobs folder, and
the terminal shows the same for all requests; behind an SSH tunnel the address is the tunnel's.
HTTP API (JSON unless noted): `GET /api/specs`, `GET /api/jobs`,
`POST /api/jobs` (multipart: `file` or `track`, `offset`, `duration`, `voices`,
`roll_steps`, `note_steps`, `sparsity`, `pitch_min`, `pitch_max`, `seed`, `lead`,
`full_memory`, `fit_mode` (`notes_and_drums`, `notes`, `drums`), `drum_kit` (comma-separated ids
of installed kits from `GET /api/drumkits`, or `noise`; never a path), `compare_kits`, `separate`,
`basic_pitch`; the last two only if `tools` in `/api/specs` says they are installed; a job that
compared kits lists them best first in its result's `drum_kits`, with their drums at
`GET /api/jobs/{id}/audio/kit_<n>.wav`), `GET /api/drumkits` (every kit, whether it's installed,
and the default),
`POST /api/jobs/demo`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`,
`GET /api/library` (cached tracks and downloads), `GET /api/library/audio?track=`,
`POST /api/library/downloads` (`{preset}` or `{source, query, name, limit}`),
`POST /api/library/downloads/{id}/cancel`,
`DELETE /api/jobs/{id}` (stops it first if it's queued or running), `GET /api/jobs/{id}/audio/{target|fit}.wav`,
`POST /api/jobs/{id}/render` (`{patches, notes, muted_voices, mute_noise, muted_drum_hits,
drum_settings}` → WAV, loss in the `X-Spectral-Loss` header; `muted_drum_hits` as `[drum index,
time]` of fitted hits, `drum_settings` one `{level, tune, decay, kit}` per drum, as in the job's
`drums`, or the generic sounds' settings; `drum_hits` as `[drum index, time, strength]` plays
those hits instead of the fitted drums), `POST /api/midi`
(`{notes, drum_hits}` → .mid, `drum_hits` as `[General MIDI note, time, strength]`).

**Dataset from YouTube:**

```
python scripts/build_aphex_twin_dataset.py --out data/aphex_twin --dry-run   # pick videos, download nothing
python scripts/build_aphex_twin_dataset.py --out data/aphex_twin             # download (resumes; keeps dry-run picks)
python scripts/build_aphex_twin_dataset.py --out data/aphex_twin --source curated --no-eps --limit 10
python scripts/build_aphex_twin_dataset.py --out data/aphex_twin --all-releases
```

It takes the track list from MusicBrainz (curated fallback built in), finds
the official upload (or the best other one) of each track on YouTube,
skips covers/remixes/re-tunes and duplicates, and writes `audio/*.opus`, a
`catalog.json` and a `manifest.jsonl` with the status and chosen video of
every track. If YouTube answers "Sign in to confirm you're not a bot"
(typical from data-centre IPs), pass `--cookies cookies.txt` exported from a
logged-in browser. Downloading copyrighted music is subject to YouTube's
terms and local law; this is for personal research use.

## Development

```
musicfit/
  synth.py        differentiable subtractive synth (PyTorch)
  drums.py        drum voices (a kit's drums, or generic sounds) from an onset roll, noise floor
  drumkit.py      drum machines made from scratch, imitations of sample-based ones, kits from folders of samples
  notes.py        soft piano roll, explicit note list, MIDI writer
  loss.py         multi-resolution STFT loss, expected spectrum of a detuned unison
  tuning.py       the recording's offset from A440
  fit.py          two-stage joint fitting procedure
  batching.py     low-memory gradients, a few notes at a time
  tools.py        optional Demucs and basic-pitch, and fitting with them
  audio_io.py     ffmpeg-based loading, wav saving
  synthetic.py    synthetic targets with known notes: random melodies, 303-style lines
  slakh.py        BabySlakh clips with their true notes
  web/            FastAPI app (app.py), background jobs and downloads (jobs.py, downloads.py), fast re-render (render.py), request log (request_log.py), static/ UI (keyboard.js: the live synth)
  dataset/        MusicBrainz catalogue + title matching (catalog.py), curated Aphex Twin list, yt-dlp pipeline (youtube.py), cached data and Zenodo (library.py), recorded drum kits (drumkits.py), example clips
scripts/          fit_audio.py, demo_fit_synthetic.py, eval_synthetic.py, eval_slakh.py, build_aphex_twin_dataset.py, make_examples.py
tests/
```

[design.md](design.md) describes how the synth and the fitter work, the
evaluation on synthetic targets and BabySlakh (and why single runs are
misleading), what was tried, the dataset matching rules, and the open problems.

```
venv/bin/python -m pytest             # unit tests (network tests deselected; the keyboard's need Chrome, else skipped)
venv/bin/python -m pytest -m network  # also query MusicBrainz
```
