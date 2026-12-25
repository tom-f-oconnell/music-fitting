"""FastAPI app: upload a clip, fit synth + notes in the background, tweak and re-render.

    uvicorn musicfit.web.app:app --port 43153          # then open http://localhost:43153
    MUSICFIT_JOBS=/path/to/jobs uvicorn ...            # where jobs and results are stored
    MUSICFIT_DATA=/path/to/data uvicorn ...            # where downloaded datasets are cached

Requests that change something are logged with their time and address to requests.log among the jobs.
"""

from __future__ import annotations

import functools
import os
import re
import tempfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..dataset import drumkits
from ..dataset.library import Library
from ..drums import KIT_SPECS, KERNEL_SPECS
from ..notes import write_midi
from ..synth import PARAM_SPECS, WAVEFORMS
from ..tools import available_tools
from .downloads import DownloadManager
from .jobs import JobManager
from .render import notes_from_dicts, render, spectral_loss, wav_bytes
from .request_log import RequestLog, timestamp_server_logs

STATIC = os.path.join(os.path.dirname(__file__), "static")
MAX_DURATION_S = 120.0
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

# Slider groups and display units for the frontend.
PARAM_GROUPS = [
    ("Amp envelope", ["amp_attack", "amp_decay", "amp_sustain", "amp_release"]),
    ("Filter", ["cutoff", "resonance", "filt_env_amount"]),
    ("Glide & unison", ["glide_time", "unison_cents"]),
    ("Filter envelope", ["filt_attack", "filt_decay", "filt_sustain", "filt_release"]),
    ("Noise & drive", ["noise_level", "drive"]),
    ("Delay", ["delay_time", "delay_feedback", "delay_mix"]),
    ("Reverb", ["reverb_rt60", "reverb_mix"]),
    ("Output", ["gain"]),
]
UNITS = {"cutoff": "Hz", "filt_env_amount": "oct", "reverb_rt60": "s", "unison_cents": "cents"}
for _n in PARAM_SPECS:
    if _n.endswith(("_attack", "_decay", "_release")) or _n in ("delay_time", "glide_time"):
        UNITS[_n] = "s"
# Hover text for the sliders.
WAVEFORM_HELP = {
    "sine": "A pure tone with no overtones: soft and round.",
    "saw": "Has every harmonic: bright and buzzy, the classic lead and bass sound.",
    "square": "Has only odd harmonics: hollow and reedy.",
    "triangle": "Odd harmonics that fade quickly: soft, between a sine and a square.",
}
PARAM_HELP = {
    "amp_attack": "How long a note takes to rise from silence to its peak volume. Short is percussive; long fades in.",
    "amp_decay": "How quickly the volume falls from its peak towards the sustain level.",
    "amp_sustain": "The volume a held note settles at, as a share of its peak. 0 fades out completely, like a pluck; "
                   "1 stays at full volume, like an organ.",
    "amp_release": "How quickly a note fades out after it ends. Long values let notes ring on.",
    "cutoff": "Where the low-pass filter starts cutting harmonics. Lower sounds darker, higher sounds brighter. "
              "The filter envelope opens the filter upwards from here.",
    "resonance": "Boosts the harmonics around the cutoff. Low values roll off smoothly; high values add a sharp, "
                 "whistling peak, as in acid basslines.",
    "filt_env_amount": "How far the filter envelope opens the filter on each note, in octaves above the cutoff, "
                       "and less on quieter notes. 0 keeps the filter still; high values sweep it.",
    "glide_time": "How quickly a note settles on its pitch when it slides in from the previous note. "
                  "Only affects notes with a slide, which the Mono lead option fits.",
    "unison_cents": "Plays three copies of each note this far apart in pitch, for a thick, chorused sound "
                    "(100 cents is a semitone). Below 0.5 there is just one copy.",
    "filt_attack": "How long the filter envelope takes to reach its peak, opening the filter. "
                    "Short gives a sharp start; long gives a slow sweep upwards.",
    "filt_decay": "How quickly the filter envelope falls from its peak towards its sustain level, closing the filter. "
                  "Short gives a snappy pluck; long gives a slow sweep downwards.",
    "filt_sustain": "How far the filter stays open while a note is held, as a share of the envelope's peak.",
    "filt_release": "How quickly the filter envelope falls after a note ends, closing the filter.",
    "noise_level": "Unfiltered white noise added to each note and following its volume, for a breathy or rough edge.",
    "drive": "Saturation, like an overdriven amp. Low values are almost clean; high values squash loud parts "
             "and add grit.",
    "delay_time": "The time between echoes.",
    "delay_feedback": "How much of each echo carries into the next. 0 gives a single echo; "
                      "higher values give more repeats that fade more slowly.",
    "delay_mix": "How loud the echoes are, added on top of the original sound. 0 turns the delay off.",
    "reverb_rt60": "How long the reverb tail lasts: the time it takes to fade by 60 dB. Longer sounds like a bigger room.",
    "reverb_mix": "How loud the reverb is, added on top of the original sound. 0 turns the reverb off.",
    "gain": "This voice's overall volume, applied after everything else.",
}

# The drums' sliders: a kit's drums, and the generic voice's sounds.
DRUM_PARAMS = {
    "kit": [
        ("level", "", "How loud this drum is: the peak of its hardest hit."),
        ("tune", "st", "Plays the drum higher or lower, in semitones, by playing its sample faster or slower, "
                       "so higher is also shorter."),
        ("decay", "/s", "Shortens the drum's tail below 0, or lets it ring a little longer above: this much is "
                        "added to how fast it fades, per second."),
    ],
    "noise": [
        ("level", "", "How loud this sound is: the peak of its hardest hit."),
        ("noise_decay", "s", "How long the noise burst rings: the time it takes to fade to about a third."),
        ("tone_level", "", "How loud the tone is next to the noise: 0 is all noise, like a hat or snare; "
                           "1 is mostly tone, like a kick."),
        ("tone_decay", "s", "How long the tone rings."),
        ("sweep_start", "Hz", "The pitch the tone starts at, as a kick's does before it drops."),
        ("sweep_end", "Hz", "The pitch the tone drops to."),
        ("sweep_time", "s", "How quickly the tone drops from its start to its end pitch."),
    ],
}
KIT_HELP = "Which drum machine's version of this drum to play."


class RevalidatedStaticFiles(StaticFiles):
    """Static files that browsers must check for changes before reusing a saved copy.

    Without this, a reload after an update can pair the new index.html with the old app.js.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class IsolatedStaticFiles(RevalidatedStaticFiles):
    """Static files for a cross-origin isolated page, which lets its WebAssembly use threads."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        return response


class DemoRequest(BaseModel):
    seed: int = 1
    length: float = Field(3.0, ge=1.0, le=8.0)
    notes: int = Field(10, ge=1, le=40)
    roll_steps: int = Field(400, ge=1, le=3000)
    note_steps: int = Field(300, ge=1, le=3000)
    sparsity: float = 0.5


class RenderRequest(BaseModel):
    patches: list[dict]
    notes: list[dict]
    muted_voices: list[int] = []
    mute_noise: bool = False  # leave out the fitted drums / noise floor
    drum_hits: list[list[float]] | None = None  # [kind, time, strength] to play instead of the drums as fitted
    muted_drum_hits: list[list[float]] = []  # [kind, time] of fitted hits to leave out
    drum_settings: list[dict[str, float | str]] | None = None  # per kind, values for its sliders (drums.render_hits)


class MidiRequest(BaseModel):
    notes: list[dict]
    tempo_bpm: float = 120.0
    drum_hits: list[list[float]] = []  # [General MIDI drum note, time, strength]


FIT_MODES = ("notes_and_drums", "notes", "drums")


class DownloadRequest(BaseModel):
    preset: str = ""  # a ready-made dataset, or:
    source: str = ""  # a key of downloads.SOURCES
    query: str = Field("", max_length=500)
    name: str = Field("", max_length=100)
    limit: int = Field(25, ge=1, le=500)


def create_app(jobs_dir: str | None = None, data_dir: str | None = None) -> FastAPI:
    jobs = JobManager(jobs_dir or os.environ.get("MUSICFIT_JOBS", os.path.join(os.getcwd(), "web_jobs")))
    library = Library(data_dir or os.environ.get("MUSICFIT_DATA", os.path.join(os.getcwd(), "data")))
    drumkits.DATA_ROOT = library.root  # where fits look for downloaded kits
    downloads = DownloadManager(library)
    app = FastAPI(title="musicfit")
    app.add_middleware(RequestLog, path=os.path.join(jobs.root, "requests.log"))
    timestamp_server_logs()
    app.state.jobs = jobs
    app.state.downloads = downloads

    @functools.lru_cache(maxsize=8)
    def target_of(job_id: str):
        return jobs.target_audio(job_id)

    @functools.lru_cache(maxsize=8)
    def noise_of(job_id: str):
        return jobs.noise_audio(job_id)

    @functools.lru_cache(maxsize=8)
    def drums_of(job_id: str):
        return jobs.drum_voice(job_id)

    def done_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        if job.status != "done":
            raise HTTPException(409, f"job is {job.status}")
        return job

    @app.get("/api/specs")
    def specs():
        return {
            "params": {n: {"low": s.low, "high": s.high, "default": s.default, "log": s.log, "unit": UNITS.get(n, ""),
                           "help": PARAM_HELP[n]}
                       for n, s in PARAM_SPECS.items()},
            "groups": [{"title": t, "params": p} for t, p in PARAM_GROUPS],
            "waveforms": list(WAVEFORMS),
            "waveform_help": WAVEFORM_HELP,
            "max_duration_s": MAX_DURATION_S,
            "tools": available_tools(),
            "drum_params": {voice: {n: {"low": s.low, "high": s.high, "default": s.default, "log": s.log, "unit": unit,
                                        "help": help_text}
                                    for n, unit, help_text in params for s in [specs[n]]}
                            for (voice, params), specs in zip(DRUM_PARAMS.items(), (KIT_SPECS, KERNEL_SPECS))},
            "kit_help": KIT_HELP,
        }

    @app.get("/api/drumkits")
    def list_drumkits():
        """Every drum kit, with which are installed, and the ones a fit uses unless told otherwise."""
        return {"kits": drumkits.catalogue(library.root), "default": drumkits.default_kits(library.root)}

    @app.get("/api/jobs")
    def list_jobs():
        return jobs.list()

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile | None = File(None),
        track: str = Form(""),
        offset: float = Form(0.0),
        duration: float = Form(4.0),
        voices: int = Form(1),
        roll_steps: int = Form(400),
        note_steps: int = Form(300),
        sparsity: float = Form(0.5),
        pitch_min: int = Form(36),
        pitch_max: int = Form(84),
        seed: int = Form(0),
        lead: bool = Form(False),
        full_memory: bool = Form(False),
        separate: bool = Form(False),
        basic_pitch: bool = Form(False),
        fit_mode: str = Form("notes_and_drums"),
        drum_kit: str = Form(""),
        compare_kits: bool = Form(False),
    ):
        if not 0.25 <= duration <= MAX_DURATION_S:
            raise HTTPException(422, f"duration must be between 0.25 and {MAX_DURATION_S} s")
        if not 1 <= voices <= 4 or not 0 <= pitch_min < pitch_max <= 127:
            raise HTTPException(422, "1-4 voices and 0 <= pitch_min < pitch_max <= 127")
        if fit_mode not in FIT_MODES:
            raise HTTPException(422, f"fit_mode must be one of {FIT_MODES}")
        # kits by name from what is installed, never a path
        kits = [k for k in drum_kit.split(",") if k] or drumkits.default_kits(library.root)
        known = {k["id"] for k in drumkits.catalogue(library.root) if k["installed"]} | {"noise"}
        if fit_mode != "notes":
            if not set(kits) <= known:
                raise HTTPException(422, f"no such drum kit (or not downloaded): {', '.join(sorted(set(kits) - known))}")
            if "noise" in kits and len(kits) > 1 and not compare_kits:
                raise HTTPException(422, "the generic sounds can't be mixed with kits: compare them instead")
            if compare_kits and len(kits) < 2:
                raise HTTPException(422, "choose at least two drum kits to compare")
        tools = available_tools()
        if (separate and not tools["demucs"]) or (basic_pitch and not tools["basic_pitch"]):
            raise HTTPException(422, "that tool is not installed; see requirements-tools.txt")
        cfg = dict(offset=max(offset, 0.0), duration=duration, voices=voices, roll_steps=max(roll_steps, 1),
                   note_steps=max(note_steps, 1), sparsity=sparsity, pitch_min=pitch_min, pitch_max=pitch_max,
                   seed=seed, lead=lead, full_memory=full_memory, separate=separate, basic_pitch=basic_pitch,
                   fit_mode=fit_mode, drum_kit=",".join(kits), compare_kits=compare_kits and fit_mode != "notes")
        if track:
            return jobs.submit_library(library.title(track), library.resolve(track), cfg).public()
        if file is None:
            raise HTTPException(422, "upload a file or choose a track")
        fd, tmp = tempfile.mkstemp(dir=jobs.root)
        size = 0
        with os.fdopen(fd, "wb") as out:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    out.close()
                    os.unlink(tmp)
                    raise HTTPException(413, "file too large")
                out.write(chunk)
        job = jobs.submit_upload(os.path.basename(file.filename or "upload"), tmp, cfg)
        return job.public()

    @app.post("/api/jobs/demo")
    def create_demo(req: DemoRequest):
        return jobs.submit_demo(req.model_dump()).public()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job.public()

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        if jobs.get(job_id) is None:
            raise HTTPException(404, "no such job")
        jobs.cancel(job_id)
        return {"ok": True}

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        """Delete a job, stopping it first if it's queued or running."""
        if jobs.get(job_id) is None:
            raise HTTPException(404, "no such job")
        try:
            jobs.delete(job_id)
        except KeyError:  # deleted by another request meanwhile
            raise HTTPException(404, "no such job") from None
        return {"ok": True}

    @app.get("/api/library")
    def list_library():
        return {"root": library.root, "datasets": library.datasets(), **downloads.state()}

    @app.get("/api/library/audio")
    def library_audio(track: str):
        try:
            return FileResponse(library.resolve(track))
        except ValueError as e:
            raise HTTPException(404, str(e)) from e

    @app.post("/api/library/downloads")
    def start_download(req: DownloadRequest):
        if req.preset:
            return downloads.submit_preset(req.preset)
        return downloads.submit(req.source, req.query, req.name, req.limit)

    @app.post("/api/library/downloads/{download_id}/cancel")
    def cancel_download(download_id: str):
        if not downloads.cancel(download_id):
            raise HTTPException(404, "no such download")
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/audio/{which}.wav")
    def job_audio(job_id: str, which: str):
        if not (which in ("target", "fit") or re.fullmatch(r"kit_\d+", which)) or jobs.get(job_id) is None:
            raise HTTPException(404)
        path = os.path.join(jobs.dir(job_id), f"{which}.wav")
        if not os.path.exists(path):
            raise HTTPException(404, "not rendered yet")
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/jobs/{job_id}/render")
    def render_job(job_id: str, req: RenderRequest):
        """Re-render the clip with an edited patch / note list (no fitting; well under a second)."""
        job = done_job(job_id)
        r = job.result
        if len(req.patches) != len(r["patches"]):
            raise HTTPException(422, f"expected {len(r['patches'])} patches")
        audio = render(req.patches, notes_from_dicts(req.notes), r["n_samples"], r["sr"], r["n_harmonics"],
                       set(req.muted_voices))
        drums = None
        if not req.mute_noise:
            voice = drums_of(job_id)  # None for jobs from before drums could be edited
            if voice is not None and req.drum_hits is not None:
                drums = voice.render_hits([(int(k), float(t), float(v)) for k, t, v in req.drum_hits], r["n_samples"],
                                          settings=req.drum_settings)
            elif voice is not None:
                drums = voice.render_fitted(r["n_samples"], req.drum_settings,
                                            [(int(m[0]), float(m[1])) for m in req.muted_drum_hits if len(m) >= 2])
            else:
                drums = noise_of(job_id)
        if drums is not None:
            audio = audio + drums[: audio.numel()]
        loss = spectral_loss(audio, target_of(job_id))
        return Response(wav_bytes(audio, r["sr"]), media_type="audio/wav",
                        headers={"X-Spectral-Loss": f"{loss:.5f}", "Access-Control-Expose-Headers": "X-Spectral-Loss"})

    @app.post("/api/midi")
    def midi(req: MidiRequest):
        fd, path = tempfile.mkstemp(suffix=".mid")
        os.close(fd)
        try:
            write_midi(notes_from_dicts(req.notes), path, tempo_bpm=req.tempo_bpm,
                       drums=[(int(g), float(t), float(v)) for g, t, v in req.drum_hits])
            with open(path, "rb") as f:
                data = f.read()
        finally:
            os.unlink(path)
        return Response(data, media_type="audio/midi")

    @app.exception_handler(ValueError)
    def value_error(_, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    # The in-browser transcription page (transcribe/), once built with `npm run build`.
    transcribe_dist = os.path.join(os.path.dirname(__file__), "..", "..", "transcribe", "dist")
    if os.path.isdir(transcribe_dist):
        app.mount("/transcribe", IsolatedStaticFiles(directory=transcribe_dist, html=True), name="transcribe")
    app.mount("/", RevalidatedStaticFiles(directory=STATIC, html=True), name="static")
    return app


def __getattr__(name):
    # `uvicorn musicfit.web.app:app` -- created lazily so importing the module has no side effects
    if name == "app":
        globals()["app"] = create_app()
        return globals()["app"]
    raise AttributeError(name)
