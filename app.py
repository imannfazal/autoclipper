# app.py - the local web server: upload a video, find clips, cut them, then edit layers (adjust, captions, hook) and export
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import uuid
import webbrowser

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

import pipeline

BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def data_dir():
    # where jobs are stored: a proper per-user folder on Mac, or ./workspace elsewhere
    custom = os.environ.get("AUTOCLIPPER_HOME")
    if custom:
        return custom
    if sys.platform == "darwin":
        return os.path.join(os.path.expanduser("~/Library/Application Support"), "AutoClipper")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "workspace")


WORK = data_dir()
os.makedirs(WORK, exist_ok=True)

app = FastAPI()
JOBS = {}                         # job id -> state dict (kept in memory)
HEAVY = threading.Lock()          # only one heavy job (transcribe/render/download) at a time
SETUP = {"status": "idle", "progress": 0.0, "message": ""}      # state of the AI-model download
DEFAULT_MODEL = pipeline.DEFAULTS["llm_model"]
FONT_FILES = {f for f in os.listdir(os.path.join(BASE, "fonts")) if f.endswith(".ttf")}

# allowed range for every setting the editor may change; anything else is ignored
STYLE_RANGES = {
    "clarity": (0, 100), "contrast": (-100, 100), "saturation": (-100, 100), "brightness": (-100, 100),
    "vignette": (0, 100), "caption_size": (30, 140), "caption_words_per_line": (1, 6),
    "caption_margin_bottom": (100, 1200), "caption_stroke": (0, 3), "hook_seconds": (0.8, 10),
    "hook_size": (40, 200), "hook_y": (0.1, 0.9), "caption_shadow": (0, 100), "caption_bg_opacity": (0, 100),
}
STYLE_BOOLS = {"captions", "caption_uppercase", "caption_highlight", "caption_bg"}
STYLE_CHOICES = {"caption_font": set(pipeline.CAPTION_FONTS), "caption_anim": {"none", "pop"}}
OUTPUTS = {"edited", "cut"}
FRAMINGS = {"auto", "crop", "fit"}
STYLE_COLORS = {"highlight_color", "caption_color", "hook_color", "caption_stroke_color", "caption_bg_color"}


def clean_style(raw):
    # keep only known editor settings, converted to the right type and clamped to a safe range
    out = {}
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if k in STYLE_RANGES:
            try:
                lo, hi = STYLE_RANGES[k]
                x = max(lo, min(hi, float(v)))
                out[k] = int(round(x)) if isinstance(pipeline.DEFAULTS[k], int) and not isinstance(pipeline.DEFAULTS[k], bool) else x
            except (TypeError, ValueError):
                pass
        elif k in STYLE_BOOLS:
            out[k] = bool(v)
        elif k in STYLE_CHOICES:
            if v in STYLE_CHOICES[k]:
                out[k] = v
        elif k in STYLE_COLORS and isinstance(v, str) and re.fullmatch(r"#?[0-9a-fA-F]{6}", v.strip()):
            out[k] = v.strip().lstrip("#").upper()
    return out


def clean_hook(raw):
    h = raw if isinstance(raw, dict) else {}
    return {"on": bool(h.get("on")), "line1": str(h.get("line1", ""))[:60], "line2": str(h.get("line2", ""))[:60]}


def new_progress(job, key=None, lo=0.0, hi=1.0):
    # returns a callback the pipeline uses to report progress (scaled into lo..hi); key=None updates the job, else a clip
    def cb(fraction, message):
        target = job if key is None else job["renders"][key]
        target["progress"] = round(lo + (hi - lo) * float(fraction), 3)
        target["message"] = message
    return cb


def effective_cfg(job, style):
    # the job's settings, with "auto" effects resolved to the detected tone and the editor's style on top
    cfg = dict(job["cfg"])
    if cfg["effects"] == "auto":
        cfg["effects"] = job["style"]["energy"]
    cfg.update(style)
    return cfg


def run_analysis(job_id):
    job = JOBS[job_id]
    try:
        with HEAVY:
            units, clips, language, style = pipeline.analyze(job["video"], job["cfg"], new_progress(job))
        job["units_full"] = units
        job["units"] = [{"id": u["id"], "text": u["text"], "dur": round(u["end"] - u["start"], 1)} for u in units]
        job["clips"] = [{**c, "index": i} for i, c in enumerate(clips)]
        job["language"] = language
        job["style"] = style
        job["status"] = "ready"
    except pipeline.PipelineError as e:
        job["status"], job["error"] = "error", str(e)
    except Exception as e:
        job["status"], job["error"] = "error", f"Unexpected error: {e}"


def run_render(job_id, index, ids, hook, style, output="edited", framing="auto"):
    # edited: stage 1 (cut + reframe) then stage 2 (layers). cut: just the clean cut at the original size
    job = JOBS[job_id]
    render = job["renders"][index]
    try:
        if output == "cut":
            with HEAVY:
                out = pipeline.render_cut(job["units_full"], ids, job["video"], job["dir"], f"clip_{index + 1}", job["cfg"],
                                          new_progress(job, index))
            render.update(file=out, ids=ids, mode="cut", base_ver=render.get("base_ver", 0) + 1,
                          export_ver=render.get("export_ver", 0) + 1, status="done")
            return
        with HEAVY:
            cfg = effective_cfg(job, style)
            cfg["framing"] = framing
            base = pipeline.render_base(job["units_full"], ids, job["video"], job["dir"], f"clip_{index + 1}", cfg,
                                        new_progress(job, index, 0.0, 0.6))
            out = os.path.join(job["dir"], f"clip_{index + 1}.mp4")
            pipeline.render_final(base["base"], base["layers"], cfg, out, new_progress(job, index, 0.6, 1.0), hook=hook)
        render.update(file=out, base=base["base"], layers=base["layers"], style=style, hook=hook, ids=ids, mode="edited",
                      base_ver=render.get("base_ver", 0) + 1, export_ver=render.get("export_ver", 0) + 1, status="done")
    except pipeline.PipelineError as e:
        render["status"], render["error"] = "error", str(e)
    except Exception as e:
        render["status"], render["error"] = "error", f"Unexpected error: {e}"


def run_finish(job_id, index, hook, style):
    # stage 2 only: re-export the existing base video with new layer settings
    job = JOBS[job_id]
    render = job["renders"][index]
    try:
        with HEAVY:
            cfg = effective_cfg(job, style)
            pipeline.render_final(render["base"], render["layers"], cfg, render["file"], new_progress(job, index), hook=hook)
        render.update(style=style, hook=hook, export_ver=render["export_ver"] + 1, status="done")
    except pipeline.PipelineError as e:
        render["status"], render["error"] = "error", str(e)
    except Exception as e:
        render["status"], render["error"] = "error", f"Unexpected error: {e}"


def run_pull(model):
    # download the AI model in the background and report progress through SETUP
    def cb(fraction, message):
        SETUP["progress"], SETUP["message"] = round(float(fraction), 3), message
    SETUP.update(status="pulling", progress=0.0, message="Starting download...")
    try:
        if not pipeline.ollama_status(model)["running"] and not pipeline.start_ollama():
            raise pipeline.PipelineError("Ollama did not start. Open the Ollama app once, then try again.")
        pipeline.pull_model(model, cb)
        SETUP.update(status="done", progress=1.0, message="AI model ready")
    except pipeline.PipelineError as e:
        SETUP.update(status="error", message=str(e))
    except Exception as e:
        SETUP.update(status="error", message=f"Unexpected error: {e}")


@app.get("/", response_class=HTMLResponse)
def home():
    with open(os.path.join(BASE, "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.get("/grade.js")
def grade_js():
    return FileResponse(os.path.join(BASE, "static", "grade.js"), media_type="application/javascript")


@app.get("/fonts/{name}")
def font(name: str):
    # the live preview uses the same bundled fonts as the export
    if name not in FONT_FILES:
        raise HTTPException(404, "Unknown font.")
    return FileResponse(os.path.join(BASE, "fonts", name), media_type="font/ttf")


@app.get("/api/system")
def system():
    # lets the page show a first-run checklist: Ollama installed / running / model downloaded
    st = pipeline.ollama_status(DEFAULT_MODEL)
    return {**st, "model_name": DEFAULT_MODEL, "setup": SETUP, "ready": st["running"] and st["model"]}


@app.post("/api/setup/start-ollama")
def setup_start_ollama():
    if not pipeline.ollama_status(DEFAULT_MODEL)["installed"]:
        raise HTTPException(400, "Ollama is not installed yet.")
    return {"started": pipeline.start_ollama()}


@app.post("/api/setup/pull")
def setup_pull():
    if SETUP["status"] == "pulling":
        return {"ok": True}
    threading.Thread(target=run_pull, args=(DEFAULT_MODEL,), daemon=True).start()
    return {"ok": True}


@app.post("/api/open-ollama-site")
def open_ollama_site():
    webbrowser.open("https://ollama.com/download")
    return {"ok": True}


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), settings: str = Form("{}")):
    # save the uploaded video, merge the user's settings over the defaults, and start analysing in the background
    try:
        user_cfg = json.loads(settings)
    except Exception:
        user_cfg = {}
    cfg = dict(pipeline.DEFAULTS)
    for k, v in user_cfg.items():
        if k in cfg and v is not None and v != "":
            cfg[k] = type(cfg[k])(v) if not isinstance(cfg[k], bool) else bool(v)
    cfg.update(clean_style({k: user_cfg[k] for k in pipeline.STYLE_KEYS if k in user_cfg}))
    if cfg.get("output") not in OUTPUTS:
        cfg["output"] = "edited"
    if cfg.get("framing") not in FRAMINGS:
        cfg["framing"] = "auto"

    job_id = uuid.uuid4().hex[:10]
    job_dir = os.path.join(WORK, job_id)
    os.makedirs(job_dir)
    ext = os.path.splitext(file.filename or "")[1].lower() or ".mp4"
    video_path = os.path.join(job_dir, "source" + ext)
    with open(video_path, "wb") as out:
        shutil.copyfileobj(file.file, out)

    JOBS[job_id] = {"id": job_id, "dir": job_dir, "video": video_path, "cfg": cfg, "status": "analyzing",
                    "progress": 0.0, "message": "Starting...", "renders": {}, "clips": [], "units": []}
    threading.Thread(target=run_analysis, args=(job_id,), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job. The app may have been restarted.")
    renders = {}
    for k, v in job["renders"].items():
        renders[str(k)] = {"status": v["status"], "progress": v["progress"], "message": v["message"],
                           "error": v.get("error", ""), "saved": v.get("saved", ""),
                           "base_ver": v.get("base_ver", 0), "export_ver": v.get("export_ver", 0),
                           "layers": v.get("layers"), "style": v.get("style", {}), "hook": v.get("hook"), "mode": v.get("mode", "edited")}
    return {"status": job["status"], "progress": job["progress"], "message": job["message"],
            "error": job.get("error", ""), "language": job.get("language", ""), "style": job.get("style", {}),
            "style_cfg": {k: job["cfg"][k] for k in pipeline.STYLE_KEYS},
            "units": job["units"], "clips": job["clips"], "renders": renders}


@app.post("/api/jobs/{job_id}/render/{index}")
def render(job_id: str, index: int, body: dict):
    # cut one clip using exactly the units the user left ticked, then add the layers with the given style
    job = JOBS.get(job_id)
    if not job or job["status"] != "ready" or not (0 <= index < len(job["clips"])):
        raise HTTPException(404, "Clip not found.")
    cur = job["renders"].get(index)
    if cur and cur["status"] == "rendering":
        raise HTTPException(409, "This clip is already rendering.")
    total_units = len(job["units_full"])
    ids = sorted({int(i) for i in body.get("ids", []) if 0 <= int(i) < total_units})
    if not ids:
        raise HTTPException(400, "Tick at least one sentence.")
    keep = {k: cur[k] for k in ("base_ver", "export_ver") if cur and k in cur}
    job["renders"][index] = {"status": "rendering", "progress": 0.0, "message": "Queued...", **keep}
    output = body.get("output") if body.get("output") in OUTPUTS else job["cfg"].get("output", "edited")
    framing = body.get("framing") if body.get("framing") in FRAMINGS else job["cfg"].get("framing", "auto")
    threading.Thread(target=run_render, args=(job_id, index, ids, clean_hook(body.get("hook")), clean_style(body.get("style")), output, framing),
                     daemon=True).start()
    return {"ok": True}


@app.post("/api/jobs/{job_id}/finish/{index}")
def finish(job_id: str, index: int, body: dict):
    # re-export an already cut clip with new layer settings (fast: no re-cutting)
    job = JOBS.get(job_id)
    cur = job["renders"].get(index) if job else None
    if not cur or "base" not in cur:
        raise HTTPException(404, "Cut this clip first.")
    if cur["status"] == "rendering":
        raise HTTPException(409, "This clip is already rendering.")
    cur.update(status="rendering", progress=0.0, message="Queued...", error="")
    threading.Thread(target=run_finish, args=(job_id, index, clean_hook(body.get("hook")), clean_style(body.get("style"))),
                     daemon=True).start()
    return {"ok": True}


@app.post("/api/jobs/{job_id}/meta/{index}")
def regenerate_meta(job_id: str, index: int, body: dict):
    # write fresh titles, captions and hashtags for a clip (uses the sentences currently ticked, if given)
    job = JOBS.get(job_id)
    if not job or job["status"] != "ready" or not (0 <= index < len(job["clips"])):
        raise HTTPException(404, "Clip not found.")
    total = len(job["units_full"])
    ids = sorted({int(i) for i in body.get("ids", []) if 0 <= int(i) < total}) or job["clips"][index]["ids"]
    try:
        meta = pipeline.make_metadata(job["units_full"], ids, job["clips"][index], job["cfg"])
    except pipeline.PipelineError as e:
        raise HTTPException(503, str(e))
    job["clips"][index]["meta"] = meta
    return {"meta": meta}


@app.get("/api/jobs/{job_id}/base/{index}")
def base_file(job_id: str, index: int):
    # the clean cut (no captions, hook or colour grade): the live editor plays this and draws the layers on top
    job = JOBS.get(job_id)
    render = job["renders"].get(index) if job else None
    if not render or "base" not in render:
        raise HTTPException(404, "This clip has not been cut yet.")
    return FileResponse(render["base"], media_type="video/mp4")


@app.get("/api/jobs/{job_id}/clip/{index}")
def clip_file(job_id: str, index: int, download: int = 0):
    job = JOBS.get(job_id)
    render = job["renders"].get(index) if job else None
    if not render or "file" not in render:
        raise HTTPException(404, "This clip has not been exported yet.")
    if download:
        return FileResponse(render["file"], media_type="video/mp4", filename=f"clip_{index + 1}.mp4")
    return FileResponse(render["file"], media_type="video/mp4")


@app.post("/api/jobs/{job_id}/save/{index}")
def save_clip(job_id: str, index: int):
    # copy the exported clip into ~/Downloads/Auto Clipper and show it in Finder (works inside the desktop window)
    job = JOBS.get(job_id)
    render = job["renders"].get(index) if job else None
    if not render or "file" not in render or render["status"] == "rendering":
        raise HTTPException(404, "This clip has not been exported yet.")
    folder = os.path.join(os.path.expanduser("~/Downloads"), "Auto Clipper")
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"clip_{job_id[:4]}_{index + 1}_v{render.get('export_ver', 1)}.mp4")
    shutil.copy(render["file"], dest)
    render["saved"] = dest
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-R", dest])
        elif sys.platform.startswith("win"):
            subprocess.Popen(["explorer", "/select,", dest])
    except Exception:
        pass
    return {"path": dest}


def serve(port):
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    print("\n  Auto Clipper is running. Open this in your browser:  http://127.0.0.1:8000\n")
    serve(8000)
