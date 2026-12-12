# app.py - the local web server: upload a video, find clips, render and save 9:16 clips
import json
import os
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


def new_progress(job, key=None):
    # returns a callback the pipeline uses to report progress; key=None updates the job, otherwise a clip's render
    def cb(fraction, message):
        target = job if key is None else job["renders"][key]
        target["progress"] = round(float(fraction), 3)
        target["message"] = message
    return cb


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


def run_render(job_id, index, ids):
    job = JOBS[job_id]
    render = job["renders"][index]
    try:
        with HEAVY:
            cfg = dict(job["cfg"])
            if cfg["effects"] == "auto":                      # match the detected tone of the video
                cfg["effects"] = job["style"]["energy"]
            path = pipeline.render_clip(job["units_full"], ids, job["video"], job["dir"], f"clip_{index + 1}",
                                        cfg, new_progress(job, index))
        render["file"], render["status"] = path, "done"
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


@app.get("/api/system")
def system():
    # lets the page show a first-run checklist: Ollama installed / running / model downloaded
    st = pipeline.ollama_status(DEFAULT_MODEL)
    return {**st, "model_name": DEFAULT_MODEL, "setup": SETUP,
            "ready": st["running"] and st["model"]}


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
    renders = {str(k): {"status": v["status"], "progress": v["progress"], "message": v["message"],
                        "error": v.get("error", ""), "saved": v.get("saved", "")} for k, v in job["renders"].items()}
    return {"status": job["status"], "progress": job["progress"], "message": job["message"],
            "error": job.get("error", ""), "language": job.get("language", ""), "style": job.get("style", {}),
            "units": job["units"], "clips": job["clips"], "renders": renders}


@app.post("/api/jobs/{job_id}/render/{index}")
def render(job_id: str, index: int, body: dict):
    # render one clip using exactly the units the user left ticked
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
    job["renders"][index] = {"status": "rendering", "progress": 0.0, "message": "Queued..."}
    threading.Thread(target=run_render, args=(job_id, index, ids), daemon=True).start()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/clip/{index}")
def clip_file(job_id: str, index: int, download: int = 0):
    job = JOBS.get(job_id)
    render = job["renders"].get(index) if job else None
    if not render or render["status"] != "done":
        raise HTTPException(404, "This clip has not been rendered yet.")
    if download:
        return FileResponse(render["file"], media_type="video/mp4", filename=f"clip_{index + 1}.mp4")
    return FileResponse(render["file"], media_type="video/mp4")


@app.post("/api/jobs/{job_id}/save/{index}")
def save_clip(job_id: str, index: int):
    # copy the finished clip into ~/Downloads/Auto Clipper and show it in Finder (works inside the desktop window)
    job = JOBS.get(job_id)
    render = job["renders"].get(index) if job else None
    if not render or render["status"] != "done":
        raise HTTPException(404, "This clip has not been rendered yet.")
    folder = os.path.join(os.path.expanduser("~/Downloads"), "Auto Clipper")
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"clip_{job_id[:4]}_{index + 1}.mp4")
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
