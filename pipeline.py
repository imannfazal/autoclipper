# pipeline.py - all the logic: transcribe, find the best clips, render 9:16 clips with captions
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request

import numpy as np

# folder that holds bundled files (fonts); differs when running as a packaged app
BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------- settings

DEFAULTS = {
    "num_clips": 3,                  # how many clips to find
    "min_seconds": 20,               # shortest clip
    "max_seconds": 50,               # longest clip
    "language": "auto",              # "auto", "en", "ur", ...
    "instructions": "Prefer moments with a strong opinion, a surprising fact, or a story with a payoff.",
    "llm_model": "qwen2.5:7b",       # any model you have pulled in Ollama
    "whisper_model": "auto",         # auto = large-v3 on GPU, small on CPU
    "max_candidates": 40,            # how many candidate clips the LLM scores
    "face_tracking": True,
    "output": "edited",              # "edited" = finished 9:16 clip with layers; "cut" = clean cut only (original size, no editing)
    "framing": "auto",               # auto = face crop, but whole frame when no face / text would be cut; crop; fit
    "hook": True,                    # show an on-screen hook headline at the start of each clip
    "hook_seconds": 2.5,             # how long the hook stays (includes the quick pop-in and fade-out)
    "hook_color": "3B5BFF",          # colour of the punchy second line
    "hook_size": 120,                # size of the second line (the first line is a bit smaller)
    "effects": "auto",               # auto = match the video's tone, or calm / medium / high / off
    "captions": True,
    "caption_size": 66,
    "caption_words_per_line": 3,
    "caption_uppercase": False,
    "caption_color": "FFFFFF",       # RGB hex
    "clarity": 60,                   # 0 to 100: local contrast ("pop")
    "contrast": 10,                  # -100 to 100
    "saturation": 10,                # -100 to 100
    "brightness": 0,                 # -100 to 100
    "vignette": 20,                  # 0 to 100: darkened corners
    "caption_stroke": 1.0,           # outline thickness multiplier (0 = none)
    "hook_y": 0.56,                  # vertical position of the hook (0 top, 1 bottom)
    "caption_font": "poppins",       # see CAPTION_FONTS
    "caption_stroke_color": "000000",
    "caption_bg": False,             # rounded box behind the text
    "caption_bg_color": "000000",
    "caption_bg_opacity": 65,        # 0 to 100
    "caption_shadow": 0,             # 0 to 100: soft drop shadow
    "caption_anim": "none",          # "none" or "pop" (each caption line pops in)
    "caption_highlight": False,      # colour the word being spoken (off = plain white captions)
    "highlight_color": "FFE500",     # colour used when caption_highlight is on
    "caption_margin_bottom": 450,    # pixels from the bottom of the 1920px frame
}

# the settings the editor can change after a clip has been cut (they only affect the finishing layers)
STYLE_KEYS = ["clarity", "contrast", "saturation", "brightness", "vignette", "captions", "caption_size",
              "caption_words_per_line", "caption_uppercase", "caption_highlight", "highlight_color", "caption_color",
              "caption_margin_bottom", "caption_stroke", "caption_font", "caption_stroke_color",
              "caption_bg", "caption_bg_color", "caption_bg_opacity", "caption_shadow", "caption_anim", "hook_seconds", "hook_color", "hook_size", "hook_y"]

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
PAD_BEFORE, PAD_AFTER = 0.08, 0.15   # small padding so cuts never clip a word

DANGLING = {"to", "and", "the", "a", "an", "of", "that", "but", "or", "with", "for", "in", "so", "because",
            "is", "are", "was", "if", "as", "trying", "whether", "like", "from", "where", "when", "what",
            "how", "my", "your", "about", "into", "on", "at", "by", "than", "then", "even", "while",
            "though", "which", "who", "not", "also"}
BAD_START = {"and", "but", "because", "which", "then", "also", "or"}
STARTERS = {"and", "but", "so", "because", "now", "then", "okay", "whether", "if", "when", "which", "or"}
SENT_END = re.compile(r'[.!?؟۔]["\')]?$')
PUNCT = re.compile(r'[,.!?؟۔]["\')]?$')


class PipelineError(Exception):
    """An error with a message that is safe and useful to show to the user."""


# ---------------------------------------------------------------- ffmpeg

def find_ffmpeg():
    # use ffmpeg from PATH if it exists, otherwise the copy bundled with imageio-ffmpeg
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise PipelineError("FFmpeg was not found. Install it from https://ffmpeg.org or run: pip install imageio-ffmpeg")


def extract_audio(video_path, ff):
    # decode the audio to 16 kHz mono float samples (what Whisper expects)
    proc = subprocess.run(
        [ff, "-loglevel", "error", "-i", video_path, "-vn", "-f", "s16le", "-ac", "1", "-ar", "16000", "-"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise PipelineError("Could not read audio from this video. Is the file a valid video with sound?")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


# ---------------------------------------------------------------- transcription

def transcribe(audio, language, model_name, progress):
    # speech to text with a timestamp for every word; uses the GPU if it works, otherwise the CPU
    from faster_whisper import WhisperModel
    try:
        import ctranslate2
        has_gpu = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_gpu = False

    auto = model_name in (None, "", "auto")
    attempts = []
    if has_gpu:
        attempts.append(("cuda", "float16", "large-v3" if auto else model_name))
    attempts.append(("cpu", "int8", "small" if auto else model_name))

    lang = None if language in (None, "", "auto") else language
    duration = len(audio) / 16000.0
    last_error = None
    for device, compute, name in attempts:
        try:
            progress(0.02, f"Loading speech model '{name}' on {device} (first run downloads it)...")
            model = WhisperModel(name, device=device, compute_type=compute)
            progress(0.05, f"Transcribing on {device}...")
            segments, info = model.transcribe(audio, word_timestamps=True, vad_filter=True, language=lang)
            words = []
            for seg in segments:
                for w in seg.words:
                    words.append({"w": w.word.strip(), "s": float(w.start), "e": float(w.end)})
                progress(0.05 + 0.40 * min(1.0, seg.end / max(duration, 1)), f"Transcribing... {seg.end:.0f}s of {duration:.0f}s")
            return [w for w in words if w["w"]], info.language
        except Exception as e:  # GPU libraries are often missing; fall through to the CPU attempt
            last_error = e
    raise PipelineError(f"Transcription failed: {last_error}")


# ---------------------------------------------------------------- units (sentence-like pieces)

def build_units(words, max_unit=8.0, min_unit=1.5):
    # group words into short natural phrases: split at punctuation or pauses, split long runs at their best pause
    def split_long(ws):
        if ws[-1]["e"] - ws[0]["s"] <= max_unit or len(ws) < 8:
            return [ws]
        mid = len(ws) / 2
        best_k, best_score = None, -1e9
        for k in range(3, len(ws) - 3):
            score = ws[k]["s"] - ws[k - 1]["e"]
            if PUNCT.search(ws[k - 1]["w"]):
                score += 0.25
            if ws[k]["w"].lower().strip(",.") in STARTERS:
                score += 0.15
            score -= 0.004 * abs(k - mid)
            if score > best_score:
                best_k, best_score = k, score
        return split_long(ws[:best_k]) + split_long(ws[best_k:])

    runs, cur = [], []
    for k, w in enumerate(words):
        cur.append(w)
        nxt = words[k + 1] if k + 1 < len(words) else None
        if nxt is None or SENT_END.search(w["w"]) or nxt["s"] - w["e"] > 0.5:
            runs.append(cur)
            cur = []

    pieces = [u for r in runs for u in split_long(r)]
    merged = []
    for u in pieces:
        if merged and (u[-1]["e"] - u[0]["s"]) < min_unit:
            merged[-1] = merged[-1] + u
        else:
            merged.append(u)

    return [
        {"id": i, "start": u[0]["s"], "end": u[-1]["e"], "text": " ".join(x["w"] for x in u), "words": u}
        for i, u in enumerate(merged)
    ]


# ---------------------------------------------------------------- cut geometry and boundary checks

def build_segments(units, ids):
    # merge consecutive unit ids into continuous (start, end, ids) segments, padded but never into skipped speech
    groups = []
    for i in sorted(set(ids)):
        if groups and i == groups[-1][-1] + 1:
            groups[-1].append(i)
        else:
            groups.append([i])
    segs = []
    for g in groups:
        first, last = units[g[0]], units[g[-1]]
        lo, hi = first["start"] - PAD_BEFORE, last["end"] + PAD_AFTER
        if g[0] > 0:
            lo = max(lo, units[g[0] - 1]["end"])
        if g[-1] < len(units) - 1:
            hi = min(hi, units[g[-1] + 1]["start"])
        lo, hi = min(lo, first["start"]), max(hi, last["end"])
        segs.append((max(0.0, lo), hi, g))
    return segs


def clip_duration(units, ids):
    return sum(hi - lo for lo, hi, _ in build_segments(units, ids))


def first_word(units, i):
    return units[i]["words"][0]["w"].lower().strip(",.?!")


def last_word(units, i):
    return units[i]["words"][-1]["w"].lower().strip(",.?!")


def natural_end(units, i, gap):
    # True if unit i ends at a real pause or the end of a sentence, so cutting there will not chop a sentence
    if i >= len(units) - 1:
        return True
    pause = units[i + 1]["words"][0]["s"] - units[i]["words"][-1]["e"]
    return pause >= gap or bool(SENT_END.search(units[i]["words"][-1]["w"]))


def clean_start(units, i, gap):
    return i == 0 or natural_end(units, i - 1, gap)


def bad_boundary(units, ids, gap=0.15):
    # describe the problem if any segment starts or ends mid-sentence; empty string means the cuts are clean
    for _, _, g in build_segments(units, ids):
        if first_word(units, g[0]) in BAD_START:
            return f"a segment starts mid-thought with '{first_word(units, g[0])}'"
        if not clean_start(units, g[0], gap):
            return "a segment starts in the middle of a sentence"
        if last_word(units, g[-1]) in DANGLING:
            return f"a segment ends on the dangling word '{last_word(units, g[-1])}'"
        if not natural_end(units, g[-1], gap):
            return "a segment ends in the middle of a sentence"
    return ""


def script_with_cuts(units, ids):
    # the clip as plain text, with [CUT] wherever speech in the middle is removed
    return "  [CUT]  ".join(" ".join(units[i]["text"] for i in g) for _, _, g in build_segments(units, ids))


# ---------------------------------------------------------------- local LLM (Ollama)

def _ollama_get(path, timeout=3):
    with urllib.request.urlopen(OLLAMA_URL + path, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_status(model):
    # where the local-AI helper stands: installed? running? model downloaded?
    installed = bool(shutil.which("ollama")) or os.path.exists("/Applications/Ollama.app")
    running, has_model = False, False
    try:
        names = {m.get("name", "") for m in _ollama_get("/api/tags").get("models", [])}
        running = True
        has_model = model in names or f"{model}:latest" in names
    except Exception:
        pass
    return {"installed": installed or running, "running": running, "model": has_model}


def start_ollama():
    # try to launch Ollama (the Mac app if present, otherwise the command line server)
    try:
        if sys.platform == "darwin" and os.path.exists("/Applications/Ollama.app"):
            subprocess.Popen(["open", "-a", "Ollama"])
        else:
            subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        return False
    import time
    for _ in range(25):
        time.sleep(1)
        try:
            _ollama_get("/api/tags")
            return True
        except Exception:
            pass
    return False


def pull_model(model, progress):
    # download a model through Ollama's API, reporting progress; blocks until finished
    body = json.dumps({"model": model, "stream": True}).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/pull", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for line in r:
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                if ev.get("error"):
                    raise PipelineError("Model download failed: " + str(ev["error"]))
                total, done = ev.get("total"), ev.get("completed")
                if total and done is not None:
                    progress(done / total, f"Downloading AI model... {100 * done / total:.0f}% ({total / 1e9:.1f} GB)")
                else:
                    progress(0.0, ev.get("status", "Working..."))
    except urllib.error.URLError:
        raise PipelineError("Could not reach Ollama. Open the Ollama app and try again.")


def check_ollama(model):
    # make sure Ollama is running and has the model; try to start it once, with a friendly error otherwise
    st = ollama_status(model)
    if not st["running"]:
        if not st["installed"]:
            raise PipelineError("The AI helper (Ollama) is not installed yet. Install it free from ollama.com, then try again.")
        if not start_ollama():
            raise PipelineError("Ollama did not start. Open the Ollama app once, then try again.")
        st = ollama_status(model)
    if not st["model"]:
        raise PipelineError(f"The AI model '{model}' is not downloaded yet. Use the Download AI model button on the main screen.")


def ask_json(model, prompt, temperature=0.1):
    body = json.dumps({
        "model": model, "stream": False, "format": "json",
        "messages": [{"role": "user", "content": prompt}],
        "options": {"temperature": temperature, "num_ctx": 8192},
    }).encode()
    req = urllib.request.Request(OLLAMA_URL + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            content = json.loads(r.read())["message"]["content"]
        return json.loads(content)
    except urllib.error.URLError:
        raise PipelineError("Lost connection to Ollama while picking clips.")
    except Exception:
        return {}  # the model returned broken JSON; treat as "no answer"


def num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- clip picking

def make_candidates(units, min_s, max_s, max_candidates):
    # for every clean start, build one contiguous clip that ends cleanly and lands near the middle of the length range
    target = (min_s + max_s) / 2
    n = len(units)
    cands, used_gap = [], 0.3
    for gap in (0.3, 0.15, 0.0):          # relax the pause rule only if too few candidates exist
        used_gap, cands = gap, []
        for i in range(n):
            if first_word(units, i) in BAD_START or not clean_start(units, i, gap):
                continue
            best_j, best_diff = None, None
            for j in range(i, n):
                dur = units[j]["end"] - units[i]["start"]
                if dur > max_s:
                    break
                if dur >= min_s and last_word(units, j) not in DANGLING and natural_end(units, j, gap):
                    diff = abs(dur - target)
                    if best_diff is None or diff < best_diff:
                        best_j, best_diff = j, diff
            if best_j is not None:
                cands.append(list(range(i, best_j + 1)))
        if len(cands) >= 6:
            break
    if len(cands) > max_candidates:
        step = len(cands) / max_candidates
        cands = [cands[int(k * step)] for k in range(max_candidates)]
    return cands, used_gap


def score_clip(units, ids, cfg):
    # ask the LLM to grade a finished clip, aware of where the cuts are
    prompt = f"""You are a strict short-form video editor. A stranger will watch this clip with no other context. [CUT] marks where speech was removed.
Viewer preference: {cfg['instructions']}

Script:
<<<
{script_with_cuts(units, ids)}
>>>

Score each from 1 to 10 (be harsh, most clips deserve 4 to 7):
- hook: does the first sentence grab attention on its own?
- standalone: could a stranger understand the whole point with no outside context?
- coherence: does the speech flow naturally, with no missing step and no reference to removed or earlier content?
- payoff: does it end on a complete, satisfying thought? A clip that stops mid-sentence, trails off in a list, or ends on a setup scores 1 to 3.
Also give a short title (max 6 words).
Return JSON only: {{"hook": n, "standalone": n, "coherence": n, "payoff": n, "title": "...", "problem": "<one sentence, empty if none>"}}"""
    r = ask_json(cfg["llm_model"], prompt)
    out = {k: num(r.get(k)) for k in ("hook", "standalone", "coherence", "payoff")}
    out["title"] = str(r.get("title", "Clip"))[:80]
    out["problem"] = str(r.get("problem", ""))
    return out


def make_clip(units, ids, s, span):
    total = s["hook"] + s["standalone"] + s["coherence"] + s["payoff"]
    return {
        "ids": list(ids), "span": span, "title": s["title"], "problem": s["problem"],
        "duration": clip_duration(units, ids), "total": total, "score": round(total / 4, 1),
        "scores": {k: s[k] for k in ("hook", "standalone", "coherence", "payoff")},
        "verified": s["standalone"] >= 7 and s["coherence"] >= 7 and s["payoff"] >= 6,
    }


def try_trim(units, clip, cfg):
    # ask the LLM for up to 3 filler/tangent units to cut from the middle; keep the cut only if quality holds
    ids = clip["ids"]
    if len(ids) < 5:
        return clip
    lines = "\n".join(f"[{i}] ({units[i]['end'] - units[i]['start']:.1f}s) {units[i]['text']}" for i in ids)
    prompt = f"""You are a short-form video editor making a clip tighter and more precise.
Below are the units of a clip. Pick up to 3 units from the MIDDLE that are filler, repetition, a tangent, or an interruption (for example a host saying 'right' or 'you spoke well'), and that can be removed without breaking the flow. Never pick the first or last unit. If nothing can be safely removed, return an empty list.
Return JSON only: {{"remove": [list of integers]}}

{lines}"""
    r = ask_json(cfg["llm_model"], prompt)
    raw = r.get("remove", []) if isinstance(r.get("remove", []), list) else []
    drop = {int(i) for i in raw if str(i).lstrip("-").isdigit()} & set(ids[1:-1])
    if not drop or len(drop) > 3:
        return clip
    new_ids = [i for i in ids if i not in drop]
    if clip_duration(units, new_ids) < cfg["min_seconds"] * 0.8 or bad_boundary(units, new_ids):
        return clip
    s = score_clip(units, new_ids, cfg)
    if s["standalone"] >= 7 and s["coherence"] >= 7 and s["coherence"] >= clip["scores"]["coherence"] - 1:
        return make_clip(units, new_ids, s, clip["span"])
    return clip


def pick_clips(units, cfg, progress):
    # build clean candidates, score them with the LLM, keep the best non-overlapping ones, then trim filler
    total = units[-1]["end"] if units else 0
    min_s = min(cfg["min_seconds"], total * 0.5)
    cfg = dict(cfg, min_seconds=min_s)
    cands, _ = make_candidates(units, min_s, cfg["max_seconds"], int(cfg["max_candidates"]))
    if not cands:
        raise PipelineError("No clean clip fits that length range. Try a lower minimum or a higher maximum length.")

    scored = []
    for k, ids in enumerate(cands, 1):
        progress(0.45 + 0.45 * k / len(cands), f"Judging candidate clips... {k}/{len(cands)}")
        s = score_clip(units, ids, cfg)
        scored.append(make_clip(units, ids, s, [ids[0], ids[-1]]))

    scored.sort(key=lambda c: (c["verified"], c["total"]), reverse=True)
    selected, used = [], set()
    for c in scored:
        if used & set(c["ids"]):
            continue
        selected.append(c)
        used |= set(c["ids"])
        if len(selected) == int(cfg["num_clips"]):
            break

    progress(0.92, "Trimming filler from the best clips...")
    return [try_trim(units, c, cfg) for c in selected]


# ---------------------------------------------------------------- rendering

class FaceFinder:
    """Finds the speaker's face. Uses OpenCV's neural face detector (handles turned heads and profiles) on three overlapping
    square windows so a wide frame is not squashed; falls back to the classic cascades (front and side views) if the model is missing."""

    def __init__(self):
        import cv2
        self.net = None
        proto = os.path.join(BASE, "models", "deploy.prototxt")
        model = os.path.join(BASE, "models", "res10_300x300_ssd_iter_140000.caffemodel")
        try:
            if os.path.exists(proto) and os.path.exists(model) and hasattr(cv2.dnn, "readNetFromCaffe"):
                self.net = cv2.dnn.readNetFromCaffe(proto, model)
        except Exception:
            self.net = None
        self.haar = []
        try:
            folder = getattr(getattr(cv2, "data", None), "haarcascades", "")
            for name in ("haarcascade_frontalface_default.xml", "haarcascade_profileface.xml"):
                c = cv2.CascadeClassifier(os.path.join(folder, name))
                if not c.empty():
                    self.haar.append(c)
        except Exception:
            self.haar = []
        self.kind = "neural" if self.net is not None else ("cascade" if self.haar else "none")
        self.available = self.kind != "none"

    def _neural(self, frame):
        import cv2
        h, w = frame.shape[:2]
        s = min(h, w)
        longest = max(h, w)
        offsets = [0] if longest <= s * 1.2 else [0, (longest - s) // 2, longest - s]
        found = []
        for off in offsets:
            x, y = (off, 0) if w >= h else (0, off)
            win = frame[y:y + s, x:x + s]
            self.net.setInput(cv2.dnn.blobFromImage(cv2.resize(win, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)))
            for d in self.net.forward()[0, 0]:
                if float(d[2]) >= 0.5:
                    x1, y1, x2, y2 = d[3] * s + x, d[4] * s + y, d[5] * s + x, d[6] * s + y
                    if (x2 - x1) >= 0.03 * h and (x2 - x1) <= 0.95 * s:
                        found.append((float(d[2]), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        return found

    def _cascade(self, frame):
        import cv2
        h, w = frame.shape[:2]
        scale = 480.0 / w
        gray = cv2.equalizeHist(cv2.cvtColor(cv2.resize(frame, (480, int(h * scale))), cv2.COLOR_BGR2GRAY))
        found = []
        for c in self.haar:
            for flip in (False, True):
                g = cv2.flip(gray, 1) if flip else gray
                for (x, y, fw, fh) in c.detectMultiScale(g, 1.1, 3, minSize=(32, 32)):
                    cx = (480 - (x + fw / 2)) if flip else (x + fw / 2)
                    found.append((0.5, cx / scale, (y + fh / 2) / scale, fw / scale, fh / scale))
        return found

    def find(self, frame, prev_cx=None):
        # returns {"cx", "cy", "w", "h"} for the speaker's face, or None. With several faces it prefers the one nearest the last position.
        faces = self._neural(frame) if self.net is not None else (self._cascade(frame) if self.haar else [])
        if not faces:
            return None
        biggest = max(f[3] * f[4] for f in faces)
        faces = [f for f in faces if f[3] * f[4] >= 0.4 * biggest]
        if prev_cx is not None:
            best = min(faces, key=lambda f: abs(f[1] - prev_cx))
        else:
            best = max(faces, key=lambda f: f[0] * f[3] * f[4])
        return {"cx": best[1], "cy": best[2], "w": best[3], "h": best[4]}


def text_lines(frame):
    # find text-like lines in a frame: character-sized strokes joined into rows. Returns [(x, y, w, h)] in a 640-wide copy, and the scale used
    import cv2
    h, w = frame.shape[:2]
    sw = 640
    sc = sw / float(w)
    gray = cv2.cvtColor(cv2.resize(frame, (sw, max(1, int(h * sc))), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 80, 200)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(edges, connectivity=8)
    keep = np.zeros(edges.shape, np.uint8)
    chars = []                                                         # character-sized strokes only: long edges (stripes, borders) are dropped
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if 3 <= bw <= 34 and 5 <= bh <= 34 and area >= 6:
            keep[labels == i] = 255
            chars.append((cents[i][0], cents[i][1], bh))
    if len(chars) < 4:
        return [], sc
    rows = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 3)))
    contours, _ = cv2.findContours(rows, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    carr = np.array(chars)
    lines = []
    for c in contours:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 40 or bh < 8 or bh > 45 or bw / float(bh) < 2.5:
            continue
        inside = carr[(carr[:, 0] >= x) & (carr[:, 0] <= x + bw) & (carr[:, 1] >= y) & (carr[:, 1] <= y + bh)]
        if len(inside) < 5:
            continue
        med = float(np.median(inside[:, 2]))
        if np.mean(np.abs(inside[:, 2] - med) <= 0.45 * med) < 0.6:    # letters in a line have similar heights
            continue
        lines.append((x, y, bw, bh))
    return lines, sc


def text_outside_crop(frame, x0, x1):
    # True if text-like graphics (a reference box, a lower third, burned-in subtitles) sit where the 9:16 crop [x0, x1] would cut them off
    lines, sc = text_lines(frame)
    a, b = x0 * sc, x1 * sc
    outside_w, count = 0.0, 0
    for x, y, bw, bh in lines:
        out = max(0.0, min(bw, a - x)) + max(0.0, min(bw, (x + bw) - b))
        if out > 0.35 * bw:                                            # a good part of this line is outside the crop
            outside_w += out
            count += 1
    return (count >= 2 and outside_w >= 0.10 * 640) or outside_w >= 0.20 * 640


def _runs(flags):
    # lengths of consecutive True runs as (start, length)
    runs, start = [], None
    for i, f in enumerate(list(flags) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            runs.append((start, i - start))
            start = None
    return runs


def analyze_segment(cap, finder, start_f, n, fps, src_w, src_h, crop_w, framing, use_faces):
    # one pass over a segment: where is the face, is anything unsafe to crop, and which layout (0 = face crop, 1 = whole frame) per frame
    import cv2
    step = max(1, int(round(fps * 0.2)))                      # look about 5 times a second
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    idx, cxs, risks = [], [], []
    prev_cx, k = None, 0
    while k < n:
        ok, frame = cap.read()
        if not ok:
            break
        det = finder.find(frame, prev_cx) if (use_faces and finder.available and framing != "fit") else None
        cx = det["cx"] if det else None
        if cx is not None:
            prev_cx = cx
        risk = False
        if framing == "auto":
            wc = min(max(cx if cx is not None else src_w / 2.0, crop_w / 2.0), src_w - crop_w / 2.0)
            risk = text_outside_crop(frame, wc - crop_w / 2.0, wc + crop_w / 2.0)
        idx.append(k); cxs.append(np.nan if cx is None else cx); risks.append(risk)
        for _ in range(step - 1):
            k += 1
            if k >= n or not cap.grab():
                break
        k += 1
    if not idx:
        return np.full(n, src_w / 2.0), np.zeros(n, np.uint8), {"fit_fraction": 0.0, "face_fraction": 0.0}
    idx = np.array(idx); cx = np.array(cxs, float); risk = np.array(risks, bool)

    # short detector dropouts (up to 1 second) keep the last known position
    face = ~np.isnan(cx)
    held = cx.copy()
    gap = 0
    for i in range(len(cx)):
        if face[i]:
            gap = 0
        elif i > 0 and not np.isnan(held[i - 1]) and gap < 5:
            held[i] = held[i - 1]; gap += 1
    has_face = ~np.isnan(held)

    if framing == "fit":
        fit = np.ones(len(idx), bool)
    elif framing == "crop":
        fit = np.zeros(len(idx), bool)
    else:
        persistent = np.zeros(len(idx), bool)                  # text must stay for 3 looks in a row (0.6 s) to count
        for st, ln in _runs(risk):
            if ln >= 3:
                persistent[st:st + ln] = True
        clamped = np.clip(np.nan_to_num(held, nan=src_w / 2.0), crop_w / 2.0, src_w - crop_w / 2.0)
        cannot_center = has_face & (np.abs(np.nan_to_num(held) - clamped) > 0.2 * crop_w)
        fit = (~has_face) | persistent | cannot_center
        if len(fit) >= 5:                                      # smooth out flicker: median of 5, then no layout lasts under 1 second
            pad = np.pad(fit.astype(int), 2, mode="edge")
            fit = np.array([np.median(pad[i:i + 5]) >= 1 for i in range(len(fit))])
        for st, ln in _runs(fit):
            if ln < 5 and len(fit) > ln:
                fit[st:st + ln] = False
        for st, ln in _runs(~fit):
            if ln < 5 and len(fit) > ln and st > 0:
                fit[st:st + ln] = True

    frames = np.arange(n)
    nearest = np.clip(np.searchsorted(idx, frames, side="right") - 1, 0, len(idx) - 1)
    modes = fit[nearest].astype(np.uint8)
    known = ~np.isnan(held)
    if known.any():
        centers = np.interp(frames, idx[known], held[known])
        win = int(fps * 0.5) | 1                               # half a second of smoothing keeps the face centred without jitter
        centers = np.convolve(np.pad(centers, (win // 2, win // 2), mode="edge"), np.ones(win) / win, mode="valid")
    else:
        centers = np.full(n, src_w / 2.0)
    centers = np.clip(centers, crop_w / 2.0, src_w - crop_w / 2.0)
    return centers, modes, {"fit_fraction": float(modes.mean()), "face_fraction": float(has_face.mean())}


def compose_fill(frame, cx, z, crop_w, crop_h, W, H):
    # the 9:16 face crop (with optional zoom)
    import cv2
    src_h, src_w = frame.shape[:2]
    cw, ch = min(src_w, int(crop_w / z)), min(src_h, int(crop_h / z))
    x0 = int(max(0, min(src_w - cw, cx - cw / 2)))
    y0 = (src_h - ch) // 2
    return cv2.resize(frame[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_CUBIC)


def compose_fit(frame, cx, W, H):
    # the whole frame, uncropped, in the middle of a 9:16 canvas over a blurred, darkened copy of itself
    import cv2
    src_h, src_w = frame.shape[:2]
    bg_w = min(src_w, int(round(src_h * W / float(H))))
    bx = int(max(0, min(src_w - bg_w, cx - bg_w / 2)))
    small = cv2.GaussianBlur(cv2.resize(frame[:, bx:bx + bg_w], (W // 8, H // 8), interpolation=cv2.INTER_AREA), (0, 0), 5)
    out = (cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR) * 0.55).astype(np.uint8)
    fg_h = int(round(src_h * W / float(src_w)))
    if fg_h >= H:                                              # tall source: fit by height instead
        fg_w = int(round(src_w * H / float(src_h)))
        fg = cv2.resize(frame, (fg_w, H), interpolation=cv2.INTER_AREA)
        x0 = (W - fg_w) // 2
        out[:, max(0, x0):max(0, x0) + min(W, fg_w)] = fg[:, max(0, -x0):max(0, -x0) + min(W, fg_w)]
        return out
    fg = cv2.resize(frame, (W, fg_h), interpolation=cv2.INTER_AREA if src_w > W else cv2.INTER_CUBIC)
    y0 = (H - fg_h) // 2
    out[y0:y0 + fg_h] = fg
    return out


# how strong each effect is for each energy level (calm talks get almost nothing, hype videos get the full set)
FX_PRESETS = {
    "off":    {"flash": 0.0,  "alt_zoom": 1.0,  "push": 0.0,  "bump": 0.0,  "sfx": 0.0,  "whoosh": False, "pop": False},
    "calm":   {"flash": 0.0,  "alt_zoom": 1.05, "push": 0.03, "bump": 0.05, "sfx": 0.0,  "whoosh": False, "pop": False},
    "medium": {"flash": 0.2,  "alt_zoom": 1.08, "push": 0.04, "bump": 0.08, "sfx": 0.10, "whoosh": True,  "pop": True},
    "high":   {"flash": 0.55, "alt_zoom": 1.12, "push": 0.05, "bump": 0.12, "sfx": 0.15, "whoosh": True,  "pop": True},
}


def detect_style(units, cfg):
    # one cheap LLM call: read the start of the transcript and classify the video's tone and energy
    text = " ".join(u["text"] for u in units)[:2500]
    prompt = f"""Classify the tone of this video from a transcript excerpt.
energy must be one of:
- "calm": spiritual, religious, reflective, serious, or a slow educational talk
- "medium": conversational, interview, motivational, business advice
- "high": comedy, hype, gaming, fast sales, or very energetic delivery
Return JSON only: {{"theme": "<3 to 6 words>", "energy": "calm" or "medium" or "high"}}

Transcript:
{text}"""
    r = ask_json(cfg["llm_model"], prompt)
    energy = str(r.get("energy", "medium")).lower()
    return {"theme": str(r.get("theme", ""))[:60], "energy": energy if energy in ("calm", "medium", "high") else "medium"}


EMPHASIS = {"never", "always", "every", "nothing", "everything", "secret", "secrets", "only", "best", "worst",
            "free", "million", "billion", "hundred", "thousand", "crazy", "insane", "huge", "biggest", "guaranteed",
            "impossible", "boom", "stop", "warning", "mistake", "truth", "proven", "instantly", "zero", "double"}


def remap_words(units, segs):
    # move word times onto the shortened timeline; returns (words, start time of each segment)
    new_words, starts, offset = [], [], 0.0
    for lo, hi, group in segs:
        starts.append(offset)
        for i in group:
            for w in units[i]["words"]:
                if w["e"] <= lo or w["s"] >= hi:
                    continue
                new_words.append({"w": w["w"], "s": offset + max(w["s"], lo) - lo, "e": offset + min(w["e"], hi) - lo})
        offset += hi - lo
    return new_words, starts


def find_emphasis(new_words, min_gap=3.0):
    # times of words worth a zoom/pop: numbers and strong words, never closer together than min_gap seconds
    out, last = [], -99.0
    for w in new_words:
        t = re.sub(r"[^\w%]", "", w["w"].lower())
        if (re.search(r"\d", t) or t in EMPHASIS) and w["s"] - last >= min_gap and w["s"] > 0.8:
            out.append(w["s"])
            last = w["s"]
    return out


def zoom_factor(t, seg_i, seg_t, fx, emph):
    # camera zoom at time t: alternate wide/tight after each cut, slow push-in, and a quick bump on emphasised words
    z = fx["alt_zoom"] if seg_i % 2 == 1 else 1.0
    z *= 1.0 + fx["push"] * min(1.0, seg_t / 6.0)
    for et in emph:
        d = t - et
        if -0.05 <= d < 0.7:
            k = (d + 0.05) / 0.2 if d < 0.15 else 1 - (d - 0.15) / 0.55
            z *= 1 + fx["bump"] * max(0.0, min(1.0, k))
    return z


SR = 44100


def _whoosh(dur=0.45):
    # synthetic whoosh: noise through a low-pass filter that opens up, with a swell envelope
    n = int(SR * dur)
    noise = np.random.default_rng(7).standard_normal(n)
    t = np.linspace(0, 1, n)
    a = 1 - np.exp(-2 * np.pi * (250 + 5000 * t ** 2) / SR)
    out, y = np.zeros(n), 0.0
    for i in range(n):
        y += a[i] * (noise[i] - y)
        out[i] = y
    out *= np.sin(np.pi * t) ** 2
    return 0.9 * out / (np.max(np.abs(out)) + 1e-9)


def _pop(dur=0.22):
    # synthetic soft pop: a short sine with a falling pitch and fast decay
    t = np.arange(int(SR * dur)) / SR
    phase = 2 * np.pi * np.cumsum(700 * np.exp(-t * 6) + 300) / SR
    return 0.8 * np.sin(phase) * np.exp(-t * 22)


def mix_sfx(ff, audio_path, cut_times, emph_times, volume, out_wav, whoosh_on=True, pop_on=True):
    # decode the clip's speech, lay whooshes at the cuts and pops on emphasised words, write a stereo wav
    raw = subprocess.run([ff, "-loglevel", "error", "-i", audio_path, "-f", "s16le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True).stdout
    speech = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 2) / 32768.0
    sfx = np.zeros(len(speech), dtype=np.float32)

    def place(sound, start_t):
        s0 = int(start_t * SR)
        a, b = max(0, s0), min(len(sfx), s0 + len(sound))
        if b > a:
            sfx[a:b] += sound[a - s0:b - s0].astype(np.float32)

    whoosh, pop = _whoosh(), _pop()
    for ct in (cut_times if whoosh_on else []):
        place(whoosh, ct - 0.28)
    for et in (emph_times if pop_on else []):
        place(pop, et - 0.02)
    mixed = np.clip(speech + volume * sfx[:, None], -1.0, 1.0)
    import wave
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes((mixed * 32767).astype(np.int16).tobytes())


ARABIC_RE = re.compile("[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")


def _rgb(hex_rgb):
    h = hex_rgb.strip("#").ljust(6, "0")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _set_weight(font, weight):
    # set the weight of the variable Arabic font by axis name (the axis order differs between fonts)
    try:
        vals = []
        for a in font.get_variation_axes():
            name = a["name"].decode() if isinstance(a["name"], bytes) else str(a["name"])
            vals.append(max(a["minimum"], min(a["maximum"], weight)) if name.lower() == "weight" else a["default"])
        font.set_variation_by_axes(vals)
    except Exception:
        pass


class ColorGrade:
    """The video layer's adjustments (brightness, contrast, saturation, clarity, vignette), done on 8-bit frames for speed.
    The maths matches the browser preview: CSS brightness/contrast/saturate filters, an unsharp-mask clarity, a radial vignette."""

    def __init__(self, cfg, W, H):
        self.W, self.H = W, H
        b = 1 + float(cfg["brightness"]) / 200.0
        c = 1 + float(cfg["contrast"]) / 100.0 * 0.5
        self.s = 1 + float(cfg["saturation"]) / 100.0
        self.k = max(0.0, float(cfg["clarity"])) / 100.0 * 0.8
        self.v = max(0.0, min(1.0, float(cfg["vignette"]) / 100.0))
        x = np.arange(256) / 255.0
        y = (np.clip(x * b, 0, 1) - 0.5) * c + 0.5
        self.lut = (np.clip(y, 0, 1) * 255 + 0.5).astype(np.uint8)
        lw = np.array([0.072, 0.715, 0.213])                      # BGR luma weights
        self.sat_m = (self.s * np.eye(3) + (1 - self.s) * np.outer(np.ones(3), lw)).astype(np.float32)
        self.mask3 = None
        if self.v > 0:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
            mask = (255 * (1 - 0.75 * self.v * np.clip((r - 0.35) / 0.65, 0, 1))).astype(np.uint8)
            self.mask3 = np.ascontiguousarray(np.repeat(mask[:, :, None], 3, axis=2))
        self.active = bool(b != 1 or c != 1 or abs(self.s - 1) > 1e-3 or self.k > 0 or self.v > 0)

    def apply(self, frame):
        import cv2
        if not self.active:
            return frame
        out = cv2.LUT(frame, self.lut)
        if abs(self.s - 1) > 1e-3:
            out = cv2.transform(out, self.sat_m)
        if self.k > 0:
            small = cv2.resize(out, (self.W // 4, self.H // 4), interpolation=cv2.INTER_AREA)
            blur = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6.0 * self.W / 1080.0), (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            out = cv2.addWeighted(out, 1 + self.k, blur, -self.k, 0)
        if self.mask3 is not None:
            out = cv2.multiply(out, self.mask3, scale=1 / 255.0)
        return out


# fonts the captions can use: key -> (label, file in fonts/, weight for variable fonts or None)
CAPTION_FONTS = {
    "poppins":    ("Poppins", "Poppins-SemiBold.ttf", None),
    "montserrat": ("Montserrat", "Montserrat-Variable.ttf", 800),
    "anton":      ("Anton", "Anton-Regular.ttf", None),
    "bebas":      ("Bebas Neue", "BebasNeue-Regular.ttf", None),
    "oswald":     ("Oswald", "Oswald-Variable.ttf", 700),
    "barlow":     ("Barlow Condensed", "BarlowCondensed-Bold.ttf", None),
    "din":        ("DIN Condensed (Mac)", None, None),          # the Mac's own font if present, otherwise Barlow
}
_DIN = ["/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf", "/Library/Fonts/DIN Condensed Bold.ttf"]


def load_caption_font(key, size, rtl):
    # Urdu/Arabic always use Noto Sans Arabic (it joins letters correctly); Latin text uses the chosen font
    from PIL import ImageFont
    if rtl:
        f = ImageFont.truetype(os.path.join(BASE, "fonts", "NotoSansArabic.ttf"), size, layout_engine=ImageFont.Layout.RAQM)
        _set_weight(f, 600)
        return f
    _, file, weight = CAPTION_FONTS.get(key, CAPTION_FONTS["poppins"])
    if file is None:
        for path in _DIN:
            if os.path.exists(path):
                try:
                    return ImageFont.truetype(path, size)
                except Exception:
                    pass
        file, weight = "BarlowCondensed-Bold.ttf", None
    f = ImageFont.truetype(os.path.join(BASE, "fonts", file), size)
    if weight:
        _set_weight(f, weight)
    return f


class CaptionRenderer:
    """Draws captions straight onto video frames: font, colours, outline, optional box, shadow, highlight and pop-in."""

    def __init__(self, new_words, cfg, W, H):
        self.W, self.H = W, H
        self.n = max(1, int(cfg["caption_words_per_line"]))
        self.size = int(cfg["caption_size"])
        self.upper = bool(cfg["caption_uppercase"])
        self.white, self.hl = _rgb(cfg["caption_color"]), _rgb(cfg["highlight_color"])
        self.stroke_rgb = _rgb(cfg.get("caption_stroke_color", "000000"))
        self.margin = int(cfg["caption_margin_bottom"])
        self.highlight = bool(cfg["caption_highlight"])
        self.stroke = max(0.0, float(cfg.get("caption_stroke", 1.0)))
        self.bg = bool(cfg.get("caption_bg", False))
        self.bg_rgb = _rgb(cfg.get("caption_bg_color", "000000"))
        self.bg_alpha = max(0.0, min(100.0, float(cfg.get("caption_bg_opacity", 65)))) / 100.0
        self.shadow = max(0.0, min(100.0, float(cfg.get("caption_shadow", 0)))) / 100.0
        self.anim = cfg.get("caption_anim", "none")
        text = " ".join(w["w"] for w in new_words)
        self.rtl = bool(ARABIC_RE.search(text))          # Urdu / Arabic: right-to-left with a shaping-capable font
        self.font = load_caption_font(cfg.get("caption_font", "poppins"), self.size, self.rtl)
        self.words = []
        for w in new_words:
            t = w["w"].upper() if (self.upper and not self.rtl) else w["w"]
            self.words.append({"t": t, "s": w["s"], "e": w["e"]})
        # each word is shown (highlighted) from its start until the next word starts
        self.times = []
        for k, w in enumerate(self.words):
            nxt = self.words[k + 1]["s"] if k + 1 < len(self.words) and k + 1 < (k // self.n + 1) * self.n else w["e"] + 0.05
            self.times.append((w["s"], nxt))
        self.chunk_start = {k // self.n: self.words[k]["s"] for k in range(0, len(self.words), self.n)}
        self.last_key, self.last_band = None, None

    def _band(self, chunk_i, hi_i):
        # build the caption image for one chunk of words with word hi_i highlighted: returns (y0, premultiplied rgb, alpha)
        from PIL import Image, ImageDraw, ImageFilter
        chunk = self.words[chunk_i * self.n:(chunk_i + 1) * self.n]
        space = self.font.getlength(" ") + self.size * 0.08
        widths = [self.font.getlength(w["t"]) for w in chunk]
        max_w = self.W - 120 - (self.size * 0.6 if self.bg else 0)
        lines, cur, cur_w = [], [], 0.0
        for k, wd in enumerate(widths):                  # greedy wrap into lines
            if cur and cur_w + space + wd > max_w:
                lines.append(cur)
                cur, cur_w = [], 0.0
            cur.append(k)
            cur_w += wd + (space if len(cur) > 1 else 0)
        if cur:
            lines.append(cur)
        asc, desc = self.font.getmetrics()
        line_h = int((asc + desc) * 1.08)
        sw = int(round(self.size / 26.0 * self.stroke))   # outline thickness
        pad = sw + 6 + (int(self.size * 0.30) if self.bg else 0) + int(self.size * 0.25 * self.shadow)
        band_h = line_h * len(lines) + 2 * pad
        img = Image.new("RGBA", (self.W, band_h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)

        def positions():
            for li, line in enumerate(lines):
                total = sum(widths[k] for k in line) + space * (len(line) - 1)
                x = (self.W - total) / 2
                for k in (list(reversed(line)) if self.rtl else line):     # right-to-left languages read from the right
                    yield li, k, x, pad + li * line_h
                    x += widths[k] + space

        if self.bg:                                       # rounded box behind each line
            for li, line in enumerate(lines):
                total = sum(widths[k] for k in line) + space * (len(line) - 1)
                px = self.size * 0.32
                box = [(self.W - total) / 2 - px, pad + li * line_h + self.size * 0.04, (self.W + total) / 2 + px, pad + (li + 1) * line_h - self.size * 0.02]
                dr.rounded_rectangle(box, radius=self.size * 0.3, fill=self.bg_rgb + (int(255 * self.bg_alpha),))
        if self.shadow > 0:                               # soft drop shadow under the text
            layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ld = ImageDraw.Draw(layer)
            for li, k, x, y in positions():
                ld.text((x, y + self.size * 0.05), chunk[k]["t"], font=self.font, fill=(0, 0, 0, 255), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
            layer = layer.filter(ImageFilter.GaussianBlur(max(1.0, self.size * 0.06 * self.shadow)))
            layer.putalpha(layer.getchannel("A").point(lambda v: int(min(255, v * self.shadow * 1.4))))
            img = Image.alpha_composite(img, layer)
            dr = ImageDraw.Draw(img)
        for li, k, x, y in positions():
            color = self.hl if (self.highlight and k == hi_i) else self.white
            dr.text((x, y), chunk[k]["t"], font=self.font, fill=color + (255,), stroke_width=sw, stroke_fill=self.stroke_rgb + (255,))
        arr = np.asarray(img).astype(np.float32)
        alpha = arr[:, :, 3:4] / 255.0
        y0 = max(0, self.H - self.margin - band_h)
        return y0, arr[:, :, :3] * alpha, alpha

    def apply(self, frame, t):
        # blend the caption for time t onto a BGR frame (in place) and return it
        import cv2
        key = None
        for k, (s0, e0) in enumerate(self.times):
            if s0 <= t < e0:
                key = (k // self.n, k % self.n)
                break
        if key is None:
            return frame
        if key != self.last_key:
            self.last_key, self.last_band = key, self._band(*key)
        y0, pm, a = self.last_band
        fade = 1.0
        if self.anim == "pop":
            age = t - self.chunk_start.get(key[0], t)
            if age < 0.16:                                  # each caption line pops in from 80% with a quick fade
                p = max(0.0, age / 0.16)
                scale, fade = 0.8 + 0.2 * (1 - (1 - p) ** 3), min(1.0, 0.25 + p)
                h0, w0 = pm.shape[:2]
                w1, h1 = max(1, int(w0 * scale)), max(1, int(h0 * scale))
                pm = cv2.resize(pm, (w1, h1), interpolation=cv2.INTER_AREA)
                a = cv2.resize(a, (w1, h1), interpolation=cv2.INTER_AREA)[:, :, None]
                y0 = y0 + (h0 - h1) // 2
        h, w = pm.shape[:2]
        x0 = (self.W - w) // 2
        y0 = max(0, min(self.H - h, y0))
        region = frame[y0:y0 + h, x0:x0 + w].astype(np.float32)
        frame[y0:y0 + h, x0:x0 + w] = (region * (1 - a * fade) + pm[:, :, ::-1] * fade).astype(np.uint8)
        return frame


def clean_hook(line1, line2, fallback_title=""):
    # keep the hook to at most 6 words total and tidy the text; fall back to the clip title if the AI gave nothing
    l1, l2 = " ".join(str(line1 or "").split()), " ".join(str(line2 or "").split())
    if not (l1 or l2):
        l2 = " ".join(fallback_title.split()[:5])
    words = (l1 + " | " + l2).split()
    out1, out2, seen, side = [], [], 0, 1
    for w in words:
        if w == "|":
            side = 2
            continue
        if seen >= 6:
            break
        (out1 if side == 1 else out2).append(w)
        seen += 1
    return {"line1": " ".join(out1)[:60], "line2": " ".join(out2)[:60]}


def make_hook(units, ids, clip, cfg):
    # ask the LLM for a short, truthful on-screen hook for this clip (2 to 6 words in two lines)
    script = " ".join(units[i]["text"] for i in ids)[:1800]
    prompt = f"""Write an on-screen hook headline for a short vertical video made from this script.

Rules:
- 2 to 6 words TOTAL, split into line1 (a short setup, 1 to 3 words) and line2 (the punchy key phrase, 1 to 3 words, written in ALL CAPS, shown in a bright colour).
- It must be TRUE to the script. Never promise or claim anything the speaker does not actually say. No fake urgency.
- It should make a stranger curious, or state the single most valuable idea, so they keep watching.
- Write it in the same language and script the speaker uses.
Style examples: line1 "Most People Get This Wrong", line2 "AVOID THIS" / line1 "Want Better Habits?", line2 "START HERE" / line1 "Nobody Tells You", line2 "THIS SECRET".

Script:
<<<
{script}
>>>
Return JSON only: {{"line1": "...", "line2": "..."}}"""
    r = ask_json(cfg["llm_model"], prompt, temperature=0.4)
    return clean_hook(r.get("line1"), r.get("line2"), clip.get("title", ""))


DIN_PATHS = ["/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf",
             "/Library/Fonts/DIN Condensed Bold.ttf"]


def _hook_font(rtl, size):
    # Latin: DIN Condensed from the Mac if installed (matches the reference style), else bundled Barlow Condensed
    from PIL import ImageFont
    if rtl:
        f = ImageFont.truetype(os.path.join(BASE, "fonts", "NotoSansArabic.ttf"), size, layout_engine=ImageFont.Layout.RAQM)
        _set_weight(f, 800)
        return f
    for path in DIN_PATHS:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.truetype(os.path.join(BASE, "fonts", "BarlowCondensed-Bold.ttf"), size)


class HookRenderer:
    """The hook headline: a white setup line over a bold coloured key phrase, with a quick pop-in and fade-out."""

    def __init__(self, line1, line2, cfg, W, H):
        from PIL import Image, ImageDraw
        self.W, self.H = W, H
        self.t0 = 0.05
        self.t1 = self.t0 + max(0.8, float(cfg["hook_seconds"]))
        rtl = bool(ARABIC_RE.search(line1 + " " + line2))
        big = int(cfg["hook_size"])
        lines = [(line1, int(big * 0.72), (255, 255, 255)), (line2, big, _rgb(cfg["hook_color"]))]
        lines = [(t, sz, col) for (t, sz, col) in lines if t.strip()]
        max_w = W - 140
        sized = []
        for text, size, col in lines:
            font = _hook_font(rtl, size)
            while font.getlength(text) > max_w and size > 40:      # shrink long lines so they always fit
                size -= 4
                font = _hook_font(rtl, size)
            asc, desc = font.getmetrics()
            sized.append((text, font, col, size, asc + desc))
        gap = 6
        pad = 24
        total_h = sum(h for *_, h in sized) + gap * (len(sized) - 1) + 2 * pad
        img = Image.new("RGBA", (W, total_h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(img)
        y = pad
        for text, font, col, size, h in sized:
            sw = max(4, size // 13)
            x = (W - font.getlength(text)) / 2
            dr.text((x, y + 5), text, font=font, fill=(0, 0, 0, 150), stroke_width=sw, stroke_fill=(0, 0, 0, 150))   # soft shadow
            dr.text((x, y), text, font=font, fill=col + (255,), stroke_width=sw, stroke_fill=(0, 0, 0, 255))
            y += h + gap
        arr = np.asarray(img).astype(np.float32)
        self.alpha = arr[:, :, 3:4] / 255.0
        self.premul = arr[:, :, :3] * self.alpha                  # premultiplied so resizing has no halo
        self.h = total_h
        self.cy = int(H * float(cfg.get("hook_y", 0.56)))            # default sits below the chin of a typical talking-head shot
        self.cache = {}

    def _scaled(self, s):
        import cv2
        k = round(s, 2)
        if k not in self.cache:
            if k >= 0.999:
                self.cache[k] = (self.premul, self.alpha)
            else:
                w, h = max(1, int(self.W * k)), max(1, int(self.h * k))
                pm = cv2.resize(self.premul, (w, h), interpolation=cv2.INTER_AREA)
                a = cv2.resize(self.alpha, (w, h), interpolation=cv2.INTER_AREA)
                self.cache[k] = (pm, a[:, :, None] if a.ndim == 2 else a)
        return self.cache[k]

    def apply(self, frame, t):
        # blend the hook onto a BGR frame (in place) while it is on screen
        if t < self.t0 or t > self.t1:
            return frame
        p = min(1.0, (t - self.t0) / 0.22)
        scale = 0.82 + 0.18 * (1 - (1 - p) ** 3)                  # pop in from 82% to 100%
        fade = min(1.0, (t - self.t0) / 0.12, (self.t1 - t) / 0.3)
        if fade <= 0:
            return frame
        pm, a = self._scaled(scale)
        h, w = pm.shape[:2]
        x0 = (self.W - w) // 2
        y0 = max(0, min(self.H - h, self.cy - h // 2))
        region = frame[y0:y0 + h, x0:x0 + w].astype(np.float32)
        blended = region * (1 - a * fade) + pm[:, :, ::-1] * fade           # rgb -> bgr
        frame[y0:y0 + h, x0:x0 + w] = blended.astype(np.uint8)
        return frame


def render_audio(ff, video_path, segs, out_path):
    # cut the same segments out of the audio, with 30 ms fades at each cut so there are no clicks
    parts, labels = [], ""
    for i, (lo, hi, _) in enumerate(segs):
        d = hi - lo
        f = min(0.03, d / 4)
        parts.append(f"[0:a]atrim=start={lo:.3f}:end={hi:.3f},asetpts=PTS-STARTPTS,"
                     f"afade=t=in:d={f:.3f},afade=t=out:st={d - f:.3f}:d={f:.3f}[a{i}]")
        labels += f"[a{i}]"
    parts.append(f"{labels}concat=n={len(segs)}:v=0:a=1[out]")
    proc = subprocess.run([ff, "-y", "-loglevel", "error", "-i", video_path, "-filter_complex", ";".join(parts),
                           "-map", "[out]", "-c:a", "aac", "-b:a", "192k", out_path], capture_output=True, text=True)
    if proc.returncode != 0:
        raise PipelineError("Audio cutting failed: " + proc.stderr[-300:])


def render_base(units, ids, video_path, job_dir, name, cfg, progress):
    # stage 1: cut the chosen units, crop to 9:16 around the face, add zoom/flash and sound effects.
    # No colour grade, captions or hook yet: those are separate layers added in stage 2. Returns {"base": path, "layers": {...}}
    import cv2
    ff = find_ffmpeg()
    segs = build_segments(units, ids)
    if not segs:
        raise PipelineError("Nothing is selected for this clip.")

    audio_path = os.path.join(job_dir, f"{name}_audio.m4a")
    base_path = os.path.join(job_dir, f"{name}_base.mp4")

    level = cfg.get("effects", "medium")
    fx = FX_PRESETS.get(level, FX_PRESETS["medium"])        # "auto" should already be resolved; medium is the safe fallback
    new_words, seg_starts = remap_words(units, segs)
    emph = find_emphasis(new_words) if (fx["bump"] > 0 or fx["pop"]) else []

    progress(0.02, "Cutting audio...")
    render_audio(ff, video_path, segs, audio_path)
    audio_in, audio_codec = os.path.basename(audio_path), ["-c:a", "copy"]
    if fx["sfx"] > 0 and (fx["whoosh"] or fx["pop"]):
        progress(0.03, "Adding sound effects...")
        mix_path = os.path.join(job_dir, f"{name}_mix.wav")
        mix_sfx(ff, audio_path, seg_starts[1:], emph, fx["sfx"], mix_path, fx["whoosh"], fx["pop"])
        audio_in, audio_codec = os.path.basename(mix_path), ["-c:a", "aac", "-b:a", "192k"]

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    src_w, src_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W, H = 1080, 1920
    target = W / H
    if src_w / src_h > target:
        crop_w, crop_h = int(src_h * target), src_h
    else:
        crop_w, crop_h = src_w, int(src_w / target)
    framing = cfg.get("framing", "auto") if cfg.get("framing") in ("auto", "crop", "fit") else "auto"
    if crop_w >= src_w:                                        # already 9:16 or narrower: nothing to crop
        framing = "crop"
    use_faces = bool(cfg["face_tracking"])
    finder = FaceFinder() if (use_faces and framing != "fit") else None
    if finder is None:
        finder = type("NoFinder", (), {"available": False, "kind": "off"})()
    if framing == "auto" and not finder.available:             # no way to find faces: a centred crop is safer than showing the whole frame everywhere
        framing = "crop"
    stats = {"fit": 0.0, "face": 0.0, "n": 0}

    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-i", audio_in, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", "-pix_fmt", "yuv420p"] + audio_codec + \
          ["-shortest", "-movflags", "+faststart", base_path]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, cwd=job_dir, stderr=subprocess.PIPE)

    total_frames = sum(int(round((hi - lo) * fps)) for lo, hi, _ in segs)
    done = 0
    try:
        for seg_i, (lo, hi, _) in enumerate(segs):
            start_f, n = int(round(lo * fps)), int(round((hi - lo) * fps))
            progress(0.05 + 0.93 * done / max(total_frames, 1), "Finding the speaker and checking the framing...")
            centers, modes, info = analyze_segment(cap, finder, start_f, n, fps, src_w, src_h, crop_w, framing, use_faces)
            stats["fit"] += info["fit_fraction"] * n; stats["face"] += info["face_fraction"] * n; stats["n"] += n
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            fade_left, prev_mode = 0, None
            for k in range(n):
                ok, frame = cap.read()
                if not ok:
                    break
                t = seg_starts[seg_i] + k / fps
                mode, cxk = int(modes[k]), centers[k]
                z = 1.0 if mode == 1 else zoom_factor(t, seg_i, k / fps, fx, emph)
                out = compose_fit(frame, cxk, W, H) if mode == 1 else compose_fill(frame, cxk, z, crop_w, crop_h, W, H)
                if prev_mode is not None and mode != prev_mode:
                    fade_left = 6                              # a quick cross-fade when the layout changes
                if fade_left > 0 and prev_mode is not None:
                    zo = 1.0 if prev_mode == 1 else zoom_factor(t, seg_i, k / fps, fx, emph)
                    old = compose_fit(frame, cxk, W, H) if prev_mode == 1 else compose_fill(frame, cxk, zo, crop_w, crop_h, W, H)
                    a_new = (7 - fade_left) / 7.0
                    out = cv2.addWeighted(old, 1 - a_new, out, a_new, 0)
                    fade_left -= 1
                prev_mode = mode
                if fx["flash"] > 0 and seg_i > 0 and k < 5:          # white flash that fades over 5 frames
                    a = fx["flash"] * (1 - k / 5)
                    out = cv2.addWeighted(out, 1 - a, np.full_like(out, 255), a, 0)
                enc.stdin.write(out.tobytes())
                done += 1
                if done % 15 == 0:
                    progress(0.05 + 0.93 * done / max(total_frames, 1), f"Cutting video... {100 * done // max(total_frames, 1)}%")
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="ignore")
        enc.wait()
    except BrokenPipeError:
        err = enc.stderr.read().decode(errors="ignore")
        raise PipelineError("FFmpeg stopped while rendering: " + err[-300:])
    finally:
        cap.release()
    if enc.returncode != 0 or not os.path.exists(base_path):
        raise PipelineError("FFmpeg failed while rendering: " + err[-300:])
    layers = {"fps": fps, "width": W, "height": H, "duration": round(sum(hi - lo for lo, hi, _ in segs), 3),
              "words": [{"w": w["w"], "s": round(w["s"], 3), "e": round(w["e"], 3)} for w in new_words],
              "tracking": finder.available, "detector": finder.kind, "framing": framing,
              "fit_fraction": round(stats["fit"] / max(stats["n"], 1), 3), "face_fraction": round(stats["face"] / max(stats["n"], 1), 3)}
    progress(1.0, "Base video ready")
    return {"base": base_path, "layers": layers}


def render_final(base_path, layers, cfg, out_path, progress, hook=None):
    # stage 2: take the base video and add the layers: colour grade on the video only, then captions, then the hook
    import cv2
    ff = find_ffmpeg()
    W, H, fps = layers["width"], layers["height"], layers["fps"]
    grade = ColorGrade(cfg, W, H)
    words = layers["words"]
    captions = CaptionRenderer(words, cfg, W, H) if (cfg["captions"] and words) else None
    hook_r = None
    if hook and hook.get("on") and (hook.get("line1", "").strip() or hook.get("line2", "").strip()):
        hook_r = HookRenderer(hook.get("line1", "").strip(), hook.get("line2", "").strip(), cfg, W, H)

    cap = cv2.VideoCapture(base_path)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
           "-r", str(fps), "-i", "-", "-i", base_path, "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "copy",
           "-shortest", "-movflags", "+faststart", out_path]
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    k = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = k / fps
            frame = grade.apply(frame)                 # adjustments touch the video layer only
            if captions is not None:
                frame = captions.apply(frame, t)
            if hook_r is not None:
                frame = hook_r.apply(frame, t)
            enc.stdin.write(frame.tobytes())
            k += 1
            if k % 15 == 0:
                progress(min(0.99, k / total), f"Adding layers... {min(99, 100 * k // total)}%")
        enc.stdin.close()
        err = enc.stderr.read().decode(errors="ignore")
        enc.wait()
    except BrokenPipeError:
        err = enc.stderr.read().decode(errors="ignore")
        raise PipelineError("FFmpeg stopped while exporting: " + err[-300:])
    finally:
        cap.release()
    if enc.returncode != 0 or not os.path.exists(out_path):
        raise PipelineError("FFmpeg failed while exporting: " + err[-300:])
    progress(1.0, "Done")
    return out_path


def render_clip(units, ids, video_path, job_dir, name, cfg, progress, hook=None):
    # both stages in one call (used by tests and simple callers): returns the finished clip's path
    base = render_base(units, ids, video_path, job_dir, name, cfg, lambda f, m: progress(0.6 * f, m))
    out = os.path.join(job_dir, f"{name}.mp4")
    render_final(base["base"], base["layers"], cfg, out, lambda f, m: progress(0.6 + 0.4 * f, m), hook=hook)
    note = ""
    if cfg["face_tracking"] and not base["layers"]["tracking"] and base["layers"]["framing"] != "fit":
        note = " (face tracking unavailable: centered crop used)"
    progress(1.0, "Done" + note)
    return out


def render_cut(units, ids, video_path, job_dir, name, cfg, progress):
    # "clean cut" output: just the chosen parts joined together, at the original size and frame rate, no cropping, captions, hook or effects.
    # Cuts are frame-accurate (re-encoded at high quality) and the audio gets a 30 ms fade at each cut so there are no clicks.
    ff = find_ffmpeg()
    segs = build_segments(units, ids)
    if not segs:
        raise PipelineError("Nothing is selected for this clip.")
    info = subprocess.run([ff, "-hide_banner", "-i", video_path], capture_output=True, text=True).stderr
    has_audio = "Audio:" in info
    total = sum(hi - lo for lo, hi, _ in segs)
    parts, labels = [], ""
    for i, (lo, hi, _) in enumerate(segs):
        d = hi - lo
        f = min(0.03, d / 4)
        parts.append(f"[0:v]trim=start={lo:.3f}:end={hi:.3f},setpts=PTS-STARTPTS[v{i}]")
        labels += f"[v{i}]"
        if has_audio:
            parts.append(f"[0:a]atrim=start={lo:.3f}:end={hi:.3f},asetpts=PTS-STARTPTS,afade=t=in:d={f:.3f},afade=t=out:st={d - f:.3f}:d={f:.3f}[a{i}]")
            labels += f"[a{i}]"
    parts.append(f"{labels}concat=n={len(segs)}:v=1:a={1 if has_audio else 0}[v]" + ("[a]" if has_audio else ""))
    out = os.path.join(job_dir, f"{name}.mp4")
    cmd = [ff, "-y", "-loglevel", "error", "-progress", "pipe:1", "-nostats", "-i", video_path, "-filter_complex", ";".join(parts), "-map", "[v]"]
    if has_audio:
        cmd += ["-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]
    progress(0.02, "Cutting the clip...")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    for line in proc.stdout:
        if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
            try:
                done = int(line.split("=")[1]) / 1e6
                progress(min(0.98, 0.02 + 0.96 * done / max(total, 0.1)), f"Cutting the clip... {min(99, int(100 * done / max(total, 0.1)))}%")
            except ValueError:
                pass
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0 or not os.path.exists(out):
        raise PipelineError("FFmpeg failed while cutting: " + err[-300:])
    progress(1.0, "Done")
    return out


# ---------------------------------------------------------------- post copy: title, caption and hashtags per platform

# limits and sweet spots (2026 guidance): TikTok shows ~80-100 characters before "more", Instagram ~125, YouTube titles hard-capped at 100
PLATFORMS = {
    "tiktok":    {"title": 60, "caption": 150, "tags": (3, 5)},
    "instagram": {"title": 60, "caption": 300, "tags": (3, 5)},
    "youtube":   {"title": 70, "caption": 300, "tags": (2, 3)},
    "facebook":  {"title": 70, "caption": 200, "tags": (1, 3)},
}


def _trim(text, limit):
    # collapse whitespace and cut at a word boundary without exceeding the limit
    t = " ".join(str(text or "").replace("\r", "").split(" ")).strip()
    t = re.sub(r"[ \t]+", " ", t)
    if len(t) <= limit:
        return t
    cut = t[:limit].rsplit(" ", 1)[0].rstrip(",;:-")
    return (cut if len(cut) > limit * 0.5 else t[:limit]).rstrip()


def _tags(raw, count, must=None):
    # clean a hashtag list: no spaces or punctuation, a leading #, no duplicates, within the platform's count
    out, seen = [], set()
    items = raw if isinstance(raw, list) else re.split(r"[\s,]+", str(raw or ""))
    for t in ([must] if must else []) + list(items):
        t = re.sub(r"[^\w]", "", str(t or ""), flags=re.UNICODE)
        if 2 <= len(t) <= 30 and not t.isdigit() and t.lower() not in seen:
            seen.add(t.lower())
            out.append("#" + t)
    return out[:count[1]]


def _fallback_meta(units, ids, clip, hook):
    # simple copy built from the clip's own words, used when the AI gives nothing usable
    title = _trim((hook or {}).get("line2") or clip.get("title") or "New clip", 60)
    first = " ".join(units[i]["text"] for i in ids).split(". ")[0]
    words = [re.sub(r"[^\w]", "", w) for w in (clip.get("title", "") + " " + title).split()]
    tags = [w for w in words if len(w) >= 5]
    return title, _trim(first, 140), tags


def make_metadata(units, ids, clip, cfg):
    # one AI call per clip returning title, caption/description and hashtags for TikTok, Instagram, YouTube Shorts and Facebook
    script = " ".join(units[i]["text"] for i in ids)[:2000]
    prompt = f"""You write social media copy for a short vertical video. Write in the same language the speaker uses (hashtags may be in English).

Hard rules:
- Use ONLY what the script actually says. Never invent facts, numbers, names, quotes, or promises. Never add Quran, hadith, or other source references that are not in the script.
- Be respectful and accurate for religious or sensitive topics. No clickbait that misrepresents the clip. No fake urgency.
- The first line of every caption must be a hook, because feeds cut captions after about 80 to 125 characters.

Per platform:
- tiktok: title = on-screen headline (max 60 characters). caption = casual, max 150 characters, ends with a question or call to action. 3 to 5 hashtags.
- instagram: title = headline (max 60 characters). caption = 2 to 3 short lines, max 300 characters, hook first, ends with a save or share call to action. 3 to 5 hashtags.
- youtube: title = clear, keyword-rich, 60 to 70 characters (never over 100). caption = the video description, 2 to 3 sentences, max 300 characters. 2 or 3 hashtags, one of them #Shorts.
- facebook: title = headline (max 70 characters). caption = 1 to 2 conversational sentences, max 200 characters. 1 to 3 hashtags.

Script:
<<<
{script}
>>>
Return JSON only, exactly this shape:
{{"tiktok": {{"title": "", "caption": "", "hashtags": []}}, "instagram": {{"title": "", "caption": "", "hashtags": []}}, "youtube": {{"title": "", "caption": "", "hashtags": []}}, "facebook": {{"title": "", "caption": "", "hashtags": []}}}}"""
    r = ask_json(cfg["llm_model"], prompt, temperature=0.5)
    if not isinstance(r, dict):
        r = {}
    f_title, f_cap, f_tags = _fallback_meta(units, ids, clip, clip.get("hook"))
    out = {}
    for name, lim in PLATFORMS.items():
        p = r.get(name) if isinstance(r.get(name), dict) else {}
        title = _trim(p.get("title"), lim["title"]) or f_title
        caption = _trim(p.get("caption") or p.get("description"), lim["caption"]) or f_cap
        tags = _tags(p.get("hashtags"), lim["tags"], must="Shorts" if name == "youtube" else None)
        if len(tags) < lim["tags"][0]:
            tags = _tags(tags + f_tags, lim["tags"], must="Shorts" if name == "youtube" else None)
        out[name] = {"title": title, "caption": caption, "hashtags": tags}
    return out


# ---------------------------------------------------------------- the full analysis

def analyze(video_path, cfg, progress):
    # video -> transcript units -> best clips. Returns (units, clips, language, style)
    ff = find_ffmpeg()
    progress(0.01, "Reading audio...")
    audio = extract_audio(video_path, ff)
    if len(audio) < 16000 * 5:
        raise PipelineError("The video is shorter than 5 seconds.")
    check_ollama(cfg["llm_model"])
    words, language = transcribe(audio, cfg["language"], cfg["whisper_model"], progress)
    if len(words) < 20:
        raise PipelineError("Almost no speech was found in this video.")
    units = build_units(words)
    clips = pick_clips(units, cfg, progress)
    if not clips:
        raise PipelineError("No clips could be built from this video.")
    progress(0.95, "Writing hook headlines...")
    for c in clips:
        c["hook"] = make_hook(units, c["ids"], c, cfg)
    progress(0.96, "Writing titles, captions and hashtags...")
    for c in clips:
        c["meta"] = make_metadata(units, c["ids"], c, cfg)
    progress(0.98, "Reading the video's tone for effects...")
    style = detect_style(units, cfg)
    progress(1.0, "Clips ready")
    return units, clips, language, style
