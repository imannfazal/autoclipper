# desktop.py - the app's entry point: starts the local server and shows it in a native window
import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

import app


def free_port():
    # ask the OS for an unused local port so the app never clashes with anything else
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(port, tries=60):
    for _ in range(tries):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system", timeout=1)
            return True
        except Exception:
            time.sleep(0.5)
    return False


def selftest():
    # used by the build: checks that every bundled piece loads, so a broken package fails early with a clear message
    problems = []

    def check(name, fn, optional=False):
        try:
            fn()
            print(f"  ok   {name}")
        except Exception as e:
            if optional:
                print(f"  warn {name}: {e} (the app still works without it)")
            else:
                problems.append(f"{name}: {e}")
                print(f"  FAIL {name}: {e}")

    import importlib
    for mod in ("faster_whisper", "ctranslate2", "av", "onnxruntime", "cv2", "numpy", "PIL", "imageio_ffmpeg", "fastapi"):
        check("import " + mod, lambda m=mod: importlib.import_module(m))

    import pipeline
    import subprocess

    def ffmpeg_runs():
        ff = pipeline.find_ffmpeg()
        out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
        assert "libx264" in out, "this FFmpeg has no H.264 encoder"
        assert " aac " in out, "this FFmpeg has no AAC encoder"
    check("ffmpeg with H.264 + AAC", ffmpeg_runs)

    def fonts_exist():
        needed = {"NotoSansArabic.ttf"} | {f for _, f, _ in pipeline.CAPTION_FONTS.values() if f}
        for f in sorted(needed):
            assert os.path.exists(os.path.join(pipeline.BASE, "fonts", f)), f + " missing"
    check("bundled fonts", fonts_exist)

    def detector():
        f = pipeline.FaceFinder()
        assert f.available, "no face detector could be loaded"
        assert f.kind == "neural", "the neural face model did not load, using the weaker backup (" + f.kind + ")"
    check("face detector", detector, optional=(sys.platform != "darwin"))      # strict on the Mac build, where it must load

    def model_files():
        for f in ("deploy.prototxt", "res10_300x300_ssd_iter_140000.caffemodel"):
            assert os.path.exists(os.path.join(pipeline.BASE, "models", f)), f + " missing"
    check("face model files bundled", model_files)

    def text_finder():
        import numpy as np
        pipeline.text_lines(np.zeros((360, 640, 3), np.uint8))
    check("on-screen text detector", text_finder)

    def vad_model():
        import faster_whisper
        assets = os.path.join(os.path.dirname(faster_whisper.__file__), "assets")
        assert os.path.isdir(assets) and any(f.endswith(".onnx") for f in os.listdir(assets)), "voice-activity model missing"
    check("voice-activity model", vad_model)

    port = free_port()
    threading.Thread(target=app.serve, args=(port,), daemon=True).start()

    def server():
        assert wait_for_server(port), "server did not start"
        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/").read().decode()
        assert "Auto" in page and "Clipper" in page, "page did not load"
        json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/system").read())
    check("web server + page", server)

    print("SELFTEST FAILED" if problems else "SELFTEST PASSED")
    return 1 if problems else 0


def main():
    port = free_port()
    threading.Thread(target=app.serve, args=(port,), daemon=True).start()
    if not wait_for_server(port):
        print("The app's server did not start.")
        return 1
    url = f"http://127.0.0.1:{port}"
    try:
        import webview
        webview.create_window("Auto Clipper", url, width=1180, height=860, min_size=(900, 620))
        webview.start()                      # blocks until the window is closed
    except Exception as e:
        print("Native window unavailable, opening your browser instead:", e)
        webbrowser.open(url)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(selftest() if "--selftest" in sys.argv else main())
