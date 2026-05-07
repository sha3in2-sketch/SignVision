# backend/main.py — improved, verbose runner + model endpoints
import os
import sys
import time
import logging
import subprocess
import threading
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import numpy as np
from PIL import Image
import cv2
import tensorflow as tf

# try import helper utils (if present)
try:
    import signvision_utils
except Exception as e:
    signvision_utils = None

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("signvision-backend")

app = FastAPI(title="SignVision Backend (dev)")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MODEL loading (best-effort)
MODEL_FILENAME = "sign_language_model.h5"
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", MODEL_FILENAME))
model: Optional[tf.keras.Model] = None
model_loaded = False
load_error: Optional[str] = None
model_input_shape = None
CONF_THRESH = 0.60

try:
    if os.path.exists(MODEL_PATH):
        logger.info("Loading Keras model from %s", MODEL_PATH)
        model = tf.keras.models.load_model(MODEL_PATH)
        model_loaded = True
        try:
            ishape = model.input_shape
            if isinstance(ishape, list):
                ishape = ishape[0]
            if ishape is not None and len(ishape) >= 3:
                if ishape[0] is None:
                    ishape = ishape[1:]
                model_input_shape = tuple(int(x) if (x is not None) else None for x in ishape)
        except Exception as e:
            logger.warning("Could not infer model input shape: %s", e)
        logger.info("Model loaded")
    else:
        load_error = f"Model file not found at {MODEL_PATH}"
        logger.warning(load_error)
except Exception as e:
    model = None
    model_loaded = False
    load_error = str(e)
    logger.exception("Model load failed: %s", load_error)

# Helpers
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPTS = {
    "air_pen": os.path.join(BASE_DIR, "air_pen.py"),
    "word_detect": os.path.join(BASE_DIR, "test.py"),
}
_running = {}  # name -> {"proc":Popen, "log":path, "started":ts, "log_handle":fileobj}

def _log_path(name: str) -> str:
    return os.path.join(os.path.dirname(__file__), f"{name}.log")

def _get_python_executable(use_pythonw_on_windows: bool = True) -> str:
    # prefer same interpreter as uvicorn (venv)
    py = sys.executable or "python"
    if os.name == "nt" and use_pythonw_on_windows:
        try:
            py_dir = os.path.dirname(py)
            pythonw = os.path.join(py_dir, "pythonw.exe")
            if os.path.exists(pythonw):
                return pythonw
        except Exception:
            pass
    return py

def _spawn_watcher(name: str):
    """
    Background thread that watches the process and writes when it exits.
    """
    if name not in _running:
        return
    proc = _running[name]["proc"]
    log_path = _running[name]["log"]
    lf = _running[name].get("log_handle")
    try:
        rc = proc.wait()
        # write exit info to log
        with open(log_path, "ab") as f:
            f.write(b"\n----- PROCESS EXITED -----\n")
            f.write(f"Exit code: {rc}\n".encode())
        logger.info("Process %s exited with code %s", name, rc)
    except Exception as e:
        logger.exception("Watcher error for %s: %s", name, e)
    finally:
        try:
            if lf:
                lf.close()
        except Exception:
            pass
        # remove from registry if present
        if name in _running:
            del _running[name]

def start_script(name: str, python_exe: Optional[str] = None):
    if name not in SCRIPTS:
        return {"ok": False, "error": "unknown_script", "available": list(SCRIPTS.keys())}
    if name in _running and _running[name]["proc"].poll() is None:
        return {"ok": False, "error": "already_running"}
    path = SCRIPTS[name]
    if not os.path.exists(path):
        return {"ok": False, "error": "script_not_found", "path": path}
    log_path = _log_path(name)
    # open binary append so we preserve prior logs
    lf = open(log_path, "ab", buffering=0)
    # choose python
    python_exec = python_exe or _get_python_executable(use_pythonw_on_windows=True)
    cmd = [python_exec, path]
    # On windows if pythonw selected, creationflags = 0 (no console). If python (console) selected, create new console.
    creationflags = 0
    if os.name == "nt":
        # If pythonw is being used, don't set CREATE_NEW_CONSOLE (it creates no console).
        if os.path.basename(python_exec).lower() == "python.exe":
            try:
                creationflags = subprocess.CREATE_NEW_CONSOLE
            except Exception:
                creationflags = 0
    logger.info("Starting script %s with cmd=%s (log=%s)", name, cmd, log_path)
    
      # prepare environment so child prints utf-8 safely
    child_env = os.environ.copy()
    child_env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            cwd=BASE_DIR,
            creationflags=creationflags,
            env=child_env,
        )
    except Exception as e:
        # write exception to log and return failure
        err = f"Failed to spawn process: {e}\n"
        lf.write(err.encode(errors="replace"))
        lf.close()
        logger.exception("Failed to spawn %s: %s", name, e)
        return {"ok": False, "error": "spawn_failed", "details": str(e)}
    # store registry
    _running[name] = {"proc": proc, "log": log_path, "started": time.time(), "log_handle": lf}
    # start watcher thread to detect immediate exit/crash
    t = threading.Thread(target=_spawn_watcher, args=(name,), daemon=True)
    t.start()
    # short sleep to give process a moment to die if it's going to
    time.sleep(0.2)
    # if process already exited, read tail of log and return failure
    if proc.poll() is not None:
        # process terminated quickly
        tail = ""
        try:
            lf.flush()
            lf.close()
            with open(log_path, "rb") as f:
                tail = f.read().decode(errors="replace")[-5000:]
        except Exception:
            tail = "<could not read log>"
        # remove from registry
        if name in _running:
            del _running[name]
        return {"ok": False, "error": "process_exited_immediately", "exit_code": proc.returncode, "log_tail": tail}
    logger.info("Spawned %s pid=%s", name, proc.pid)
    return {"ok": True, "pid": proc.pid, "log": log_path}

def stop_script(name: str):
    if name not in _running:
        return {"ok": False, "error": "not_running"}
    proc = _running[name]["proc"]
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
    except Exception as e:
        logger.exception("Failed to terminate %s: %s", name, e)
        return {"ok": False, "error": "terminate_failed", "details": str(e)}
    try:
        _running[name]["log_handle"].close()
    except Exception:
        pass
    del _running[name]
    return {"ok": True}

def status_script(name: str):
    if name not in _running:
        return {"running": False}
    proc = _running[name]["proc"]
    return {"running": proc.poll() is None, "pid": proc.pid, "started": _running[name]["started"], "log": _running[name]["log"]}

def tail_log(path: str, n: int = 200):
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            to_read = min(size, 60 * 1024)
            f.seek(max(0, size - to_read))
            data = f.read()
            text = data.decode(errors="replace")
            lines = text.splitlines()[-n:]
            return "\n".join(lines)
    except Exception as e:
        return f"ERROR reading log: {e}"

# Health
@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model_loaded, "error": (load_error if not model_loaded else None)}

# predict-sign (same behavior as earlier)
@app.post("/predict-sign")
async def predict_sign(file: UploadFile = File(...)):
    if not model_loaded or model is None:
        return JSONResponse({"error": "model not loaded", "details": load_error}, status_code=500)
    try:
        content = await file.read()
        arr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("could not decode image")
    except Exception as e:
        return JSONResponse({"error": "invalid image", "details": str(e)}, status_code=400)
    rule = None
    lm = None
    try:
        if signvision_utils is None:
            raise RuntimeError("signvision_utils missing")
        lm = signvision_utils.get_hand_landmarks_from_bgr(img)
        if lm:
            rule = signvision_utils.rule_based_letter(lm)
    except Exception as e:
        logger.warning("Landmark step failed: %s", e)
        lm = None
        rule = None
    h, w = img.shape[:2]
    if lm:
        xs = [p[0] for p in lm]; ys = [p[1] for p in lm]
        x_min, y_min = max(min(xs), 0), max(min(ys), 0)
        x_max, y_max = min(max(xs), w-1), min(max(ys), h-1)
    else:
        cx, cy = w//2, h//2
        s = min(w,h)//2
        x_min, y_min = max(cx - s//2, 0), max(cy - s//2, 0)
        x_max, y_max = min(cx + s//2, w-1), min(cy + s//2, h-1)
    roi = img[y_min:y_max+1, x_min:x_max+1]
    model_letter = "-"
    conf = 0.0
    try:
        if roi.size > 0:
            resized = cv2.resize(roi, (64,64))
            if model_input_shape is None:
                inp = np.expand_dims(resized.astype("float32")/255.0, axis=0)
            else:
                if len(model_input_shape) == 3 and model_input_shape[2] == 1:
                    grey = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    inp = grey.reshape(1,64,64,1).astype("float32")/255.0
                else:
                    rgb_in = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    inp = rgb_in.reshape(1,64,64,3).astype("float32")/255.0
            preds = model.predict(inp)
            if isinstance(preds, list):
                preds = preds[0]
            preds = np.array(preds).squeeze()
            model_idx = int(np.argmax(preds))
            model_letter = chr(65 + model_idx) if preds.size >= 26 else str(model_idx)
            conf = float(np.max(preds))
    except Exception as e:
        logger.warning("Model inference failed: %s", e)
        model_letter = "-"
        conf = 0.0
    final = rule if rule is not None else (model_letter if conf >= CONF_THRESH else "-")
    return {"rule": rule, "model": model_letter, "confidence": conf, "letter": final}

# airpen recognition endpoint
@app.post("/airpen/recognize")
async def airpen_recognize(file: UploadFile = File(...)):
    if signvision_utils is None:
        return JSONResponse({"error": "signvision_utils missing on server"}, status_code=500)
    try:
        content = await file.read()
        arr = np.frombuffer(content, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
        if img is None:
            return JSONResponse({"error":"invalid image"}, status_code=400)
        if img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        if img.ndim == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        detected = signvision_utils.recognize_text_from_ink(gray)
        return {"text": detected}
    except Exception as e:
        logger.exception("Airpen recognition failed")
        return JSONResponse({"error":"server error", "details": str(e)}, status_code=500)

# Script control endpoints
@app.post("/run-script")
async def run_script(req: Request):
    payload = await req.json()
    name = (payload.get("name") or "").strip()
    python_exe = payload.get("python_exe")
    if not name:
        return JSONResponse({"ok": False, "error": "missing_name"}, status_code=400)
    res = start_script(name, python_exe=python_exe)
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    return res

@app.post("/stop-script")
async def stop_script_route(req: Request):
    payload = await req.json()
    name = (payload.get("name") or "").strip()
    if not name:
        return JSONResponse({"ok": False, "error": "missing_name"}, status_code=400)
    res = stop_script(name)
    if not res.get("ok"):
        return JSONResponse(res, status_code=400)
    return res

@app.get("/script-status")
async def script_status(name: str):
    return status_script(name)

@app.get("/script-logs")
async def script_logs(name: str, lines: int = 200):
    path = _log_path(name)
    content = tail_log(path, n=lines)
    return {"log": content}