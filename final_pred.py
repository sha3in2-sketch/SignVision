import os, sys, subprocess, shutil, tempfile
from pathlib import Path

PRINT = lambda *a: print("▶", *a)

# 0) Show Python you're using (must match your venv)
PRINT("Python:", sys.executable)

# 1) Import pytesseract (correct PyPI name is *pytesseract*)
try:
    import pytesseract
except Exception as e:
    PRINT("pytesseract NOT installed in this environment.")
    PRINT("Fix: run ->", f'"{sys.executable}" -m pip install pytesseract')
    raise

# 2) Try to locate tesseract.exe on PATH
exe = shutil.which("tesseract")
PRINT("tesseract on PATH:", exe)

# 3) If not found, try common locations; set it for this process
common = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
if exe is None:
    for p in common:
        if Path(p).exists():
            exe = p
            break
    if exe:
        pytesseract.pytesseract.tesseract_cmd = exe
        PRINT("Using fallback path:", exe)
    else:
        PRINT("Could not find tesseract.exe.")
        PRINT("Install from: https://github.com/UB-Mannheim/tesseract/wiki")
        PRINT("Or ensure the folder is in PATH, then restart VS Code/Terminal.")
        sys.exit(1)
else:
    # Also set explicitly so pytesseract uses the same binary
    pytesseract.pytesseract.tesseract_cmd = exe

# 4) Print versions to prove wiring is correct
try:
    ver = pytesseract.get_tesseract_version()
    PRINT("Tesseract version:", ver)
except Exception as e:
    PRINT("Unable to query Tesseract version:", e)
    PRINT("If you just edited PATH, close & reopen terminal (or reboot).")
    sys.exit(1)

# 5) Make a quick fake image and OCR it (no camera needed)
try:
    import cv2
    import numpy as np
except Exception:
    PRINT("OpenCV not installed. Install with:")
    PRINT(f'"{sys.executable}" -m pip install opencv-python')
    sys.exit(1)

# Create a simple test image with clear text
img = 255 * np.ones((120, 500, 3), dtype=np.uint8)
cv2.putText(img, "Hello Tesseract 123!", (12, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,0,0), 3)

# OCR with explicit config (English, treat as single line)
try:
    txt = pytesseract.image_to_string(img, lang="eng", config="--psm 7")
    PRINT("OCR Output:", repr(txt.strip()))
except Exception as e:
    PRINT("OCR call failed:", e)
    PRINT("If error mentions language data, install 'eng.traineddata'.")
    sys.exit(1)

# 6) Optional: show the image window for confidence (press any key to close)
try:
    cv2.imshow("Tesseract Doctor - Test Image", img)
    cv2.waitKey(1500)
    cv2.destroyAllWindows()
except cv2.error:
    PRINT("GUI not available; skipping imshow (OK on headless).")

PRINT("✅ Tesseract Doctor finished successfully.")