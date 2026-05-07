# backend/signvision_utils.py
import math
import numpy as np
import cv2
from PIL import Image
import io
import os
import pytesseract

# Try import easyocr
try:
    import easyocr
    EASYOK = True
except Exception:
    EASYOK = False
    easyocr = None

# mediapipe for landmarks
try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils
    MEDIAPIPE_OK = True
except Exception:
    MEDIAPIPE_OK = False
    mp_hands = None
    mp_draw = None

# -------------------------
# Geometry helpers (from test.py)
# -------------------------
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def _palm_width(lm):
    return max(1.0, dist(lm[5], lm[17]))

def _bbox_diag(lm):
    xs = [p[0] for p in lm]; ys = [p[1] for p in lm]
    return math.hypot(max(xs)-min(xs), max(ys)-min(ys))

def thumb_extension_score(lm):
    PW = _palm_width(lm)
    return math.hypot(lm[4][0]-lm[2][0], lm[4][1]-lm[2][1]) / PW

def fingers_up(lm):
    up = [False]*5
    tips = [4,8,12,16,20]
    pips = [3,6,10,14,18]
    for i in range(1,5):
        up[i] = lm[tips[i]][1] < lm[pips[i]][1]
    up[0] = lm[tips[0]][0] > lm[pips[0]][0]
    return up

def angle_between(a,b,c):
    ab = (a[0]-b[0], a[1]-b[1])
    cb = (c[0]-b[0], c[1]-b[1])
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    mag_ab = math.hypot(*ab); mag_cb = math.hypot(*cb)
    if mag_ab * mag_cb == 0: return 0.0
    cos_t = max(-1.0, min(1.0, dot/(mag_ab*mag_cb)))
    return math.degrees(math.acos(cos_t))

# -------------------------
# Rule-based letter function (from test.py)
# -------------------------
def rule_based_letter(lm):
    """
    lm: list of 21 (x,y) tuples in image pixel coords
    returns uppercase letter or None
    """
    up = fingers_up(lm)
    thumb, idx, mid, ring, pinky = up

    wrist        = lm[0]
    thumb_tip    = lm[4]
    idx_tip      = lm[8]
    mid_tip      = lm[12]
    ring_tip     = lm[16]
    pinky_tip    = lm[20]
    idx_pip      = lm[6]

    PW   = _palm_width(lm)
    DIAG = _bbox_diag(lm)

    def _dist(a,b): return dist(a,b)

    d_thumb_idx   = _dist(thumb_tip, idx_tip)
    d_thumb_wrist = _dist(thumb_tip, wrist)
    d_idx_wrist   = _dist(idx_tip, wrist)

    # A vs E
    if not idx and not mid and not ring and not pinky:
        if thumb_tip[1] < idx_tip[1] - 8:
            return "A"
        idx_base = lm[5]; mid_base = lm[9]
        if (thumb_tip[1] > idx_base[1] and thumb_tip[1] > mid_base[1] and
            d_thumb_wrist < 0.65 * PW):
            return "E"

    # B
    if idx and mid and ring and pinky and not thumb:
        return "B"

    # O (robust)
    if not mid and not ring and not pinky:
        close_by_palm  = d_thumb_idx <= 0.38 * PW
        close_by_diag  = d_thumb_idx <= 0.22 * DIAG
        far_from_wrist = (d_thumb_wrist >= 0.55 * PW) and (d_idx_wrist >= 0.55 * PW)
        idx_curved     = idx_tip[1] > (idx_pip[1] - 10)
        if (close_by_palm or close_by_diag) and far_from_wrist and idx_curved:
            return "O"

    # C
    if (idx and (mid or ring) and 0.42 * PW <= d_thumb_idx <= 0.85 * PW):
        return "C"

    # D vs L
    if idx and not mid and not ring and not pinky:
        ang_IL = angle_between(thumb_tip, wrist, idx_tip)
        if not thumb and 60.0 < ang_IL < 120.0:
            return "L"
        if thumb:
            return "D"

    # F
    if idx and mid and ring and pinky and d_thumb_idx < 0.28 * PW:
        return "F"

    # G
    if idx and not mid and not ring and not pinky:
        if abs(thumb_tip[1] - idx_tip[1]) < 0.08 * DIAG and thumb_tip[0] < idx_tip[0]:
            return "G"

    # H
    if idx and mid and not ring and not pinky:
        if (abs(idx_tip[1] - mid_tip[1]) < 0.07 * DIAG and
            abs(idx_tip[1] - thumb_tip[1]) < 0.12 * DIAG):
            return "H"

    # I
    if (not idx and not mid and not ring) and pinky:
        t_ext = thumb_extension_score(lm)
        t_wrist = dist(thumb_tip, wrist)
        if (t_ext < 0.45) and (t_wrist < 0.55 * PW):
            return "I"

    # K
    if idx and mid and not ring and not pinky and thumb:
        if thumb_tip[0] < idx_tip[0] and thumb_tip[0] > mid_tip[0]:
            return "K"

    # M / N
    if not idx and not mid and not ring and not pinky:
        if (thumb_tip[1] > lm[10][1]) and (thumb_tip[0] < lm[2][0]):
            return "M"
        if lm[6][1] < thumb_tip[1] < lm[10][1]:
            return "N"

    # P
    if idx and mid and not ring and not pinky and thumb:
        if mid_tip[1] > idx_tip[1]:
            return "P"

    # Q
    if idx and not mid and not ring and not pinky:
        if thumb_tip[1] > idx_tip[1]:
            return "Q"

    # R
    if idx and mid and not ring and not pinky:
        if dist(idx_tip, mid_tip) < 0.11 * PW:
            return "R"

    # S
    if not idx and not mid and not ring and not pinky:
        if thumb_tip[0] < lm[9][0]:
            return "S"

    # T
    if not idx and not mid and not ring and not pinky:
        if dist(thumb_tip, lm[6]) < 0.28 * PW:
            return "T"

    # U / V
    if idx and mid and not ring and not pinky:
        gap = dist(idx_tip, mid_tip)
        if gap < 0.18 * PW:
            return "U"
        else:
            return "V"

    # W
    if idx and mid and ring and not pinky:
        return "W"

    # X
    if not mid and not ring and not pinky and (idx_tip[1] > lm[6][1]):
        return "X"

    # Y
    if pinky and (not idx and not mid and not ring):
        t_ext = thumb_extension_score(lm)
        t_wrist = dist(thumb_tip, wrist)
        tp_spread = dist(thumb_tip, pinky_tip)
        if (t_ext >= 0.55) and (t_wrist >= 0.60 * PW) and (tp_spread >= 0.65 * PW):
            return "Y"

    return None

# -------------------------
# MediaPipe helper: extract 21 landmarks from BGR image
# Returns list of (x,y) pixel coords or None
# -------------------------
def get_hand_landmarks_from_bgr(bgr_img):
    if not MEDIAPIPE_OK:
        return None
    h, w = bgr_img.shape[:2]
    with mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5) as hands:
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        hand = res.multi_hand_landmarks[0]
        lm = [(int(p.x * w), int(p.y * h)) for p in hand.landmark]
        return lm

# -------------------------
# Air-pen OCR helpers (compact versions)
# -------------------------
VALID_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
CONFIDENCE_THRESHOLD = 0.3
TARGET_HEIGHT = 80

def prepare_ink_for_ocr(ink_roi):
    if ink_roi is None or ink_roi.size == 0:
        return None
    if ink_roi.ndim == 3:
        ink = cv2.cvtColor(ink_roi, cv2.COLOR_BGR2GRAY)
    else:
        ink = ink_roi.copy()
    _, bin0 = cv2.threshold(ink, 1, 255, cv2.THRESH_BINARY)
    h, w = bin0.shape
    if h == 0 or w == 0:
        return None
    scale = TARGET_HEIGHT / float(h)
    new_w = max(10, int(w * scale))
    bin_res = cv2.resize(bin0, (new_w, TARGET_HEIGHT), interpolation=cv2.INTER_CUBIC)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    thick = cv2.dilate(bin_res, kernel, iterations=2)
    closed = cv2.morphologyEx(thick, cv2.MORPH_CLOSE, kernel, iterations=2)
    inv = cv2.bitwise_not(closed)
    bordered = cv2.copyMakeBorder(inv, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255)
    _, final = cv2.threshold(bordered, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return final

def clean_ocr_result(text):
    if not text:
        return ""
    cleaned = ''.join(c for c in text.upper() if c in VALID_CHARS or c == ' ')
    cleaned = ' '.join(cleaned.split())
    return cleaned

def ocr_tesseract(img_bin):
    if img_bin is None or img_bin.size == 0:
        return "", 0.0
    try:
        cfgs = [
            "--psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        ]
        best_t = ""
        best_c = 0.0
        for cfg in cfgs:
            data = pytesseract.image_to_data(img_bin, config=cfg, output_type=pytesseract.Output.DICT)
            for i, conf in enumerate(data.get('conf', [])):
                try:
                    conff = float(conf)
                except:
                    continue
                if conff > 0:
                    text = data['text'][i].strip()
                    if text and conff > best_c:
                        best_t = text
                        best_c = conff
        cleaned = clean_ocr_result(best_t)
        if cleaned:
            return cleaned, best_c / 100.0
        return "", 0.0
    except Exception as e:
        return "", 0.0

def ocr_easyocr(img_gray_or_rgb):
    if not EASYOK:
        return "", 0.0
    try:
        if img_gray_or_rgb.ndim == 2:
            rgb = cv2.cvtColor(img_gray_or_rgb, cv2.COLOR_GRAY2RGB)
        else:
            rgb = img_gray_or_rgb
        reader = easyocr.Reader(['en'], gpu=False)  # use CPU/GPU according to installation
        results = reader.readtext(rgb, detail=1, paragraph=False)
        if results:
            best = max(results, key=lambda r: r[2])
            text = best[1].strip()
            conf = best[2]
            cleaned = clean_ocr_result(text)
            if cleaned and conf >= CONFIDENCE_THRESHOLD:
                return cleaned, conf
        return "", 0.0
    except Exception:
        return "", 0.0

def recognize_text_from_ink(ink_roi):
    prepped = prepare_ink_for_ocr(ink_roi)
    if prepped is None:
        return ""
    tess_text, tess_conf = ocr_tesseract(prepped)
    easy_text, easy_conf = ocr_easyocr(prepped)
    if tess_conf >= easy_conf and tess_text:
        return tess_text
    elif easy_text:
        return easy_text
    return ""
