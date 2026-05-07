# air_pen_merged.py — Air Pen + Suggestions + Translate + Manual Input + (optional) TTS
# -*- coding: utf-8 -*-
import sys, io, os, time, math, re
import cv2
import numpy as np
import pytesseract
import shutil
import heapq
from difflib import SequenceMatcher, get_close_matches
import difflib

# ensure utf-8 output
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
except Exception:
    pass
os.environ["PYTHONIOENCODING"] = "utf-8"

# extras
import atexit
import signal

# PIL for unicode drawing
from PIL import Image, ImageDraw, ImageFont

# ---- GPU & easyocr setup ----
import torch
USE_GPU = torch.cuda.is_available()
if USE_GPU:
    print(f"GPU DETECTED: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}")
else:
    print(" No GPU detected. Using CPU (slower).")

EASY_OK = True
try:
    import easyocr
    _easy_reader = easyocr.Reader(['en'], gpu=USE_GPU, verbose=False)
    print(f" EasyOCR loaded (GPU: {USE_GPU})")
except Exception as e:
    EASY_OK = False
    _easy_reader = None
    print(f" EasyOCR not available: {e}")

# Tesseract path
_DEFAULT_TESS = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
if shutil.which("tesseract"):
    pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract")
elif os.path.exists(_DEFAULT_TESS):
    pytesseract.pytesseract.tesseract_cmd = _DEFAULT_TESS

# Mediapipe
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

# ---- CONFIG ----
INK_THICKNESS      = 7
DOT_SPACING_PX     = 4
SMOOTH_ALPHA       = 0.6
FIST_THRESHOLD     = 1.5
FIST_COOLDOWN_FR   = 20
CANVAS_ALPHA       = 0.8
BBOX_PAD           = 15
MIN_STROKE_PIXELS  = 100
TARGET_HEIGHT      = 80
SHOW_PREVIEW       = False
WINDOW_NAME        = " Air Pen - GPU Accelerated"
CONFIDENCE_THRESHOLD = 0.3

# ---- UI color palette & small extras ----
UI_BG = (12, 12, 12)            # very dark background for panels (BGR)
UI_PANEL = (20, 24, 30)         # slightly lighter panel
UI_ACCENT = (32, 160, 130)      # teal accent
UI_WARN = (0, 165, 255)         # orange-ish
UI_TEXT = (230, 230, 230)       # off-white text
UI_SUB = (170, 180, 190)        # subdued text
UI_DIM = (80, 85, 90)           # dim separators



# ---- UI / font for Hindi (optional) ----
FONT_PATH = "NotoSansDevanagari-Regular.ttf"
try:
    HINDI_FONT = ImageFont.truetype(FONT_PATH, 28)
    print(f"✅ Loaded Hindi font: {FONT_PATH}")
except Exception:
    HINDI_FONT = None
    print(f"⚠️ Hindi font not found ({FONT_PATH}). Devanagari overlay will use default font (may not render properly).")
    
    
# small PIL font sizes (fallback will be used if font not loaded)
try:
    UI_FONT = ImageFont.truetype(FONT_PATH, 18) if HINDI_FONT else ImageFont.truetype("arial.ttf", 18)
except Exception:
    UI_FONT = ImageFont.load_default()




# Suggestion / Phrase config
HUD_TAIL_CHARS = 48

# Whitelist: Only letters and numbers
VALID_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")



# ---- Optional TTS (pyttsx3) ----
TTS_OK = False
try:
    import pyttsx3
    try:
        TTS_ENGINE = pyttsx3.init(driverName='sapi5')
    except Exception:
        TTS_ENGINE = pyttsx3.init()
    voices = TTS_ENGINE.getProperty("voices")
    def _pick_default_voice_idx(vs):
        for i, v in enumerate(vs):
            name = (getattr(v, "name", "") or "").lower()
            lang = "".join(getattr(v, "languages", []) or []).lower()
            if ("zira" in name or "female" in name) and ("en" in name or "en" in lang):
                return i
        for i, v in enumerate(vs):
            name = (getattr(v, "name", "") or "").lower()
            lang = "".join(getattr(v, "languages", []) or []).lower()
            if "en" in name or "en" in lang:
                return i
        return 0 if vs else None
    VOICE_IDX = _pick_default_voice_idx(voices) or 0
    def _apply_voice():
        if voices:
            TTS_ENGINE.setProperty("voice", voices[VOICE_IDX].id)
    _apply_voice()
    RATE = 160; VOL = 1.0
    TTS_ENGINE.setProperty("rate", RATE); TTS_ENGINE.setProperty("volume", VOL)
    TTS_OK = True
    print("TTS enabled.")
except Exception:
    TTS_ENGINE = None
    voices, VOICE_IDX = [], 0
    RATE, VOL = 160, 1.0
    print("TTS not available.")

def speak(text):
    if not TTS_OK or TTS_ENGINE is None:
        print("🔇 TTS not available.")
        return
    text = (text or "").strip()
    if not text:
        print("🔇 Nothing to speak.")
        return
    try:
        _apply_voice()
        TTS_ENGINE.setProperty("rate", RATE); TTS_ENGINE.setProperty("volume", VOL)
        TTS_ENGINE.say(text); TTS_ENGINE.runAndWait()
        print("🔊 Spoke.")
    except Exception as e:
        print("TTS error:", e)

# ---- Helpers (OCR + preprocessing) ----
def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def ema_point(prev, curr, alpha=SMOOTH_ALPHA):
    if prev is None:
        return curr
    return (int(alpha*curr[0] + (1-alpha)*prev[0]), int(alpha*curr[1] + (1-alpha)*prev[1]))

def prepare_ink_for_ocr(ink_roi):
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
    if SHOW_PREVIEW:
        cv2.imshow(" OCR Preview", final)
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
        configs = [
            "--psm 10 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        ]
        best_text, best_conf = "", 0.0
        for cfg in configs:
            data = pytesseract.image_to_data(img_bin, config=cfg, output_type=pytesseract.Output.DICT)
            for i, conf in enumerate(data['conf']):
                try:
                    confv = float(conf)
                except:
                    confv = -1.0
                if confv > 0:
                    text = data['text'][i].strip()
                    if text and confv > best_conf:
                        best_text = text; best_conf = confv
        cleaned = clean_ocr_result(best_text)
        if cleaned:
            print(f" Tesseract: '{cleaned}' (conf: {best_conf:.1f}%)")
            return cleaned, best_conf / 100.0
        return "", 0.0
    except Exception as e:
        print(f"Tesseract error: {e}")
        return "", 0.0

def ocr_easyocr(img_gray_or_rgb):
    if not EASY_OK:
        return "", 0.0
    try:
        if len(img_gray_or_rgb.shape) == 2:
            rgb = cv2.cvtColor(img_gray_or_rgb, cv2.COLOR_GRAY2RGB)
        else:
            rgb = img_gray_or_rgb
        results = _easy_reader.readtext(rgb, detail=1, paragraph=False)
        if results:
            best = max(results, key=lambda r: r[2])
            text = best[1].strip(); conf = best[2]
            cleaned = clean_ocr_result(text)
            if cleaned and conf >= CONFIDENCE_THRESHOLD:
                print(f" EasyOCR: '{cleaned}' (conf: {conf:.2f})")
                return cleaned, conf
        return "", 0.0
    except Exception as e:
        print(f"EasyOCR error: {e}")
        return "", 0.0

def recognize_text_from_ink(ink_roi):
    print(" Starting OCR...")
    prepped = prepare_ink_for_ocr(ink_roi)
    if prepped is None:
        print(" Failed to prepare image"); return ""
    tess_text, tess_conf = ocr_tesseract(prepped)
    easy_text, easy_conf = ocr_easyocr(prepped)
    if tess_conf >= easy_conf and tess_text:
        return tess_text
    elif easy_text:
        return easy_text
    print(" No valid text detected"); return ""

# ---- Gesture helpers ----
def count_fingers_up(lm):
    tips = [4, 8, 12, 16, 20]; pips = [3, 6, 10, 14, 18]; cnt = 0
    if lm[tips[0]][0] > lm[pips[0]][0]:
        cnt += 1
    for i in range(1, 5):
        if lm[tips[i]][1] < lm[pips[i]][1]:
            cnt += 1
    return cnt

def is_fist(lm):
    cnt = count_fingers_up(lm)
    return cnt <= FIST_THRESHOLD

def is_drawing_gesture(lm):
    tips = [4, 8, 12, 16, 20]; pips = [3, 6, 10, 14, 18]
    index_up = lm[tips[1]][1] < lm[pips[1]][1]
    middle_down = lm[tips[2]][1] >= lm[pips[2]][1]
    ring_down = lm[tips[3]][1] >= lm[pips[3]][1]
    pinky_down = lm[tips[4]][1] >= lm[pips[4]][1]
    return index_up and middle_down and ring_down and pinky_down

# ---- Unicode text drawing using PIL (good for Hindi overlay) ----
def draw_text_unicode(frame_bgr, text, xy=(16, 140), font=None,
                      color_bgr=(0,255,255), max_width_px=None, line_spacing=6):
    if font is None and HINDI_FONT is not None:
        font = HINDI_FONT
    if font is None:
        font = ImageFont.load_default()
    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    if max_width_px is None:
        max_width_px = img_pil.width - xy[0] - 16
    words = str(text).split()
    lines = []; cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        if draw.textlength(test, font=font) <= max_width_px:
            cur = test
        else:
            if cur: lines.append(cur)
            if draw.textlength(w, font=font) > max_width_px and cur == "":
                lines.append(w); cur = ""
            else:
                cur = w
    if cur: lines.append(cur)
    line_heights = []; max_line_w = 0
    for ln in lines:
        w, h = draw.textbbox((0,0), ln, font=font)[2:]
        line_heights.append(h); max_line_w = max(max_line_w, w)
    total_h = sum(line_heights) + line_spacing * (len(lines)-1)
    pad = 8
    box_tl = (xy[0]-pad, xy[1]-pad); box_br = (xy[0]+max_line_w+pad, xy[1]+total_h+pad)
    draw.rectangle([box_tl, box_br], fill=(0,0,0))
    y = xy[1]; color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    for i, ln in enumerate(lines):
        draw.text((xy[0], y), ln, font=font, fill=color_rgb)
        y += line_heights[i] + line_spacing
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ---- Translation helpers (robust fallback order) ----
def _normalize_for_translate(text):
    t = (text or "").strip()
    if not t: return ""
    parts = t.split()
    if all(len(p) == 1 for p in parts) and len(parts) > 1:
        t = "".join(parts)
    return t

def translate_safe(text, target_lang="hi"):
    text = _normalize_for_translate(text)
    if not text: return ""
    # user helper
    try:
        from translate_util import translate as _u
        out = _u(text, target_lang=target_lang); print("translate_safe: used translate_util"); return out
    except Exception:
        pass
    # deep_translator
    try:
        from deep_translator import GoogleTranslator
        out = GoogleTranslator(source="auto", target=target_lang).translate(text)
        print("translate_safe: used deep_translator.GoogleTranslator"); return out
    except Exception:
        pass
    # googletrans fallback
    try:
        from googletrans import Translator
        tr = Translator(); res = tr.translate(text, dest=target_lang)
        out = getattr(res, "text", None) or str(res); print("translate_safe: used googletrans.Translator"); return out
    except Exception:
        pass
    return f"[no-translate:{target_lang}] {text}"

# ---- Phrase rules and fuzzy suggestion engine (from test.py) ----
BUILTIN_COMMON = [
    "hello","help","water","please","thanks","thank","you","yes","no",
    "i","am","to","the","and","is","are","we","they","he","she","it",
    "go","going","come","coming","home","school","college","today","tomorrow",
    "friend","good","morning","night","play","playing","study","studying",
    "boy","bad","rude","hungry","thirsty","tired","need","want","food","washroom"
]
BUILTIN_RULES = [
    (["i","need","water"], "I need water, please."),
    (["need","water"], "I need water, please."),
    (["i","go","school"], "I am going to school."),
    (["i","am","go","school"], "I am going to school."),
    (["i","to","school"], "I am going to school."),
    (["i","go","home"], "I am going home."),
    (["i","am","fine"], "I am fine."),
    (["hello"], "Hello!"),
    (["boy","bad"], "That boy is being rude."),
]

COMMON_WORDS = list(dict.fromkeys(BUILTIN_COMMON))
PHRASE_RULES  = list(BUILTIN_RULES)
SUGGESTION_PHRASES = [exp for (_, exp) in PHRASE_RULES] + [w.capitalize() for w in COMMON_WORDS if len(w) > 2]

def _similarity(a: str, b: str) -> float:
    if not a or not b: return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def phrase_suggestion_and_matchlen(transcript_tail):
    tail = transcript_tail.lower().strip()
    if not tail: return "", 0
    toks = tail.split()
    for pat, expansion in PHRASE_RULES:
        k = len(pat)
        if len(toks) >= k and toks[-k:] == pat:
            return expansion, k
    return "", 0

def suggest_phrases_live(transcript: str, max_suggestions=3, max_tail_words=6):
    out = []
    text = (transcript or "").strip()
    if not text: return []
    toks = text.split()
    tail = " ".join(toks[-max_tail_words:]) if toks else text
    last_tok = toks[-1] if toks else ""
    for cand in SUGGESTION_PHRASES:
        s1 = _similarity(tail, cand)
        s2 = _similarity(last_tok, cand)
        prefix_boost = 0.1 if cand.lower().startswith(last_tok.lower()) and last_tok else 0.0
        score = max(s1, 0.6*s2) + prefix_boost
        if abs(len(tail.split()) - len(cand.split())) > 6: score *= 0.8
        if score > 0.18: out.append((score, cand))
    if last_tok:
        close = get_close_matches(last_tok.lower(), COMMON_WORDS, n=3, cutoff=0.6)
        for c in close:
            s = _similarity(last_tok, c) + 0.05; out.append((s, c.capitalize()))
    if not out: return []
    top = heapq.nlargest(max_suggestions, out, key=lambda x: x[0])
    return [(ph, float(sc)) for sc, ph in top]

# ---- Camera open helper (try multiple backends on Windows) ----
def open_camera_prefer_windows():
    prefs = []
    if hasattr(cv2, "CAP_DSHOW"): prefs += [(i, cv2.CAP_DSHOW) for i in range(4)]
    if hasattr(cv2, "CAP_MSMF"):  prefs += [(i, cv2.CAP_MSMF)  for i in range(4)]
    prefs += [(i, 0) for i in range(4)]
    for idx, backend in prefs:
        cap = cv2.VideoCapture(idx, backend) if backend else cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                print(f" Camera opened: index={idx} backend={backend}")
                return cap
            cap.release()
    return None




# ---- UI helper functions (rounded panels, badges, suggestion cards) ----
def rounded_rect(img, tl, br, color, radius=12, thickness=-1, opacity=0.75):
    """Draw a rounded rectangle by drawing filled rect + 4 corner circles then alpha-blend."""
    overlay = img.copy()
    x1, y1 = tl; x2, y2 = br
    # filled rectangle center
    cv2.rectangle(overlay, (x1+radius, y1), (x2-radius, y2), color, -1)
    cv2.rectangle(overlay, (x1, y1+radius), (x2, y2-radius), color, -1)
    # corners
    cv2.circle(overlay, (x1+radius, y1+radius), radius, color, -1)
    cv2.circle(overlay, (x2-radius, y1+radius), radius, color, -1)
    cv2.circle(overlay, (x1+radius, y2-radius), radius, color, -1)
    cv2.circle(overlay, (x2-radius, y2-radius), radius, color, -1)
    cv2.addWeighted(overlay, opacity, img, 1 - opacity, 0, img)

def draw_badge(img, text, topright, bg_color, txt_color=UI_TEXT, pad=(10,6)):
    """Draw a small pill badge anchored at topright=(x,y). Returns top-left & bottom-right of badge rect.
    Robust text-size measurement that works across Pillow versions.
    """
    (x, y) = topright

    # Create a PIL draw object to measure text
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)

    # Robust text measurement: try several methods in order
    w = h = None
    try:
        # Pillow >= 8: textbbox is the most reliable
        bbox = draw.textbbox((0, 0), text, font=UI_FONT)
        w = bbox[2] - bbox[0]; h = bbox[3] - bbox[1]
    except Exception:
        try:
            # Some builds have textsize (older)
            w, h = draw.textsize(text, font=UI_FONT)
        except Exception:
            try:
                # Try the font object directly
                w, h = UI_FONT.getsize(text)
            except Exception:
                try:
                    # getbbox on font
                    bbox = UI_FONT.getbbox(text)
                    w = bbox[2] - bbox[0]; h = bbox[3] - bbox[1]
                except Exception:
                    # Last resort: estimate
                    w = int(len(text) * 8)
                    h = 14

    bw = int(w + pad[0]*2); bh = int(h + pad[1]*2)
    topleft = (int(x - bw), int(y))
    bottomright = (int(x), int(y + bh))

    # draw rounded pill background
    rounded_rect(img, topleft, bottomright, bg_color, radius=bh//2, opacity=0.9)

    # draw text centered in pill using PIL (ensures unicode fonts render)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    text_x = topleft[0] + pad[0]
    text_y = topleft[1] + pad[1]
    draw.text((text_x, text_y), text, font=UI_FONT, fill=txt_color)
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    return topleft, bottomright



def draw_progress_bar(img, topleft, width, height, progress, bar_color=UI_ACCENT, bg_color=(40,40,40)):
    x, y = topleft
    br = (x + width, y + height)
    rounded_rect(img, (x, y), br, bg_color, radius=height//2, opacity=0.85)
    if progress > 0:
        filled_w = int(width * max(0.0, min(1.0, progress)))
        rounded_rect(img, (x, y), (x + filled_w, y + height), bar_color, radius=height//2, opacity=0.95)

def draw_suggestions_card(img, suggestions, highlight_idx=0, topleft=(14,110), card_w=520):
    """Draw a vertical card listing suggestions (max 3)."""
    x, y = topleft
    h_line = 28
    padding = 12
    entries = suggestions[:3]
    card_h = padding*2 + h_line * max(1, len(entries))
    rounded_rect(img, (x-8, y-8), (x + card_w, y + card_h + 8), UI_PANEL, radius=14, opacity=0.85)
    # Header small
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    header_txt = "Suggestions"
    draw.text((x + padding, y), header_txt, font=UI_FONT, fill=UI_SUB)
    # entries
    for i, (ph, sc) in enumerate(entries):
        yy = y + padding + h_line * i
        # highlight background
        if i == highlight_idx:
            rounded_rect(img, (x + padding - 6, yy - 2), (x + card_w - padding + 6, yy + h_line - 6), UI_ACCENT, radius=10, opacity=0.2)
            txt_color = (255,255,255)
            thickness =1
        else:
            txt_color = UI_TEXT
            thickness =1
            cv2.putText(img, ph, (x + padding + 2, yy + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.50, txt_color, thickness, cv2.LINE_AA)
            
        # draw text via PIL to support unicode nicely
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.text((x + padding, yy), ph, font=UI_FONT, fill=txt_color)
        img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def draw_transcript_panel(img, text, topleft=(14, 58), panel_w=960, panel_h=42):
    x, y = topleft
    rounded_rect(img, (x-8, y-8), (x + panel_w + 8, y + panel_h + 8), UI_PANEL, radius=12, opacity=0.85)
    # small muted label
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text((x + 10, y), "Transcript", font=UI_FONT, fill=UI_SUB)
    # transcript (clamped to width, draw ellipsis if needed)
    max_w = panel_w - 140
    tx = text if len(text) < 200 else "..." + text[-200:]
    # wrap/clamp using PIL
    draw.text((x + 10, y + 18), tx, font=UI_FONT, fill=UI_TEXT)
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

def draw_ui(frame, transcript_str, live_suggestions, live_suggestion_idx, exact_suggestion, fist_cooldown, max_cooldown, use_gpu, tts_enabled):
    Hf, Wf = frame.shape[:2]
    # Top-left app panel (title + badges)
    rounded_rect(frame, (8, 8), (Wf - 8, 140), UI_BG, radius=14, opacity=0.6)
    # Title
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    title = "Air Pen — Smart OCR & Suggestions"
    draw.text((24, 12), title, font=UI_FONT, fill=UI_TEXT)
    imgtmp = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    frame[:] = imgtmp
    # Badges on top-right
    br_x = Wf - 16
    # GPU badge
    gpu_text = "GPU" if use_gpu else "CPU"
    draw_badge(frame, gpu_text, (br_x, 12), UI_ACCENT if use_gpu else UI_WARN)
    # TTS badge
    tts_text = "TTS" if tts_enabled else "TTS-?"
    draw_badge(frame, tts_text, (br_x - 110, 12), UI_ACCENT if tts_enabled else UI_DIM)
    # Draw transcript panel
    draw_transcript_panel(frame, transcript_str, topleft=(24, 48), panel_w=min(1150, Wf-200), panel_h=46)
    # Draw exact suggestion if exists
    if exact_suggestion:
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        draw.text((24, 110), f"Exact: {exact_suggestion}", font=UI_FONT, fill=UI_SUB)
        frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    # Draw suggestions card
    if live_suggestions:
        draw_suggestions_card(frame, live_suggestions, highlight_idx=live_suggestion_idx, topleft=(24, 136), card_w=min(620, Wf-48))
    # Draw cooldown bar top-right under badges
    if max_cooldown > 0:
        prog = max(0.0, min(1.0, (max_cooldown - fist_cooldown) / float(max_cooldown)))
        draw_progress_bar(frame, (Wf - 220, 48), width=180, height=14, progress=prog, bar_color=UI_ACCENT, bg_color=(30,30,30))
        # label
        pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)); draw = ImageDraw.Draw(pil)
        draw.text((Wf - 220, 66), "Capture cooldown", font=UI_FONT, fill=UI_SUB)
        frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)




def merge_letter_runs(tokens):
    """
    Given a list of tokens (transcript items), merge consecutive tokens that
    are single letters into a single word. Keeps tokens that are length>1 alone.
    Example: ["Play", "B", "A", "L", "L"] -> ["Play", "BALL"]
    """
    if not tokens:
        return tokens
    out = []
    run = []
    for t in tokens:
        t_stripped = (t or "").strip()
        # treat single-character A-Z as letter run
        if len(t_stripped) == 1 and t_stripped.isalpha():
            run.append(t_stripped.upper())
        else:
            if len(run) >= 2:
                out.append("".join(run))   # join run into word
            elif len(run) == 1:
                out.append(run[0])         # single letter left alone
            run = []
            out.append(t_stripped)
    # flush tail run
    if len(run) >= 2:
        out.append("".join(run))
    elif len(run) == 1:
        out.append(run[0])
    return out





# ---- Main ----
def main():
    cap = open_camera_prefer_windows()
    if cap is None:
        msg = " Could not open webcam."
        print(msg)
        blank = np.zeros((260, 900, 3), dtype=np.uint8)
        cv2.putText(blank, msg, (18, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Camera Error", blank); cv2.waitKey(3000)
        raise RuntimeError(msg)

    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.7, min_tracking_confidence=0.7)

    ok, frame0 = cap.read()
    if not ok:
        raise RuntimeError("Camera read failed.")
    frame0 = cv2.flip(frame0, 1); H, W = frame0.shape[:2]
    ink = np.zeros((H, W), dtype=np.uint8)

    transcript = []           # list of captured words/phrases
    drawing = False
    last_pt = None
    ema_pt = None
    fist_cooldown = 0
    was_fist = False
    
    
    # suggestion state
    live_suggestions = []
    live_suggestion_idx = 0
    exact_suggestion = ""
    live_matchlen = 0
    
          # overlay (translation) state — must exist before first read
    overlay_text = ""
    overlay_until = 0.0

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    print("\n" + "="*60)
    print(" AIR PEN - GPU ACCELERATED (merged features)")
    print("="*60)
    print(" DRAW: Point with index finger (others down)")
    print(" CAPTURE: Make a FIST to detect & save letter/number")
    print(" KEYS: [C]=Clear | [S]=Save image | [Q]=Quit | [M]=Manual transcript | [F]=Accept suggestion")
    print("       [Tab/N]=Cycle suggestions | [H]=Hindi | [E]=English | [P]=Speak (TTS)")
    print("="*60 + "\n")

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        hand_present = False; draw_now = False; fist_now = False

        if result.multi_hand_landmarks:
            hand_present = True
            hand = result.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            lm = [(int(p.x * W), int(p.y * H)) for p in hand.landmark]

            fist_now = is_fist(lm)
            draw_now = is_drawing_gesture(lm)

            pt = (lm[8][0], lm[8][1])
            ema_pt = ema_point(ema_pt, pt, SMOOTH_ALPHA)

            if draw_now:
                if not drawing:
                    drawing = True; last_pt = ema_pt
                else:
                    if last_pt and dist(last_pt, ema_pt) >= DOT_SPACING_PX:
                        cv2.line(ink, last_pt, ema_pt, 255, INK_THICKNESS, lineType=cv2.LINE_AA)
                        last_pt = ema_pt
            else:
                drawing = False; last_pt = None

            # Fist capture (gesture)
            if fist_now and not was_fist and fist_cooldown == 0:
                print("\n FIST DETECTED! Processing...")
                was_fist = True; fist_cooldown = FIST_COOLDOWN_FR
                ys, xs = np.where(ink > 0)
                print(f"Ink pixels: {len(xs)}")
                if len(xs) >= MIN_STROKE_PIXELS:
                    x1, x2 = max(0, xs.min() - BBOX_PAD), min(W - 1, xs.max() + BBOX_PAD)
                    y1, y2 = max(0, ys.min() - BBOX_PAD), min(H - 1, ys.max() + BBOX_PAD)
                    roi = ink[y1:y2+1, x1:x2+1]
                    if roi.size > 0:
                        detected = recognize_text_from_ink(roi)
                        if detected:
                            transcript.append(detected)
                            transcript = merge_letter_runs(transcript)
                            print(f"CAPTURED: '{detected}'")
                            print(" Transcript:", ' '.join(transcript))
                        else:
                            print(" No valid character detected")
                    ink[:] = 0
                    print("Canvas cleared for next character\n")
                else:
                    print(f" Not enough ink ({len(xs)} < {MIN_STROKE_PIXELS}). Draw bigger!\n")
            if not fist_now:
                was_fist = False

        # cooldown decrement
        if fist_cooldown > 0:
            fist_cooldown -= 1

        # Build HUD suggestion state from transcript string
        transcript_str = ' '.join(transcript).strip()
        tail = transcript_str[-HUD_TAIL_CHARS:]
        exact_suggestion, live_matchlen = phrase_suggestion_and_matchlen(tail)
        live_suggestions = suggest_phrases_live(transcript_str, max_suggestions=3)
        if live_suggestions:
            live_suggestion_idx = min(live_suggestion_idx, len(live_suggestions)-1)
        else:
            live_suggestion_idx = 0

        # Compose overlay frame
               # --- Styled UI draw (replaces legacy HUD drawing) ---
        color_ink = cv2.cvtColor(ink, cv2.COLOR_GRAY2BGR)
        ink_colored = np.zeros_like(color_ink)
        ink_colored[:, :, 1] = (ink > 0).astype(np.uint8) * 255  # green ink
        blended = cv2.addWeighted(frame, 1.0, ink_colored, CANVAS_ALPHA, 0)

        # Build transcript string and call draw_ui to render panels + suggestions
        transcript_str = ' '.join(transcript).strip()
        draw_ui(blended,
                transcript_str=transcript_str,
                live_suggestions=live_suggestions,
                live_suggestion_idx=live_suggestion_idx,
                exact_suggestion=exact_suggestion,
                fist_cooldown=fist_cooldown,
                max_cooldown=FIST_COOLDOWN_FR,
                use_gpu=USE_GPU,
                tts_enabled=TTS_OK)

        # Draw translation overlay (below suggestions) if active
        if 'overlay_text' in globals() and overlay_text and time.time() < overlay_until:
            blended = draw_text_unicode(blended, overlay_text, xy=(24, 240), font=HINDI_FONT,
                                        color_bgr=(0,255,255), max_width_px=blended.shape[1]-48)


        cv2.imshow(WINDOW_NAME, blended)
        key = cv2.waitKey(1) & 0xFF

        # Debug keycode
        if key != 255:
            try:
                ch = chr(key) if 32 <= key < 128 else ""
            except:
                ch = ""
            print(f"DEBUG: key={key} chr='{ch}'")

        if key == ord('q'):
            break
        elif key in (ord('c'), ord('C')):
            print("Manual clear"); ink[:] = 0
        elif key in (ord('s'), ord('S')):
            fname = f"airpen_{int(time.time())}.png"
            white = np.full((H, W), 255, dtype=np.uint8); out = white.copy()
            out[ink > 0] = 0; cv2.imwrite(fname, out); print(f" Saved {fname}")

        # Cycle suggestions: Tab or N
        if key == 9 or key in (ord('n'), ord('N')):
            if live_suggestions:
                live_suggestion_idx = (live_suggestion_idx + 1) % len(live_suggestions)
                print("DEBUG: cycled suggestion ->", live_suggestions[live_suggestion_idx][0])

        # Accept suggestion with F (prefers exact rule expansion)
        if key in (ord('f'), ord('F')):
            if live_matchlen and exact_suggestion:
                s = transcript_str.rstrip()
                toks = s.split()
                toks = toks[:-live_matchlen]
                new_text = (" ".join(toks) + " " if toks else "") + exact_suggestion
                transcript = [new_text]  # replace transcript with the accepted sentence
                live_suggestions = []; live_suggestion_idx = 0
                print("ACCEPTED PHRASE_RULES suggestion:", exact_suggestion)
            elif live_suggestions:
                sug = live_suggestions[live_suggestion_idx][0]
                # replace entire transcript with suggestion for simplicity
                transcript = [sug]
                live_suggestions = []; live_suggestion_idx = 0
                print("ACCEPTED SUGGESTION:", sug)

        # Manual input mode (M) — replace transcript with typed input
        if key in (ord('m'), ord('M')):
            print("\n🟡 Manual Input Mode — type your sentence and press ENTER:")
            sys.stdout.flush()
            try:
                user_text = input().strip()
            except Exception as e:
                print("Manual input failed:", e); user_text = ""
            if user_text:
                transcript = [user_text]
                exact_suggestion, live_matchlen = phrase_suggestion_and_matchlen(' '.join(transcript)[-HUD_TAIL_CHARS:])
                live_suggestions = suggest_phrases_live(' '.join(transcript), max_suggestions=3)
                live_suggestion_idx = 0
                print("📝 Transcript manually set to:", repr(' '.join(transcript)))
            else:
                print("⚠️ Empty input ignored.")

        # Translate Hindi (H) / English (E)
        if key in (ord('h'), ord('H')):
            try:
                src = get_last_sentence(' '.join(transcript)).strip()
                print("DEBUG: H pressed. src:", repr(src))
                if src:
                    src_norm = _normalize_for_translate(src)
                    out = translate_safe(src_norm, target_lang="hi")
                    if isinstance(out, str) and out.startswith("[no-translate:"):
                        print("translate_safe: no translator available or translation failed. Output:", out)
                        overlay_text = f"HI: {src}"
                    else:
                        overlay_text = f"HI: {out}"
                    overlay_until = time.time() + 5.0
                    print("🟢 HI:", out)
                else:
                    overlay_text = "HI: (no sentence to translate)"; overlay_until = time.time() + 2.0
            except Exception as e:
                print("Error during H->HI translation:", e)
                overlay_text = "HI: (translation error)"; overlay_until = time.time() + 2.0

        if key in (ord('e'), ord('E')):
            try:
                src = get_last_sentence(' '.join(transcript)).strip()
                print("DEBUG: E pressed. src:", repr(src))
                if src:
                    out = translate_safe(src, target_lang="en")
                    overlay_text = f"EN: {out}"; overlay_until = time.time() + 3.0
                    print("🔵 EN:", out)
                else:
                    overlay_text = "EN: (no sentence to translate)"; overlay_until = time.time() + 2.0
            except Exception as e:
                print("Error during EN translation:", e)
                overlay_text = "EN: (translation error)"; overlay_until = time.time() + 2.0

        # Speak (TTS) with P (avoid conflict with Save S)
        if key in (ord('p'), ord('P')):
            s = ' '.join(transcript).strip()
            if s:
                speak(s)

    cap.release(); cv2.destroyAllWindows()
    print("\n" + "="*60); print(" FINAL TRANSCRIPT:"); print("="*60)
    print(' '.join(transcript)); print("="*60)

# small helper: get last sentence from the joined transcript
def get_last_sentence(s: str) -> str:
    s = (s or "").strip()
    if not s: return ""
    parts = re.split(r'([.!?])', s)
    if len(parts) < 2: return s
    sentences = []
    for i in range(0, len(parts)-1, 2):
        sentences.append((parts[i] + parts[i+1]).strip())
    tail = parts[-1].strip()
    if tail and not tail.endswith(('.', '!', '?')):
        sentences.append(tail)
    return sentences[-1].strip() if sentences else s

if __name__ == "__main__":
    import traceback, datetime, platform
    try:
        print("=== STARTING air_pen_merged.py ===")
        main()
    except BaseException as e:
        # Format traceback & environment info
        tb = traceback.format_exc()
        info = []
        info.append("==== air_pen crash report ====")
        info.append(f"Time: {datetime.datetime.now().isoformat()}")
        info.append(f"Exception type: {type(e)}")
        info.append(f"Exception repr: {repr(e)}")
        info.append("Platform: " + platform.platform())
        info.append("Python: " + sys.version.replace("\n", " "))
        info.append("\n--- Traceback ---\n")
        info.append(tb)
        info.append("\n--- End traceback ---\n")
        report = "\n".join(info)
        print(report)
        # write to file for safe keeping
        try:
            with open("air_pen_error_log.txt", "w", encoding="utf-8") as f:
                f.write(report)
            print("Wrote crash log to air_pen_error_log.txt")
        except Exception as wf:
            print("Failed to write crash log:", wf)
        # keep terminal open so we can inspect
        try:
            input("Press Enter to exit (keeps terminal open so you can read the error)...")
        except Exception:
            pass


