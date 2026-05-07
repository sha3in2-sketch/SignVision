# test.py — Hybrid SignVision + Stable Letters + TTS + Phrase Suggestions + Translate (Hindi/English)
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import math, os, time, difflib
import heapq
from difflib import SequenceMatcher, get_close_matches
import sys


# --- ADD THESE ---
from PIL import Image, ImageDraw, ImageFont
# -----------------

# ----------- CONFIG -----------
MODEL_PATH = "sign_language_model.h5"
IMG_SIZE = 64
NO_HAND_SPACE_SECONDS = 2.5
STABILITY_FRAMES = 5
CONF_THRESH = 0.60          # model confidence for fallback
HUD_TAIL_CHARS = 48
DRAW_DEBUG = False          # True => draw ROI/conf
# ------------------------------

# ===== TTS (pyttsx3) =====
TTS_OK = False
try:
    import pyttsx3
    try:
        TTS_ENGINE = pyttsx3.init(driverName='sapi5')  # clearer on Windows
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
    RATE = 160
    VOL = 1.0
    TTS_ENGINE.setProperty("rate", RATE)
    TTS_ENGINE.setProperty("volume", VOL)
    TTS_OK = True
except Exception:
    TTS_ENGINE = None
    voices, VOICE_IDX = [], 0
    RATE, VOL = 160, 1.0

def speak(text):
    """Speak full transcript now."""
    global TTS_ENGINE, TTS_OK
    if not TTS_OK or TTS_ENGINE is None:
        print("🔇 TTS not available.")
        return
    text = text.strip()
    if not text:
        print("🔇 Nothing to speak.")
        return
    try:
        _apply_voice()
        TTS_ENGINE.setProperty("rate", RATE)
        TTS_ENGINE.setProperty("volume", VOL)
        TTS_ENGINE.say(text)
        TTS_ENGINE.runAndWait()
        print("🔊 Spoke.")
    except Exception as e:
        print("TTS error:", e)
        try:
            TTS_ENGINE = pyttsx3.init()
            _apply_voice()
            TTS_ENGINE.setProperty("rate", RATE)
            TTS_ENGINE.setProperty("volume", VOL)
        except Exception as e2:
            print("TTS re-init error:", e2)
            TTS_ENGINE = None
            TTS_OK = False

# ===== Spellcheck (optional) =====
try:
    import enchant
    ENCHANT_OK = True
    EN_DICT = enchant.Dict("en-US")
except Exception:
    ENCHANT_OK = False
    EN_DICT = None

# ===== Translation helper (works even if translate_util missing) =====
TRANSLATE_OK = True

def _normalize_for_translate(text):
    # Trim, remove extra spaces, keep punctuation for meaning, but collapse letter-by-letter cases like "H E L L O" -> "HELLO"
    t = (text or "").strip()
    if not t:
        return ""
    parts = t.split()
    if all(len(p) == 1 for p in parts) and len(parts) > 1:
        t = "".join(parts)
    return t

def translate_safe(text, target_lang="hi"):
    text = _normalize_for_translate(text)
    if not text:
        return ""
    # Try user helper first if present
    try:
        from translate_util import translate as _u
        out = _u(text, target_lang=target_lang)
        print("translate_safe: used translate_util")
        return out
    except Exception:
        pass

    # Try deep-translator (GoogleTranslator) if installed
    try:
        from deep_translator import GoogleTranslator
        out = GoogleTranslator(source="auto", target=target_lang).translate(text)
        print("translate_safe: used deep_translator.GoogleTranslator")
        return out
    except Exception:
        pass

    # Try googletrans (community library) as a fallback
    try:
        from googletrans import Translator
        tr = Translator()
        res = tr.translate(text, dest=target_lang)
        out = getattr(res, "text", None) or str(res)
        print("translate_safe: used googletrans.Translator")
        return out
    except Exception:
        pass

    # Final fallback: mark as no-translate so you can detect it in UI
    return f"[no-translate:{target_lang}] {text}"

# ===== MediaPipe =====
mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

# ===== Load model =====
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("❌ sign_language_model.h5 not found!")
print("➡️ Found model file, loading...")
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully.")
labels = [chr(i) for i in range(65, 91)]  # A..Z

# --- ADD THIS: LOAD HINDI FONT ---
FONT_PATH = "NotoSansDevanagari-Regular.ttf"
try:
    HINDI_FONT = ImageFont.truetype(FONT_PATH, 32)
    print(f"✅ Loaded Hindi font: {FONT_PATH}")
except IOError:
    print(f"❌❌❌ FONT FILE NOT FOUND: {FONT_PATH}")
    print("The program will crash when you press 'H'.")
    print("➡️ SOLUTION: Download 'NotoSansDevanagari-Regular.ttf' from Google Fonts")
    print("     and place it in the same folder as this .py script.")
    raise FileNotFoundError(f"Could not find font file: {FONT_PATH}")
# ----------------------------------

try:
    in_shape = model.input_shape
    if isinstance(in_shape, list): in_shape = in_shape[0]
    channels = in_shape[-1]
except Exception:
    channels = 1

print(f"🔊 TTS: {'ON' if TTS_OK else 'OFF'} | 🪄 Spellcheck: {ENCHANT_OK} | 🌐 Translate: {TRANSLATE_OK}")
print(f"🧠 Model expects channels={channels}, img={IMG_SIZE}x{IMG_SIZE}")

# ===== Helpers =====
def get_last_sentence(s: str) -> str:
    """Return the last sentence from a text (split by . ! ?)."""
    s = (s or "").strip()
    if not s:
        return ""
    import re
    parts = re.split(r'([.!?])', s)
    if len(parts) < 2:
        return s
    sentences = []
    for i in range(0, len(parts)-1, 2):
        sentences.append((parts[i] + parts[i+1]).strip())
    tail = parts[-1].strip()
    if tail and not tail.endswith(('.', '!', '?')):
        sentences.append(tail)
    return sentences[-1].strip() if sentences else s

def dist(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])

def _palm_width(lm):
    """Approx palm scale using index MCP (5) to pinky MCP (17)."""
    return max(1.0, dist(lm[5], lm[17]))

def _bbox_diag(lm):
    xs = [p[0] for p in lm]; ys = [p[1] for p in lm]
    return math.hypot(max(xs)-min(xs), max(ys)-min(ys))

def thumb_extension_score(lm):
    """Thumb extension normalized to palm width."""
    PW = _palm_width(lm)
    return math.hypot(lm[4][0]-lm[2][0], lm[4][1]-lm[2][1]) / PW

def fingers_up(lm):
    """
    Returns [thumb, index, middle, ring, pinky] booleans.
    tip.y < pip.y => up for index..pinky; thumb by lateral test.
    """
    up = [False]*5
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]
    for i in range(1, 5):
        up[i] = lm[tips[i]][1] < lm[pips[i]][1]
    up[0] = lm[tips[0]][0] > lm[pips[0]][0]
    return up

def angle_between(a, b, c):
    ab = (a[0]-b[0], a[1]-b[1])
    cb = (c[0]-b[0], c[1]-b[1])
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    mag_ab = math.hypot(*ab); mag_cb = math.hypot(*cb)
    if mag_ab * mag_cb == 0:
        return 0.0
    cos_t = max(-1.0, min(1.0, dot/(mag_ab*mag_cb)))
    return math.degrees(math.acos(cos_t))

# --- Unicode text drawing using PIL (good for Hindi) ---
def draw_text_unicode(frame_bgr, text, xy=(16, 190), font=None,
                      color_bgr=(0,255,255), max_width_px=None, line_spacing=6):
    """
    Draw Unicode text (Hindi etc.) on an OpenCV BGR frame using PIL.
    Auto-wraps text to fit max_width_px and draws a dark background box.
    """
    if font is None:
        font = ImageFont.load_default()

    img_pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    if max_width_px is None:
        max_width_px = img_pil.width - xy[0] - 16

    words = str(text).split()
    lines = []
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        if draw.textlength(test, font=font) <= max_width_px:
            cur = test
        else:
            if cur:
                lines.append(cur)
            if draw.textlength(w, font=font) > max_width_px and cur == "":
                lines.append(w)
                cur = ""
            else:
                cur = w
    if cur:
        lines.append(cur)

    line_heights = []
    max_line_w = 0
    for ln in lines:
        w, h = draw.textbbox((0,0), ln, font=font)[2:]
        line_heights.append(h)
        max_line_w = max(max_line_w, w)
    total_h = sum(line_heights) + line_spacing * (len(lines)-1)

    pad = 10
    box_tl = (xy[0]-pad, xy[1]-pad)
    box_br = (xy[0]+max_line_w+pad, xy[1]+total_h+pad)
    draw.rectangle([box_tl, box_br], fill=(0,0,0))

    y = xy[1]
    color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
    for i, ln in enumerate(lines):
        draw.text((xy[0], y), ln, font=font, fill=color_rgb)
        y += line_heights[i] + line_spacing

    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

# ===== Rule-based layer (ASL static letters) =====
def rule_based_letter(lm):
    """
    Heuristic ASL letter guess from landmarks.
    Uses palm-relative thresholds so O is distinct from C/E.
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

    PW   = _palm_width(lm)     # ~hand size
    DIAG = _bbox_diag(lm)

    d_thumb_idx   = dist(thumb_tip, idx_tip)
    d_thumb_wrist = dist(thumb_tip, wrist)
    d_idx_wrist   = dist(idx_tip, wrist)

    # A vs E
    if not idx and not mid and not ring and not pinky:
        if thumb_tip[1] < idx_tip[1] - 8:   # thumb above index tip line
            return "A"
        idx_base = lm[5]; mid_base = lm[9]
        if (thumb_tip[1] > idx_base[1] and thumb_tip[1] > mid_base[1] and
            d_thumb_wrist < 0.65 * PW):
            return "E"

    # B
    if idx and mid and ring and pinky and not thumb:
        return "B"

    # O (robust): tips very close + both away from wrist + index slightly curved
    if (not mid and not ring and not pinky):
        close_by_palm  = d_thumb_idx <= 0.38 * PW
        close_by_diag  = d_thumb_idx <= 0.22 * DIAG
        far_from_wrist = (d_thumb_wrist >= 0.55 * PW) and (d_idx_wrist >= 0.55 * PW)
        idx_curved     = idx_tip[1] > (idx_pip[1] - 10)
        if (close_by_palm or close_by_diag) and far_from_wrist and idx_curved:
            return "O"

    # C: curved but not closed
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

    # I (pinky only, thumb tucked)
    if (not idx and not mid and not ring) and pinky:
        t_ext = thumb_extension_score(lm)
        t_wrist = dist(lm[4], wrist)
        if (t_ext < 0.45) and (t_wrist < 0.55 * PW):
            return "I"

    # K
    if idx and mid and not ring and not pinky and up[0]:
        if thumb_tip[0] < idx_tip[0] and thumb_tip[0] > mid_tip[0]:
            return "K"

    # M / N
    if not idx and not mid and not ring and not pinky:
        if (thumb_tip[1] > lm[10][1]) and (thumb_tip[0] < lm[2][0]):
            return "M"
        if lm[6][1] < thumb_tip[1] < lm[10][1]:
            return "N"

    # P
    if idx and mid and not ring and not pinky and up[0]:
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
    if not mid and not ring and not pinky and (lm[8][1] > lm[6][1]):
        return "X"

    # Y (🤙)
    if pinky and (not idx and not mid and not ring):
        t_ext = thumb_extension_score(lm)
        t_wrist = dist(lm[4], wrist)
        tp_spread = dist(lm[4], lm[20])
        if (t_ext >= 0.55) and (t_wrist >= 0.60 * PW) and (tp_spread >= 0.65 * PW):
            return "Y"

    return None

# ===== Auto-correct + phrases =====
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

def autocorrect_last_word(transcript):
    s = transcript.rstrip()
    if not s:
        return transcript, False
    parts = s.split(" ")
    last = parts[-1]
    if not last or len(last) < 2:
        return transcript, False

    if ENCHANT_OK:
        try:
            if EN_DICT.check(last):
                return transcript, False
            sug = EN_DICT.suggest(last)
            if sug:
                parts[-1] = sug[0]
                return " ".join(parts) + " ", True
        except Exception:
            pass

    cand = difflib.get_close_matches(last, COMMON_WORDS, n=1, cutoff=0.75)
    if cand:
        parts[-1] = cand[0]
        return " ".join(parts) + " ", True

    return transcript, False

def phrase_suggestion_and_matchlen(transcript_tail):
    tail = transcript_tail.lower().strip()
    if not tail:
        return "", 0
    toks = tail.split()
    for pat, expansion in PHRASE_RULES:
        k = len(pat)
        if len(toks) >= k and toks[-k:] == pat:
            return expansion, k
    return "", 0

# -----------------------
# ===== SUGGESTION HELPERS (inserted) =====
# -----------------------
# Build a canonical small-corpus of suggestions (phrase_rules expansions + single-word map)
SUGGESTION_PHRASES = [exp for (_, exp) in PHRASE_RULES]
SUGGESTION_PHRASES += [w.capitalize() for w in COMMON_WORDS if len(w) > 2]

def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def suggest_phrases_live(transcript: str, max_suggestions=3, max_tail_words=6):
    out = []
    text = (transcript or "").strip()
    if not text:
        return []

    toks = text.split()
    tail = " ".join(toks[-max_tail_words:]) if toks else text
    last_tok = toks[-1] if toks else ""

    for cand in SUGGESTION_PHRASES:
        s1 = _similarity(tail, cand)
        s2 = _similarity(last_tok, cand)
        prefix_boost = 0.1 if cand.lower().startswith(last_tok.lower()) and last_tok else 0.0
        score = max(s1, 0.6*s2) + prefix_boost
        if abs(len(tail.split()) - len(cand.split())) > 6:
            score *= 0.8
        if score > 0.18:
            out.append((score, cand))

    if last_tok:
        close = get_close_matches(last_tok.lower(), COMMON_WORDS, n=3, cutoff=0.6)
        for c in close:
            s = _similarity(last_tok, c) + 0.05
            out.append((s, c.capitalize()))

    if not out:
        return []
    top = heapq.nlargest(max_suggestions, out, key=lambda x: x[0])
    return [(ph, float(sc)) for sc, ph in top]

# ===== Main =====
CAM_IDX = 0
if os.name == 'nt':
    cap = cv2.VideoCapture(CAM_IDX, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(CAM_IDX)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Close other apps using the camera.")
cv2.namedWindow("🧠 Hybrid SignVision", cv2.WINDOW_NORMAL)

hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)

print("✋ Hybrid SignVision + TTS + Auto-fill — Press Q to quit")
print("⌨️  Space='. ' | S=Speak | F=Accept phrase | H=Hindi | E=English | V=Voice | [ / ] rate | - / = volume")

overlay_text  = ""
overlay_until = 0.0

prev_letter    = "-"
transcript     = ""
stable_letter  = "-"
same_count     = 0
last_hand_time = time.time()
live_suggestion = ""
live_matchlen   = 0

# SUGGESTION state
live_suggestions = []        # list of (phrase, score)
live_suggestion_idx = 0      # which suggestion is highlighted

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    letter = "-"
    hand_present = False

    if result.multi_hand_landmarks:
        hand_present = True
        last_hand_time = time.time()

        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            h, w, _ = frame.shape
            lm = [(int(l.x*w), int(l.y*h)) for l in hand_landmarks.landmark]

            # RULE prediction
            rule_pred = rule_based_letter(lm)

            # MODEL prediction (ROI around hand)
            xs = [p[0] for p in lm]; ys = [p[1] for p in lm]
            x_min, y_min = max(min(xs), 0), max(min(ys), 0)
            x_max, y_max = min(max(xs), w-1), min(max(ys), h-1)

            roi = frame[y_min:y_max, x_min:x_max]
            model_pred, conf = "-", 0.0
            if roi.size > 0 and (y_max-y_min) > 0 and (x_max-x_min) > 0:
                resized = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
                if channels == 1:
                    grey = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    inp = grey.reshape(1, IMG_SIZE, IMG_SIZE, 1) / 255.0
                else:
                    rgb_in = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    inp = rgb_in.reshape(1, IMG_SIZE, IMG_SIZE, 3) / 255.0
                preds = model.predict(inp, verbose=0)
                model_pred = labels[int(np.argmax(preds))]
                conf = float(np.max(preds))

            # FUSION
            if rule_pred is not None:
                letter = rule_pred
            elif conf >= CONF_THRESH:
                letter = model_pred
            else:
                letter = "-"

            if DRAW_DEBUG:
                cv2.rectangle(frame, (x_min,y_min), (x_max,y_max), (180,255,180), 1)
                cv2.putText(frame, f"model:{model_pred} {conf:.2f}", (10, 170),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150,200,255), 2)

    # Stabilize letters
    if letter == stable_letter:
        same_count += 1
    else:
        same_count = 0
        stable_letter = letter

    if same_count >= STABILITY_FRAMES and letter != "-" and letter != prev_letter:
        transcript += letter
        prev_letter = letter
        same_count = 0

    # Auto-space + autocorrect when idle
    if not hand_present and (time.time() - last_hand_time) >= NO_HAND_SPACE_SECONDS:
        if not transcript.endswith(" "):
            transcript += " "
            transcript, _ = autocorrect_last_word(transcript)
        last_hand_time = time.time()

    # Live phrase suggestion - exact match + fuzzy live suggestions
    tail = transcript[-HUD_TAIL_CHARS:]
    # exact rule match (keeps legacy PHRASE_RULES behavior)
    exact_suggestion, live_matchlen = phrase_suggestion_and_matchlen(tail)

    # build fuzzy live suggestions (top-3)
    live_suggestions = suggest_phrases_live(transcript, max_suggestions=3)
    if live_suggestions:
        live_suggestion_idx = min(live_suggestion_idx, len(live_suggestions)-1)
        live_suggestion = live_suggestions[live_suggestion_idx][0]
    else:
        live_suggestion = ""
        live_suggestion_idx = 0

    # HUD
    cv2.putText(frame, f"Letter: {letter}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 255, 0), 3)
    cv2.putText(frame, f"Transcript: {transcript[-HUD_TAIL_CHARS:]}",
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    vname = (voices[VOICE_IDX].name if (TTS_OK and voices) else "N/A")
    status = f"TTS:{'ON' if TTS_OK else 'OFF'} ({vname} {RATE} {VOL:.2f})  Suggestion:{'YES' if live_suggestion else 'NO'}"
    cv2.putText(frame, status, (10, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,0), 2)
    cv2.putText(frame, "[Space]=.  [S]=Speak  [F]=Accept  [H]=Hindi  [E]=English  [V]=Voice  [ / ]=Rate  -/==Vol",
                (10, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (180,180,255), 2)

    # show top-3 suggestions on HUD
    if live_suggestions:
        base_y = 195
        for i, (ph, sc) in enumerate(live_suggestions):
            prefix = ">" if i == live_suggestion_idx else " "
            y = base_y + (22 * i)
            cv2.putText(frame, f"{prefix} {ph} ({sc:.2f})", (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255 if i==live_suggestion_idx else 200, 180), 2)

    # Translation overlay (3s)
    now = time.time()
    if 'overlay_text' not in globals():
        overlay_text = ""
        overlay_until = 0.0
    if overlay_text and now < overlay_until:
        frame = draw_text_unicode(
            frame,
            overlay_text,
            xy=(16, 180),
            font=HINDI_FONT,
            color_bgr=(0, 255, 255),
            max_width_px=frame.shape[1]-32  # wrap to window width
        )
    else:
        overlay_text = ""

    # Show & read key (SINGLE waitKey)
    cv2.imshow("🧠 Hybrid SignVision", frame)
    key = cv2.waitKey(1) & 0xFF

    # DEBUG: print key codes (only when a key is pressed)
    if key != 255:
        try:
            ch = chr(key) if 32 <= key < 128 else ""
        except:
            ch = ""
        print(f"DEBUG: key={key} chr='{ch}'")

    # Quit
    if key == ord('q'):
        break

    # Speak transcript
    if key in (ord('s'), ord('S')):
        speak(transcript.strip())

    # Cycle suggestions with Tab (9) or 'n' / 'N'
    if key == 9 or key in (ord('n'), ord('N')):
        if live_suggestions:
            live_suggestion_idx = (live_suggestion_idx + 1) % len(live_suggestions)
            live_suggestion = live_suggestions[live_suggestion_idx][0]
            print("DEBUG: cycled suggestion ->", live_suggestion)

    # Accept highlighted suggestion with F (combined with exact rule match if available)
    if key in (ord('f'), ord('F')):
        # if exact PHRASE_RULES matched, prefer that (replace tail tokens that matched)
        if live_matchlen and exact_suggestion:
            s = transcript.rstrip()
            toks = s.split()
            toks = toks[:-live_matchlen]
            transcript = (" ".join(toks) + " " if toks else "") + exact_suggestion + " "
            print("ACCEPTED PHRASE_RULES suggestion:", exact_suggestion)
            # reset fuzzy suggestions too
            live_suggestions = []
            live_suggestion_idx = 0
            live_suggestion = ""
        elif live_suggestions:
            sug = live_suggestions[live_suggestion_idx][0]
            toks = transcript.rstrip().split()
            # keep everything except last up to 6 tokens (adjust 6->3 if you prefer)
            keep = max(0, len(toks) - 6)
            transcript = (" ".join(toks[:keep]) + " " if toks[:keep] else "") + sug + " "
            live_suggestions = []
            live_suggestion_idx = 0
            live_suggestion = ""
            print("ACCEPTED SUGGESTION:", sug)

    # Space => ". "
    if key == 32:
        if not transcript.endswith(". "):
            transcript = (transcript.rstrip() + ". ").replace("  ", " ")



# ===== Manual transcript input mode =====
    # ===== Manual transcript input mode (press M) =====
    if key in (ord('m'), ord('M')):
        print("\n🟡 Manual Input Mode — type your sentence and press ENTER:")
        sys.stdout.flush()
        try:
            user_text = input().strip()
        except Exception as e:
            print("Manual input failed:", e)
            user_text = ""
        if user_text:
            transcript = user_text + " "
            # recompute exact & fuzzy suggestions immediately
            exact_suggestion, live_matchlen = phrase_suggestion_and_matchlen(transcript[-HUD_TAIL_CHARS:])
            live_suggestions = suggest_phrases_live(transcript, max_suggestions=3)
            live_suggestion_idx = 0
            print("📝 Transcript manually set to:", repr(transcript))
        else:
            print("⚠️ Empty input ignored.")



    # Voice controls
    if key in (ord('v'), ord('V')) and TTS_OK and voices:
        VOICE_IDX = (VOICE_IDX + 1) % len(voices)
        try:
            TTS_ENGINE.setProperty("voice", voices[VOICE_IDX].id)
        except Exception:
            pass

    if key == ord('[') and TTS_OK:
        RATE = max(100, RATE - 10); TTS_ENGINE.setProperty("rate", RATE)
    if key == ord(']') and TTS_OK:
        RATE = min(220, RATE + 10); TTS_ENGINE.setProperty("rate", RATE)

    if key == ord('-') and TTS_OK:
        VOL = max(0.2, round(VOL - 0.1, 2)); TTS_ENGINE.setProperty("volume", VOL)
    if key in (ord('='), 187) and TTS_OK:
        VOL = min(1.0, round(VOL + 0.1, 2)); TTS_ENGINE.setProperty("volume", VOL)

    # ===== Translation hotkeys (fixed & safe) =====
        # ===== Translation hotkeys (fixed & safe) =====
    if key in (ord('h'), ord('H')):
        try:
            src = get_last_sentence(transcript).strip()
            print("DEBUG: H pressed. src:", repr(src))
            if src:
                src_norm = _normalize_for_translate(src)
                out = translate_safe(src_norm, target_lang="hi")
                # if translate_safe returned the fallback marker, show original instead
                if isinstance(out, str) and out.startswith("[no-translate:"):
                    print("translate_safe: no translator available or translation failed. Output:", out)
                    overlay_text = f"HI: {src}"   # fallback: show original
                else:
                    overlay_text = f"HI: {out}"
                overlay_until = time.time() + 5.0  # show for 5 seconds
                print("🟢 HI:", out)
            else:
                overlay_text = "HI: (no sentence to translate)"
                overlay_until = time.time() + 2.0
        except Exception as e:
            print("Error during H->HI translation:", e)
            overlay_text = "HI: (translation error)"
            overlay_until = time.time() + 2.0

    if key in (ord('e'), ord('E')):
        try:
            src = get_last_sentence(transcript).strip()
            print("DEBUG: E pressed. src:", repr(src))
            if src:
                out = translate_safe(src, target_lang="en")
                overlay_text  = f"EN: {out}"
                overlay_until = time.time() + 3.0
                print("🔵 EN:", out)
            else:
                overlay_text = "EN: (no sentence to translate)"
                overlay_until = time.time() + 2.0
        except Exception as e:
            print("Error during EN translation:", e)
            overlay_text = "EN: (translation error)"
            overlay_until = time.time() + 2.0
    # ==============================================


cap.release()
cv2.destroyAllWindows()
print("🧠 Transcript:", transcript.strip())
