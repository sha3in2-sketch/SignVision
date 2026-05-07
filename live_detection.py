"""
signvision_merged.py
Merged, single-file rule-based SignVision (A-Z best-effort).
Combines:
 - live_detection.py (simple finger-up rules for A,B,D,V,Y, smoothing + transcript)
 - test.py (improved C detection using curvature ratios)

How to use:
 1) pip install opencv-python mediapipe numpy
 2) python signvision_merged.py
 Press 'q' to quit. Transcript will be printed and saved to transcript_<ts>.txt
"""

import time
import math
from collections import deque, Counter
import cv2
import mediapipe as mp
import numpy as np
import os

# --------------- Config ---------------
SEQ_LEN = 5                 # frames for short smoothing
HISTORY_SIZE = 5
COOLDOWN_FRAMES = 8
NO_HAND_SPACE_SECONDS = 2.5
MIN_HAND_AREA = 1000        # min pixels for detection inside box
DEBUG = False               # set True to print debugging details to console
SAVE_TRANSCRIPT = True
# --------------------------------------

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# ---------- Geometry helpers ----------
def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

# fingers up routine (pixel coords)
def fingers_up_from_landmarks(lm_list):
    # expects list of 21 (x,y, z) where x,y are pixels
    tips = [4, 8, 12, 16, 20]
    pips = [3, 6, 10, 14, 18]  # slightly lower joint for reference
    up = [False] * 5
    try:
        # index..pinky: tip.y < pip.y => finger is up (origin at top-left)
        for i in range(1, 5):
            tip = lm_list[tips[i]]
            pip = lm_list[pips[i]]
            up[i] = tip[1] < pip[1]
        # thumb heuristic: tip.x greater than ip.x (assuming mirrored webcam — common)
        thumb_tip = lm_list[4]
        thumb_ip = lm_list[3]
        # If tip.x > ip.x -> thumb is usually extended to the right (for mirrored feed).
        up[0] = thumb_tip[0] > thumb_ip[0]
    except Exception:
        return [False]*5
    return up

# compute simple curvature ratios for C detection (like test.py)
def compute_curves(lm_list):
    # uses tip distances from wrist vs base distances
    tips = [4, 8, 12, 16, 20]
    bases = [2, 5, 9, 13, 17]
    curves = []
    for t, b in zip(tips, bases):
        try:
            tip_d = dist(lm_list[t], lm_list[0])
            base_d = dist(lm_list[b], lm_list[0])
            ratio = (tip_d / base_d) if base_d != 0 else 0
            curves.append(ratio)
        except Exception:
            curves.append(0)
    return curves

# ---------- Heuristic mapping (A-Z) ----------
def landmark_to_letter(lm_list):
    """
    Best effort rule-based mapping from landmarks -> letter (A..Z or None).
    Uses a mix of finger-up tests, distances and curvature for C.
    This is deterministic heuristics — won't be perfect but practical for static letters.
    """
    if not lm_list or len(lm_list) < 21:
        return None

    up = fingers_up_from_landmarks(lm_list)
    thumb, idx, mid, ring, pinky = up
    tip_idx = lm_list[8]
    tip_mid = lm_list[12]
    tip_ring = lm_list[16]
    tip_pink = lm_list[20]
    tip_thumb = lm_list[4]
    wrist = lm_list[0]

    d_idx_thumb = dist(tip_idx, tip_thumb)
    d_idx_mid = dist(tip_idx, tip_mid)
    d_mid_ring = dist(tip_mid, tip_ring)
    d_thumb_wrist = dist(tip_thumb, wrist)
    d_idx_pip = dist(tip_idx, lm_list[6])

    curves = compute_curves(lm_list)
    avg_curv = (curves[1] + curves[2]) / 2.0 if len(curves) >= 3 else 0.0
    if DEBUG:
        print(f"Fingers_up={up} | curves={[round(x,2) for x in curves]} | avg_curv={avg_curv:.2f} | d_idx_thumb={d_idx_thumb:.1f}")

    # RULES (order matters) - conservative and readable

    # A: fist (all four fingers down)
    if (not idx) and (not mid) and (not ring) and (not pinky):
        return "A"

    # B: flat palm (all four fingers up, thumb folded)
    if idx and mid and ring and pinky and (not thumb):
        return "B"

    # C: semi-curved hand — use avg curvature + thumb folded (from test.py)
    if (avg_curv >= 1.45 and avg_curv <= 2.3) and (not thumb):
        # ensure hand is not fully open (B) or fully closed (A)
        return "C"

    # D: index up only
    if idx and (not mid) and (not ring) and (not pinky):
        return "D"

    # E: curled fingers with thumb near wrist
    if (not idx) and (not mid) and (not ring) and (not pinky) and d_thumb_wrist < 40:
        return "E"

    # F: index+thumb touching, others up
    if idx and mid and ring and pinky and d_idx_thumb < 55:
        return "F"

    # G/H: index pointing sideways (approx). choose G if thumb out, H if thumb near index
    if idx and (not mid) and (not ring) and (not pinky):
        if thumb:
            return "G"
        else:
            return "H"

    # I/J: pinky up only => I (J dynamic)
    if (not idx) and (not mid) and (not ring) and pinky:
        return "I"

    # K: index+middle up with thumb between
    if idx and mid and (not ring) and (not pinky) and thumb:
        return "K"

    # L: thumb + index up
    if thumb and idx and (not mid) and (not ring) and (not pinky):
        return "L"

    # M / N: fists with thumb tucked under different fingers.
    if (not idx) and (not mid) and (not ring) and (not pinky) and d_thumb_wrist < 35:
        # use thumb horizontal position vs middle tip to decide
        if tip_thumb[0] < lm_list[12][0]:
            return "N"
        return "M"

    # O: circular shape (tips close)
    if d_idx_thumb < 45 and (not idx and not mid):
        return "O"

    # P / Q: rotated K/G family — approximate
    if idx and mid and (not ring) and (not pinky):
        if not thumb:
            return "P"
        else:
            return "Q"

    # R: index+middle up and close together
    if idx and mid and dist(tip_idx, tip_mid) < 40:
        return "R"

    # S: all fingers down, thumb in front (similar to A). Prefer A earlier.
    # T: thumb between index (hard); approximate by thumb near index base
    if (not idx) and (not mid) and (not ring) and (not pinky) and dist(tip_thumb, lm_list[2]) < 25:
        return "T"

    # U / V / W / X / Y
    if idx and mid and (not ring) and (not pinky):
        # U: two fingers together
        if dist(tip_idx, tip_mid) < 34:
            return "U"
        # V: two fingers separated
        return "V"

    if idx and mid and pinky and (not ring):
        return "W"

    # X: bent index (tip lower than pip) and others down
    if (lm_list[8][1] > lm_list[6][1]) and (not mid and not ring and not pinky):
        return "X"

    # Y: thumb+pinky
    if thumb and pinky and (not idx and not mid and not ring):
        return "Y"

    # Z is dynamic drawing shape with index — fallback: if index extended and mid down but we detect motion we would detect Z.
    # Static fallback: if index extended and tip traces diagonal shape (not available here) => skip; return None
    # Fall back to None / unknown
    return None

# ---------- Smoothing / main loop ----------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open webcam. Close other apps using camera.")
        return

    hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                           min_detection_confidence=0.55, min_tracking_confidence=0.5)

    seq_buf = deque(maxlen=SEQ_LEN)
    transcript = []
    prev_locked = None
    cooldown = 0
    last_hand_seen_time = time.time()
    box_size = 360

    print("✋ SignVision merged started — show your hand! Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Frame read failed, exiting.")
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        cx, cy = w//2, h//2
        half = box_size // 2
        box_tl = (cx-half, cy-half)
        box_br = (cx+half, cy+half)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        letter = None
        hand_in_box = False

        # draw base box
        cv2.rectangle(frame, box_tl, box_br, (0, 200, 0), 2)

        if results.multi_hand_landmarks:
            hand_lm = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand_lm, mp_hands.HAND_CONNECTIONS)

            # convert to pixel list
            lm_list = []
            for lm in hand_lm.landmark:
                lm_list.append((int(lm.x * w), int(lm.y * h), lm.z))

            # compute bounding box & centroid
            xs = [p[0] for p in lm_list]; ys = [p[1] for p in lm_list]
            x_min, x_max = min(xs), max(xs); y_min, y_max = min(ys), max(ys)
            w_box, h_box = x_max - x_min, y_max - y_min
            area = max(0, w_box * h_box)
            hand_cx = x_min + w_box//2
            hand_cy = y_min + h_box//2
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255,180,0), 1)

            # only proceed if hand centroid is inside box and area large enough
            if (box_tl[0] <= hand_cx <= box_br[0] and box_tl[1] <= hand_cy <= box_br[1]) and area >= MIN_HAND_AREA:
                hand_in_box = True
                last_hand_seen_time = time.time()
                # active box color
                cv2.rectangle(frame, box_tl, box_br, (0,255,0), 3)

                # get letter by heuristics (merges C/DC logic)
                letter = landmark_to_letter(lm_list)
                seq_buf.append(letter)
            else:
                # if hand present but not in box: clear buffer to avoid wrong detection
                seq_buf.clear()
        else:
            seq_buf.clear()

        # majority vote when buffer full
        if len(seq_buf) == SEQ_LEN:
            items = [x for x in seq_buf if x is not None]
            if items:
                maj, cnt = Counter(items).most_common(1)[0]
                if cnt >= (SEQ_LEN//2) and cooldown == 0:
                    # append if not same as last appended
                    if not transcript or transcript[-1] != maj:
                        transcript.append(maj)
                        if DEBUG:
                            print("Appended:", maj)
                        prev_locked = maj
                        cooldown = COOLDOWN_FRAMES
            seq_buf.clear()

        # cooldown countdown
        if cooldown > 0:
            cooldown -= 1

        # auto-space when no-hand for threshold seconds
        now = time.time()
        if (now - last_hand_seen_time) >= NO_HAND_SPACE_SECONDS:
            if transcript and transcript[-1] != " ":
                transcript.append(" ")
                if DEBUG:
                    print("Auto-inserted space")
            last_hand_seen_time = now
            prev_locked = None
            seq_buf.clear()
            cooldown = 0

        # Display current letter (top-left), transcript below
        cur_letter = transcript[-1] if transcript and transcript[-1] != " " else "-"
        disp_transcript = "".join(transcript)[-100:]
        cv2.putText(frame, f"Letter: {cur_letter}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
        cv2.putText(frame, f"Transcript: {disp_transcript}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, f"Buffer:{len(seq_buf)}/{SEQ_LEN}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

        cv2.imshow("SignVision (merged) — press q to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    final = "".join(transcript).strip()
    if final:
        print("\n=== Final transcript ===")
        print(final)
        if SAVE_TRANSCRIPT:
            fname = f"transcript_{int(time.time())}.txt"
            with open(fname, "w", encoding="utf8") as f:
                f.write(final)
            print("Saved ->", fname)
    else:
        print("No transcript captured.")
    return

if __name__ == "__main__":
    main()
