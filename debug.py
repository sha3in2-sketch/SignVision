import cv2, time, math, traceback
import numpy as np
import mediapipe as mp
from collections import Counter, deque
from PIL import Image, ImageTk
import tkinter as tk

print("🚀 Starting SignVision (rule-based edition)")

# === Mediapipe setup ===
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1,
                       min_detection_confidence=0.6, min_tracking_confidence=0.5)

# === Geometry helper ===
def dist(a, b): return math.hypot(a[0]-b[0], a[1]-b[1])

def fingers_up(lm):
    tip = [4,8,12,16,20]
    pip = [3,6,10,14,18]
    up = [False]*5
    for i in range(1,5):
        up[i] = lm[tip[i]][1] < lm[pip[i]][1]
    up[0] = lm[4][0] > lm[3][0]  # thumb heuristic
    return up

# === Letter logic (simple rule-based) ===
def get_letter(lm):
    up = fingers_up(lm)
    thumb, idx, mid, ring, pink = up
    d_idx_thumb = dist(lm[8], lm[4])

    # Rules
    if not idx and not mid and not ring and not pink: return "A"
    if idx and mid and ring and pink and not thumb: return "B"
    if idx and mid and ring and not pink and 50 < d_idx_thumb < 140: return "C"
    if idx and not mid and not ring and not pink: return "D"
    if not idx and not mid and not ring and not pink and d_idx_thumb < 40: return "E"
    if idx and mid and ring and pink and d_idx_thumb < 50: return "F"
    if idx and not mid and not ring and not pink and thumb: return "G"
    if not idx and not mid and not ring and pink: return "I"
    if idx and mid and not ring and not pink and thumb: return "K"
    if thumb and idx and not mid and not ring and not pink: return "L"
    if idx and mid and not ring and not pink and dist(lm[8], lm[12]) > 35: return "V"
    if idx and mid and not ring and not pink and dist(lm[8], lm[12]) <= 35: return "U"
    if idx and mid and ring and pink: return "W"
    if not idx and not mid and not ring and not pink and dist(lm[4], lm[2]) < 25: return "T"
    if thumb and pink and not idx and not mid and not ring: return "Y"
    return "-"

# === GUI App ===
class SignVisionApp:
    def _init_(self):
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened(): raise RuntimeError("Camera error ❌")

        self.root = tk.Tk()
        self.root.title("SignVision — Live Sign Detection (A-Z)")
        self.root.geometry("1050x700")

        self.panel = tk.Label(self.root)
        self.panel.place(x=20, y=20, width=640, height=480)
        self.label = tk.Label(self.root, text="Letter: -", font=("Helvetica", 24))
        self.label.place(x=700, y=50)
        self.transcript_box = tk.Label(self.root, text="", font=("Courier", 18),
                                       bg="white", anchor="nw", justify="left", relief="sunken")
        self.transcript_box.place(x=700, y=100, width=320, height=300)

        self.transcript = []
        self.buffer = deque(maxlen=6)
        self.last_letter = None
        self.last_time = time.time()

        self.root.after(1, self.loop)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.mainloop()

    def loop(self):
        try:
            ret, frame = self.cap.read()
            if not ret: return
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            letter = "-"
            if res.multi_hand_landmarks:
                hand = res.multi_hand_landmarks[0]
                h, w = frame.shape[:2]
                lm = [(int(p.x*w), int(p.y*h), p.z) for p in hand.landmark]
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

                letter = get_letter(lm)
                self.buffer.append(letter)
                if len(self.buffer) == self.buffer.maxlen:
                    items = [x for x in self.buffer if x != "-"]
                    if items:
                        maj = Counter(items).most_common(1)[0][0]
                        if maj != self.last_letter:
                            self.transcript.append(maj)
                            self.last_letter = maj
                            self.transcript_box.config(text="".join(self.transcript))
            else:
                self.buffer.clear()
                # auto-space if hand disappears
                if time.time() - self.last_time > 2 and (not self.transcript or self.transcript[-1] != " "):
                    self.transcript.append(" ")
                    self.transcript_box.config(text="".join(self.transcript))
                self.last_time = time.time()

            cv2.rectangle(frame, (100,100), (540,420), (0,255,0), 2)
            img = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.panel.imgtk = img
            self.panel.config(image=img)
            self.label.config(text=f"Letter: {letter}")
        except Exception:
            print("Error:", traceback.format_exc())
        finally:
            self.root.after(10, self.loop)

    def close(self):
        print("🛑 Closing SignVision...")
        self.cap.release()
        hands.close()
        self.root.destroy()

if _name_ == "_main_":
    SignVisionApp()