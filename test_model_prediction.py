# ==========================
# SIGN LANGUAGE DEBUG BUILD
# ==========================

import cv2
import numpy as np
import math
from keras.models import load_model
from cvzone.HandTrackingModule import HandDetector
from PIL import Image, ImageTk
import tkinter as tk
import traceback

# Load model
print("🧠 Loading trained CNN model...")
model = load_model("cnn8grps_rad1_model.h5")
print("✅ Model loaded successfully!")

# Hand detector
detector = HandDetector(maxHands=1)
offset = 30
imgSize = 400


class SignApp:
    def __init__(self):
        self.vs = cv2.VideoCapture(0)
        self.current_image = None

        self.root = tk.Tk()
        self.root.title("Sign Language Recognition - Debug Mode")
        self.root.geometry("1200x700")

        self.panel = tk.Label(self.root)
        self.panel.pack(padx=20, pady=20)

        self.result_label = tk.Label(self.root, text="Prediction: None", font=("Courier", 22))
        self.result_label.pack()

        self.root.after(1, self.video_loop)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.mainloop()

    def video_loop(self):
        import math  # local import — fixes scope bug!

        try:
            success, frame = self.vs.read()
            if not success:
                print("🚫 Camera not found or busy.")
                return

            frame = cv2.flip(frame, 1)
            hands, img = detector.findHands(frame, flipType=False)

            if hands:
                hand = hands[0]
                x, y, w, h = hand['bbox']

                # crop hand region safely
                y1 = max(0, y - offset)
                y2 = min(frame.shape[0], y + h + offset)
                x1 = max(0, x - offset)
                x2 = min(frame.shape[1], x + w + offset)

                hand_img = frame[y1:y2, x1:x2]

                # create white background image
                white = np.ones((imgSize, imgSize, 3), np.uint8) * 255
                aspect = h / w

                try:
                    if aspect > 1:
                        k = imgSize / h
                        wCal = math.ceil(k * w)
                        imgResize = cv2.resize(hand_img, (wCal, imgSize))
                        wGap = math.ceil((imgSize - wCal) / 2)
                        white[:, wGap:wCal + wGap] = imgResize
                    else:
                        k = imgSize / w
                        hCal = math.ceil(k * h)
                        imgResize = cv2.resize(hand_img, (imgSize, hCal))
                        hGap = math.ceil((imgSize - hCal) / 2)
                        white[hGap:hCal + hGap, :] = imgResize

                    # preprocess and predict
                    img_array = np.expand_dims(white, axis=0)
                    pred = model.predict(img_array)
                    letter_index = np.argmax(pred)
                    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[letter_index % 26]
                    self.result_label.config(text=f"Prediction: {alphabet}")

                except Exception as e:
                    print("⚠️ Prediction Error:", e)

            # update Tkinter panel
            cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imgtk = ImageTk.PhotoImage(image=Image.fromarray(cv2image))
            self.panel.imgtk = imgtk
            self.panel.config(image=imgtk)

        except Exception:
            print("Error processing frame:", traceback.format_exc())

        finally:
            self.root.after(1, self.video_loop)

    def close(self):
        print("🛑 Closing Application...")
        self.vs.release()
        self.root.destroy()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    print("🚀 Starting Debug App...")
    SignApp()