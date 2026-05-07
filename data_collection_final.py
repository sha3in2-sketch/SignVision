import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import os

# ========== SETUP ==========
dataset_dir = "AtoZ_3.1"
os.makedirs(dataset_dir, exist_ok=True)

label = input("Enter label (A-Z): ").strip().upper()
save_path = os.path.join(dataset_dir, label)
os.makedirs(save_path, exist_ok=True)

# Initialize camera and hand detector
capture = cv2.VideoCapture(0)
hd = HandDetector(maxHands=1)
offset = 20
count = len(os.listdir(save_path))

print(f"📸 Collecting images for label '{label}' (current count: {count})")
print("Press 'q' to quit")

while True:
    success, frame = capture.read()
    if not success:
        print("❌ Failed to access webcam")
        break

    frame = cv2.flip(frame, 1)
    hands, frame = hd.findHands(frame)  # Draw hand landmarks

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        white = np.ones((400, 400, 3), np.uint8) * 255
        hand_crop = frame[y - offset:y + h + offset, x - offset:x + w + offset]

        try:
            aspect_ratio = h / w
            if aspect_ratio > 1:
                k = 400 / h
                new_w = int(k * w)
                resized = cv2.resize(hand_crop, (new_w, 400))
                w_gap = (400 - new_w) // 2
                white[:, w_gap:w_gap + new_w] = resized
            else:
                k = 400 / w
                new_h = int(k * h)
                resized = cv2.resize(hand_crop, (400, new_h))
                h_gap = (400 - new_h) // 2
                white[h_gap:h_gap + new_h, :] = resized

            cv2.imshow("Image", white)
        except Exception as e:
            print("⚠️ Error cropping:", e)
            continue

    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1)

    if key == ord('s'):  # Save image when 's' pressed
        count += 1
        filename = f"{count}.jpg"
        cv2.imwrite(os.path.join(save_path, filename), white)
        print(f"✅ Saved {filename} to {save_path}")

    elif key == ord('q'):  # Quit when 'q' pressed
        print("👋 Stopping collection...")
        break

capture.release()
cv2.destroyAllWindows()