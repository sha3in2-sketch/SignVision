import cv2
from cvzone.HandTrackingModule import HandDetector

print("🚀 Starting hand detection test...")

cap = cv2.VideoCapture(0)
detector = HandDetector(detectionCon=0.8, maxHands=1)

if not cap.isOpened():
    print("❌ Camera failed to open! Try index 1 or 2 instead of 0.")
    exit()

while True:
    success, img = cap.read()
    if not success:
        print("❌ Failed to grab frame from camera.")
        break

    hands, img = detector.findHands(img)
    cv2.imshow("Hand Detector Test", img)

    if hands:
        print("✅ Hands detected! Here's the data:")
        print(hands)
        break

    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        print("👋 Exiting manually.")
        break

cap.release()
cv2.destroyAllWindows()
print("🧩 Test complete.")