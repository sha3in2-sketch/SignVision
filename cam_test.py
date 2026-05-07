import cv2, time, sys

def test_camera(idx=0):
    print("Trying camera index", idx)
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # on Windows use CAP_DSHOW for fewer conflicts
    print("cap.isOpened():", cap.isOpened())
    if not cap.isOpened():
        print("Failed to open camera at index", idx)
        return
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read failed after", time.time()-t0, "s")
            break
        cv2.imshow("cam_test - press q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("User quit.")
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    test_camera(idx)
