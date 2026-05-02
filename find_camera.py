"""Run this script to find your correct camera index."""
import cv2

print("Scanning cameras 0–5 ...\n")
found = []
for i in range(6):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)   # CAP_DSHOW = faster on Windows
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            print(f"  [FOUND] Camera index {i}  —  resolution {w}x{h}")
            found.append(i)
        cap.release()
    else:
        print(f"  [ -- ]  Camera index {i}  not available")

print()
if found:
    print(f"Set  CAMERA_INDEX = {found[0]}  in air_writer.py")
else:
    print("No cameras found. Check your webcam is plugged in and not used by another app.")