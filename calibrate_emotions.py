"""
STEP 1 — Emotion Calibration Tool
===================================
Run this FIRST before emotion_detector.py

It will ask you to hold each emotion for 3 seconds,
measure your actual face geometry, and save it to
'my_emotion_profile.json'

Then run emotion_detector.py which loads that file.

Usage:
    python calibrate_emotions.py

Controls during calibration:
    SPACE = start recording this emotion
    S     = skip this emotion
    Q     = quit early (saves what was recorded so far)
"""

import cv2
import numpy as np
import mediapipe as mp
import json
import time
import os
from collections import deque

from mediapipe.tasks.python        import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# ── Model ────────────────────────────────────
MODEL_PATH = "face_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
PROFILE_PATH = "my_emotion_profile.json"

EMOTIONS_TO_CALIBRATE = [
    ("neutral",  "Relax your face completely. Just look at the camera normally."),
    ("happy",    "Smile naturally. Raise your cheeks."),
    ("sad",      "Pull your mouth corners DOWN. Droop your eyes slightly."),
    ("angry",    "Pull eyebrows DOWN and together. Tighten your jaw."),
    ("disgust",  "Raise ONE side of your upper lip. Scrunch your nose slightly."),
    ("fear",     "Open your eyes WIDE. Raise both eyebrows. Open mouth slightly."),
    ("surprise", "Drop your jaw open. Raise both eyebrows high."),
]

RECORD_SECONDS = 3   # how long to record each emotion
SAMPLE_RATE    = 10  # samples per second to average

# ── Landmark indices ─────────────────────────
L_EYE = [33,  160, 158, 133, 153, 144]
R_EYE = [362, 385, 387, 263, 373, 380]
L_BROW = [55, 65, 52, 53, 46]
R_BROW = [285, 295, 282, 283, 276]
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291
MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
NOSE_TIP     = 4
L_BROW_INNER = 55
R_BROW_INNER = 285


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        import urllib.request
        print(f"Downloading face model (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Done.")


def lm(landmarks, idx):
    p = landmarks[idx]
    return np.array([p.x, p.y, p.z])


def dist2d(a, b):
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))


def extract_features(landmarks) -> dict:
    """Extract all 6 geometric features."""

    # EAR
    def ear(eye_idx):
        p = [lm(landmarks, i) for i in eye_idx]
        v = dist2d(p[1], p[5]) + dist2d(p[2], p[4])
        h = dist2d(p[0], p[3])
        return v / (2.0 * h + 1e-6)

    ear_val = (ear(L_EYE) + ear(R_EYE)) / 2.0

    # MAR
    top    = lm(landmarks, MOUTH_TOP)
    bottom = lm(landmarks, MOUTH_BOTTOM)
    left   = lm(landmarks, MOUTH_LEFT)
    right  = lm(landmarks, MOUTH_RIGHT)
    mar = dist2d(top, bottom) / (dist2d(left, right) + 1e-6)

    # MCA — mouth corner angle
    nose   = lm(landmarks, NOSE_TIP)
    face_h = dist2d(nose, top) + 1e-6
    centre_y = (left[1] + right[1]) / 2.0
    mca = float((top[1] - centre_y) / face_h)

    # BED — brow eye distance
    l_brow_y = np.mean([lm(landmarks, i)[1] for i in L_BROW])
    r_brow_y = np.mean([lm(landmarks, i)[1] for i in R_BROW])
    l_eye_y  = np.mean([lm(landmarks, i)[1] for i in L_EYE])
    r_eye_y  = np.mean([lm(landmarks, i)[1] for i in R_EYE])
    l_eye_pt = lm(landmarks, L_EYE[0])
    r_eye_pt = lm(landmarks, R_EYE[0])
    inter    = dist2d(l_eye_pt, r_eye_pt) + 1e-6
    bed = float(((l_eye_y - l_brow_y) + (r_eye_y - r_brow_y)) / (2 * inter))

    # MAsym — mouth asymmetry
    masym = float(abs(left[1] - right[1]) / face_h)

    # BAsym — brow asymmetry
    l_inner = lm(landmarks, L_BROW_INNER)
    r_inner = lm(landmarks, R_BROW_INNER)
    basym   = float(abs((l_eye_y - l_inner[1]) - (r_eye_y - r_inner[1])) / inter)

    return {
        "EAR":   float(ear_val),
        "MAR":   float(mar),
        "MCA":   float(mca),
        "BED":   float(bed),
        "MAsym": float(masym),
        "BAsym": float(basym),
    }


def open_camera():
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                for _ in range(8):
                    ret, f = cap.read()
                    if ret and f is not None:
                        return cap
                    time.sleep(0.05)
                cap.release()
    return None


def run_calibration():
    ensure_model()

    options = FaceLandmarkerOptions(
        base_options = BaseOptions(model_asset_path=MODEL_PATH),
        running_mode = VisionTaskRunningMode.VIDEO,
        num_faces    = 1,
        min_face_detection_confidence = 0.5,
        min_face_presence_confidence  = 0.5,
        min_tracking_confidence       = 0.5,
    )
    detector = FaceLandmarker.create_from_options(options)

    cap = open_camera()
    if cap is None:
        print("ERROR: No camera found.")
        return

    profile = {}
    ts_counter = 0   # strictly increasing timestamp

    for emotion, instruction in EMOTIONS_TO_CALIBRATE:
        print(f"\n{'='*55}")
        print(f"EMOTION: {emotion.upper()}")
        print(f"Instruction: {instruction}")
        print(f"Press SPACE to start {RECORD_SECONDS}s recording, S to skip, Q to quit")

        state    = "waiting"   # waiting / countdown / recording / done
        samples  = []
        start_ts = 0
        countdown_start = 0

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.03)
                continue

            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            # Run detection
            ts_counter += 33
            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = detector.detect_for_video(mp_image, ts_counter)

            face_detected = bool(result.face_landmarks)
            feats = None
            if face_detected:
                feats = extract_features(result.face_landmarks[0])

            # ── Overlay ──────────────────────────────────
            # Background panel
            cv2.rectangle(frame, (0, 0), (fw, 120), (30, 30, 30), -1)

            # Emotion name
            cv2.putText(frame, f"Calibrating: {emotion.upper()}",
                        (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (100, 220, 100), 2)

            # Instruction (word-wrapped roughly)
            words = instruction.split()
            line  = ""
            lines = []
            for w in words:
                if len(line + w) > 50:
                    lines.append(line)
                    line = w + " "
                else:
                    line += w + " "
            lines.append(line)
            for i, ln in enumerate(lines):
                cv2.putText(frame, ln, (15, 65 + i*22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (200, 200, 200), 1)

            # Face status
            face_color = (0, 220, 80) if face_detected else (0, 0, 220)
            face_txt   = "Face: DETECTED" if face_detected else "Face: NOT FOUND — move closer"
            cv2.putText(frame, face_txt, (15, fh - 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, face_color, 1)

            if state == "waiting":
                cv2.putText(frame, "SPACE=Record   S=Skip   Q=Quit",
                            (15, fh - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            elif state == "countdown":
                elapsed = time.time() - countdown_start
                remaining = 3 - int(elapsed)
                cv2.putText(frame,
                            f"Hold expression! Starting in {max(1,remaining)}...",
                            (15, fh - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                if elapsed >= 3.0:
                    state    = "recording"
                    start_ts = time.time()
                    samples  = []
                    print(f"  Recording {emotion}...")

            elif state == "recording":
                elapsed   = time.time() - start_ts
                remaining = RECORD_SECONDS - elapsed
                pct       = int((elapsed / RECORD_SECONDS) * fw)

                # Progress bar
                cv2.rectangle(frame, (0, fh-8), (fw, fh), (50,50,50), -1)
                cv2.rectangle(frame, (0, fh-8), (pct, fh), (0, 220, 100), -1)

                cv2.putText(frame,
                            f"Recording... {remaining:.1f}s  ({len(samples)} samples)",
                            (15, fh - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 100), 2)

                if face_detected and feats:
                    samples.append(feats)

                if elapsed >= RECORD_SECONDS:
                    state = "done"

            elif state == "done":
                cv2.putText(frame, f"Done! {len(samples)} samples recorded. SPACE=next",
                            (15, fh - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)

            # Live feature values (debug)
            if feats and face_detected:
                vals = [
                    f"EAR:{feats['EAR']:.3f}",
                    f"MAR:{feats['MAR']:.3f}",
                    f"MCA:{feats['MCA']:+.3f}",
                    f"BED:{feats['BED']:.3f}",
                    f"MAsym:{feats['MAsym']:.3f}",
                ]
                for i, v in enumerate(vals):
                    cv2.putText(frame, v,
                                (fw - 130, 140 + i * 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                                (180, 220, 180), 1)

            cv2.imshow("Emotion Calibration", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\nQuitting calibration early.")
                cap.release()
                detector.close()
                cv2.destroyAllWindows()
                _save_profile(profile)
                return

            elif key == ord("s"):
                print(f"  Skipped {emotion}.")
                break

            elif key == ord(" "):
                if state == "waiting":
                    state = "countdown"
                    countdown_start = time.time()
                elif state == "done":
                    # Move to next emotion
                    break

            if state == "done" and len(samples) > 0:
                # Auto-advance after 2 seconds
                pass

        # Save averaged samples for this emotion
        if samples:
            avg = {k: float(np.mean([s[k] for s in samples]))
                   for k in samples[0]}
            profile[emotion] = avg
            print(f"  Saved {emotion}: {avg}")

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    _save_profile(profile)


def _save_profile(profile):
    if not profile:
        print("\nNo data recorded.")
        return
    with open(PROFILE_PATH, "w") as f:
        json.dump(profile, f, indent=2)
    print(f"\n{'='*55}")
    print(f"Profile saved to: {PROFILE_PATH}")
    print(f"Emotions recorded: {list(profile.keys())}")
    print(f"\nNow run:  python emotion_detector.py")


if __name__ == "__main__":
    run_calibration()