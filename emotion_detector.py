"""
STEP 2 — Emotion Detector (loads your calibration profile)
============================================================
Run calibrate_emotions.py FIRST to generate my_emotion_profile.json
Then run this file.

Install:  pip install mediapipe opencv-python numpy
Run:      python emotion_detector.py
          D = toggle debug panel
          Q = quit
"""

import cv2
import numpy as np
import mediapipe as mp
import json
import os
import time
import urllib.request
from collections import deque

from mediapipe.tasks.python        import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
CAMERA_INDEX  = 0
MODEL_PATH    = "face_landmarker.task"
PROFILE_PATH  = "my_emotion_profile.json"
MODEL_URL     = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
SMOOTH_WINDOW = 3   # small window = fast response

# Feature weights — higher = more important
# EAR reduced because glasses distort eye measurements
FEATURE_WEIGHTS = {
    "EAR":   1.0,
    "MAR":   4.0,
    "MCA":   5.0,
    "BED":   5.5,   # boosted — angry pulls brows down hard
    "MAsym": 5.5,   # boosted — disgust raises one lip corner
    "BAsym": 1.5,
}
COLORS = {
    "happy":    (0,   210, 255),
    "sad":      (200, 110,  40),
    "angry":    (30,   30, 220),
    "neutral":  (170, 170, 170),
    "surprise": (255, 180,   0),
    "fear":     (150,   0, 210),
    "disgust":  (30,  160,  60),
}

# Landmark indices
L_EYE        = [33,  160, 158, 133, 153, 144]
R_EYE        = [362, 385, 387, 263, 373, 380]
L_BROW       = [55, 65, 52, 53, 46]
R_BROW       = [285, 295, 282, 283, 276]
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291
MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
NOSE_TIP     = 4
L_BROW_INNER = 55
R_BROW_INNER = 285


# ──────────────────────────────────────────────
#  FEATURE EXTRACTION
# ──────────────────────────────────────────────
def lm(landmarks, idx):
    p = landmarks[idx]
    return np.array([p.x, p.y, p.z])


def dist2d(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def extract_features(landmarks) -> dict:
    # EAR — eye aspect ratio
    def ear(eye_idx):
        p = [lm(landmarks, i) for i in eye_idx]
        v = dist2d(p[1], p[5]) + dist2d(p[2], p[4])
        h = dist2d(p[0], p[3])
        return v / (2.0 * h + 1e-6)
    ear_val = (ear(L_EYE) + ear(R_EYE)) / 2.0

    # MAR — mouth aspect ratio
    top    = lm(landmarks, MOUTH_TOP)
    bottom = lm(landmarks, MOUTH_BOTTOM)
    left   = lm(landmarks, MOUTH_LEFT)
    right  = lm(landmarks, MOUTH_RIGHT)
    mar    = dist2d(top, bottom) / (dist2d(left, right) + 1e-6)

    # MCA — mouth corner angle
    nose   = lm(landmarks, NOSE_TIP)
    face_h = dist2d(nose, top) + 1e-6
    mca    = float((top[1] - ((left[1] + right[1]) / 2.0)) / face_h)

    # BED — brow-eye distance
    l_brow_y = np.mean([lm(landmarks, i)[1] for i in L_BROW])
    r_brow_y = np.mean([lm(landmarks, i)[1] for i in R_BROW])
    l_eye_y  = np.mean([lm(landmarks, i)[1] for i in L_EYE])
    r_eye_y  = np.mean([lm(landmarks, i)[1] for i in R_EYE])
    l_eye_pt = lm(landmarks, L_EYE[0])
    r_eye_pt = lm(landmarks, R_EYE[0])
    inter    = dist2d(l_eye_pt, r_eye_pt) + 1e-6
    bed      = float(((l_eye_y - l_brow_y) + (r_eye_y - r_brow_y)) / (2 * inter))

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


# ──────────────────────────────────────────────
#  CLASSIFIER
# ──────────────────────────────────────────────
def classify(features: dict, profile: dict) -> tuple:
    """
    Weighted nearest-neighbour classifier.
    Compares live geometry against each calibrated emotion prototype.
    Returns (best_emotion, score_dict, distance_dict)
    """
    keys = list(FEATURE_WEIGHTS.keys())
    live = np.array([features.get(k, 0.0) for k in keys])
    w    = np.array([FEATURE_WEIGHTS[k] for k in keys])

    # Compute weighted Euclidean distance to each calibrated emotion
    distances = {}
    for emotion, proto_feats in profile.items():
        proto = np.array([proto_feats.get(k, 0.0) for k in keys])
        diff  = (live - proto) * w
        distances[emotion] = float(np.sqrt(np.dot(diff, diff)))

    # ── Neutral dead-band ─────────────────────────────────────
    # Only switch away from neutral when another emotion is
    # clearly closer (12% closer = 0.88 threshold)
    if "neutral" in distances:
        neutral_dist = distances["neutral"]
        non_neutral  = {e: d for e, d in distances.items() if e != "neutral"}
        if non_neutral:
            best_other_dist = min(non_neutral.values())
           
        if best_other_dist > neutral_dist * 0.85:   
                distances["neutral"] = 0.0
                for e in distances:
                    if e != "neutral":
                        distances[e] += neutral_dist

    # Convert distances → probabilities via softmax
    max_d  = max(distances.values()) + 1e-6
    scores = {e: float(1.0 - d / max_d) for e, d in distances.items()}
    vals   = np.array(list(scores.values()))
    exp_v  = np.exp((vals - vals.max()) * 35)
    probs  = exp_v / exp_v.sum()
    scores = {e: float(p) for e, p in zip(scores.keys(), probs)}

    best = max(scores, key=scores.get)
    return best, scores, distances


# ──────────────────────────────────────────────
#  SMOOTHER
# ──────────────────────────────────────────────
class FeatureSmoother:
    def __init__(self, window=SMOOTH_WINDOW):
        self.history = deque(maxlen=window)
        self.weights = np.linspace(0.5, 1.0, window)

    def update(self, f: dict) -> dict:
        self.history.append(f)
        n = len(self.history)
        w = self.weights[-n:]
        return {
            k: float(np.dot(w, [h[k] for h in self.history]) / w.sum())
            for k in f
        }

    def reset(self):
        self.history.clear()


# ──────────────────────────────────────────────
#  CAMERA
# ──────────────────────────────────────────────
def open_camera():
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
        for idx in [0, 1, 2]:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                for _ in range(8):
                    ret, f = cap.read()
                    if ret and f is not None:
                        print(f"  Camera {idx} OK ({f.shape[1]}x{f.shape[0]})")
                        return cap
                    time.sleep(0.05)
                cap.release()
    return None


# ──────────────────────────────────────────────
#  DRAWING
# ──────────────────────────────────────────────
def draw_result(frame, landmarks, emotion, scores, distances,
                features, profile, show_debug, fw, fh):
    color = COLORS.get(emotion, (180, 180, 180))

    nx = int(landmarks[NOSE_TIP].x * fw)
    ny = int(landmarks[NOSE_TIP].y * fh)

    # Landmark dots
    for idx in (L_EYE + R_EYE + L_BROW + R_BROW +
                [MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOTTOM]):
        px = int(landmarks[idx].x * fw)
        py = int(landmarks[idx].y * fh)
        cv2.circle(frame, (px, py), 2, color, -1)

    # Mouth corners larger
    for idx in [MOUTH_LEFT, MOUTH_RIGHT]:
        px = int(landmarks[idx].x * fw)
        py = int(landmarks[idx].y * fh)
        cv2.circle(frame, (px, py), 5, color, 2)

    # Emotion label above face
    label = f"{emotion.upper()}  {scores.get(emotion, 0) * 100:.0f}%"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
    tx  = max(0, nx - tw // 2)
    ty  = max(50, ny - int(fh * 0.28))
    cv2.rectangle(frame, (tx - 6, ty - th - 10), (tx + tw + 6, ty + 5), color, -1)
    cv2.putText(frame, label, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

    # Score bars (right side, sorted by score)
    emotions_sorted = sorted(scores.keys(), key=lambda e: scores[e], reverse=True)
    bx = fw - 150;  bar_max = 110;  bar_h = 15;  gap = 20
    for i, emo in enumerate(emotions_sorted):
        sc   = scores.get(emo, 0.0)
        bw   = int(sc * bar_max)
        c    = COLORS.get(emo, (150, 150, 150))
        by   = 30 + i * gap
        is_t = (emo == emotion)
        cv2.rectangle(frame, (bx, by), (bx + bar_max, by + bar_h),
                      (70, 70, 70) if is_t else (35, 35, 35), -1)
        if bw > 0:
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bar_h), c, -1)
        if is_t:
            cv2.rectangle(frame, (bx, by), (bx + bar_max, by + bar_h),
                          (255, 255, 255), 1)
        cv2.putText(frame, emo[:3], (bx + bar_max + 4, by + bar_h - 1),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 200, 200), 1)

    # Debug panel
    if show_debug and profile:
        panel_x = 10
        panel_y = fh - 30 - len(FEATURE_WEIGHTS) * 22
        cv2.putText(frame, f"Feature   Live    [{emotion} ref]  dist",
                    (panel_x, panel_y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1)
        proto = profile.get(emotion, {})
        for i, key in enumerate(FEATURE_WEIGHTS.keys()):
            live_v  = features.get(key, 0)
            proto_v = proto.get(key, 0)
            diff    = abs(live_v - proto_v)
            thresh  = 0.05
            col     = (80, 220, 80)  if diff < thresh     else \
                      (80, 200, 220) if diff < thresh * 2  else \
                      (80, 80, 220)
            cv2.putText(frame,
                        f"{key:<6} {live_v:+.3f}  [{proto_v:+.3f}]  {diff:.3f}",
                        (panel_x, panel_y + 18 + i * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1)


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def run():
    # Load calibration profile
    if not os.path.exists(PROFILE_PATH):
        print(f"\n[ERROR] {PROFILE_PATH} not found!")
        print("Run this first:\n\n    python calibrate_emotions.py\n")
        return

    with open(PROFILE_PATH) as f:
        profile = json.load(f)
    print(f"[OK] Profile loaded: {list(profile.keys())}")

    # Load face landmarker model
    if not os.path.exists(MODEL_PATH):
        print("Downloading face model (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[OK] Downloaded.")

    options = FaceLandmarkerOptions(
        base_options = BaseOptions(model_asset_path=MODEL_PATH),
        running_mode = VisionTaskRunningMode.VIDEO,
        num_faces    = 1,
        min_face_detection_confidence = 0.5,
        min_face_presence_confidence  = 0.5,
        min_tracking_confidence       = 0.5,
    )
    detector = FaceLandmarker.create_from_options(options)
    print("[OK] Face detector ready.\n")

    # Open camera
    print("Opening camera...")
    cap = open_camera()
    if cap is None:
        print("[ERROR] No camera found.")
        print("  Settings → Privacy & Security → Camera → ON")
        return

    # State
    smoother     = FeatureSmoother(window=SMOOTH_WINDOW)
    prev_emotion = "neutral"
    fps_buf      = deque(maxlen=20)
    prev_tick    = cv2.getTickCount()
    ts           = 0
    show_debug   = True
    fail_count   = 0

    print("Running.  D = debug panel   Q = quit\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            fail_count += 1
            if fail_count > 30:
                print("[!] Camera stopped.")
                break
            time.sleep(0.03)
            continue
        fail_count = 0

        frame  = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]
        ts    += 33       # strictly increasing timestamp

        tick      = cv2.getTickCount()
        elapsed   = (tick - prev_tick) / cv2.getTickFrequency()
        prev_tick = tick
        if elapsed > 0:
            fps_buf.append(1.0 / elapsed)

        # ── Detect landmarks ─────────────────────────────────
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = detector.detect_for_video(mp_image, ts)

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            raw_feats = extract_features(landmarks)
            sm_feats  = smoother.update(raw_feats)

            emotion, scores, distances = classify(sm_feats, profile)

            # Reset smoother on emotion change — removes neutral lag
            if emotion != prev_emotion:
                smoother.reset()
                prev_emotion = emotion

            draw_result(frame, landmarks, emotion, scores,
                        distances, sm_feats, profile, show_debug, fw, fh)
        else:
            smoother.reset()
            prev_emotion = "neutral"
            cv2.putText(frame, "No face — move closer / improve lighting",
                        (fw // 2 - 200, fh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 80, 220), 2)

        # HUD
        fps = np.mean(fps_buf) if fps_buf else 0
        cv2.putText(frame, f"FPS {fps:.1f}",
                    (10, fh - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 130, 130), 1)
        cv2.putText(frame, "Q=quit  D=debug",
                    (fw - 145, fh - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.43, (130, 130, 130), 1)
        cv2.putText(frame, "Personalised Geometry",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 200, 100), 1)

        cv2.imshow("Emotion Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("d"):
            show_debug = not show_debug

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    run()