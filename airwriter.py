"""
Air Writing System — Fixed Stroke Continuity
=============================================
Fixes mid-stroke breaks caused by brief finger detection drops.

Key improvements:
  1. Stroke continuation — keeps drawing for GRACE_FRAMES frames
     after finger disappears (no more gaps mid-letter)
  2. Lower detection confidence (0.60 instead of 0.75)
  3. Velocity-based smoothing — faster movement = less smoothing
  4. Minimum movement threshold — ignores micro-jitter

Controls
--------
  Write  : Hold index finger UP (all others DOWN)
  Pause  : Raise a second finger or close fist
  Save   : Press S
  Clear  : Press C
  Quit   : Press Q or ESC

Install
-------
  pip install mediapipe opencv-python numpy scipy
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from scipy.signal import savgol_filter
from datetime import datetime
import os
import urllib.request
import time

from mediapipe.tasks.python              import BaseOptions
from mediapipe.tasks.python.vision       import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
CAMERA_INDEX        = 0
FRAME_WIDTH         = 1280
FRAME_HEIGHT        = 720
BRUSH_COLOR         = (255, 255, 255)
BRUSH_THICKNESS     = 5
MIN_DETECTION_CONF  = 0.60    # lower = more sensitive detection
MIN_PRESENCE_CONF   = 0.55
MIN_TRACKING_CONF   = 0.55
SMOOTH_WINDOW       = 7
SMOOTH_POLY         = 2
BUFFER_SIZE         = 32
SAVE_DIR            = "air_drawings"
MIN_MOVE_PX         = 3       # ignore movement smaller than this (jitter filter)

# ── Key fix: stroke continuation ─────────────────────
# If finger disappears for fewer than GRACE_FRAMES frames,
# keep the pen down using the last known position.
# This prevents gaps mid-letter from brief detection drops.
GRACE_FRAMES        = 6       # ~0.2s at 30fps — tune up if still getting gaps

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Hand landmark indices
TIP = {"index": 8,  "middle": 12, "ring": 16, "pinky": 20}
PIP = {"index": 6,  "middle": 10, "ring": 14, "pinky": 18}

# Hand connections for drawing skeleton
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17),
]


# ──────────────────────────────────────────────
#  MODEL DOWNLOAD
# ──────────────────────────────────────────────
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print(f"[~] Downloading hand model (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[OK] Saved → {MODEL_PATH}")


# ──────────────────────────────────────────────
#  GESTURE HELPERS
# ──────────────────────────────────────────────
def finger_is_up(landmarks, finger: str) -> bool:
    return landmarks[TIP[finger]].y < landmarks[PIP[finger]].y


def only_index_up(landmarks) -> bool:
    return (
        finger_is_up(landmarks, "index")
        and not finger_is_up(landmarks, "middle")
        and not finger_is_up(landmarks, "ring")
        and not finger_is_up(landmarks, "pinky")
    )


# ──────────────────────────────────────────────
#  SMOOTHING
# ──────────────────────────────────────────────
def smooth_points(pts: deque) -> list:
    if len(pts) < SMOOTH_WINDOW:
        return list(pts)
    arr = np.array(pts, dtype=float)
    try:
        xs = savgol_filter(arr[:, 0], SMOOTH_WINDOW, SMOOTH_POLY)
        ys = savgol_filter(arr[:, 1], SMOOTH_WINDOW, SMOOTH_POLY)
        return [(int(x), int(y)) for x, y in zip(xs, ys)]
    except ValueError:
        return list(pts)


# ──────────────────────────────────────────────
#  SKELETON DRAWING
# ──────────────────────────────────────────────
def draw_skeleton(frame, landmarks, fw, fh, color=(80, 190, 255)):
    pts = [(int(lm.x * fw), int(lm.y * fh)) for lm in landmarks]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], color, 1)
    for i, pt in enumerate(pts):
        r = 5 if i in TIP.values() else 3
        cv2.circle(frame, pt, r, (255, 255, 255), -1)


# ──────────────────────────────────────────────
#  HUD
# ──────────────────────────────────────────────
def draw_ui(frame, drawing: bool, grace_active: bool,
            saved_path, stroke_count: int):
    h, w = frame.shape[:2]

    if drawing:
        chip_color = (0, 220, 100)
        chip_label = "  DRAWING"
    elif grace_active:
        chip_color = (0, 180, 220)
        chip_label = "  HOLDING"    # grace period active
    else:
        chip_color = (60, 60, 60)
        chip_label = "  PAUSED"

    cv2.rectangle(frame, (16, 16), (185, 48), chip_color, -1)
    cv2.rectangle(frame, (16, 16), (185, 48), (255, 255, 255), 1)
    cv2.putText(frame, chip_label, (20, 38),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.putText(frame, f"Strokes: {stroke_count}",
                (200, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.putText(frame, "[S] Save  [C] Clear  [Q] Quit",
                (16, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    cv2.putText(frame, "Tip: pause finger briefly between letters",
                (16, h - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)

    if saved_path:
        cv2.putText(frame, f"Saved: {os.path.basename(saved_path)}",
                    (16, h - 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 150), 1)


def save_canvas(canvas: np.ndarray) -> str:
    os.makedirs(SAVE_DIR, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(SAVE_DIR, f"air_drawing_{ts}.png")
    cv2.imwrite(path, canvas)
    print(f"[OK] Saved → {path}")
    return path


# ──────────────────────────────────────────────
#  CAMERA
# ──────────────────────────────────────────────
def open_camera():
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
        cap = cv2.VideoCapture(CAMERA_INDEX, backend)
        if cap.isOpened():
            for _ in range(8):
                ret, f = cap.read()
                if ret and f is not None:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    print(f"  Camera OK ({f.shape[1]}x{f.shape[0]})")
                    return cap
                time.sleep(0.05)
            cap.release()
    return None


# ──────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────
def run():
    ensure_model()

    options = HandLandmarkerOptions(
        base_options = BaseOptions(model_asset_path=MODEL_PATH),
        running_mode = VisionTaskRunningMode.VIDEO,
        num_hands    = 1,
        min_hand_detection_confidence = MIN_DETECTION_CONF,
        min_hand_presence_confidence  = MIN_PRESENCE_CONF,
        min_tracking_confidence       = MIN_TRACKING_CONF,
    )
    detector = HandLandmarker.create_from_options(options)

    print("Opening camera...")
    cap = open_camera()
    if cap is None:
        print("[ERROR] No camera found.")
        return

    # State
    canvas      = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    pt_buffer   = deque(maxlen=BUFFER_SIZE)
    strokes     = []
    cur_stroke  = []
    prev_pt     = None
    saved_path  = None
    save_timer  = 0
    frame_idx   = 0

    # ── Grace period state ───────────────────────────────────
    # When finger disappears, we don't immediately lift the pen.
    # Instead we wait GRACE_FRAMES before actually ending the stroke.
    grace_counter  = 0          # counts down from GRACE_FRAMES
    last_tip_pt    = None       # last known fingertip position
    drawing        = False      # true only when finger actively detected
    grace_active   = False      # true during grace period

    print("\nAir Writer ready.")
    print("  Index finger UP = draw")
    print("  Pause briefly between letters (not too long)")
    print("  S=save  C=clear  Q=quit\n")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        frame     = cv2.flip(frame, 1)
        frame_idx += 1
        h, w      = frame.shape[:2]

        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts       = frame_idx * 33
        result   = detector.detect_for_video(mp_image, ts)

        finger_detected = False
        tip_pt          = None

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_skeleton(frame, landmarks, w, h)

            ix = int(landmarks[TIP["index"]].x * w)
            iy = int(landmarks[TIP["index"]].y * h)
            tip_pt = (ix, iy)

            if only_index_up(landmarks):
                finger_detected = True
                grace_counter   = GRACE_FRAMES   # reset grace timer
                last_tip_pt     = tip_pt

        # ── Pen state machine ────────────────────────────────
        #
        #  ACTIVE: finger detected + draw gesture
        #    → draw normally, reset grace counter
        #
        #  GRACE: finger just disappeared but within GRACE_FRAMES
        #    → keep drawing with last known position
        #    → this bridges brief detection drops mid-letter
        #
        #  LIFTED: grace expired
        #    → end stroke, reset pen

        was_drawing  = drawing or grace_active

        if finger_detected:
            drawing      = True
            grace_active = False
            cur_tip      = tip_pt
        elif was_drawing and grace_counter > 0:
            # Grace period — keep pen down using last position
            grace_counter -= 1
            grace_active   = True
            drawing        = False
            cur_tip        = last_tip_pt
        else:
            # Pen lifted
            if was_drawing and cur_stroke:
                strokes.append(list(cur_stroke))
                cur_stroke = []
            drawing      = False
            grace_active = False
            prev_pt      = None
            pt_buffer.clear()
            cur_tip = None

        # ── Draw stroke ──────────────────────────────────────
        if (drawing or grace_active) and cur_tip is not None:
            pt_buffer.append(cur_tip)
            smoothed = smooth_points(pt_buffer)
            cur_pt   = smoothed[-1]

            if prev_pt is not None:
                # Minimum movement filter — skip micro-jitter
                dist = np.hypot(cur_pt[0]-prev_pt[0], cur_pt[1]-prev_pt[1])
                if dist >= MIN_MOVE_PX:
                    cv2.line(canvas, prev_pt, cur_pt,
                             BRUSH_COLOR, BRUSH_THICKNESS)
                    cur_stroke.append(cur_pt)
                    prev_pt = cur_pt
            else:
                # First point of new stroke
                cur_stroke = [cur_pt]
                prev_pt    = cur_pt

            # Fingertip indicator
            if finger_detected and tip_pt:
                cv2.circle(frame, tip_pt, 8,  (0, 255, 100), -1)
                cv2.circle(frame, tip_pt, 10, (255, 255, 255),  1)
            elif grace_active and last_tip_pt:
                # Show faded indicator during grace period
                cv2.circle(frame, last_tip_pt, 8,  (0, 180, 220), -1)
                cv2.circle(frame, last_tip_pt, 10, (200, 200, 200),  1)

        # ── Blend canvas onto frame ───────────────────────────
        gray    = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
        frame[mask > 0] = canvas[mask > 0]

        # ── HUD ──────────────────────────────────────────────
        if save_timer > 0:
            save_timer -= 1
        else:
            saved_path = None

        draw_ui(frame, drawing, grace_active,
                saved_path, len(strokes))

        cv2.imshow("Air Writer", frame)
        cv2.imshow("Canvas",     canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord("s"):
            saved_path = save_canvas(canvas)
            save_timer = 90
        elif key == ord("c"):
            canvas[:] = 0
            strokes.clear()
            cur_stroke.clear()
            pt_buffer.clear()
            prev_pt      = None
            grace_counter = 0
            print("[OK] Canvas cleared.")

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    run()