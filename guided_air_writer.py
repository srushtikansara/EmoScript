"""
Guided Air Writer — Letter by Letter Mode
==========================================
Shows one box at a time. You write ONE letter inside it.
Press SPACE to confirm and move to next letter.
Press BACKSPACE to redo the last letter.
Press S when done to recognise all letters.

This eliminates segmentation entirely — each letter is
captured cleanly in isolation.

Controls
--------
  Index finger UP = draw inside the box
  SPACE           = confirm letter, next box
  BACKSPACE       = redo current letter
  S               = finish and recognise text
  C               = clear all and restart
  Q               = quit

Install
-------
  pip install mediapipe opencv-python numpy scipy onnxruntime
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
from scipy.signal import savgol_filter
from datetime import datetime
import os
import time
import urllib.request

from mediapipe.tasks.python              import BaseOptions
from mediapipe.tasks.python.vision       import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
CAMERA_INDEX       = 0
FRAME_W            = 1280
FRAME_H            = 720
BRUSH_THICKNESS    = 6
MIN_DETECTION_CONF = 0.60
MIN_PRESENCE_CONF  = 0.55
MIN_TRACKING_CONF  = 0.55
SMOOTH_WINDOW      = 7
SMOOTH_POLY        = 2
BUFFER_SIZE        = 32
MIN_MOVE_PX        = 3
GRACE_FRAMES       = 6
SAVE_DIR           = "air_drawings"

# ── Letter box layout ──────────────────────────
BOX_SIZE      = 200    # size of each letter box (square)
BOX_Y         = 200    # top of the letter box row
MAX_LETTERS   = 12     # max letters per line
BOX_SPACING   = 220    # horizontal spacing between box centres

MODEL_PATH = "hand_landmarker.task"
MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

TIP = {"index": 8,  "middle": 12, "ring": 16, "pinky": 20}
PIP = {"index": 6,  "middle": 10, "ring": 14, "pinky": 18}

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ──────────────────────────────────────────────
#  MODEL
# ──────────────────────────────────────────────
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("[~] Downloading hand model (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[OK] {MODEL_PATH}")


# ──────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────
def finger_is_up(lm, f):
    return lm[TIP[f]].y < lm[PIP[f]].y

def only_index_up(lm):
    return (finger_is_up(lm,"index") and
            not finger_is_up(lm,"middle") and
            not finger_is_up(lm,"ring") and
            not finger_is_up(lm,"pinky"))

def smooth_pts(pts):
    if len(pts) < SMOOTH_WINDOW:
        return list(pts)
    arr = np.array(pts, dtype=float)
    try:
        xs = savgol_filter(arr[:,0], SMOOTH_WINDOW, SMOOTH_POLY)
        ys = savgol_filter(arr[:,1], SMOOTH_WINDOW, SMOOTH_POLY)
        return [(int(x),int(y)) for x,y in zip(xs,ys)]
    except:
        return list(pts)

def draw_skeleton(frame, lms, fw, fh):
    pts = [(int(l.x*fw), int(l.y*fh)) for l in lms]
    for s,e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (80,190,255), 1)
    for i,pt in enumerate(pts):
        cv2.circle(frame, pt, 5 if i in TIP.values() else 3,
                   (255,255,255), -1)


# ──────────────────────────────────────────────
#  LETTER BOX LAYOUT
# ──────────────────────────────────────────────
def get_box_rect(idx: int) -> tuple:
    """
    Returns (x1, y1, x2, y2) for the letter box at position idx.
    Boxes are arranged in a row near the top of the screen.
    """
    # Centre boxes horizontally
    total_width  = min(idx + 1, MAX_LETTERS) * BOX_SPACING
    start_x      = max(30, (FRAME_W - MAX_LETTERS * BOX_SPACING) // 2)
    cx           = start_x + idx * BOX_SPACING + BOX_SIZE // 2
    cy           = BOX_Y + BOX_SIZE // 2
    half         = BOX_SIZE // 2
    return (cx - half, cy - half, cx + half, cy + half)


def point_in_box(pt, box) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= pt[0] <= x2 and y1 <= pt[1] <= y2


# ──────────────────────────────────────────────
#  ONNX INFERENCE (optional — if model available)
# ──────────────────────────────────────────────
def load_htr_session():
    try:
        import onnxruntime as ort
        if os.path.exists("emnist_cnn.onnx"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            sess = ort.InferenceSession("emnist_cnn.onnx",
                                        sess_options=opts,
                                        providers=["CPUExecutionProvider"])
            print("[OK] HTR model loaded.")
            return sess
    except:
        pass
    print("[~] HTR model not found — text recognition disabled.")
    return None


def recognise_letter_canvas(canvas_bgr, session) -> tuple:
    """Run EMNIST inference on a single letter canvas."""
    if session is None:
        return "?", 0.0

    import onnxruntime as ort

    EMNIST_MEAN = 0.1736
    EMNIST_STD  = 0.3317
    IMG_SIZE    = 28

    gray    = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)

    # Find content bounding box and centre it
    coords = cv2.findNonZero(binary)
    if coords is None:
        return "?", 0.0
    x, y, w, h = cv2.boundingRect(coords)
    crop    = binary[y:y+h, x:x+w]

    # Pad to square
    size   = max(h, w) + 20
    padded = np.zeros((size, size), dtype=np.uint8)
    yp     = (size - h) // 2
    xp     = (size - w) // 2
    padded[yp:yp+h, xp:xp+w] = crop

    resized = cv2.resize(padded, (IMG_SIZE, IMG_SIZE))
    norm    = (resized.astype(np.float32) / 255.0 - EMNIST_MEAN) / EMNIST_STD
    tensor  = norm[np.newaxis, np.newaxis, :, :]

    inp     = session.get_inputs()[0].name
    logits  = session.run(None, {inp: tensor})[0][0]
    probs   = np.exp(logits - logits.max())
    probs  /= probs.sum()
    idx     = int(probs.argmax())
    return ALPHABET[idx], float(probs[idx])


# ──────────────────────────────────────────────
#  MAIN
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
    htr_sess = load_htr_session()

    # Camera
    print("Opening camera...")
    cap = None
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
        c = cv2.VideoCapture(CAMERA_INDEX, backend)
        if c.isOpened():
            for _ in range(8):
                ret, f = c.read()
                if ret and f is not None:
                    c.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
                    c.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                    cap = c
                    break
            if cap:
                break
            c.release()
    if cap is None:
        print("[ERROR] No camera.")
        return

    print("\nGuided Air Writer ready.")
    print("  Write ONE letter inside the ACTIVE box (orange)")
    print("  SPACE = confirm + next  BACKSPACE = redo  S = recognise  Q = quit\n")

    # ── Per-letter state ──────────────────────────────────
    letter_canvases  = []   # list of (canvas, recognised_char, confidence)
    current_idx      = 0    # which box is active
    current_canvas   = np.zeros((BOX_SIZE, BOX_SIZE, 3), dtype=np.uint8)
    recognised_chars = []   # final recognised characters

    # Drawing state
    pt_buffer     = deque(maxlen=BUFFER_SIZE)
    prev_pt       = None
    drawing       = False
    grace_counter = 0
    grace_active  = False
    last_tip_pt   = None
    frame_idx     = 0
    result_text   = ""
    show_result   = False

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.03)
            continue

        frame     = cv2.flip(frame, 1)
        frame_idx += 1
        h, w      = frame.shape[:2]

        # ── Hand detection ────────────────────────────────
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img   = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = detector.detect_for_video(mp_img, frame_idx * 33)

        finger_detected = False
        tip_pt          = None

        if result.hand_landmarks:
            lms = result.hand_landmarks[0]
            draw_skeleton(frame, lms, w, h)
            ix = int(lms[TIP["index"]].x * w)
            iy = int(lms[TIP["index"]].y * h)
            tip_pt = (ix, iy)

            if only_index_up(lms):
                finger_detected = True
                grace_counter   = GRACE_FRAMES
                last_tip_pt     = tip_pt

        # ── Grace period ──────────────────────────────────
        was_active = drawing or grace_active
        if finger_detected:
            drawing = True; grace_active = False
            cur_tip = tip_pt
        elif was_active and grace_counter > 0:
            grace_counter -= 1
            grace_active = True; drawing = False
            cur_tip = last_tip_pt
        else:
            drawing = False; grace_active = False
            prev_pt = None; pt_buffer.clear()
            cur_tip = None

        # ── Draw into current letter canvas ───────────────
        active_box = get_box_rect(current_idx)
        bx1, by1, bx2, by2 = active_box

        if (drawing or grace_active) and cur_tip is not None:
            pt_buffer.append(cur_tip)
            smoothed = smooth_pts(pt_buffer)
            cur_pt   = smoothed[-1]

            # Map screen point to letter canvas coordinates
            canvas_x = int((cur_pt[0] - bx1) * BOX_SIZE / (bx2 - bx1))
            canvas_y = int((cur_pt[1] - by1) * BOX_SIZE / (by2 - by1))
            canvas_pt = (
                max(0, min(BOX_SIZE-1, canvas_x)),
                max(0, min(BOX_SIZE-1, canvas_y))
            )

            if prev_pt is not None:
                dist = np.hypot(canvas_pt[0]-prev_pt[0],
                                canvas_pt[1]-prev_pt[1])
                if dist >= MIN_MOVE_PX:
                    cv2.line(current_canvas, prev_pt, canvas_pt,
                             (255, 255, 255), BRUSH_THICKNESS)
                    prev_pt = canvas_pt
            else:
                prev_pt = canvas_pt

            # Fingertip dot on frame
            col = (0,255,100) if finger_detected else (0,180,220)
            cv2.circle(frame, cur_pt, 8,  col, -1)
            cv2.circle(frame, cur_pt, 10, (255,255,255), 1)

        # ── Draw all letter boxes on frame ────────────────
        # Draw completed letter boxes
        for i, (cv2_canvas, char, conf) in enumerate(letter_canvases):
            b = get_box_rect(i)
            if b[0] < 0 or b[2] > FRAME_W:
                continue
            x1,y1,x2,y2 = b

            # Paste canvas into frame
            thumb = cv2.resize(cv2_canvas, (BOX_SIZE, BOX_SIZE))
            frame[y1:y2, x1:x2] = cv2.addWeighted(
                frame[y1:y2, x1:x2], 0.3, thumb, 0.7, 0)

            # Box border (green = confirmed)
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,80), 2)

            # Character label below box
            label = f"{char} {conf*100:.0f}%" if char != "?" else "?"
            cv2.putText(frame, label, (x1+5, y2+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0,230,100) if char != "?" else (100,100,200), 2)

        # Draw active (current) box
        if current_idx < MAX_LETTERS and not show_result:
            b = get_box_rect(current_idx)
            x1,y1,x2,y2 = b
            if 0 <= x1 and x2 <= FRAME_W:
                # Show current canvas in box
                thumb = cv2.resize(current_canvas, (BOX_SIZE, BOX_SIZE))
                frame[y1:y2, x1:x2] = cv2.addWeighted(
                    frame[y1:y2, x1:x2], 0.2, thumb, 0.8, 0)

                # Active box = orange border
                cv2.rectangle(frame, (x1-2,y1-2), (x2+2,y2+2),
                               (0,140,255), 3)

                # Guide text inside box if empty
                if current_canvas.sum() == 0:
                    cv2.putText(frame, f"#{current_idx+1}",
                                (x1+BOX_SIZE//2-15, y1+BOX_SIZE//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                                (60,60,60), 2)

                # Instruction below active box
                cv2.putText(frame, "Write here",
                            (x1+5, y2+22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (0,140,255), 1)

        # ── HUD ──────────────────────────────────────────
        # Status
        if drawing:
            status, s_col = "DRAWING", (0,220,100)
        elif grace_active:
            status, s_col = "HOLDING", (0,180,220)
        else:
            status, s_col = "PAUSED",  (80,80,80)

        cv2.rectangle(frame, (16,16), (180,46), s_col, -1)
        cv2.putText(frame, f"  {status}", (18,38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

        # Key hints
        hints = "SPACE=confirm  BKSP=redo  S=done  C=clear  Q=quit"
        cv2.putText(frame, hints, (16, h-16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160,160,160), 1)

        # Letter count
        cv2.putText(frame,
                    f"Letters: {len(letter_canvases)}/{MAX_LETTERS}",
                    (16, h-40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160,160,160), 1)

        # Result text display
        if show_result and result_text:
            # Large result overlay at bottom
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h-120), (w, h), (20,20,20), -1)
            frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
            cv2.putText(frame, f"Recognised: {result_text}",
                        (20, h-60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (100,255,150), 3)
            cv2.putText(frame,
                        "S=save result  C=clear all  Q=quit",
                        (20, h-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (160,160,160), 1)

        cv2.imshow("Guided Air Writer", frame)

        # ── Keys ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

        elif key == ord(" "):    # SPACE — confirm current letter
            if current_canvas.sum() > 0 and current_idx < MAX_LETTERS:
                # Recognise this letter
                char, conf = recognise_letter_canvas(current_canvas, htr_sess)
                letter_canvases.append((current_canvas.copy(), char, conf))
                recognised_chars.append(char)
                print(f"  Letter {current_idx+1}: {char} ({conf*100:.0f}%)")

                # Move to next letter
                current_idx   += 1
                current_canvas = np.zeros((BOX_SIZE, BOX_SIZE, 3),
                                          dtype=np.uint8)
                prev_pt        = None
                pt_buffer.clear()
                show_result    = False

        elif key == 8:           # BACKSPACE — redo current letter
            if letter_canvases:
                letter_canvases.pop()
                recognised_chars = recognised_chars[:-1] if recognised_chars else []
                current_idx      = max(0, current_idx - 1)
                current_canvas   = np.zeros((BOX_SIZE, BOX_SIZE, 3),
                                            dtype=np.uint8)
                prev_pt          = None
                pt_buffer.clear()
                show_result      = False
                print("  [Redo] Last letter removed.")
            else:
                # Clear current canvas
                current_canvas = np.zeros((BOX_SIZE, BOX_SIZE, 3),
                                          dtype=np.uint8)
                prev_pt = None; pt_buffer.clear()

        elif key == ord("s"):    # S — recognise all + save
            if letter_canvases:
                result_text = "".join(recognised_chars)
                show_result = True
                print(f"\n{'='*45}")
                print(f"  RESULT: {result_text}")
                print(f"{'='*45}\n")

                # Save combined canvas
                os.makedirs(SAVE_DIR, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                combined_path = os.path.join(
                    SAVE_DIR, f"air_drawing_{ts}.png"
                )
                # Save individual letter canvases as a strip
                strip = np.hstack([
                    cv2.resize(c, (BOX_SIZE, BOX_SIZE))
                    for c, _, _ in letter_canvases
                ])
                cv2.imwrite(combined_path, strip)
                print(f"  Saved → {combined_path}")

        elif key == ord("c"):    # C — clear all
            letter_canvases  = []
            recognised_chars = []
            current_idx      = 0
            current_canvas   = np.zeros((BOX_SIZE, BOX_SIZE, 3),
                                        dtype=np.uint8)
            prev_pt          = None
            pt_buffer.clear()
            result_text      = ""
            show_result      = False
            print("[OK] Cleared.")

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    run()