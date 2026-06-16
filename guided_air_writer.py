"""
Guided Air Writer — Fixed Drawing + Recognition
================================================
Key fixes:
  - Aggressive Kalman-style exponential smoothing on finger position
  - Minimum distance threshold prevents jitter dots
  - Stroke rendered with anti-aliased thick lines for clean appearance
  - Canvas drawn at 400x400 internally, resized to 28x28 for model
  - Velocity-based drawing: only draws when finger actually moving
"""

import cv2
import mediapipe as mp
import numpy as np
from collections import deque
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
BRUSH_THICKNESS    = 12        # thick brush on 400x400 canvas
MIN_DETECTION_CONF = 0.60
MIN_PRESENCE_CONF  = 0.55
MIN_TRACKING_CONF  = 0.55
GRACE_FRAMES       = 20        # generous grace period
SAVE_DIR           = "air_drawings"

# Canvas is 400x400 internally — gives model much more detail
CANVAS_SIZE  = 400
BOX_SIZE     = 200             # display size on screen
BOX_Y        = 200
MAX_LETTERS  = 12
BOX_SPACING  = 220

# Smoothing — EMA (exponential moving average)
# Alpha closer to 0 = smoother but more lag
# Alpha closer to 1 = less smooth but more responsive
EMA_ALPHA          = 0.15      # tuned for balance of smooth vs responsive

# Minimum pixels finger must move (on 1280px frame) before we draw
# Prevents jitter dots when finger is held still
MIN_DRAW_DIST      = 12         # pixels on frame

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

# 36-class system: A-Z (covers visually identical lowercase too) + distinct lowercase
# Merged pairs: c/C  f/F  m/M  o/O  p/P  s/S  u/U  v/V  w/W  x/X  z/Z
DISTINCT_LOWER = list("abdeghijklnqrty")
ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CONFUSION_BOOSTS = {
    # Based on full A-Z test results + debug tile analysis
    "T": [("L", 3.0), ("K", 2.5), ("R", 2.0), ("Y", 2.0)],  # T dominates everything
    "M": [("E", 3.5), ("W", 2.0), ("N", 1.5)],               # M looks like E, W
    "N": [("S", 3.5), ("Z", 2.0), ("W", 1.5)],               # N looks like S
    "F": [("H", 3.0), ("K", 2.0)],                           # F looks like H, K
    "I": [("H", 2.5)],                                        # I looks like H
    "P": [("R", 2.5)],                                        # P looks like R
    "G": [("S", 2.5), ("C", 1.5)],                           # G looks like S
    "Q": [("O", 1.8), ("G", 1.5)],                           # Q looks like O
    "J": [("U", 2.0), ("V", 1.5), ("D", 1.2)],               # J looks like U, V
    "O": [("C", 1.5), ("D", 1.5)],                           # O looks like C, D
    "S": [("Z", 1.5)],                                        # S looks like Z
    "A": [("R", 1.5), ("D", 1.2)],                           # A looks like R
    "D": [("P", 1.5), ("O", 1.2)],                           # D looks like P
    "Z": [("S", 2.0)],                                        # Z looks like S
    # lowercase
    "g": [("q", 1.5), ("y", 1.2)],
    "i": [("l", 1.5), ("j", 1.2)],
    "l": [("i", 1.2), ("I", 1.2)],
    "u": [("v", 0.8), ("n", 0.8)],
    "v": [("u", 0.8)],
    "n": [("s", 2.0), ("u", 0.8)],
}


# ──────────────────────────────────────────────
#  EMA SMOOTHER
# ──────────────────────────────────────────────
class EMASmoother:
    """
    Exponential Moving Average smoother for 2D points.
    Much better than Savitzky-Golay for real-time use because:
    - No buffer needed — updates on every frame
    - No lag accumulation
    - Tunable with single alpha parameter
    """
    def __init__(self, alpha=EMA_ALPHA):
        self.alpha = alpha
        self.x = None
        self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = float(x), float(y)
        else:
            self.x = self.alpha * x + (1 - self.alpha) * self.x
            self.y = self.alpha * y + (1 - self.alpha) * self.y
        return int(self.x), int(self.y)

    def reset(self):
        self.x = None
        self.y = None


# ──────────────────────────────────────────────
#  HELPERS
# ──────────────────────────────────────────────
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("[~] Downloading hand model (~6 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"[OK] {MODEL_PATH}")

def finger_is_up(lm, f):
    return lm[TIP[f]].y < lm[PIP[f]].y

def only_index_up(lm):
    return (finger_is_up(lm, "index") and
            not finger_is_up(lm, "middle") and
            not finger_is_up(lm, "ring") and
            not finger_is_up(lm, "pinky"))

def draw_skeleton(frame, lms, fw, fh):
    pts = [(int(l.x * fw), int(l.y * fh)) for l in lms]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (80, 190, 255), 1)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 5 if i in TIP.values() else 3, (255, 255, 255), -1)

def get_box_rect(idx):
    start_x = max(30, (FRAME_W - MAX_LETTERS * BOX_SPACING) // 2)
    cx      = start_x + idx * BOX_SPACING + BOX_SIZE // 2
    cy      = BOX_Y + BOX_SIZE // 2
    half    = BOX_SIZE // 2
    return (cx - half, cy - half, cx + half, cy + half)


# ──────────────────────────────────────────────
#  HTR SESSION
# ──────────────────────────────────────────────
def load_htr_session():
    try:
        import onnxruntime as ort
        if os.path.exists("my_style_cnn.onnx"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            sess = ort.InferenceSession(
                "my_style_cnn.onnx",
                sess_options=opts,
                providers=["CPUExecutionProvider"]
            )
            print("[OK] HTR model loaded.")
            return sess
    except Exception:
        pass
    print("[~] HTR model not found.")
    return None


# ──────────────────────────────────────────────
#  PREPROCESSING
# ──────────────────────────────────────────────
def thin_strokes(binary):
    """
    Thin thick air-drawn strokes to match EMNIST thin stroke style.
    Measures average stroke width and erodes down to ~1px.
    """
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    if dist.max() == 0:
        return binary
    avg_radius = float(dist[dist > 0].mean())
    erode_px   = max(1, int(avg_radius - 1.0))
    kernel     = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*erode_px+1, 2*erode_px+1)
    )
    thinned = cv2.erode(binary, kernel, iterations=1)
    # Safety: if too much eroded, use lighter version
    if thinned.sum() < binary.sum() * 0.15:
        k2 = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_px+1, erode_px+1)
        )
        thinned = cv2.erode(binary, k2, iterations=1)
    return thinned


def preprocess_for_emnist(canvas_bgr):
    """
    Canvas (400x400 BGR) → normalized 28x28 tensor for EMNIST model.
    Includes stroke thinning to match EMNIST thin handwriting style.
    """
    EMNIST_MEAN = 0.1736
    EMNIST_STD  = 0.3317

    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)

    # Close small gaps in strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    coords = cv2.findNonZero(binary)
    if coords is None:
        return None

    # Tight crop around letter
    x, y, w, h = cv2.boundingRect(coords)
    crop = binary[y:y+h, x:x+w]

    # Thin strokes to match EMNIST style
    crop = thin_strokes(crop)

    # Pad to square with 15% margin
    margin = int(max(w, h) * 0.15)
    size   = max(w, h) + margin * 2
    padded = np.zeros((size, size), dtype=np.uint8)
    yp, xp = (size-h)//2, (size-w)//2
    padded[yp:yp+h, xp:xp+w] = crop

    # Resize to 28x28
    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)

    if resized.max() < 10:
        return None

    float_img  = resized.astype(np.float32) / 255.0
    normalized = (float_img - EMNIST_MEAN) / EMNIST_STD
    return normalized[np.newaxis, np.newaxis, :, :].astype(np.float32)


def save_debug_tile(canvas_bgr, idx):
    """Save raw canvas + preprocessed 28x28 for inspection."""
    os.makedirs("debug_tiles", exist_ok=True)
    raw = cv2.resize(canvas_bgr, (140, 140))
    tensor = preprocess_for_emnist(canvas_bgr)
    if tensor is not None:
        tile = tensor[0, 0]
        t_min, t_max = tile.min(), tile.max()
        if t_max > t_min:
            vis = ((tile - t_min) / (t_max - t_min) * 255).astype(np.uint8)
        else:
            vis = np.zeros((28, 28), dtype=np.uint8)
        vis = cv2.resize(vis, (140, 140))
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    else:
        vis = np.zeros((140, 140, 3), dtype=np.uint8)
    combined = np.hstack([raw, vis])
    cv2.imwrite(f"debug_tiles/letter_{idx:02d}.png", combined)


# ──────────────────────────────────────────────
#  INFERENCE
# ──────────────────────────────────────────────
def recognise_top3(canvas_bgr, session):
    if session is None:
        return [("?", 0.0)] * 3

    tensor = preprocess_for_emnist(canvas_bgr)
    if tensor is None:
        return [("?", 0.0)] * 3

    inp    = session.get_inputs()[0].name
    logits = session.run(None, {inp: tensor})[0][0]
    probs  = np.exp(logits - logits.max())
    probs /= probs.sum()
    scores = {ALPHABET[i]: float(probs[i]) for i in range(26)}

    # Confusion boosting
    top1 = max(scores, key=scores.get)
    if top1 in CONFUSION_BOOSTS:
        for boost_char, mult in CONFUSION_BOOSTS[top1]:
            if boost_char in scores:
                scores[boost_char] = min(1.0, scores[boost_char] * mult)
        total = sum(scores.values())
        scores = {c: v/total for c, v in scores.items()}

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3]


# ──────────────────────────────────────────────
#  TOP-3 PANEL
# ──────────────────────────────────────────────
def draw_top3_panel(frame, top3, preview_canvas):
    fw, fh = frame.shape[1], frame.shape[0]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (fw, fh), (0, 0, 0), -1)
    frame[:] = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)

    cv2.putText(frame, "Which letter did you write?",
                (fw//2 - 220, fh//2 - 180),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Preview
    psz = 150
    preview = cv2.resize(preview_canvas, (psz, psz))
    px, py = fw//2 - psz//2, fh//2 - 140
    frame[py:py+psz, px:px+psz] = preview
    cv2.rectangle(frame, (px-2, py-2), (px+psz+2, py+psz+2), (200, 200, 200), 2)

    # 3 boxes
    bw, bh, gap = 180, 160, 30
    sx = fw//2 - (3*bw + 2*gap)//2
    sy = fh//2 + 30
    colors = [(0, 200, 100), (0, 160, 255), (200, 100, 255)]

    for i, (char, conf) in enumerate(top3):
        bx = sx + i * (bw + gap)
        cv2.rectangle(frame, (bx, sy), (bx+bw, sy+bh), colors[i], -1)
        cv2.rectangle(frame, (bx, sy), (bx+bw, sy+bh), (255, 255, 255), 2)
        cv2.putText(frame, f"Press [{i+1}]",
                    (bx+20, sy+28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1)
        cv2.putText(frame, char,
                    (bx+bw//2-30, sy+bh//2+20), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0,0,0), 4)
        cv2.putText(frame, f"{conf*100:.0f}%",
                    (bx+bw//2-25, sy+bh-15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)

    cv2.putText(frame, "BACKSPACE=redraw   M=type manually",
                (fw//2-200, sy+bh+40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def run():
    ensure_model()

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MIN_DETECTION_CONF,
        min_hand_presence_confidence=MIN_PRESENCE_CONF,
        min_tracking_confidence=MIN_TRACKING_CONF,
    )
    detector = HandLandmarker.create_from_options(options)
    htr_sess = load_htr_session()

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
    print("  Raise ONLY index finger to draw")
    print("  SPACE=confirm  1/2/3=pick  BKSP=redo  S=done  C=clear  Q=quit\n")

    # ── State ────────────────────────────────────────────────────────
    letter_canvases  = []
    recognised_chars = []
    current_idx      = 0
    # 400x400 internal canvas for better detail
    current_canvas   = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)

    smoother      = EMASmoother(alpha=EMA_ALPHA)
    prev_canvas_pt = None
    drawing        = False
    grace_counter  = 0
    grace_active   = False
    last_smooth_pt = None

    result_text    = ""
    show_result    = False
    waiting_choice = False
    waiting_manual = False
    pending_top3   = []
    pending_canvas = None

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        # ── Hand detection ────────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_img, int(time.time() * 1000))

        finger_detected = False
        raw_tip = None

        if result.hand_landmarks and not waiting_choice:
            lms = result.hand_landmarks[0]
            draw_skeleton(frame, lms, fw, fh)
            rx = int(lms[TIP["index"]].x * fw)
            ry = int(lms[TIP["index"]].y * fh)
            raw_tip = (rx, ry)
            if only_index_up(lms):
                finger_detected = True
                grace_counter   = GRACE_FRAMES

        # ── Smooth the tip position ───────────────────────────────────
        if finger_detected and raw_tip:
            smooth_tip = smoother.update(raw_tip[0], raw_tip[1])
            last_smooth_pt = smooth_tip
        elif grace_counter > 0 and last_smooth_pt:
            grace_counter -= 1
            grace_active = True
            smooth_tip = last_smooth_pt
        else:
            smooth_tip = None
            grace_active = False
            smoother.reset()

        # ── Decide draw/pause state ───────────────────────────────────
        was_drawing = drawing
        drawing = finger_detected
        if not drawing and grace_counter > 0:
            drawing = True  # grace period keeps drawing active

        if not drawing and was_drawing:
            # Just stopped drawing — reset prev point but keep canvas
            prev_canvas_pt = None

        # ── Map smooth tip → canvas coordinates ──────────────────────
        if not waiting_choice and smooth_tip is not None:
            bx1, by1, bx2, by2 = get_box_rect(current_idx)
            box_w = bx2 - bx1
            box_h = by2 - by1

            # Map frame coords into 400x400 canvas
            cx = int((smooth_tip[0] - bx1) / box_w * CANVAS_SIZE)
            cy = int((smooth_tip[1] - by1) / box_h * CANVAS_SIZE)
            canvas_pt = (
                max(0, min(CANVAS_SIZE - 1, cx)),
                max(0, min(CANVAS_SIZE - 1, cy)),
            )

            if drawing:
                if prev_canvas_pt is not None:
                    dist = np.hypot(
                        canvas_pt[0] - prev_canvas_pt[0],
                        canvas_pt[1] - prev_canvas_pt[1]
                    )
                    # Only draw if finger moved enough — kills jitter dots
                    if dist >= MIN_DRAW_DIST * (CANVAS_SIZE / fw):
                        cv2.line(current_canvas,
                                 prev_canvas_pt, canvas_pt,
                                 (255, 255, 255), BRUSH_THICKNESS,
                                 lineType=cv2.LINE_AA)
                        prev_canvas_pt = canvas_pt
                else:
                    prev_canvas_pt = canvas_pt

            # Draw cursor on frame
            in_box = (bx1 <= smooth_tip[0] <= bx2 and by1 <= smooth_tip[1] <= by2)
            col = (0, 255, 100) if (finger_detected and in_box) else (0, 120, 255)
            cv2.circle(frame, smooth_tip, 10, col, -1)
            cv2.circle(frame, smooth_tip, 12, (255, 255, 255), 2)

        # ── Render completed boxes ────────────────────────────────────
        for i, (cv_canvas, char, conf) in enumerate(letter_canvases):
            b = get_box_rect(i)
            if b[0] < 0 or b[2] > fw:
                continue
            x1, y1, x2, y2 = b
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
            thumb = cv2.resize(cv_canvas, (BOX_SIZE, BOX_SIZE))
            frame[y1:y2, x1:x2] = thumb
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 80), 2)
            label = f"{char} {conf*100:.0f}%"
            cv2.putText(frame, label, (x1+5, y2+22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 230, 100), 2)

        # ── Render active box ─────────────────────────────────────────
        if current_idx < MAX_LETTERS and not show_result and not waiting_choice:
            b = get_box_rect(current_idx)
            x1, y1, x2, y2 = b
            if 0 <= x1 and x2 <= fw:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), -1)
                thumb = cv2.resize(current_canvas, (BOX_SIZE, BOX_SIZE))
                frame[y1:y2, x1:x2] = thumb
                cv2.rectangle(frame, (x1-2, y1-2), (x2+2, y2+2), (0, 140, 255), 3)
                if current_canvas.sum() == 0:
                    cv2.putText(frame, f"#{current_idx+1}",
                                (x1+BOX_SIZE//2-15, y1+BOX_SIZE//2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 80), 2)
                cv2.putText(frame, "Write here -> SPACE to confirm",
                            (x1+5, y2+22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 140, 255), 1)

        # ── Top-3 panel ───────────────────────────────────────────────
        if waiting_choice and pending_top3 and pending_canvas is not None:
            draw_top3_panel(frame, pending_top3, pending_canvas)

        # ── HUD ───────────────────────────────────────────────────────
        if not waiting_choice:
            if drawing and finger_detected:
                status, s_col = "DRAWING", (0, 220, 100)
            elif drawing:
                status, s_col = "HOLDING", (0, 180, 220)
            else:
                status, s_col = "PAUSED",  (60, 60, 60)
            cv2.rectangle(frame, (16, 16), (190, 46), s_col, -1)
            cv2.putText(frame, f"  {status}", (18, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
            cv2.putText(frame,
                        "SPACE=confirm  BKSP=redo  S=done  C=clear  Q=quit",
                        (16, fh-16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (160, 160, 160), 1)
            cv2.putText(frame, f"Letters: {len(letter_canvases)}/{MAX_LETTERS}",
                        (16, fh-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (160, 160, 160), 1)

        if show_result and result_text:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, fh-120), (fw, fh), (20, 20, 20), -1)
            frame = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
            cv2.putText(frame, f"Result: {result_text}",
                        (20, fh-60), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (100, 255, 150), 3)

        cv2.imshow("Guided Air Writer", frame)
        key = cv2.waitKey(1) & 0xFF

        # ── Key handling ──────────────────────────────────────────────
        if key in (ord("q"), 27):
            break

        elif key == ord(" ") and not waiting_choice:
            if current_canvas.sum() > 0:
                save_debug_tile(current_canvas, current_idx)
                top3           = recognise_top3(current_canvas, htr_sess)
                pending_top3   = top3
                pending_canvas = cv2.resize(current_canvas, (BOX_SIZE, BOX_SIZE))
                waiting_choice = True
                print(f"  Top 3: {[(c, f'{p*100:.0f}%') for c, p in top3]}")

        elif waiting_choice and key in (ord("1"), ord("2"), ord("3")):
            pick       = int(chr(key)) - 1
            char, conf = pending_top3[pick]
            letter_canvases.append((
                cv2.resize(pending_canvas, (BOX_SIZE, BOX_SIZE)), char, conf
            ))
            recognised_chars.append(char)
            print(f"  Letter {current_idx+1}: {char} ({conf*100:.0f}%) [#{pick+1}]")
            current_idx    += 1
            current_canvas  = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
            prev_canvas_pt  = None
            smoother.reset()
            waiting_choice  = False
            pending_top3    = []
            pending_canvas  = None

        elif waiting_choice and key == ord("m"):
            waiting_manual = True
            print("  Type the correct letter (a-z):")

        elif waiting_choice and waiting_manual and ord("a") <= key <= ord("z"):
            char = chr(key - 32)
            letter_canvases.append((
                cv2.resize(pending_canvas, (BOX_SIZE, BOX_SIZE)) if pending_canvas is not None
                else np.zeros((BOX_SIZE, BOX_SIZE, 3), dtype=np.uint8),
                char, 1.0
            ))
            recognised_chars.append(char)
            print(f"  Letter {current_idx+1}: {char} [manual]")
            current_idx    += 1
            current_canvas  = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
            prev_canvas_pt  = None
            smoother.reset()
            waiting_choice  = False
            waiting_manual  = False
            pending_top3    = []
            pending_canvas  = None

        elif key == 8:  # BACKSPACE
            if waiting_choice:
                waiting_choice = False
                waiting_manual = False
                pending_top3   = []
                pending_canvas = None
                print("  [Back] Redrawing.")
            elif letter_canvases:
                letter_canvases.pop()
                recognised_chars = recognised_chars[:-1]
                current_idx      = max(0, current_idx - 1)
                current_canvas   = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
                prev_canvas_pt   = None
                smoother.reset()
                show_result      = False
                print("  [Undo] Last letter removed.")
            else:
                current_canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
                prev_canvas_pt = None
                smoother.reset()

        elif key == ord("s") and not waiting_choice:
            if letter_canvases:
                result_text = "".join(recognised_chars)
                show_result = True
                print(f"\n{'='*40}\n  RESULT: {result_text}\n{'='*40}\n")
                os.makedirs(SAVE_DIR, exist_ok=True)
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(SAVE_DIR, f"drawing_{ts}.png")
                strip = np.hstack([
                    cv2.resize(c, (BOX_SIZE, BOX_SIZE))
                    for c, _, _ in letter_canvases
                ])
                cv2.imwrite(path, strip)
                print(f"  Saved -> {path}")

        elif key == ord("c"):
            letter_canvases  = []
            recognised_chars = []
            current_idx      = 0
            current_canvas   = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
            prev_canvas_pt   = None
            smoother.reset()
            result_text      = ""
            show_result      = False
            waiting_choice   = False
            waiting_manual   = False
            pending_top3     = []
            pending_canvas   = None
            print("[OK] Cleared.")

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Closed.")


if __name__ == "__main__":
    run()
