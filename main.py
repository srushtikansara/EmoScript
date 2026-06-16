"""
Emotion-Based Antigravity Handwriting System — main.py
=======================================================
Combines:
  - Module 1: Guided Air Writer (hand tracking + letter recognition)
  - Module 2: Emotion Detector (face landmarks + geometric features)
  - Module 3: Text Recogniser (my_style_cnn.onnx — 99.4% accuracy)

Run:
    python main.py
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import json
import threading
import queue
import asyncio
import base64
import os
import webbrowser
from pathlib import Path

from mediapipe.tasks.python              import BaseOptions
from mediapipe.tasks.python.vision       import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

import onnxruntime as ort

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    import uvicorn
    HAS_FASTAPI = True
except ImportError:
    HAS_FASTAPI = False
    print("[~] FastAPI not installed — running without WebSocket frontend")


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
CAMERA_INDEX     = 0
FRAME_W          = 1280
FRAME_H          = 720
HAND_MODEL_PATH  = "hand_landmarker.task"
FACE_MODEL_PATH  = "face_landmarker.task"
ONNX_MODEL_PATH  = "my_style_cnn.onnx"      # your 99.4% personal model
EMOTION_PROFILE  = "my_emotion_profile.json"

CANVAS_SIZE      = 400
BOX_SIZE         = 200
BOX_Y            = 200
MAX_LETTERS      = 12
BOX_SPACING      = 220
BRUSH_THICKNESS  = 12
EMA_ALPHA        = 0.35
MIN_DRAW_DIST    = 8
GRACE_FRAMES     = 20

ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Emotion → styling
EMOTION_STYLES = {
    "happy":    {"color": "#FFD700", "animation": "bounce",  "shadow": "#FF6B00", "label": "Happy"},
    "sad":      {"color": "#6BA3E8", "animation": "drip",    "shadow": "#2255AA", "label": "Sad"},
    "angry":    {"color": "#FF3C3C", "animation": "shake",   "shadow": "#8B0000", "label": "Angry"},
    "disgust":  {"color": "#7BC67A", "animation": "wobble",  "shadow": "#2D6E2D", "label": "Disgust"},
    "fear":     {"color": "#C084FC", "animation": "tremble", "shadow": "#5B0EA6", "label": "Fear"},
    "surprise": {"color": "#FB923C", "animation": "pop",     "shadow": "#9A3412", "label": "Surprise"},
    "neutral":  {"color": "#E2E8F0", "animation": "none",    "shadow": "#94A3B8", "label": "Neutral"},
}


# ──────────────────────────────────────────────
#  SHARED STATE
# ──────────────────────────────────────────────
state_lock   = threading.Lock()
shared_state = {
    "current_emotion":    "neutral",
    "emotion_confidence": 1.0,
    "text_buffer":        [],
    "canvas_b64":         None,
}
ws_queue = queue.Queue()
shared_frame_queue = queue.Queue(maxsize=2)


# ──────────────────────────────────────────────
#  EMA SMOOTHER
# ──────────────────────────────────────────────
class EMASmoother:
    def __init__(self, alpha=EMA_ALPHA):
        self.alpha = alpha
        self.x = self.y = None

    def update(self, x, y):
        if self.x is None:
            self.x, self.y = float(x), float(y)
        else:
            self.x = self.alpha * x + (1 - self.alpha) * self.x
            self.y = self.alpha * y + (1 - self.alpha) * self.y
        return int(self.x), int(self.y)

    def reset(self):
        self.x = self.y = None


# ──────────────────────────────────────────────
#  MODULE 2: EMOTION DETECTOR
#  Uses same code as emotion_detector.py (working version)
# ──────────────────────────────────────────────
from collections import deque

FEATURE_WEIGHTS_DICT = {
    "EAR": 1.0, "MAR": 4.0, "MCA": 5.0,
    "BED": 5.5, "MAsym": 5.5, "BAsym": 1.5,
}

L_EYE_IDX    = [33,  160, 158, 133, 153, 144]
R_EYE_IDX    = [362, 385, 387, 263, 373, 380]
L_BROW_IDX   = [55, 65, 52, 53, 46]
R_BROW_IDX   = [285, 295, 282, 283, 276]
MOUTH_LEFT   = 61
MOUTH_RIGHT  = 291
MOUTH_TOP    = 13
MOUTH_BOTTOM = 14
NOSE_TIP     = 4
L_BROW_INNER = 55
R_BROW_INNER = 285

def _lm(landmarks, idx):
    p = landmarks[idx]
    return np.array([p.x, p.y, p.z])

def _dist2d(a, b):
    return float(np.hypot(a[0]-b[0], a[1]-b[1]))

def _extract_features(landmarks):
    def ear(eye_idx):
        p = [_lm(landmarks, i) for i in eye_idx]
        v = _dist2d(p[1], p[5]) + _dist2d(p[2], p[4])
        h = _dist2d(p[0], p[3])
        return v / (2.0 * h + 1e-6)
    ear_val = (ear(L_EYE_IDX) + ear(R_EYE_IDX)) / 2.0

    top    = _lm(landmarks, MOUTH_TOP)
    bottom = _lm(landmarks, MOUTH_BOTTOM)
    left   = _lm(landmarks, MOUTH_LEFT)
    right  = _lm(landmarks, MOUTH_RIGHT)
    mar    = _dist2d(top, bottom) / (_dist2d(left, right) + 1e-6)

    nose   = _lm(landmarks, NOSE_TIP)
    face_h = _dist2d(nose, top) + 1e-6
    mca    = float((top[1] - ((left[1] + right[1]) / 2.0)) / face_h)

    l_brow_y = np.mean([_lm(landmarks, i)[1] for i in L_BROW_IDX])
    r_brow_y = np.mean([_lm(landmarks, i)[1] for i in R_BROW_IDX])
    l_eye_y  = np.mean([_lm(landmarks, i)[1] for i in L_EYE_IDX])
    r_eye_y  = np.mean([_lm(landmarks, i)[1] for i in R_EYE_IDX])
    l_eye_pt = _lm(landmarks, L_EYE_IDX[0])
    r_eye_pt = _lm(landmarks, R_EYE_IDX[0])
    inter    = _dist2d(l_eye_pt, r_eye_pt) + 1e-6
    bed      = float(((l_eye_y - l_brow_y) + (r_eye_y - r_brow_y)) / (2 * inter))

    masym = float(abs(left[1] - right[1]) / face_h)

    l_inner = _lm(landmarks, L_BROW_INNER)
    r_inner = _lm(landmarks, R_BROW_INNER)
    basym   = float(abs((l_eye_y - l_inner[1]) - (r_eye_y - r_inner[1])) / inter)

    return {
        "EAR": float(ear_val), "MAR": float(mar),
        "MCA": float(mca),     "BED": float(bed),
        "MAsym": float(masym), "BAsym": float(basym),
    }

def _classify(features, profile):
    keys = list(FEATURE_WEIGHTS_DICT.keys())
    live = np.array([features.get(k, 0.0) for k in keys])
    w    = np.array([FEATURE_WEIGHTS_DICT[k] for k in keys])
    distances = {}
    for emotion, proto_feats in profile.items():
        proto = np.array([proto_feats.get(k, 0.0) for k in keys])
        diff  = (live - proto) * w
        distances[emotion] = float(np.sqrt(np.dot(diff, diff)))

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

    max_d  = max(distances.values()) + 1e-6
    scores = {e: float(1.0 - d / max_d) for e, d in distances.items()}
    vals   = np.array(list(scores.values()))
    exp_v  = np.exp((vals - vals.max()) * 35)
    probs  = exp_v / exp_v.sum()
    scores = {e: float(p) for e, p in zip(scores.keys(), probs)}
    best   = max(scores, key=scores.get)
    return best, scores

class EmotionDetector:
    def __init__(self, model_path, profile_path):
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=False,
        )
        self.detector    = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self.profile     = {}
        self.smoother    = deque(maxlen=3)
        self.prev_emotion = "neutral"
        if os.path.exists(profile_path):
            with open(profile_path) as f:
                self.profile = json.load(f)
            print(f"[EmotionDetector] Profile loaded: {list(self.profile.keys())}")

    def detect(self, frame_bgr, ts_ms):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.detector.detect_for_video(img, ts_ms)
        if not res.face_landmarks:
            return "neutral", 0.0
        if not self.profile:
            return "neutral", 0.0
        feats   = _extract_features(res.face_landmarks[0])
        emotion, scores = _classify(feats, self.profile)
        self.smoother.append(emotion)
        if emotion != self.prev_emotion:
            self.smoother.clear()
            self.smoother.append(emotion)
            self.prev_emotion = emotion
        from collections import Counter
        smoothed = Counter(self.smoother).most_common(1)[0][0]
        return smoothed, float(scores.get(smoothed, 0.0))

# ──────────────────────────────────────────────
#  MODULE 3: TEXT RECOGNISER
# ──────────────────────────────────────────────
def thin_strokes(binary):
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
    if dist.max() == 0:
        return binary
    avg_radius = float(dist[dist > 0].mean())
    erode_px   = max(1, int(avg_radius - 1.0))
    kernel     = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*erode_px+1, 2*erode_px+1)
    )
    thinned = cv2.erode(binary, kernel, iterations=1)
    if thinned.sum() < binary.sum() * 0.15:
        k2 = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (erode_px+1, erode_px+1)
        )
        thinned = cv2.erode(binary, k2, iterations=1)
    return thinned

def preprocess_canvas(canvas_bgr):
    EMNIST_MEAN = 0.1736
    EMNIST_STD  = 0.3317
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return None
    x, y, w, h = cv2.boundingRect(coords)
    crop   = binary[y:y+h, x:x+w]
    crop   = thin_strokes(crop)
    margin = int(max(w, h) * 0.15)
    size   = max(w, h) + margin * 2
    padded = np.zeros((size, size), dtype=np.uint8)
    yp, xp = (size-h)//2, (size-w)//2
    padded[yp:yp+h, xp:xp+w] = crop
    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)
    if resized.max() < 10:
        return None
    float_img  = resized.astype(np.float32) / 255.0
    normalized = (float_img - EMNIST_MEAN) / EMNIST_STD
    return normalized[np.newaxis, np.newaxis, :, :].astype(np.float32)

class TextRecogniser:
    def __init__(self, onnx_path):
        if not os.path.exists(onnx_path):
            print(f"[Recogniser] {onnx_path} not found")
            self.session = None
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            onnx_path, sess_options=opts,
            providers=["CPUExecutionProvider"]
        )
        print(f"[OK] Recogniser loaded: {onnx_path}")

    def recognise_top3(self, canvas_bgr):
        if self.session is None:
            return [("?", 0.0)] * 3
        tensor = preprocess_canvas(canvas_bgr)
        if tensor is None:
            return [("?", 0.0)] * 3
        inp    = self.session.get_inputs()[0].name
        logits = self.session.run(None, {inp: tensor})[0][0]
        probs  = np.exp(logits - logits.max())
        probs /= probs.sum()
        top3   = probs.argsort()[::-1][:3]
        return [(ALPHABET[i], float(probs[i])) for i in top3]



def emotion_thread_fn(stop_event):
    if not os.path.exists(FACE_MODEL_PATH):
        print(f"[EmotionThread] {FACE_MODEL_PATH} not found")
        return
    detector   = EmotionDetector(FACE_MODEL_PATH, EMOTION_PROFILE)
    ts_counter = 0
    print("[EmotionThread] Running...")
    while not stop_event.is_set():
        try:
            frame      = shared_frame_queue.get(timeout=1.0)
            ts_counter += 33
            emo, conf  = detector.detect(frame, ts_counter)
            print(f"[EMO] {emo} {conf:.2f}")
            with state_lock:
                shared_state["current_emotion"]    = emo
                shared_state["emotion_confidence"] = conf
        except queue.Empty:
            continue
    print("[EmotionThread] Stopped")

# ──────────────────────────────────────────────
#  FASTAPI WEBSOCKET SERVER
# ──────────────────────────────────────────────
if HAS_FASTAPI:
    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origins=["*"],
                       allow_methods=["*"], allow_headers=["*"])
    connected_clients = []

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        await websocket.accept()
        connected_clients.append(websocket)
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            connected_clients.remove(websocket)

    async def broadcast_loop():
        while True:
            try:
                msg  = ws_queue.get_nowait()
                dead = []
                for ws in connected_clients:
                    try:
                        await ws.send_json(msg)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    connected_clients.remove(ws)
            except queue.Empty:
                pass
            await asyncio.sleep(0.05)

    @app.on_event("startup")
    async def startup():
        asyncio.create_task(broadcast_loop())

    def run_server():
        uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")


# ──────────────────────────────────────────────
#  BOX HELPERS
# ──────────────────────────────────────────────
def get_box_rect(idx):
    start_x = max(30, (FRAME_W - MAX_LETTERS * BOX_SPACING) // 2)
    cx      = start_x + idx * BOX_SPACING + BOX_SIZE // 2
    cy      = BOX_Y + BOX_SIZE // 2
    half    = BOX_SIZE // 2
    return (cx - half, cy - half, cx + half, cy + half)

def finger_is_up(lm, tip, pip):
    return lm[tip].y < lm[pip].y

TIP = {"index": 8,  "middle": 12, "ring": 16, "pinky": 20}
PIP = {"index": 6,  "middle": 10, "ring": 14, "pinky": 18}
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17),
]

def only_index_up(lm):
    return (lm[TIP["index"]].y < lm[PIP["index"]].y and
            not lm[TIP["middle"]].y < lm[PIP["middle"]].y and
            not lm[TIP["ring"]].y   < lm[PIP["ring"]].y and
            not lm[TIP["pinky"]].y  < lm[PIP["pinky"]].y)

def draw_skeleton(frame, lms, fw, fh):
    pts = [(int(l.x*fw), int(l.y*fh)) for l in lms]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (80,190,255), 1)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 5 if i in TIP.values() else 3, (255,255,255), -1)


# ──────────────────────────────────────────────
#  TOP-3 PANEL
# ──────────────────────────────────────────────
def draw_top3_panel(frame, top3, preview_canvas):
    fw, fh = frame.shape[1], frame.shape[0]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0,0), (fw,fh), (0,0,0), -1)
    frame[:] = cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)
    cv2.putText(frame, "Which letter did you write?",
                (fw//2-220, fh//2-180), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    psz = 150
    preview = cv2.resize(preview_canvas, (psz, psz))
    px, py  = fw//2-psz//2, fh//2-140
    frame[py:py+psz, px:px+psz] = preview
    cv2.rectangle(frame, (px-2,py-2), (px+psz+2,py+psz+2), (200,200,200), 2)
    bw, bh, gap = 180, 160, 30
    sx = fw//2 - (3*bw+2*gap)//2
    sy = fh//2 + 30
    colors = [(0,200,100),(0,160,255),(200,100,255)]
    for i, (char, conf) in enumerate(top3):
        bx = sx + i*(bw+gap)
        cv2.rectangle(frame, (bx,sy), (bx+bw,sy+bh), colors[i], -1)
        cv2.rectangle(frame, (bx,sy), (bx+bw,sy+bh), (255,255,255), 2)
        cv2.putText(frame, f"Press [{i+1}]", (bx+20,sy+28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 1)
        cv2.putText(frame, char, (bx+bw//2-30,sy+bh//2+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0,0,0), 4)
        cv2.putText(frame, f"{conf*100:.0f}%", (bx+bw//2-25,sy+bh-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1)
    cv2.putText(frame, "BACKSPACE=redraw   M=type manually",
                (fw//2-200, sy+bh+40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)


# ──────────────────────────────────────────────
#  PUSH UPDATE TO WEBSOCKET
# ──────────────────────────────────────────────
def push_ws_update(text_buffer, canvas_bgr):
    if not HAS_FASTAPI:
        return
    _, buf = cv2.imencode(".jpg", canvas_bgr, [cv2.IMWRITE_JPEG_QUALITY, 70])
    b64 = base64.b64encode(buf.tobytes()).decode()
    with state_lock:
        emo   = shared_state["current_emotion"]
        style = EMOTION_STYLES.get(emo, EMOTION_STYLES["neutral"])
    ws_queue.put({
        "type":            "update",
        "text_buffer":     text_buffer,
        "current_emotion": emo,
        "emotion_style":   style,
        "canvas_b64":      b64,
    })


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def main():
    # Start WebSocket server
    if HAS_FASTAPI:
        server_thread = threading.Thread(target=run_server, daemon=True)
        server_thread.start()
        time.sleep(1.0)
        print("[Server] WebSocket at ws://127.0.0.1:8765/ws")
        frontend = Path(__file__).parent / "frontend" / "index.html"
        if frontend.exists():
            webbrowser.open(f"file://{frontend.resolve()}")

    # Start emotion detector
    stop_event = threading.Event()
    emo_thread = threading.Thread(
        target=emotion_thread_fn, args=(stop_event,), daemon=True
    )
    emo_thread.start()

    # Load recogniser
    recogniser = TextRecogniser(ONNX_MODEL_PATH)

    # Hand detector
    if not os.path.exists(HAND_MODEL_PATH):
        print(f"[ERROR] {HAND_MODEL_PATH} not found.")
        stop_event.set()
        return

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    detector = HandLandmarker.create_from_options(options)

    # Camera
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera.")
        stop_event.set()
        return

    print("\n[Controls]")
    print("  SPACE     → confirm letter")
    print("  1/2/3     → pick from top-3")
    print("  BACKSPACE → undo last letter")
    print("  M         → type manually")
    print("  C         → clear all")
    print("  S         → save result")
    print("  Q         → quit\n")

    # State
    letter_canvases  = []
    recognised_chars = []
    current_idx      = 0
    current_canvas   = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
    smoother         = EMASmoother()
    prev_canvas_pt   = None
    grace_counter    = 0
    last_tip         = None
    result_text      = ""
    show_result      = False
    waiting_choice   = False
    waiting_manual   = False
    pending_top3     = []
    pending_canvas   = None
    text_buffer      = []

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        # Send frame to emotion thread
        try:
            shared_frame_queue.put_nowait(frame.copy())
        except queue.Full:
            pass
        fh, fw = frame.shape[:2]

        # Hand detection
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_img, int(time.time()*1000))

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
                last_tip        = raw_tip

        # Smooth tip
        if finger_detected and raw_tip:
            smooth_tip = smoother.update(raw_tip[0], raw_tip[1])
        elif grace_counter > 0 and last_tip:
            grace_counter -= 1
            smooth_tip = smoother.update(last_tip[0], last_tip[1])
        else:
            smooth_tip = None
            smoother.reset()
            prev_canvas_pt = None

        drawing = finger_detected or grace_counter > 0

        # Draw on canvas
        if not waiting_choice and smooth_tip and drawing:
            bx1, by1, bx2, by2 = get_box_rect(current_idx)
            box_w = bx2 - bx1
            box_h = by2 - by1
            cx = int((smooth_tip[0]-bx1)/box_w*CANVAS_SIZE)
            cy = int((smooth_tip[1]-by1)/box_h*CANVAS_SIZE)
            canvas_pt = (max(0,min(CANVAS_SIZE-1,cx)),
                         max(0,min(CANVAS_SIZE-1,cy)))
            if prev_canvas_pt is not None:
                dist = np.hypot(canvas_pt[0]-prev_canvas_pt[0],
                                canvas_pt[1]-prev_canvas_pt[1])
                if dist >= MIN_DRAW_DIST*(CANVAS_SIZE/fw):
                    cv2.line(current_canvas, prev_canvas_pt, canvas_pt,
                             (255,255,255), BRUSH_THICKNESS, lineType=cv2.LINE_AA)
                    prev_canvas_pt = canvas_pt
            else:
                prev_canvas_pt = canvas_pt
            col = (0,255,100) if finger_detected else (0,180,220)
            cv2.circle(frame, smooth_tip, 10, col, -1)
            cv2.circle(frame, smooth_tip, 12, (255,255,255), 2)

        # Render completed boxes
        for i, (cv_canvas, char, conf) in enumerate(letter_canvases):
            b = get_box_rect(i)
            if b[0]<0 or b[2]>fw: continue
            x1,y1,x2,y2 = b
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,0),-1)
            thumb = cv2.resize(cv_canvas,(BOX_SIZE,BOX_SIZE))
            frame[y1:y2,x1:x2] = thumb
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,200,80),2)
            cv2.putText(frame,f"{char} {conf*100:.0f}%",(x1+5,y2+22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,230,100),2)

        # Render active box
        if current_idx < MAX_LETTERS and not show_result and not waiting_choice:
            b = get_box_rect(current_idx)
            x1,y1,x2,y2 = b
            if 0<=x1 and x2<=fw:
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,0),-1)
                thumb = cv2.resize(current_canvas,(BOX_SIZE,BOX_SIZE))
                frame[y1:y2,x1:x2] = thumb
                cv2.rectangle(frame,(x1-2,y1-2),(x2+2,y2+2),(0,140,255),3)
                if current_canvas.sum()==0:
                    cv2.putText(frame,f"#{current_idx+1}",
                                (x1+BOX_SIZE//2-15,y1+BOX_SIZE//2),
                                cv2.FONT_HERSHEY_SIMPLEX,1.0,(80,80,80),2)
                cv2.putText(frame,"Write here -> SPACE to confirm",
                            (x1+5,y2+22),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,140,255),1)

        # Top-3 panel
        if waiting_choice and pending_top3 and pending_canvas is not None:
            draw_top3_panel(frame, pending_top3, pending_canvas)

        # Emotion badge
        with state_lock:
            emo   = shared_state["current_emotion"]
        style = EMOTION_STYLES.get(emo, EMOTION_STYLES["neutral"])
        hex_c = style["color"].lstrip("#")
        r,g,b = int(hex_c[0:2],16),int(hex_c[2:4],16),int(hex_c[4:6],16)
        cv2.putText(frame, style["label"], (10,35),
                    cv2.FONT_HERSHEY_SIMPLEX,0.9,(b,g,r),2)

        # HUD
        if not waiting_choice:
            if drawing and finger_detected:
                st,sc = "DRAWING",(0,220,100)
            elif drawing:
                st,sc = "HOLDING",(0,180,220)
            else:
                st,sc = "PAUSED",(60,60,60)
            cv2.rectangle(frame,(16,50),(190,80),sc,-1)
            cv2.putText(frame,f"  {st}",(18,72),
                        cv2.FONT_HERSHEY_SIMPLEX,0.62,(255,255,255),2)
            cv2.putText(frame,"SPACE=confirm  BKSP=undo  C=clear  Q=quit",
                        (16,fh-16),cv2.FONT_HERSHEY_SIMPLEX,0.45,(160,160,160),1)

        if show_result and result_text:
            overlay = frame.copy()
            cv2.rectangle(overlay,(0,fh-120),(fw,fh),(20,20,20),-1)
            frame = cv2.addWeighted(frame,0.3,overlay,0.7,0)
            cv2.putText(frame,f"Result: {result_text}",
                        (20,fh-60),cv2.FONT_HERSHEY_SIMPLEX,1.2,(100,255,150),3)

        cv2.imshow("Emotion Handwriting System", frame)
        key = cv2.waitKey(1) & 0xFF

        # Key handling
        if key in (ord("q"), 27):
            break

        elif key == ord(" ") and not waiting_choice:
            if current_canvas.sum() > 0:
                top3           = recogniser.recognise_top3(current_canvas)
                pending_top3   = top3
                pending_canvas = cv2.resize(current_canvas,(BOX_SIZE,BOX_SIZE))
                waiting_choice = True
                print(f"  Top 3: {[(c,f'{p*100:.0f}%') for c,p in top3]}")

        elif waiting_choice and key in (ord("1"),ord("2"),ord("3")):
            pick       = int(chr(key))-1
            char, conf = pending_top3[pick]
            with state_lock:
                emo = shared_state["current_emotion"]
            letter_canvases.append((pending_canvas.copy(), char, conf))
            recognised_chars.append(char)
            text_buffer.append({"letter": char, "emotion": emo})
            print(f"  Letter {current_idx+1}: {char} ({conf*100:.0f}%) #{pick+1}")
            current_idx    += 1
            current_canvas  = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3),dtype=np.uint8)
            prev_canvas_pt  = None
            smoother.reset()
            waiting_choice  = False
            pending_top3    = []
            pending_canvas  = None
            push_ws_update(text_buffer, current_canvas)

        elif waiting_choice and key == ord("m"):
            waiting_manual = True
            print("  Type letter (a-z):")

        elif waiting_choice and waiting_manual and ord("a")<=key<=ord("z"):
            char = chr(key-32)
            with state_lock:
                emo = shared_state["current_emotion"]
            letter_canvases.append((
                pending_canvas.copy() if pending_canvas is not None
                else np.zeros((BOX_SIZE,BOX_SIZE,3),dtype=np.uint8),
                char, 1.0
            ))
            recognised_chars.append(char)
            text_buffer.append({"letter": char, "emotion": emo})
            print(f"  Letter {current_idx+1}: {char} [manual]")
            current_idx    += 1
            current_canvas  = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3),dtype=np.uint8)
            prev_canvas_pt  = None
            smoother.reset()
            waiting_choice  = False
            waiting_manual  = False
            pending_top3    = []
            pending_canvas  = None
            push_ws_update(text_buffer, current_canvas)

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
                text_buffer      = text_buffer[:-1]
                current_idx      = max(0, current_idx-1)
                current_canvas   = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3),dtype=np.uint8)
                prev_canvas_pt   = None
                smoother.reset()
                show_result      = False
                push_ws_update(text_buffer, current_canvas)
            else:
                current_canvas = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3),dtype=np.uint8)
                prev_canvas_pt = None
                smoother.reset()

        elif key == ord("s") and not waiting_choice:
            if letter_canvases:
                result_text = "".join(recognised_chars)
                show_result = True
                print(f"\n{'='*40}\n  RESULT: {result_text}\n{'='*40}\n")

        elif key == ord("c"):
            letter_canvases  = []
            recognised_chars = []
            text_buffer      = []
            current_idx      = 0
            current_canvas   = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3),dtype=np.uint8)
            prev_canvas_pt   = None
            smoother.reset()
            result_text      = ""
            show_result      = False
            waiting_choice   = False
            waiting_manual   = False
            pending_top3     = []
            pending_canvas   = None
            push_ws_update(text_buffer, current_canvas)
            print("[OK] Cleared.")

    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    stop_event.set()
    print("Done.")


if __name__ == "__main__":
    main()