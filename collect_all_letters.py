"""
Collect ALL 26 Letters — Your Style Only
==========================================
Collects 50 samples of every letter A-Z in YOUR drawing style.
This data will be used to train a model that knows ONLY your style.

Controls:
  Index finger UP = draw
  SPACE           = save sample
  BACKSPACE       = clear and redraw
  Q               = quit (saves progress, resumes next time)
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time
import urllib.request

from mediapipe.tasks.python              import BaseOptions
from mediapipe.tasks.python.vision       import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# ── CONFIG ────────────────────────────────────
CAMERA_INDEX  = 0
FRAME_W       = 1280
FRAME_H       = 720
CANVAS_SIZE   = 400
BOX_DISPLAY   = 300
BRUSH_THICK   = 12
GRACE_FRAMES  = 20
EMA_ALPHA     = 0.15      # smooth strokes
MIN_DRAW_DIST = 12
SAMPLES_PER   = 50
DATA_DIR      = "my_style_data"   # separate from personal_data

# ALL 26 letters
ALL_LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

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


# ── EMA SMOOTHER ──────────────────────────────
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


# ── HELPERS ───────────────────────────────────
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print("[~] Downloading hand model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

def finger_is_up(lm, f):
    return lm[TIP[f]].y < lm[PIP[f]].y

def only_index_up(lm):
    return (finger_is_up(lm, "index") and
            not finger_is_up(lm, "middle") and
            not finger_is_up(lm, "ring") and
            not finger_is_up(lm, "pinky"))

def draw_skeleton(frame, lms, fw, fh):
    pts = [(int(l.x*fw), int(l.y*fh)) for l in lms]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (80,190,255), 1)
    for i, pt in enumerate(pts):
        cv2.circle(frame, pt, 5 if i in TIP.values() else 3, (255,255,255), -1)


# ── STROKE THINNING ───────────────────────────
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


# ── SAVE SAMPLE ───────────────────────────────
def save_sample(canvas_bgr, letter, sample_idx):
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    coords = cv2.findNonZero(binary)
    if coords is None:
        return False
    x, y, w, h = cv2.boundingRect(coords)
    crop = binary[y:y+h, x:x+w]
    crop = thin_strokes(crop)
    margin = int(max(w,h) * 0.15)
    size   = max(w,h) + margin*2
    padded = np.zeros((size,size), dtype=np.uint8)
    yp, xp = (size-h)//2, (size-w)//2
    padded[yp:yp+h, xp:xp+w] = crop
    resized = cv2.resize(padded, (28,28), interpolation=cv2.INTER_AREA)
    if resized.max() < 10:
        return False
    EMNIST_MEAN = 0.1736
    EMNIST_STD  = 0.3317
    norm = (resized.astype(np.float32)/255.0 - EMNIST_MEAN) / EMNIST_STD
    folder = os.path.join(DATA_DIR, letter)
    os.makedirs(folder, exist_ok=True)
    np.save(os.path.join(folder, f"sample_{sample_idx:03d}.npy"), norm)
    return True


# ── MAIN ──────────────────────────────────────
def run():
    ensure_model()
    os.makedirs(DATA_DIR, exist_ok=True)

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionTaskRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.60,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    detector = HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)  
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    bx1 = FRAME_W//2 - BOX_DISPLAY//2
    by1 = FRAME_H//2 - BOX_DISPLAY//2
    bx2 = bx1 + BOX_DISPLAY
    by2 = by1 + BOX_DISPLAY

    print("\n== Collect All Letters — Your Style ==")
    print(f"50 samples per letter × 26 letters = 1300 total")
    print("SPACE=save  BACKSPACE=clear  Q=quit (progress saved)\n")

    # Count overall progress
    def total_done():
        count = 0
        for L in ALL_LETTERS:
            d = os.path.join(DATA_DIR, L)
            if os.path.exists(d):
                count += len([f for f in os.listdir(d) if f.endswith('.npy')])
        return count

    for letter in ALL_LETTERS:
        folder = os.path.join(DATA_DIR, letter)
        os.makedirs(folder, exist_ok=True)
        existing  = len([f for f in os.listdir(folder) if f.endswith('.npy')])
        collected = existing

        if collected >= SAMPLES_PER:
            print(f"  {letter}: complete ({existing} samples) ✓")
            continue

        print(f"\n── Letter: {letter} ──  ({SAMPLES_PER - existing} more needed)")

        canvas        = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
        smoother      = EMASmoother()
        prev_pt       = None
        grace_counter = 0
        last_tip      = None

        while collected < SAMPLES_PER:
            ret, frame = cap.read()
            if not ret:
                continue
            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_img, int(time.time()*1000))

            finger_detected = False
            raw_tip = None

            if result.hand_landmarks:
                lms = result.hand_landmarks[0]
                draw_skeleton(frame, lms, fw, fh)
                rx = int(lms[TIP["index"]].x * fw)
                ry = int(lms[TIP["index"]].y * fh)
                raw_tip = (rx, ry)
                if only_index_up(lms):
                    finger_detected = True
                    grace_counter   = GRACE_FRAMES
                    last_tip        = raw_tip

            if finger_detected and raw_tip:
                smooth_tip = smoother.update(raw_tip[0], raw_tip[1])
            elif grace_counter > 0 and last_tip:
                grace_counter -= 1
                smooth_tip = smoother.update(last_tip[0], last_tip[1])
            else:
                smooth_tip = None
                smoother.reset()
                prev_pt = None

            drawing = finger_detected or grace_counter > 0

            if smooth_tip and drawing:
                cx = int((smooth_tip[0]-bx1)/BOX_DISPLAY*CANVAS_SIZE)
                cy = int((smooth_tip[1]-by1)/BOX_DISPLAY*CANVAS_SIZE)
                canvas_pt = (max(0,min(CANVAS_SIZE-1,cx)),
                             max(0,min(CANVAS_SIZE-1,cy)))
                if prev_pt is not None:
                    dist = np.hypot(canvas_pt[0]-prev_pt[0],
                                    canvas_pt[1]-prev_pt[1])
                    if dist >= MIN_DRAW_DIST*(CANVAS_SIZE/fw):
                        cv2.line(canvas, prev_pt, canvas_pt,
                                 (255,255,255), BRUSH_THICK,
                                 lineType=cv2.LINE_AA)
                        prev_pt = canvas_pt
                else:
                    prev_pt = canvas_pt
                col = (0,255,100) if finger_detected else (0,180,220)
                cv2.circle(frame, smooth_tip, 10, col, -1)
                cv2.circle(frame, smooth_tip, 12, (255,255,255), 2)

            # Render box
            cv2.rectangle(frame, (bx1,by1), (bx2,by2), (0,0,0), -1)
            thumb = cv2.resize(canvas, (BOX_DISPLAY,BOX_DISPLAY))
            frame[by1:by2, bx1:bx2] = thumb
            cv2.rectangle(frame, (bx1-3,by1-3), (bx2+3,by2+3), (0,140,255), 3)

            # Progress bar for current letter
            prog_w = int((collected/SAMPLES_PER)*BOX_DISPLAY)
            cv2.rectangle(frame, (bx1,by2+10), (bx2,by2+25), (50,50,50), -1)
            cv2.rectangle(frame, (bx1,by2+10), (bx1+prog_w,by2+25), (0,200,100), -1)

            # Overall progress bar
            total = total_done()
            total_prog = int((total/1300)*FRAME_W)
            cv2.rectangle(frame, (0,fh-8), (FRAME_W,fh), (50,50,50), -1)
            cv2.rectangle(frame, (0,fh-8), (total_prog,fh), (0,180,100), -1)

            # Labels
            cv2.putText(frame, f"Write:  {letter}",
                        (bx1, by1-55), cv2.FONT_HERSHEY_SIMPLEX,
                        1.8, (0,220,255), 3)
            cv2.putText(frame, f"Sample {collected}/{SAMPLES_PER}",
                        (bx1, by1-15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (200,200,200), 2)
            cv2.putText(frame, f"Overall: {total}/1300",
                        (bx1, by2+50), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (160,160,160), 1)
            cv2.putText(frame, "SPACE=save  BACKSPACE=clear  Q=quit",
                        (bx1, by2+75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (160,160,160), 1)

            # Status
            if drawing and finger_detected:
                st, sc = "DRAWING", (0,200,80)
            elif drawing:
                st, sc = "HOLDING", (0,160,220)
            else:
                st, sc = "PAUSED",  (60,60,60)
            cv2.rectangle(frame, (16,16), (190,46), sc, -1)
            cv2.putText(frame, f"  {st}", (18,38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

            cv2.imshow("Collect All Letters", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                print(f"\n[~] Stopped. Progress saved to {DATA_DIR}/")
                print(f"    Run again to continue from where you left off.")
                cap.release(); detector.close(); cv2.destroyAllWindows()
                return

            elif key == ord(" "):
                if canvas.sum() > 0:
                    if save_sample(canvas, letter, collected):
                        collected += 1
                        print(f"  {letter} {collected}/{SAMPLES_PER}")
                        canvas  = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3), dtype=np.uint8)
                        prev_pt = None
                        smoother.reset()
                    else:
                        print("  Too empty — draw more clearly")
                else:
                    print("  Canvas empty — draw first")

            elif key == 8:
                canvas  = np.zeros((CANVAS_SIZE,CANVAS_SIZE,3), dtype=np.uint8)
                prev_pt = None
                smoother.reset()
                print("  Cleared")

        print(f"  [OK] {letter} complete ✓")

    cap.release(); detector.close(); cv2.destroyAllWindows()
    print(f"\n[DONE] All 1300 samples collected in {DATA_DIR}/")
    print("Now run:  python train_my_style.py")


if __name__ == "__main__":
    run()
    