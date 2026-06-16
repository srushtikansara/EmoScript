"""
Personal Data Collector + Fine-Tuner
======================================
Step 1: Collect 50 air-written samples for each hard letter
Step 2: Fine-tune the EMNIST model on your personal samples

Run
---
  python personal_finetune.py --collect   # collect samples only
  python personal_finetune.py --train     # fine-tune on collected data
  python personal_finetune.py --all       # collect then fine-tune
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time
import argparse
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from mediapipe.tasks.python              import BaseOptions
from mediapipe.tasks.python.vision       import HandLandmarker, HandLandmarkerOptions
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
CAMERA_INDEX   = 0
FRAME_W        = 1280
FRAME_H        = 720
CANVAS_SIZE    = 400
BOX_DISPLAY    = 300
BRUSH_THICK    = 12
GRACE_FRAMES   = 20
EMA_ALPHA      = 0.35
MIN_DRAW_DIST  = 8
SAMPLES_PER    = 50
DATA_DIR       = "personal_data"
ONNX_PATH      = "emnist_cnn.onnx"
PT_PATH        = "emnist_cnn.pt"
FINETUNED_PT   = "emnist_finetuned.pt"
FINETUNED_ONNX = "emnist_finetuned.onnx"

HARD_LETTERS = ["A","B","C","D","E","G","H","I","L","S","U","V","W","Z","a","b","d","e","g","h","i","l","w"]

# 41-class system matching train_emnist.py
DISTINCT_LOWER = list("abdeghijklnqrty")
NUM_CLASSES    = 26 + len(DISTINCT_LOWER)   # = 41
CLASS_LABELS   = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + DISTINCT_LOWER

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
#  HELPERS
# ──────────────────────────────────────────────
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

def open_camera():
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
        c = cv2.VideoCapture(CAMERA_INDEX, backend)
        if c.isOpened():
            for _ in range(8):
                ret, f = c.read()
                if ret and f is not None:
                    c.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
                    c.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                    return c
                time.sleep(0.05)
            c.release()
    return None


# ──────────────────────────────────────────────
#  CANVAS → 28×28 TENSOR
#  Includes stroke thinning to match EMNIST style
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


def canvas_to_tensor(canvas_bgr):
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
    crop = binary[y:y+h, x:x+w]

    # Thin strokes to match EMNIST style
    crop = thin_strokes(crop)

    margin = int(max(w, h) * 0.15)
    size   = max(w, h) + margin * 2
    padded = np.zeros((size, size), dtype=np.uint8)
    yp, xp = (size-h)//2, (size-w)//2
    padded[yp:yp+h, xp:xp+w] = crop

    resized = cv2.resize(padded, (28, 28), interpolation=cv2.INTER_AREA)
    if resized.max() < 10:
        return None

    norm = (resized.astype(np.float32) / 255.0 - EMNIST_MEAN) / EMNIST_STD
    return norm  # (28, 28) float32


# ──────────────────────────────────────────────
#  DATA COLLECTION
# ──────────────────────────────────────────────
def collect_samples():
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
    cap = open_camera()
    if cap is None:
        print("[ERROR] No camera.")
        return

    bx1 = FRAME_W//2 - BOX_DISPLAY//2
    by1 = FRAME_H//2 - BOX_DISPLAY//2
    bx2 = bx1 + BOX_DISPLAY
    by2 = by1 + BOX_DISPLAY

    print("\n== Personal Data Collection ==")
    print(f"Letters: {HARD_LETTERS}")
    print(f"Samples per letter: {SAMPLES_PER}")
    print("SPACE=save  BACKSPACE=clear  Q=quit\n")

    for letter in HARD_LETTERS:
        letter_dir = os.path.join(DATA_DIR, letter)
        os.makedirs(letter_dir, exist_ok=True)
        existing  = len([f for f in os.listdir(letter_dir) if f.endswith(".npy")])
        collected = existing

        if collected >= SAMPLES_PER:
            print(f"  {letter}: already complete ({existing} samples), skipping")
            continue

        print(f"\n[Letter: {letter}]  Need {SAMPLES_PER - existing} more samples")

        canvas        = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
        smoother      = EMASmoother()
        prev_pt       = None
        grace_counter = 0
        last_tip      = None

        while collected < SAMPLES_PER:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            fh, fw = frame.shape[:2]

            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_img, int(time.time() * 1000))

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
                cx = int((smooth_tip[0] - bx1) / BOX_DISPLAY * CANVAS_SIZE)
                cy = int((smooth_tip[1] - by1) / BOX_DISPLAY * CANVAS_SIZE)
                canvas_pt = (
                    max(0, min(CANVAS_SIZE-1, cx)),
                    max(0, min(CANVAS_SIZE-1, cy)),
                )
                if prev_pt is not None:
                    dist = np.hypot(canvas_pt[0]-prev_pt[0], canvas_pt[1]-prev_pt[1])
                    if dist >= MIN_DRAW_DIST * (CANVAS_SIZE / fw):
                        cv2.line(canvas, prev_pt, canvas_pt,
                                 (255,255,255), BRUSH_THICK, lineType=cv2.LINE_AA)
                        prev_pt = canvas_pt
                else:
                    prev_pt = canvas_pt

                col = (0,255,100) if finger_detected else (0,180,220)
                cv2.circle(frame, smooth_tip, 10, col, -1)
                cv2.circle(frame, smooth_tip, 12, (255,255,255), 2)

            cv2.rectangle(frame, (bx1,by1), (bx2,by2), (0,0,0), -1)
            thumb = cv2.resize(canvas, (BOX_DISPLAY, BOX_DISPLAY))
            frame[by1:by2, bx1:bx2] = thumb
            cv2.rectangle(frame, (bx1-3,by1-3), (bx2+3,by2+3), (0,140,255), 3)

            prog_w = int((collected / SAMPLES_PER) * BOX_DISPLAY)
            cv2.rectangle(frame, (bx1, by2+10), (bx2, by2+25), (50,50,50), -1)
            cv2.rectangle(frame, (bx1, by2+10), (bx1+prog_w, by2+25), (0,200,100), -1)

            cv2.putText(frame, f"Write:  {letter}",
                        (bx1, by1-50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0,220,255), 3)
            cv2.putText(frame, f"Sample {collected}/{SAMPLES_PER}",
                        (bx1, by1-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)
            cv2.putText(frame, "SPACE=save  BACKSPACE=clear  Q=quit",
                        (bx1, by2+50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160,160,160), 1)

            if drawing and finger_detected:
                st, sc = "DRAWING", (0,200,80)
            elif drawing:
                st, sc = "HOLDING", (0,160,220)
            else:
                st, sc = "PAUSED",  (60,60,60)
            cv2.rectangle(frame, (16,16), (190,46), sc, -1)
            cv2.putText(frame, f"  {st}", (18,38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

            cv2.imshow("Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                print("\n[~] Stopped early.")
                cap.release(); detector.close(); cv2.destroyAllWindows()
                return

            elif key == ord(" "):
                tensor = canvas_to_tensor(canvas)
                if tensor is not None:
                    path = os.path.join(letter_dir, f"sample_{collected:03d}.npy")
                    np.save(path, tensor)
                    collected += 1
                    print(f"  Saved {letter} {collected}/{SAMPLES_PER}")
                    canvas  = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
                    prev_pt = None
                    smoother.reset()
                else:
                    print("  Canvas too empty — draw more clearly")

            elif key == 8:
                canvas  = np.zeros((CANVAS_SIZE, CANVAS_SIZE, 3), dtype=np.uint8)
                prev_pt = None
                smoother.reset()
                print("  Cleared.")

        print(f"  [OK] {letter} complete")

    cap.release(); detector.close(); cv2.destroyAllWindows()
    print(f"\n[OK] All samples saved to {DATA_DIR}/")
    print("Now run:  python personal_finetune.py --train")


# ──────────────────────────────────────────────
#  MODEL
# ──────────────────────────────────────────────
class SeparableConv2d(nn.Module):
    def __init__(self, i, o, k=3, p=1):
        super().__init__()
        self.dw = nn.Conv2d(i, i, k, padding=p, groups=i, bias=False)
        self.pw = nn.Conv2d(i, o, 1, bias=False)
        self.bn = nn.BatchNorm2d(o)
    def forward(self, x):
        return F.relu(self.bn(self.pw(self.dw(x))))

class MicroCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1,bias=False), nn.BatchNorm2d(32), nn.ReLU(),
            SeparableConv2d(32,32), nn.MaxPool2d(2), nn.Dropout2d(0.1))
        self.block2 = nn.Sequential(
            SeparableConv2d(32,64), SeparableConv2d(64,64),
            nn.MaxPool2d(2), nn.Dropout2d(0.15))
        self.block3 = nn.Sequential(
            SeparableConv2d(64,128), SeparableConv2d(128,128),
            nn.MaxPool2d(2), nn.Dropout2d(0.2))
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128,64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, num_classes))
    def forward(self, x):
        return self.classifier(self.gap(self.block3(self.block2(self.block1(x)))))


# ──────────────────────────────────────────────
#  PERSONAL DATASET
# ──────────────────────────────────────────────
class PersonalDataset(Dataset):
    def __init__(self, data_dir=DATA_DIR, augment=True):
        self.samples = []
        self.labels  = []
        self.augment = augment
        self.aug = transforms.Compose([
            transforms.RandomRotation(20),
            transforms.RandomAffine(0, translate=(0.15,0.15),
                                    scale=(0.8,1.1), shear=10),
        ])
        for letter in HARD_LETTERS:
            d = os.path.join(data_dir, letter)
            if not os.path.isdir(d):
                continue
            if letter in CLASS_LABELS:
                label = CLASS_LABELS.index(letter)
            elif letter.upper() in CLASS_LABELS:
                label = CLASS_LABELS.index(letter.upper())
            else:
                continue
            for fname in os.listdir(d):
                if fname.endswith(".npy"):
                    arr = np.load(os.path.join(d, fname))
                    self.samples.append(arr)
                    self.labels.append(label)
        print(f"  Personal dataset: {len(self.samples)} samples "
              f"across {len(set(self.labels))} letters")

    def __len__(self):
        return len(self.samples) * (8 if self.augment else 1)

    def __getitem__(self, idx):
        from PIL import Image
        real_idx = idx % len(self.samples)
        arr      = self.samples[real_idx].copy()
        label    = self.labels[real_idx]
        img = Image.fromarray(
            np.clip((arr * 0.3317 + 0.1736) * 255, 0, 255).astype(np.uint8)
        ).convert("L")
        if self.augment:
            img = self.aug(img)
        tensor = torch.tensor(
            np.array(img, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        return tensor, label


# ──────────────────────────────────────────────
#  FINE-TUNING — FIXED
#  - Unfreeze block3 + classifier (not just classifier)
#  - 30 epochs instead of 10
#  - Lower LR 5e-4 to avoid forgetting EMNIST knowledge
# ──────────────────────────────────────────────
def fine_tune():
    print("\n== Fine-Tuning on Personal Data ==\n")

    if not os.path.exists(PT_PATH):
        print(f"[ERROR] {PT_PATH} not found. Run train_emnist.py first.")
        return

    total = sum(
        len([f for f in os.listdir(os.path.join(DATA_DIR, L)) if f.endswith(".npy")])
        for L in HARD_LETTERS
        if os.path.isdir(os.path.join(DATA_DIR, L))
    )
    if total == 0:
        print(f"[ERROR] No data in {DATA_DIR}/. Run --collect first.")
        return
    print(f"Found {total} personal samples.")

    model = MicroCNN()
    model.load_state_dict(torch.load(PT_PATH, map_location="cpu"))

    # Unfreeze ALL layers — needed when plateau is due to architecture
    # Use very low LR to avoid forgetting EMNIST knowledge
    for name, param in model.named_parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trainable:,} parameters (ALL layers)")
    print(f"Using very low LR to preserve EMNIST knowledge\n")

    dataset = PersonalDataset(augment=True)
    loader  = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)

    # Lower LR — avoid overwriting EMNIST knowledge
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    EPOCHS    = 30
    best_acc  = 0.0
    best_state = None

    model.train()
    for epoch in range(1, EPOCHS+1):
        loss_sum = correct = total = 0
        for imgs, labels in loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            correct  += (logits.argmax(1) == labels).sum().item()
            total    += imgs.size(0)
        scheduler.step()
        acc = correct / total * 100
        tag = ""
        if acc > best_acc:
            best_acc   = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            tag = "  ← best"
        print(f"  Epoch {epoch:02d}/{EPOCHS}  "
              f"loss {loss_sum/total:.4f}  acc {acc:.1f}%{tag}")

    # Save best model
    if best_state:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), FINETUNED_PT)
    print(f"\n[OK] Best acc: {best_acc:.1f}%  Saved → {FINETUNED_PT}")

    # Export ONNX
    model.eval()
    dummy = torch.zeros(1, 1, 28, 28)
    torch.onnx.export(
        model, dummy, FINETUNED_ONNX,
        input_names=["input"], output_names=["output"],
        opset_version=17, do_constant_folding=True,
    )
    print(f"[OK] Exported → {FINETUNED_ONNX}")
    print(f"\nNow update guided_air_writer.py:")
    print(f'  Change: if os.path.exists("emnist_cnn.onnx")')
    print(f'  To:     if os.path.exists("emnist_finetuned.onnx")')
    print(f'  And:    ort.InferenceSession("emnist_finetuned.onnx", ...)')


# ──────────────────────────────────────────────
#  ENTRY POINT
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()

    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--train",   action="store_true")
    parser.add_argument("--all",     action="store_true")
    args = parser.parse_args()

    if args.all:
        collect_samples(); fine_tune()
    elif args.collect:
        collect_samples()
    elif args.train:
        fine_tune()
    else:
        print("Usage:")
        print("  python personal_finetune.py --collect   collect samples")
        print("  python personal_finetune.py --train     fine-tune model")
        print("  python personal_finetune.py --all       collect + fine-tune")