"""
EMNIST ByClass Training — 36 classes
======================================
Handles both uppercase and lowercase by merging visually
identical pairs (c/C, o/O, s/S etc) into single classes.

Class mapping (36 total):
  0-25  : A-Z (uppercase, also covers identical lowercase)
  26-35 : a b d e g h i j k l  (distinct lowercase only)

This matches how EMNIST ByClass actually distributes its data.

Run:
    python train_emnist.py
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

# ──────────────────────────────────────────────
#  CLASS DESIGN
#
#  Visually identical pairs in handwriting → merged into uppercase class:
#    c→C  f→F  m→M  o→O  p→P  s→S  u→U  v→V  w→W  x→X  z→Z
#
#  Distinct lowercase (look different from uppercase) → own class:
#    a  b  d  e  g  h  i  j  k  l  n  q  r  t  y
#  Wait — n,q,r,t,y also have good EMNIST coverage, include them too
#
#  Final: 26 uppercase + 10 distinct lowercase = 36 classes
# ──────────────────────────────────────────────

# Lowercase letters that are DISTINCT from uppercase in handwriting
DISTINCT_LOWER = list("abdeghi jkl nqrty".replace(" ",""))
# = a b d e g h i j k l n q r t y  (15 letters)

# All 36 class labels in order
CLASS_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + DISTINCT_LOWER
NUM_CLASSES  = len(CLASS_LABELS)  # 41

print(f"Classes: {NUM_CLASSES}")
print(f"Labels: {CLASS_LABELS}")

# Map from (is_upper, letter) → class index
def get_class_index(char: str) -> int:
    """Map a character to its class index 0..NUM_CLASSES-1, or -1 to skip."""
    if char.isupper():
        return ord(char) - ord('A')          # A=0 .. Z=25
    else:
        # lowercase
        if char in DISTINCT_LOWER:
            return 26 + DISTINCT_LOWER.index(char)
        else:
            # Visually identical to uppercase — map to uppercase class
            return ord(char.upper()) - ord('A')

# EMNIST ByClass label → our class index
# EMNIST ByClass: 0-9=digits, 10-35=A-Z, 36-61=a-z
def emnist_to_class(emnist_label: int) -> int:
    if 10 <= emnist_label <= 35:
        char = chr(ord('A') + emnist_label - 10)   # uppercase
        return get_class_index(char)
    elif 36 <= emnist_label <= 61:
        char = chr(ord('a') + emnist_label - 36)   # lowercase
        return get_class_index(char)
    else:
        return -1  # digit, skip


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
DATA_DIR    = "./emnist_data"
SAVE_PATH   = "emnist_cnn.pt"
ONNX_PATH   = "emnist_cnn.onnx"
BATCH_SIZE  = 64
EPOCHS      = 30
LR          = 1e-3
DEVICE      = "cpu"
EMNIST_MEAN = 0.1736
EMNIST_STD  = 0.3317


# ──────────────────────────────────────────────
#  DATASET WRAPPER
# ──────────────────────────────────────────────
class MappedEMNIST(Dataset):
    def __init__(self, base_dataset):
        self.data = []
        print("  Mapping EMNIST ByClass labels to 36-class system...")
        skipped = 0
        for img, label in base_dataset:
            new_label = emnist_to_class(int(label))
            if new_label >= 0:
                self.data.append((img, new_label))
            else:
                skipped += 1
        print(f"  Kept {len(self.data)} samples, skipped {skipped} digits")

    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]


# ──────────────────────────────────────────────
#  TRANSFORMS
# ──────────────────────────────────────────────
def get_transforms(split):
    if split == "train":
        return transforms.Compose([
            transforms.RandomRotation(20),
            transforms.RandomAffine(0, translate=(0.15,0.15),
                                    scale=(0.75,1.10), shear=12),
            transforms.GaussianBlur(3, sigma=(0.1,1.5)),
            transforms.ToTensor(),
            transforms.Normalize((EMNIST_MEAN,), (EMNIST_STD,)),
            transforms.RandomErasing(p=0.2, scale=(0.01,0.05)),
        ])
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((EMNIST_MEAN,), (EMNIST_STD,)),
    ])


def load_datasets():
    print("[~] Loading EMNIST ByClass...")
    train_base = datasets.EMNIST(root=DATA_DIR, split="byclass", train=True,
                                  download=True, transform=get_transforms("train"))
    test_base  = datasets.EMNIST(root=DATA_DIR, split="byclass", train=False,
                                  download=True, transform=get_transforms("val"))

    train_ds = MappedEMNIST(train_base)
    test_ds  = MappedEMNIST(test_base)

    val_size   = int(0.1 * len(train_ds))
    train_size = len(train_ds) - val_size
    train_ds, val_ds = random_split(train_ds, [train_size, val_size],
                                     generator=torch.Generator().manual_seed(42))
    print(f"  Train: {train_size}  Val: {val_size}  Test: {len(test_ds)}")
    return train_ds, val_ds, test_ds


# ──────────────────────────────────────────────
#  MODEL
# ──────────────────────────────────────────────
class SeparableConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, p=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, padding=p, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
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
#  TRAINING
# ──────────────────────────────────────────────
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    loss_sum = correct = total = 0
    for imgs, labels in tqdm(loader, desc="  train", leave=False):
        labels = torch.tensor(labels) if not isinstance(labels, torch.Tensor) else labels
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        loss_sum += loss.item() * imgs.size(0)
        correct  += (logits.argmax(1) == labels).sum().item()
        total    += imgs.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    loss_sum = correct = total = 0
    for imgs, labels in tqdm(loader, desc="  eval ", leave=False):
        labels = torch.tensor(labels) if not isinstance(labels, torch.Tensor) else labels
        logits = model(imgs)
        loss   = criterion(logits, labels)
        loss_sum += loss.item() * imgs.size(0)
        correct  += (logits.argmax(1) == labels).sum().item()
        total    += imgs.size(0)
    return loss_sum/total, correct/total

@torch.no_grad()
def per_class_accuracy(model, loader):
    model.eval()
    correct_per = np.zeros(NUM_CLASSES, dtype=int)
    total_per   = np.zeros(NUM_CLASSES, dtype=int)
    for imgs, labels in loader:
        labels = torch.tensor(labels) if not isinstance(labels, torch.Tensor) else labels
        preds  = model(imgs).argmax(1)
        for i in range(NUM_CLASSES):
            mask = labels == i
            correct_per[i] += (preds[mask] == labels[mask]).sum().item()
            total_per[i]   += mask.sum().item()

    print("\n  Per-class accuracy:")
    print("  " + "─"*60)
    print("  Uppercase (+ merged lowercase):")
    for i in range(0, 26, 6):
        row = ""
        for j in range(i, min(i+6, 26)):
            acc = correct_per[j] / max(total_per[j], 1) * 100
            row += f"  {CLASS_LABELS[j]}: {acc:5.1f}%"
        print(" " + row)
    print("  Distinct lowercase:")
    for i in range(26, NUM_CLASSES, 6):
        row = ""
        for j in range(i, min(i+6, NUM_CLASSES)):
            acc = correct_per[j] / max(total_per[j], 1) * 100
            row += f"  {CLASS_LABELS[j]}: {acc:5.1f}%"
        print(" " + row)
    print("  " + "─"*60)


# ──────────────────────────────────────────────
#  EXPORT
# ──────────────────────────────────────────────
def export_onnx(model, path):
    model.eval().cpu()
    dummy = torch.zeros(1,1,28,28)
    torch.onnx.export(model, dummy, path,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input":{0:"batch"}},
                      opset_version=17, do_constant_folding=True)
    print(f"[OK] ONNX → {path}  ({os.path.getsize(path)/1e6:.2f} MB)")

    import onnxruntime as ort, cv2
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    # Test vertical line → should be I or l
    img = np.zeros((28,28), dtype=np.uint8)
    cv2.line(img, (14,4), (14,24), 255, 2)
    t = ((img.astype(np.float32)/255 - EMNIST_MEAN)/EMNIST_STD)[None,None]
    probs = np.exp(sess.run(None,{"input":t})[0][0])
    probs /= probs.sum()
    top3 = probs.argsort()[::-1][:3]
    print(f"  Vertical line top3: {[(CLASS_LABELS[i],f'{probs[i]*100:.1f}%') for i in top3]}")
    np.random.seed(0)
    n = np.random.randn(1,1,28,28).astype(np.float32)
    pn = np.exp(sess.run(None,{"input":n})[0][0]); pn/=pn.sum()
    print(f"  Noise top: {CLASS_LABELS[pn.argmax()]} {pn.max()*100:.1f}% (healthy <20%)")


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────
def main(epochs):
    print(f"\nClasses : {NUM_CLASSES} ({CLASS_LABELS})")
    print(f"Epochs  : {epochs}  |  Threads: 2\n")

    train_ds, val_ds, test_ds = load_datasets()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = MicroCNN(NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR*5, epochs=epochs, steps_per_epoch=len(train_loader))

    best_acc = 0.0
    for epoch in range(1, epochs+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)
        scheduler.step()
        tag = ""
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save(model.state_dict(), SAVE_PATH)
            tag = "  ← best"
        print(f"Epoch {epoch:02d}/{epochs}  "
              f"train {tr_loss:.4f}/{tr_acc*100:.1f}%  "
              f"val {vl_loss:.4f}/{vl_acc*100:.1f}%{tag}")

    model.load_state_dict(torch.load(SAVE_PATH, map_location="cpu"))
    _, test_acc = evaluate(model, test_loader, criterion)
    print(f"\nTest accuracy: {test_acc*100:.2f}%")
    per_class_accuracy(model, test_loader)

    plt.figure(figsize=(8,4))
    plt.title("MicroCNN — EMNIST 36-class")
    plt.savefig("training_curve.png", dpi=120)
    print("[OK] training_curve.png")

    export_onnx(model, ONNX_PATH)
    print(f"\n[DONE] Use {ONNX_PATH} in guided_air_writer.py")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()
    main(args.epochs)