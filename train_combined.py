import cv2
"""
Combined Training — EMNIST + Personal Data
===========================================
Trains MicroCNN on EMNIST ByClass + your personal air-drawn samples
together from scratch. This fixes the domain gap that fine-tuning
cannot overcome.

Run:
    python train_combined.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split, ConcatDataset
from torchvision import datasets, transforms
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(2)
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

# ── CONFIG ────────────────────────────────────
DATA_DIR     = "./emnist_data"
PERSONAL_DIR = "./personal_data"
SAVE_PATH    = "emnist_cnn.pt"
ONNX_PATH    = "emnist_cnn.onnx"
BATCH_SIZE   = 64
EPOCHS       = 20
LR           = 1e-3
DEVICE       = "cpu"
EMNIST_MEAN  = 0.1736
EMNIST_STD   = 0.3317

# 41-class system
DISTINCT_LOWER = list("abdeghijklnqrty")
NUM_CLASSES    = 26 + len(DISTINCT_LOWER)  # 41
CLASS_LABELS   = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + DISTINCT_LOWER

# Personal data letters
HARD_LETTERS = ["A","B","C","D","E","G","H","I","L","S","U","V","W","Z",
                "a","b","d","e","g","h","i","l","w"]

# EMNIST label mapping (same as train_emnist.py)
def emnist_to_class(label):
    if 10 <= label <= 35:
        char = chr(ord('A') + label - 10)
        return CLASS_LABELS.index(char)
    elif 36 <= label <= 61:
        char = chr(ord('a') + label - 36)
        if char in CLASS_LABELS:
            return CLASS_LABELS.index(char)
        return CLASS_LABELS.index(char.upper())
    return -1


# ── EMNIST DATASET ────────────────────────────
class MappedEMNIST(Dataset):
    def __init__(self, base_dataset):
        self.data = []
        for img, label in base_dataset:
            new_label = emnist_to_class(int(label))
            if new_label >= 0:
                self.data.append((img, new_label))
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]


# ── STROKE THINNING ──────────────────────────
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


# ── PERSONAL DATASET ─────────────────────────
class PersonalDataset(Dataset):
    """
    Loads personal .npy samples.
    Upsamples personal data 20x to balance with large EMNIST dataset.
    """
    def __init__(self, data_dir, augment=True, upsample=20):
        self.samples  = []
        self.labels   = []
        self.augment  = augment
        self.upsample = upsample
        self.aug = transforms.Compose([
            transforms.RandomRotation(25),
            transforms.RandomAffine(0, translate=(0.15,0.15),
                                    scale=(0.75,1.15), shear=12),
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
        print(f"  Personal samples: {len(self.samples)} "
              f"across {len(set(self.labels))} letters "
              f"(upsampled {upsample}x = {len(self.samples)*upsample} effective)")

    def __len__(self):
        return len(self.samples) * self.upsample

    def __getitem__(self, idx):
        from PIL import Image
        real_idx = idx % len(self.samples)
        arr      = self.samples[real_idx].copy()
        label    = self.labels[real_idx]

        # Convert back to uint8 for thinning
        img_uint8 = np.clip((arr * 0.3317 + 0.1736) * 255, 0, 255).astype(np.uint8)

        # Apply stroke thinning to match EMNIST thin stroke style
        thinned = thin_strokes(img_uint8)

        img = Image.fromarray(thinned).convert("L")
        if self.augment:
            img = self.aug(img)
        tensor = torch.tensor(
            np.array(img, dtype=np.float32) / 255.0
        ).unsqueeze(0)
        return tensor, label


# ── TRANSFORMS ───────────────────────────────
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

    emnist_train = MappedEMNIST(train_base)
    emnist_test  = MappedEMNIST(test_base)

    # Load personal data
    personal = PersonalDataset(PERSONAL_DIR, augment=True, upsample=20)

    # Combine EMNIST + personal
    if len(personal) > 0:
        combined = ConcatDataset([emnist_train, personal])
        print(f"  Combined: {len(emnist_train)} EMNIST + {len(personal)} personal = {len(combined)} total")
    else:
        combined = emnist_train
        print("  No personal data found — training on EMNIST only")

    val_size   = int(0.1 * len(combined))
    train_size = len(combined) - val_size
    train_ds, val_ds = random_split(combined, [train_size, val_size],
                                     generator=torch.Generator().manual_seed(42))

    print(f"  Train: {train_size}  Val: {val_size}  Test: {len(emnist_test)}")
    return train_ds, val_ds, emnist_test


# ── MODEL ─────────────────────────────────────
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


# ── TRAINING ──────────────────────────────────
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


# ── EXPORT ────────────────────────────────────
def export_onnx(model, path):
    model.eval().cpu()
    dummy = torch.zeros(1,1,28,28)
    torch.onnx.export(model, dummy, path,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input":{0:"batch"}},
                      opset_version=17, do_constant_folding=True)
    print(f"[OK] ONNX → {path}  ({os.path.getsize(path)/1e6:.2f} MB)")


# ── MAIN ──────────────────────────────────────
def main():
    print(f"\nCombined Training: EMNIST + Personal Data")
    print(f"Classes: {NUM_CLASSES}  |  Threads: 2\n")

    train_ds, val_ds, test_ds = load_datasets()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    model     = MicroCNN(NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR*5, epochs=EPOCHS,
        steps_per_epoch=len(train_loader))

    best_acc = 0.0
    for epoch in range(1, EPOCHS+1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        vl_loss, vl_acc = evaluate(model, val_loader, criterion)
        scheduler.step()
        tag = ""
        if vl_acc > best_acc:
            best_acc = vl_acc
            torch.save(model.state_dict(), SAVE_PATH)
            tag = "  ← best"
        print(f"Epoch {epoch:02d}/{EPOCHS}  "
              f"train {tr_loss:.4f}/{tr_acc*100:.1f}%  "
              f"val {vl_loss:.4f}/{vl_acc*100:.1f}%{tag}")

    model.load_state_dict(torch.load(SAVE_PATH, map_location="cpu"))
    _, test_acc = evaluate(model, test_loader, criterion)
    print(f"\nTest accuracy: {test_acc*100:.2f}%")

    export_onnx(model, ONNX_PATH)
    print(f"\n[DONE] Use {ONNX_PATH} in guided_air_writer.py")


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()