"""
Train My Style Model
=====================
Trains MicroCNN ONLY on your personal air-drawn samples.
No EMNIST — pure your style.

Run AFTER collect_all_letters.py

Usage:
    python train_my_style.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")

torch.set_num_threads(2)

# ── CONFIG ────────────────────────────────────
DATA_DIR   = "my_style_data"
SAVE_PATH  = "my_style_cnn.pt"
ONNX_PATH  = "my_style_cnn.onnx"
BATCH_SIZE = 32
EPOCHS     = 50        # more epochs since less data
LR         = 1e-3
DEVICE     = "cpu"
EMNIST_MEAN = 0.1736
EMNIST_STD  = 0.3317

ALL_LETTERS  = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
NUM_CLASSES  = 26


# ── DATASET ───────────────────────────────────
class MyStyleDataset(Dataset):
    def __init__(self, data_dir, augment=True):
        self.samples  = []
        self.labels   = []
        self.augment  = augment
        self.aug = transforms.Compose([
            transforms.RandomRotation(25),
            transforms.RandomAffine(0,
                translate=(0.15,0.15),
                scale=(0.75,1.15),
                shear=15),
            transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        ])
        missing = []
        for i, letter in enumerate(ALL_LETTERS):
            d = os.path.join(data_dir, letter)
            if not os.path.isdir(d):
                missing.append(letter)
                continue
            files = [f for f in os.listdir(d) if f.endswith('.npy')]
            if len(files) == 0:
                missing.append(letter)
                continue
            for fname in files:
                arr = np.load(os.path.join(d, fname))
                self.samples.append(arr)
                self.labels.append(i)

        if missing:
            print(f"  WARNING: Missing data for: {missing}")
            print(f"  Run collect_all_letters.py to collect these letters")

        print(f"  My style dataset: {len(self.samples)} samples "
              f"across {len(set(self.labels))}/26 letters")

    def __len__(self):
        # Augment 20x to get enough training data
        return len(self.samples) * 20

    def __getitem__(self, idx):
        from PIL import Image
        real_idx = idx % len(self.samples)
        arr      = self.samples[real_idx].copy()
        label    = self.labels[real_idx]

        # Convert to uint8 for augmentation
        img_uint8 = np.clip(
            (arr * EMNIST_STD + EMNIST_MEAN) * 255, 0, 255
        ).astype(np.uint8)

        img = Image.fromarray(img_uint8).convert("L")
        if self.augment:
            img = self.aug(img)

        # Renormalize
        arr_aug = np.array(img, dtype=np.float32) / 255.0
        tensor  = torch.tensor(
            (arr_aug - EMNIST_MEAN) / EMNIST_STD
        ).unsqueeze(0)
        return tensor, label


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
def train():
    print(f"\nTraining on YOUR style data only")
    print(f"Classes: {NUM_CLASSES} (A-Z uppercase)\n")

    dataset = MyStyleDataset(DATA_DIR, augment=True)
    if len(dataset) == 0:
        print("[ERROR] No data found. Run collect_all_letters.py first.")
        return

    val_size   = max(1, int(0.15 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0)

    model     = MicroCNN(NUM_CLASSES)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR*5, epochs=EPOCHS,
        steps_per_epoch=len(train_loader))

    best_acc   = 0.0
    best_state = None

    for epoch in range(1, EPOCHS+1):
        # Train
        model.train()
        loss_sum = correct = total = 0
        for imgs, labels in train_loader:
            optimizer.zero_grad()
            logits = model(imgs)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += loss.item() * imgs.size(0)
            correct  += (logits.argmax(1) == labels).sum().item()
            total    += imgs.size(0)
        scheduler.step()
        tr_acc = correct / total * 100

        # Val
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                correct += (model(imgs).argmax(1) == labels).sum().item()
                total   += imgs.size(0)
        vl_acc = correct / total * 100

        tag = ""
        if vl_acc > best_acc:
            best_acc   = vl_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            tag = "  ← best"

        print(f"Epoch {epoch:02d}/{EPOCHS}  "
              f"train {tr_acc:.1f}%  val {vl_acc:.1f}%{tag}")

    # Save best
    if best_state:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), SAVE_PATH)
    print(f"\n[OK] Best val accuracy: {best_acc:.1f}%")
    print(f"[OK] Saved → {SAVE_PATH}")

    # Export ONNX
    model.eval()
    dummy = torch.zeros(1,1,28,28)
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        input_names=["input"], output_names=["output"],
        opset_version=17, do_constant_folding=True,
    )
    print(f"[OK] Exported → {ONNX_PATH}")
    print(f"\nIn guided_air_writer.py change to:")
    print(f'  if os.path.exists("{ONNX_PATH}")')
    print(f'  ort.InferenceSession("{ONNX_PATH}", ...)')
    print(f"\nAlso change ALPHABET back to 26 classes:")
    print(f'  ALPHABET = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")')


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    train()