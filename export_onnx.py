"""
Export existing trained checkpoint to ONNX — no retraining needed.
Run: python export_onnx.py
"""

import torch
import os

SAVE_PATH = "emnist_cnn.pt"
ONNX_PATH = "emnist_cnn.onnx"
IMG_SIZE  = 28


# ── Copy MicroCNN definition (must match train_emnist.py exactly) ──
import torch.nn as nn
import torch.nn.functional as F

class SeparableConv2d(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel, padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        return F.relu(self.bn(self.pw(self.dw(x))))

class MicroCNN(nn.Module):
    def __init__(self, num_classes=26):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            SeparableConv2d(32, 32),
            nn.MaxPool2d(2), nn.Dropout2d(0.1),
        )
        self.block2 = nn.Sequential(
            SeparableConv2d(32, 64), SeparableConv2d(64, 64),
            nn.MaxPool2d(2), nn.Dropout2d(0.15),
        )
        self.block3 = nn.Sequential(
            SeparableConv2d(64, 128), SeparableConv2d(128, 128),
            nn.MaxPool2d(2), nn.Dropout2d(0.2),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.gap(self.block3(self.block2(self.block1(x)))))


if not os.path.exists(SAVE_PATH):
    print(f"[ERROR] {SAVE_PATH} not found.")
    print("Run:  python train_emnist.py --export")
else:
    model = MicroCNN(26)
    model.load_state_dict(torch.load(SAVE_PATH, map_location="cpu"))
    model.eval()

    dummy = torch.zeros(1, 1, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model, dummy, ONNX_PATH,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}},
        opset_version=17, do_constant_folding=True,
    )
    mb = os.path.getsize(ONNX_PATH) / 1e6
    print(f"[OK] Exported → {ONNX_PATH}  ({mb:.2f} MB)")
    print("Now run:  python air_writer_inference.py --image <your_canvas.png>")