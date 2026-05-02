"""
Air Writing Inference — Vertical Projection Segmentation
=========================================================
Handles connected/touching letters in air writing by using
vertical projection profiles instead of connected components.

Pipeline:
  Canvas → Binary → Crop writing area → Vertical projection
  → Find valleys (gaps between letters) → Split into letter crops
  → Resize each to 28×28 → ONNX inference → text string

Usage:
    python air_writer_inference.py --image air_drawings/your_drawing.png
    python air_writer_inference.py --image air_drawings/your_drawing.png --debug
"""

import cv2
import numpy as np
import onnxruntime as ort
import os
import argparse


# ──────────────────────────────────────────────
#  CONFIG
# ──────────────────────────────────────────────
ONNX_PATH       = "emnist_cnn.onnx"
IMG_SIZE        = 28
ALPHABET        = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
CONF_THRESH     = 0.35
EMNIST_MEAN     = 0.1736
EMNIST_STD      = 0.3317
MIN_LETTER_W    = 15     # minimum pixel width to be a letter
MIN_LETTER_H    = 15     # minimum pixel height to be a letter
PADDING         = 6      # padding around each letter crop
WORD_GAP_RATIO  = 2.0    # gap > 2x avg width = space between words


# ──────────────────────────────────────────────
#  ONNX SESSION
# ──────────────────────────────────────────────
def build_session(path: str = ONNX_PATH) -> ort.InferenceSession:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\n"
            "Run:  python export_onnx.py"
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads     = 2
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, sess_options=opts,
                                providers=["CPUExecutionProvider"])


# ──────────────────────────────────────────────
#  PREPROCESSING
# ──────────────────────────────────────────────
def preprocess_canvas(canvas_bgr: np.ndarray) -> np.ndarray:
    """Convert canvas to clean binary (white strokes on black)."""
    gray = cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    # Close small gaps in strokes
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    return binary


def crop_writing_area(binary: np.ndarray):
    """
    Find the bounding box of all writing and crop to it.
    Returns (cropped_binary, x_offset, y_offset)
    """
    coords = cv2.findNonZero(binary)
    if coords is None:
        return binary, 0, 0
    x, y, w, h = cv2.boundingRect(coords)
    pad = 10
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(binary.shape[1], x + w + pad)
    y2 = min(binary.shape[0], y + h + pad)
    return binary[y1:y2, x1:x2], x1, y1


def preprocess_letter_crop(crop_binary: np.ndarray) -> np.ndarray:
    """
    Prepare a single letter binary crop for EMNIST model.
    Returns float32 tensor (1, 1, 28, 28).
    """
    h, w = crop_binary.shape

    # Pad to square with extra border
    size   = max(h, w) + PADDING * 2
    padded = np.zeros((size, size), dtype=np.uint8)
    y_off  = (size - h) // 2
    x_off  = (size - w) // 2
    padded[y_off:y_off+h, x_off:x_off+w] = crop_binary

    # Resize to EMNIST input
    resized = cv2.resize(padded, (IMG_SIZE, IMG_SIZE),
                         interpolation=cv2.INTER_AREA)

    # Normalise
    norm   = (resized.astype(np.float32) / 255.0 - EMNIST_MEAN) / EMNIST_STD
    return norm[np.newaxis, np.newaxis, :, :].astype(np.float32)


# ──────────────────────────────────────────────
#  VERTICAL PROJECTION SEGMENTATION
#
#  Counts white pixels in each column.
#  Valleys (low counts) = gaps between letters.
#  Works even when letters touch at a single point.
# ──────────────────────────────────────────────
def vertical_projection_segment(binary: np.ndarray) -> list:
    """
    Segment letters using vertical projection profile.

    Steps:
      1. Sum white pixels in each column → profile
      2. Smooth profile to remove noise
      3. Find valleys (zero or near-zero columns) = letter boundaries
      4. Extract bounding box for each segment

    Returns list of (x, y, w, h) tuples sorted left to right.
    """
    if binary.sum() == 0:
        return []

    h, w = binary.shape

    # Vertical projection: count white pixels per column
    proj = binary.sum(axis=0).astype(np.float32)

    # Smooth with small window to remove single-pixel noise
    kernel_size = max(3, w // 80)
    if kernel_size % 2 == 0:
        kernel_size += 1
    proj_smooth = cv2.GaussianBlur(
        proj.reshape(1, -1), (kernel_size, 1), 0
    ).flatten()

    # Threshold: column is "empty" if very few white pixels
    # Use 2% of max projection as threshold
    empty_thresh = proj_smooth.max() * 0.02

    # Find runs of non-empty columns = letter segments
    in_letter = False
    segments  = []
    start_x   = 0

    for col in range(w):
        is_filled = proj_smooth[col] > empty_thresh

        if is_filled and not in_letter:
            in_letter = True
            start_x   = col

        elif not is_filled and in_letter:
            in_letter = False
            end_x     = col
            seg_w     = end_x - start_x
            if seg_w >= MIN_LETTER_W:
                segments.append((start_x, end_x))

    # Handle segment that reaches the right edge
    if in_letter:
        seg_w = w - start_x
        if seg_w >= MIN_LETTER_W:
            segments.append((start_x, w))

    # Convert column ranges to full bounding boxes
    boxes = []
    for (x1, x2) in segments:
        col_slice = binary[:, x1:x2]
        rows      = np.where(col_slice.sum(axis=1) > 0)[0]
        if len(rows) == 0:
            continue
        y1 = int(rows.min())
        y2 = int(rows.max()) + 1
        seg_h = y2 - y1
        if seg_h >= MIN_LETTER_H:
            boxes.append((x1, y1, x2 - x1, seg_h))

    return boxes


def split_wide_segments(boxes: list, binary: np.ndarray) -> list:
    """
    If a segment is much wider than the average, it likely contains
    multiple connected letters. Split it using the projection valley
    within the segment.
    """
    if len(boxes) < 2:
        return boxes

    avg_w   = np.median([b[2] for b in boxes])
    result  = []

    for (x, y, w, h) in boxes:
        # If this box is more than 2x the median width, try to split it
        if w > avg_w * 2.0:
            sub_binary = binary[y:y+h, x:x+w]
            sub_proj   = sub_binary.sum(axis=0).astype(np.float32)

            # Find the minimum point in the projection (best split point)
            # Only consider the middle 80% to avoid edge effects
            margin     = max(1, w // 10)
            inner_proj = sub_proj[margin:-margin]

            if len(inner_proj) > 0:
                split_local = int(np.argmin(inner_proj)) + margin
                left_w  = split_local
                right_w = w - split_local

                if left_w >= MIN_LETTER_W and right_w >= MIN_LETTER_W:
                    # Split into two boxes
                    result.append((x,             y, left_w,  h))
                    result.append((x + split_local, y, right_w, h))
                    continue

        result.append((x, y, w, h))

    return sorted(result, key=lambda b: b[0])


def insert_spaces(boxes: list, chars: list) -> str:
    """Insert spaces where gaps between letters are large."""
    if not boxes or not chars:
        return ""

    avg_w     = np.median([b[2] for b in boxes])
    gap_thresh = avg_w * WORD_GAP_RATIO
    result    = []

    for i, (box, char) in enumerate(zip(boxes, chars)):
        result.append(char)
        if i < len(boxes) - 1:
            gap = boxes[i+1][0] - (box[0] + box[2])
            if gap > gap_thresh:
                result.append(" ")

    return "".join(result)


# ──────────────────────────────────────────────
#  INFERENCE
# ──────────────────────────────────────────────
def recognise_letter(session: ort.InferenceSession,
                     crop_binary: np.ndarray) -> tuple:
    """Run ONNX inference on one letter crop. Returns (char, confidence)."""
    inp_name = session.get_inputs()[0].name
    tensor   = preprocess_letter_crop(crop_binary)
    logits   = session.run(None, {inp_name: tensor})[0][0]

    exp_l  = np.exp(logits - logits.max())
    probs  = exp_l / exp_l.sum()
    idx    = int(probs.argmax())
    conf   = float(probs[idx])
    char   = ALPHABET[idx] if idx < len(ALPHABET) else "?"
    return char, conf


def recognise_canvas(canvas_bgr: np.ndarray,
                     session: ort.InferenceSession = None,
                     debug: bool = False) -> dict:
    """
    Full pipeline: canvas image → recognised text string.

    Returns:
        {
          "text":        "HELLO",
          "chars":       ["H","E","L","L","O"],
          "confidences": [0.92, 0.87, ...],
          "debug_image": annotated canvas or None
        }
    """
    if session is None:
        session = build_session()

    # 1. Preprocess
    binary = preprocess_canvas(canvas_bgr)

    # 2. Crop to writing area
    cropped, x_off, y_off = crop_writing_area(binary)

    # 3. Segment using vertical projection
    boxes = vertical_projection_segment(cropped)

    # 4. Try to split wide blobs
    boxes = split_wide_segments(boxes, cropped)

    if not boxes:
        return {"text": "", "chars": [], "confidences": [], "debug_image": None}

    # 5. Recognise each letter
    chars       = []
    confidences = []

    for (bx, by, bw, bh) in boxes:
        # Extract letter crop from binary
        pad = PADDING
        y1  = max(0, by - pad)
        y2  = min(cropped.shape[0], by + bh + pad)
        x1  = max(0, bx - pad)
        x2  = min(cropped.shape[1], bx + bw + pad)
        crop = cropped[y1:y2, x1:x2]

        if crop.size == 0 or crop.sum() == 0:
            continue

        char, conf = recognise_letter(session, crop)
        chars.append(char if conf >= CONF_THRESH else "?")
        confidences.append(conf)

    # 6. Insert spaces between words
    text = insert_spaces(boxes[:len(chars)], chars)

    # 7. Debug visualisation
    debug_img = None
    if debug:
        debug_img = canvas_bgr.copy()
        for i, (bx, by, bw, bh) in enumerate(boxes[:len(chars)]):
            # Map back to original canvas coordinates
            ax = bx + x_off;  ay = by + y_off
            conf = confidences[i] if i < len(confidences) else 0
            char = chars[i]       if i < len(chars)       else "?"
            col  = (0, 200, 100)  if conf >= CONF_THRESH  else (0, 80, 200)

            cv2.rectangle(debug_img, (ax, ay), (ax+bw, ay+bh), col, 2)
            cv2.putText(debug_img, f"{char} {conf*100:.0f}%",
                        (ax, ay - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)

        # Show result text on image
        result_label = f"Text: {text}"
        cv2.putText(debug_img, result_label,
                    (10, canvas_bgr.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100, 255, 100), 2)

    return {
        "text":        text,
        "chars":       chars,
        "confidences": confidences,
        "debug_image": debug_img,
    }


# ──────────────────────────────────────────────
#  STANDALONE TEST
# ──────────────────────────────────────────────
def run_on_image(image_path: str, debug: bool = True):
    print(f"[~] Loading model: {ONNX_PATH}")
    session = build_session()
    print("[OK] Model ready.\n")

    canvas = cv2.imread(image_path)
    if canvas is None:
        print(f"[ERROR] Cannot read: {image_path}")
        return

    print(f"[~] Processing: {os.path.basename(image_path)}")
    result = recognise_canvas(canvas, session, debug=debug)

    print(f"\n{'='*45}")
    print(f"  RECOGNISED TEXT : {result['text']}")
    print(f"{'='*45}")
    if result["chars"]:
        print(f"  Letters   : {result['chars']}")
        print(f"  Confidence: {[f'{c*100:.0f}%' for c in result['confidences']]}")

    if debug and result["debug_image"] is not None:
        debug_path = image_path.replace(".png", "_debug.png")
        cv2.imwrite(debug_path, result["debug_image"])
        print(f"\n  Debug image → {debug_path}")
        cv2.imshow("Recognition Result", result["debug_image"])
        print("\n  Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result["text"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True,
                        help="Path to canvas image from airwriter.py")
    parser.add_argument("--debug", action="store_true", default=True,
                        help="Show bounding boxes (default: on)")
    args = parser.parse_args()
    run_on_image(args.image, args.debug)