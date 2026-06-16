"""
Emotion Detector — DeepFace Based
===================================
Replaces geometric approach with DeepFace CNN.
Detects all 7 emotions reliably without calibration.

Install:
    pip install deepface
    pip install tf-keras

Usage in main.py:
    from emotion_detector_deepface import detect_emotion
"""

import cv2
import numpy as np

_analyzer = None

def _load_analyzer():
    global _analyzer
    if _analyzer is None:
        print("[EmotionDetector] Loading DeepFace model...")
        from deepface import DeepFace
        # Warm up the model
        dummy = np.zeros((48, 48, 3), dtype=np.uint8)
        try:
            DeepFace.analyze(dummy, actions=["emotion"],
                           enforce_detection=False, silent=True)
        except Exception:
            pass
        _analyzer = DeepFace
        print("[EmotionDetector] DeepFace loaded!")
    return _analyzer

# Map DeepFace emotion names to our system
EMOTION_MAP = {
    "happy":    "happy",
    "sad":      "sad",
    "angry":    "angry",
    "disgust":  "disgust",
    "fear":     "fear",
    "surprise": "surprise",
    "neutral":  "neutral",
}

_history = []
SMOOTHER_WIN = 5

def detect_emotion(frame_bgr):
    """
    Detect emotion from frame.
    Returns (emotion_str, confidence_float)
    """
    global _history

    try:
        analyzer = _load_analyzer()
        result = analyzer.analyze(
            frame_bgr,
            actions=["emotion"],
            enforce_detection=False,
            silent=True
        )

        if isinstance(result, list):
            result = result[0]

        emotions    = result["emotion"]
        dominant    = result["dominant_emotion"].lower()
        confidence  = emotions[dominant] / 100.0
        emotion     = EMOTION_MAP.get(dominant, "neutral")

        # Smooth over last 5 frames
        _history.append(emotion)
        if len(_history) > SMOOTHER_WIN:
            _history.pop(0)

        from collections import Counter
        smoothed = Counter(_history).most_common(1)[0][0]
        return smoothed, confidence

    except Exception as e:
        return "neutral", 0.0


if __name__ == "__main__":
    # Test
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    print("Testing DeepFace emotion detection...")
    print("Press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        emo, conf = detect_emotion(frame)
        cv2.putText(frame, f"{emo} {conf*100:.0f}%",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, (0, 255, 0), 2)
        cv2.imshow("Emotion Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()