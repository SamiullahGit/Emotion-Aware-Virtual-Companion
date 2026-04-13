"""
evaluate.py — Evaluate the trained Emotion CNN on the test set.

Usage:
  python training/evaluate.py

Loads the saved model from backend/model/emotion_model.h5 and the test set
from training/dataset/test/, then prints:
  - Per-class accuracy
  - Overall accuracy
  - Full confusion matrix (ASCII art)
  - Classification report (precision / recall / F1)

Theory of Automata Project — Emotion-Aware Virtual Companion
"""

import os
import sys
import logging

import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
BACKEND_DIR = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

MODEL_PATH = os.path.join(PROJECT_ROOT, "backend", "model", "emotion_model.h5")
TEST_DIR = os.path.join(SCRIPT_DIR, "dataset", "test")

# ---------------------------------------------------------------------------
# Must match the mapping used in train_model.py
# ---------------------------------------------------------------------------
FER_TO_5CLASS = {
    "angry":    0,
    "disgust":  1,
    "fear":     1,
    "happy":    2,
    "neutral":  3,
    "sad":      4,
    "surprise": 3,
}
EMOTION_LABELS = ["angry", "stressed", "happy", "neutral", "sad"]
NUM_CLASSES = len(EMOTION_LABELS)
IMAGE_SIZE = (48, 48)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ===========================================================================
# Helpers
# ===========================================================================

def load_test_set() -> tuple[np.ndarray, np.ndarray]:
    """
    Load the test split from training/dataset/test/.
    Returns (images, labels) as (N,48,48,1) float32 and (N,) int32.
    """
    import cv2
    from pathlib import Path

    images, labels = [], []

    if not os.path.exists(TEST_DIR):
        raise FileNotFoundError(
            f"Test directory not found: {TEST_DIR}\n"
            "Please make sure you have downloaded FER-2013 and run train_model.py first."
        )

    for fer_class, label_idx in FER_TO_5CLASS.items():
        class_dir = os.path.join(TEST_DIR, fer_class)
        if not os.path.isdir(class_dir):
            logger.warning(f"Skipping missing folder: {class_dir}")
            continue

        files = list(Path(class_dir).glob("*.png")) + list(Path(class_dir).glob("*.jpg"))
        for fpath in files:
            img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            images.append(img)
            labels.append(label_idx)

    X = np.array(images, dtype=np.float32) / 255.0
    X = X[..., np.newaxis]
    y = np.array(labels, dtype=np.int32)
    logger.info(f"Loaded {len(X)} test samples.")
    return X, y


def print_confusion_matrix(cm: np.ndarray, labels: list[str]):
    """Pretty-print a confusion matrix to stdout."""
    pad = max(len(l) for l in labels) + 2
    header = " " * pad + "  ".join(f"{l:>{pad}}" for l in labels)
    print("\nConfusion Matrix (rows=actual, cols=predicted):")
    print(header)
    print("-" * len(header))
    for i, row_label in enumerate(labels):
        row = "  ".join(f"{cm[i, j]:>{pad}d}" for j in range(len(labels)))
        print(f"{row_label:<{pad}}{row}")
    print()


def per_class_accuracy(cm: np.ndarray, labels: list[str]):
    """Print per-class accuracy derived from the confusion matrix."""
    print("Per-Class Accuracy:")
    print("-" * 35)
    for i, label in enumerate(labels):
        total = cm[i].sum()
        correct = cm[i, i]
        acc = correct / total if total > 0 else 0.0
        bar = "#" * int(acc * 20)
        print(f"  {label:10s}: {acc * 100:6.2f}%  [{bar:<20}]  ({correct}/{total})")
    print()


# ===========================================================================
# Main
# ===========================================================================

def evaluate():
    import tensorflow as tf
    from tensorflow import keras

    logger.info("=" * 60)
    logger.info("  Emotion CNN — Evaluation Script")
    logger.info("=" * 60)

    # -- Load model ----------------------------------------------------------
    if not os.path.exists(MODEL_PATH):
        logger.error(
            f"Model not found at: {MODEL_PATH}\n"
            "Please train the model first:\n"
            "  python training/train_model.py"
        )
        sys.exit(1)

    logger.info(f"Loading model from: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)
    logger.info("Model loaded.")
    model.summary(print_fn=logger.info)

    # -- Load test data ------------------------------------------------------
    logger.info("Loading test data …")
    X_test, y_test = load_test_set()

    y_test_ohe = keras.utils.to_categorical(y_test, NUM_CLASSES)

    # -- Overall evaluation --------------------------------------------------
    logger.info("Running model.evaluate() …")
    test_loss, test_acc = model.evaluate(X_test, y_test_ohe, verbose=1, batch_size=64)

    print("\n" + "=" * 60)
    print(f"  Overall Test Accuracy : {test_acc * 100:.2f}%")
    print(f"  Overall Test Loss     : {test_loss:.4f}")
    print("=" * 60)

    # -- Predictions for detailed metrics ------------------------------------
    logger.info("Generating per-sample predictions …")
    y_pred_probs = model.predict(X_test, batch_size=64, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)    # predicted class indices

    # -- Confusion matrix ----------------------------------------------------
    from collections import defaultdict

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=int)
    for true, pred in zip(y_test, y_pred):
        cm[true, pred] += 1

    print_confusion_matrix(cm, EMOTION_LABELS)
    per_class_accuracy(cm, EMOTION_LABELS)

    # -- Scikit-learn report (if available) ----------------------------------
    try:
        from sklearn.metrics import classification_report

        report = classification_report(
            y_test, y_pred, target_names=EMOTION_LABELS, digits=3
        )
        print("Classification Report (sklearn):")
        print("-" * 60)
        print(report)
    except ImportError:
        logger.info(
            "scikit-learn not installed — skipping classification_report.\n"
            "Install with: pip install scikit-learn"
        )

    # -- Top-2 accuracy ------------------------------------------------------
    top2_correct = 0
    for true, probs in zip(y_test, y_pred_probs):
        top2 = np.argsort(probs)[-2:]
        if true in top2:
            top2_correct += 1
    top2_acc = top2_correct / len(y_test)
    print(f"Top-2 Accuracy: {top2_acc * 100:.2f}%\n")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    evaluate()
