"""
emotion_detector.py — CNN-based emotion classification from a webcam frame.

The EmotionDetector class:
  1. Tries to load a trained Keras model from backend/model/emotion_model.h5.
  2. If the model file is missing (common during development) it operates in
     DEMO MODE: OpenCV still detects a face, but softmax scores are generated
     randomly so the UI remains fully functional without training first.

Emotion classes (5):
  angry | stressed | happy | neutral | sad

FER-2013 → 5-class mapping applied during training:
  0 angry   → angry
  1 disgust  → stressed   (merged: disgust ≈ stress response)
  2 fear     → stressed   (merged: fear ≈ stress response)
  3 happy    → happy
  4 neutral  → neutral
  5 sad      → sad
  6 surprise → neutral    (merged: brief surprise ≈ neutral)

Theory of Automata Project — Emotion-Aware Virtual Companion
"""

import base64
import io
import os
import random
import logging

import cv2
import numpy as np
from PIL import Image

from collections import deque
from face_utils import detect_and_crop_face, preprocess_face, detect_face_bbox

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Our 5 output classes (order must match the model's output layer)
EMOTION_CLASSES = ["angry", "stressed", "happy", "neutral", "sad"]

# Path relative to backend/ where the trained model is stored
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "emotion_model.h5")


class EmotionDetector:
    """
    Detects emotions from a base64-encoded JPEG image.

    Attributes
    ----------
    demo_mode : bool
        True when the trained model is unavailable; uses random scores.
    model : keras.Model or None
        The loaded TensorFlow/Keras model, or None in demo mode.
    """

    def __init__(self):
        """
        Attempt to load the Keras model.  If the file does not exist or
        TensorFlow is not installed, fall back gracefully to demo mode.
        """
        self.model = None
        self.demo_mode = False
        self._score_buffer = deque(maxlen=5)

        # Check environment variable override first
        env_demo = os.getenv("DEMO_MODE", "false").lower()
        if env_demo in ("true", "1", "yes"):
            logger.info("DEMO_MODE env var is set — skipping model load.")
            self.demo_mode = True
            return

        # Try to load the model
        if not os.path.exists(MODEL_PATH):
            logger.warning(
                f"Model file not found at '{MODEL_PATH}'. "
                "Running in DEMO MODE with random emotion scores. "
                "Train the model first: python training/train_model.py"
            )
            self.demo_mode = True
            return

        try:
            # Import TensorFlow lazily so the server can still start even if
            # TF is not installed (useful for front-end only development).
            import tensorflow as tf  # noqa: F401
            from tensorflow import keras

            logger.info(f"Loading emotion model from: {MODEL_PATH}")
            self.model = keras.models.load_model(MODEL_PATH)
            logger.info("Model loaded successfully.")
        except Exception as exc:
            logger.error(f"Failed to load model: {exc}. Falling back to DEMO MODE.")
            self.demo_mode = True

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, base64_image_string: str) -> dict:
        """
        Run emotion detection on a base64-encoded JPEG image.

        Parameters
        ----------
        base64_image_string : str
            Base64-encoded JPEG (as sent from the browser canvas).
            May include the data-URL prefix: "data:image/jpeg;base64,..."

        Returns
        -------
        dict with keys:
            emotion       (str)   — top predicted emotion label
            confidence    (float) — probability of top emotion, 0–1
            all_scores    (dict)  — {label: probability} for all 5 classes
            face_detected (bool)  — whether OpenCV found a face
        """
        # -- Decode base64 → BGR numpy array -----------------------------------
        frame_bgr = self._decode_base64_image(base64_image_string)

        # -- Run OpenCV face detection -----------------------------------------
        face_crop = detect_and_crop_face(frame_bgr)
        face_detected = face_crop is not None
        face_bbox = detect_face_bbox(frame_bgr)

        if not face_detected:
            # No face → return neutral with low confidence
            return self._build_result(
                emotion="neutral",
                scores=self._uniform_scores(),
                face_detected=False,
                face_bbox=None,
            )

        # -- Choose score source: real model or demo random -------------------
        if self.demo_mode:
            scores = self._demo_scores()
        else:
            scores = self._model_scores(face_crop)

        # -- Smoothing buffer: rolling average of last 5 predictions ----------
        self._score_buffer.append(scores)
        avg_scores = np.mean(self._score_buffer, axis=0)
        top_idx = int(np.argmax(avg_scores))
        top_emotion = EMOTION_CLASSES[top_idx]

        return self._build_result(
            emotion=top_emotion,
            scores=avg_scores,
            face_detected=True,
            face_bbox=face_bbox,
        )

    # ------------------------------------------------------------------
    # CNN architecture (reference — mirrors training/train_model.py)
    # ------------------------------------------------------------------

    @staticmethod
    def build_model():
        """
        Build and return the CNN architecture without loading weights.
        Useful for inspecting the graph or for transfer-learning experiments.

        Architecture:
          Block 1: Conv(32, 3×3) → BN → ReLU → Conv(32, 3×3) → BN → ReLU → MaxPool → Dropout(0.25)
          Block 2: Conv(64, 3×3) → BN → ReLU → Conv(64, 3×3) → BN → ReLU → MaxPool → Dropout(0.25)
          Block 3: Conv(128,3×3) → BN → ReLU → Conv(128,3×3) → BN → ReLU → MaxPool → Dropout(0.25)
          Dense:   Flatten → Dense(512) → BN → ReLU → Dropout(0.5) → Dense(5, softmax)
        """
        from tensorflow import keras
        from tensorflow.keras import layers

        inp = keras.Input(shape=(48, 48, 1), name="face_input")

        # ---- Convolutional block 1 ----
        x = layers.Conv2D(32, (3, 3), padding="same", name="conv1_1")(inp)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(32, (3, 3), padding="same", name="conv1_2")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # ---- Convolutional block 2 ----
        x = layers.Conv2D(64, (3, 3), padding="same", name="conv2_1")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(64, (3, 3), padding="same", name="conv2_2")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # ---- Convolutional block 3 ----
        x = layers.Conv2D(128, (3, 3), padding="same", name="conv3_1")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(128, (3, 3), padding="same", name="conv3_2")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(pool_size=(2, 2))(x)
        x = layers.Dropout(0.25)(x)

        # ---- Dense head ----
        x = layers.Flatten()(x)
        x = layers.Dense(512, name="fc1")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Dropout(0.5)(x)
        out = layers.Dense(len(EMOTION_CLASSES), activation="softmax", name="output")(x)

        model = keras.Model(inputs=inp, outputs=out, name="EmotionCNN")
        return model

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _model_scores(self, face_crop: np.ndarray) -> np.ndarray:
        """Run the Keras model and return a (5,) float32 softmax array."""
        tensor = preprocess_face(face_crop)          # (1, 48, 48, 1)
        predictions = self.model.predict(tensor, verbose=0)  # (1, 5)
        return predictions[0]                        # (5,)

    @staticmethod
    def _demo_scores() -> np.ndarray:
        """
        Generate plausible random softmax scores for demo mode.

        Uses a Dirichlet distribution so the scores always sum to 1 and
        one emotion tends to dominate (alpha < 1 creates spiky distributions).
        """
        alpha = [0.3] * len(EMOTION_CLASSES)
        raw = np.random.dirichlet(alpha)
        return raw.astype(np.float32)

    @staticmethod
    def _uniform_scores() -> np.ndarray:
        """Return uniform scores (used when no face is detected)."""
        n = len(EMOTION_CLASSES)
        return np.array([1.0 / n] * n, dtype=np.float32)

    @staticmethod
    def _decode_base64_image(b64_string: str) -> np.ndarray:
        """
        Convert a base64 JPEG string (with or without data-URL prefix)
        into a BGR NumPy array.
        """
        # Strip data-URL prefix if present: "data:image/jpeg;base64,..."
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]

        # Decode base64 → bytes
        img_bytes = base64.b64decode(b64_string)

        # Bytes → PIL Image (handles JPEG/PNG/WebP transparently)
        pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

        # PIL RGB → NumPy BGR (OpenCV convention)
        rgb_array = np.array(pil_img)
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

        return bgr_array

    @staticmethod
    def _build_result(emotion: str, scores: np.ndarray, face_detected: bool,
                      face_bbox: "dict | None" = None) -> dict:
        """Package raw scores into the API response dict."""
        all_scores = {
            label: round(float(scores[i]), 4)
            for i, label in enumerate(EMOTION_CLASSES)
        }
        top_confidence = round(float(max(scores)), 4)

        return {
            "emotion": emotion,
            "confidence": top_confidence,
            "all_scores": all_scores,
            "face_detected": face_detected,
            "face_bbox": face_bbox,
        }
