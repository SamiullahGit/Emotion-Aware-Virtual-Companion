"""
face_utils.py — Face detection and preprocessing utilities.

Uses OpenCV's built-in Haar cascade classifier to detect faces in a BGR frame,
then crops and resizes the face region to a 48x48 grayscale image — the exact
input format expected by our CNN emotion classifier.

Theory of Automata Project — Emotion-Aware Virtual Companion
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Load the Haar cascade once at module import time so every call reuses it.
# cv2.data.haarcascades gives us the path to OpenCV's bundled XML files.
# ---------------------------------------------------------------------------
_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = cv2.CascadeClassifier(_CASCADE_PATH)

if _face_cascade.empty():
    raise RuntimeError(
        f"Failed to load Haar cascade from: {_CASCADE_PATH}\n"
        "Make sure opencv-python is installed correctly."
    )


def detect_and_crop_face(frame_bgr: np.ndarray) -> "np.ndarray | None":
    """
    Detect the largest face in a BGR image, crop it, and return a
    grayscale 48×48 NumPy array ready for the CNN.

    Parameters
    ----------
    frame_bgr : np.ndarray
        A BGR image as returned by cv2.imread or cv2.VideoCapture.read().
        Shape: (H, W, 3), dtype uint8.

    Returns
    -------
    np.ndarray or None
        A (48, 48) uint8 grayscale array if a face was found, otherwise None.
    """

    # -- Step 1: convert to grayscale (Haar cascade works on grayscale) ------
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # -- Step 2: histogram equalisation improves detection under poor lighting -
    gray_eq = cv2.equalizeHist(gray)

    # -- Step 3: run the cascade detector -------------------------------------
    # scaleFactor  – how much the image size is reduced at each image scale
    # minNeighbors – how many neighbors a rectangle should retain to call it a face
    # minSize      – minimum possible face size; ignored smaller rectangles
    faces = _face_cascade.detectMultiScale(
        gray_eq,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )

    # -- Step 4: if no face detected, return None -----------------------------
    if len(faces) == 0:
        return None

    # -- Step 5: pick the LARGEST face (by area) so we use the most prominent -
    #  faces is an array of (x, y, w, h) rectangles
    faces_sorted = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
    x, y, w, h = faces_sorted[0]

    # -- Step 6: crop from the EQUALISED grayscale image ----------------------
    face_crop = gray_eq[y : y + h, x : x + w]

    # -- Step 7: resize to 48×48 (CNN input size) with INTER_AREA for shrinking
    face_resized = cv2.resize(face_crop, (48, 48), interpolation=cv2.INTER_AREA)

    return face_resized  # dtype uint8, shape (48, 48)


def preprocess_face(face_48x48: np.ndarray) -> np.ndarray:
    """
    Normalise a 48×48 uint8 face crop for CNN inference.

    Converts to float32 in [0, 1], adds batch and channel dimensions so the
    final shape is (1, 48, 48, 1) — what Keras expects.

    Parameters
    ----------
    face_48x48 : np.ndarray
        Grayscale 48×48 image (output of detect_and_crop_face).

    Returns
    -------
    np.ndarray
        Shape (1, 48, 48, 1), float32, values in [0.0, 1.0].
    """
    # Normalise pixel values from [0, 255] → [0.0, 1.0]
    normalised = face_48x48.astype(np.float32) / 255.0

    # Add batch dimension  → (1, 48, 48)
    batched = np.expand_dims(normalised, axis=0)

    # Add channel dimension → (1, 48, 48, 1)
    batched = np.expand_dims(batched, axis=-1)

    return batched


def detect_face_bbox(frame_bgr: np.ndarray) -> "dict | None":
    """Return face bounding box as fraction of image size, or None."""
    if frame_bgr is None:
        return None
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    if len(faces) == 0:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    x, y, w, h = faces[0]
    return {
        "x": round(x / w_img, 4),
        "y": round(y / h_img, 4),
        "w": round(w / w_img, 4),
        "h": round(h / h_img, 4),
    }


def draw_face_box(
    frame_bgr: np.ndarray,
    color: tuple = (0, 255, 255),
    label: str = "",
) -> np.ndarray:
    """
    Detect a face and draw a bounding box + optional label on the frame.
    Returns a copy of the frame (original is not modified).

    Useful for debugging / live preview.
    """
    output = frame_bgr.copy()
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    gray_eq = cv2.equalizeHist(gray)

    faces = _face_cascade.detectMultiScale(
        gray_eq, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    for x, y, w, h in faces:
        cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
        if label:
            cv2.putText(
                output,
                label,
                (x, y - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

    return output
