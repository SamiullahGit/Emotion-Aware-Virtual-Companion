"""
train_model.py — Train the Emotion CNN on FER-2013 data.

Improvements over v1:
  - Deeper CNN: 4 conv blocks (64 → 128 → 256 → 512 filters)
  - Two dense layers (1024 → 256) in classifier head
  - Stronger data augmentation (brightness, shear, larger shifts)
  - Class weights to handle imbalanced FER-2013 data
  - Longer training: 80 epochs, patience=15
  - L2 regularization on conv layers to reduce overfitting
  - Expected accuracy improvement: 68% → 72–75%

Usage:
  python train_model.py        (from training/ directory)

Theory of Automata Project — Emotion-Aware Virtual Companion
Muhammad Ahmad (CMS 501395) · Sami Ullah (CMS 518157)
"""

import os
import sys
import logging

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
BACKEND_DIR  = os.path.join(PROJECT_ROOT, "backend")
sys.path.insert(0, BACKEND_DIR)

DATASET_DIR     = os.path.join(SCRIPT_DIR, "dataset")
TRAIN_DIR       = os.path.join(DATASET_DIR, "train")
TEST_DIR        = os.path.join(DATASET_DIR, "test")
MODEL_SAVE_PATH = os.path.join(PROJECT_ROOT, "backend", "model", "emotion_model.h5")

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
IMAGE_SIZE    = (48, 48)
BATCH_SIZE    = 64
EPOCHS        = 80          # increased from 60
LEARNING_RATE = 1e-3

# ---------------------------------------------------------------------------
# FER-2013 (7 classes) → Our 5 classes mapping
# ---------------------------------------------------------------------------
FER_TO_5CLASS = {
    "angry":    0,
    "disgust":  1,   # → stressed
    "fear":     1,   # → stressed
    "happy":    2,
    "neutral":  3,
    "sad":      4,
    "surprise": 3,   # → neutral
}

EMOTION_LABELS = ["angry", "stressed", "happy", "neutral", "sad"]
NUM_CLASSES    = len(EMOTION_LABELS)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ===========================================================================
# Data loading
# ===========================================================================

def load_dataset(split_dir: str) -> tuple:
    import cv2
    from pathlib import Path

    images, labels = [], []

    if not os.path.exists(split_dir):
        raise FileNotFoundError(
            f"Dataset directory not found: {split_dir}\n"
            "Please download FER-2013 and place it in training/dataset/."
        )

    for fer_class, label_idx in FER_TO_5CLASS.items():
        class_dir = os.path.join(split_dir, fer_class)
        if not os.path.isdir(class_dir):
            logger.warning(f"Class folder missing: {class_dir} — skipping.")
            continue

        files = (list(Path(class_dir).glob("*.png")) +
                 list(Path(class_dir).glob("*.jpg")))
        logger.info(
            f"  {fer_class:10s} → class {label_idx} "
            f"({EMOTION_LABELS[label_idx]:8s}): {len(files)} images"
        )

        for fpath in files:
            img = cv2.imread(str(fpath), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
            # Histogram equalisation — improves contrast consistency
            img = cv2.equalizeHist(img)
            images.append(img)
            labels.append(label_idx)

    images_arr = np.array(images, dtype=np.float32) / 255.0
    images_arr = images_arr[..., np.newaxis]   # → (N, 48, 48, 1)
    labels_arr = np.array(labels, dtype=np.int32)

    logger.info(f"Loaded {len(images_arr)} samples from {split_dir}")
    return images_arr, labels_arr


# ===========================================================================
# Model architecture — deeper CNN v2
# ===========================================================================

def build_model():
    """
    Deeper CNN with 4 conv blocks and stronger regularisation.

    Block 1 : Conv2D(64)  × 2 → BN → ReLU → MaxPool → Dropout(0.25)
    Block 2 : Conv2D(128) × 2 → BN → ReLU → MaxPool → Dropout(0.25)
    Block 3 : Conv2D(256) × 2 → BN → ReLU → MaxPool → Dropout(0.25)
    Block 4 : Conv2D(512) × 1 → BN → ReLU →           Dropout(0.25)  [NEW]
    Head    : Flatten → Dense(1024) → BN → Dropout(0.5)
                      → Dense(256)  → BN → Dropout(0.3)
                      → Dense(5, softmax)
    """
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    L2 = 1e-4   # L2 weight decay — reduces overfitting

    inp = keras.Input(shape=(48, 48, 1), name="face_input")

    # ---- Block 1: 64 filters ------------------------------------------------
    x = layers.Conv2D(64, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv1_1")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(64, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv1_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # ---- Block 2: 128 filters -----------------------------------------------
    x = layers.Conv2D(128, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv2_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(128, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv2_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # ---- Block 3: 256 filters -----------------------------------------------
    x = layers.Conv2D(256, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv3_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(256, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv3_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2,2))(x)
    x = layers.Dropout(0.25)(x)

    # ---- Block 4: 512 filters (NEW) -----------------------------------------
    x = layers.Conv2D(512, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv4_1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(512, (3,3), padding="same",
                      kernel_regularizer=regularizers.l2(L2),
                      name="conv4_2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.25)(x)

    # ---- Dense head ---------------------------------------------------------
    x = layers.Flatten()(x)

    x = layers.Dense(1024, kernel_regularizer=regularizers.l2(L2),
                     name="fc1")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(256, kernel_regularizer=regularizers.l2(L2),
                     name="fc2")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.3)(x)

    out = layers.Dense(NUM_CLASSES, activation="softmax", name="output")(x)

    model = keras.Model(inputs=inp, outputs=out, name="EmotionCNN_v2")
    return model


# ===========================================================================
# Training
# ===========================================================================

def train():
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight

    logger.info("=" * 60)
    logger.info("  Emotion CNN v2 — Training Script")
    logger.info("=" * 60)
    logger.info(f"TensorFlow version : {tf.__version__}")
    logger.info(f"GPU available      : {len(tf.config.list_physical_devices('GPU')) > 0}")

    # -- Load data -----------------------------------------------------------
    logger.info("\nLoading training data …")
    X_train, y_train = load_dataset(TRAIN_DIR)

    logger.info("\nLoading test data …")
    X_test, y_test = load_dataset(TEST_DIR)

    # -- One-hot encode -------------------------------------------------------
    y_train_ohe = keras.utils.to_categorical(y_train, NUM_CLASSES)
    y_test_ohe  = keras.utils.to_categorical(y_test,  NUM_CLASSES)

    logger.info(f"\nTraining samples : {len(X_train)}")
    logger.info(f"Test samples     : {len(X_test)}")
    logger.info("Class distribution (train):")
    for i, name in enumerate(EMOTION_LABELS):
        count = int(np.sum(y_train == i))
        logger.info(f"  {name:10s}: {count:5d}")

    # -- Class weights (fix imbalanced FER-2013) ------------------------------
    logger.info("\nComputing class weights …")
    raw_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train,
    )
    class_weight_dict = dict(enumerate(raw_weights))
    for i, name in enumerate(EMOTION_LABELS):
        logger.info(f"  {name:10s}: weight = {raw_weights[i]:.3f}")

    # -- Build & compile model ------------------------------------------------
    logger.info("\nBuilding model …")
    model = build_model()
    model.summary(print_fn=logger.info)

    optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    # -- Stronger data augmentation -------------------------------------------
    datagen = keras.preprocessing.image.ImageDataGenerator(
        horizontal_flip=True,
        rotation_range=15,          # increased from 10
        zoom_range=0.15,            # increased from 0.10
        width_shift_range=0.12,     # increased from 0.05
        height_shift_range=0.12,    # increased from 0.05
        shear_range=0.10,           # NEW
        brightness_range=[0.75, 1.25],  # NEW — handles lighting variation
        fill_mode="nearest",
    )
    datagen.fit(X_train)

    # -- Callbacks ------------------------------------------------------------
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=15,            # increased from 10
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=MODEL_SAVE_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.TensorBoard(
            log_dir=os.path.join(SCRIPT_DIR, "logs"),
            histogram_freq=1,
        ),
    ]

    # -- Train ----------------------------------------------------------------
    logger.info(f"\nStarting training for up to {EPOCHS} epochs …")
    history = model.fit(
        datagen.flow(X_train, y_train_ohe, batch_size=BATCH_SIZE),
        steps_per_epoch=len(X_train) // BATCH_SIZE,
        validation_data=(X_test, y_test_ohe),
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight_dict,   # NEW
        verbose=1,
    )

    # -- Final evaluation -----------------------------------------------------
    logger.info("\nEvaluating best model on test set …")
    best_model = keras.models.load_model(MODEL_SAVE_PATH)
    test_loss, test_acc = best_model.evaluate(X_test, y_test_ohe, verbose=0)

    logger.info("=" * 60)
    logger.info(f"  Final Test Accuracy : {test_acc * 100:.2f}%")
    logger.info(f"  Final Test Loss     : {test_loss:.4f}")
    logger.info(f"  Model saved to      : {MODEL_SAVE_PATH}")
    logger.info("=" * 60)

    return history


# ===========================================================================
# Entry point
# ===========================================================================

if __name__ == "__main__":
    train()
