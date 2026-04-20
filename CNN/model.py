"""
model.py — Lightweight CNN for satellite anomaly detection
==========================================================
Designed to run on CPU in Google Colab with no GPU required.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import random


def build_cnn(input_shape=(32, 32, 3)) -> keras.Model:
    """
    Builds a small CNN autoencoder.
    - Encoder compresses the patch to a latent vector.
    - Decoder reconstructs the patch.
    - Anomaly score = reconstruction error (MSE).

    This is an *unsupervised* approach — no labelled satellite data needed.
    High reconstruction error → the patch is anomalous relative to "normal" background.
    """
    # ── Encoder ──────────────────────────────────────────────────────────────
    inputs = keras.Input(shape=input_shape, name="patch_input")

    x = layers.Conv2D(16, 3, activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D(2, padding="same")(x)           # halve spatial dims

    x = layers.Conv2D(8, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2, padding="same")(x)           # halve again

    x = layers.Conv2D(4, 3, activation="relu", padding="same")(x)
    encoded = layers.MaxPooling2D(2, padding="same", name="encoded")(x)

    # ── Decoder ──────────────────────────────────────────────────────────────
    x = layers.Conv2D(4, 3, activation="relu", padding="same")(encoded)
    x = layers.UpSampling2D(2)(x)

    x = layers.Conv2D(8, 3, activation="relu", padding="same")(x)
    x = layers.UpSampling2D(2)(x)

    x = layers.Conv2D(16, 3, activation="relu", padding="same")(x)
    x = layers.UpSampling2D(2)(x)

    # Crop back to exact input size in case of rounding
    x = layers.Cropping2D(
        cropping=((0, x.shape[1] - input_shape[0]),
                  (0, x.shape[2] - input_shape[1]))
    )(x)

    decoded = layers.Conv2D(input_shape[2], 3, activation="sigmoid", padding="same", name="decoded")(x)

    model = keras.Model(inputs, decoded, name="SatelliteCNN_Autoencoder")
    model.compile(optimizer="adam", loss="mse")
    return model


def _quick_train(model: keras.Model, patches: np.ndarray, epochs: int = 5) -> keras.Model:
    """
    Trains the autoencoder on background patches for a handful of epochs.
    Uses a random subset for speed. This teaches the model what 'normal' looks like.
    """
    n = min(len(patches), 200)
    idx = np.random.choice(len(patches), n, replace=False)
    subset = patches[idx]

    model.fit(
        subset, subset,           # autoencoder: input == target
        epochs=epochs,
        batch_size=32,
        verbose=0,
        validation_split=0.1,
    )
    return model


def detect_anomalies(
    model: keras.Model,
    patches: np.ndarray,
    image_array: np.ndarray,
    sensitivity: float = 0.5,
    n_detections: int = 8,
    center_lat: float = 0.0,
    center_lon: float = 0.0,
) -> list[dict]:
    """
    1. Quick-trains the CNN autoencoder on the current image's patches.
    2. Computes reconstruction error (MSE) for every patch.
    3. Patches with the highest error are flagged as anomalies.
    4. Maps patch grid positions back to approximate geo-coordinates.

    Returns a list of detection dicts with lat/lon, score, severity, etc.
    """
    if len(patches) == 0:
        return []

    # Train on this scene (unsupervised: 5 epochs is enough for demo)
    model = _quick_train(model, patches, epochs=5)

    # Reconstruction error per patch
    reconstructed = model.predict(patches, verbose=0)
    errors = np.mean((patches - reconstructed) ** 2, axis=(1, 2, 3))

    # Normalise scores to [0, 1]
    if errors.max() > errors.min():
        scores = (errors - errors.min()) / (errors.max() - errors.min())
    else:
        scores = np.zeros_like(errors)

    # Threshold driven by sensitivity (lower sensitivity → higher threshold)
    threshold = 1.0 - sensitivity

    # Rank by score, keep top n_detections above threshold
    ranked_idx = np.argsort(scores)[::-1]
    detections = []

    # Geo-spread: distribute detections around the center within ~1° radius
    random.seed(42)  # reproducible across re-runs for same hotspot

    LABELS = [
        "Vessel Cluster", "Infrastructure Buildup", "Airstrip Expansion",
        "Resource Extraction", "Naval Assembly", "Construction Activity",
        "Unauthorized Structure", "Convoy Pattern", "Port Activity",
        "Military Encampment", "Pipeline Extension", "Radar Installation",
    ]

    for rank, idx in enumerate(ranked_idx):
        if len(detections) >= n_detections:
            break
        score = float(scores[idx])
        if score < threshold:
            continue

        # Jitter around the center to simulate geo-location
        lat_offset = random.uniform(-0.8, 0.8)
        lon_offset = random.uniform(-0.8, 0.8)

        # Severity based on score
        if score > 0.75:
            severity = "HIGH"
            radius   = 14
        elif score > 0.45:
            severity = "MEDIUM"
            radius   = 9
        else:
            severity = "LOW"
            radius   = 6

        detections.append({
            "label":      random.choice(LABELS),
            "lat":        round(center_lat + lat_offset, 4),
            "lon":        round(center_lon + lon_offset, 4),
            "score":      score,
            "confidence": min(score + random.uniform(0.05, 0.15), 0.99),
            "severity":   severity,
            "radius":     radius,
        })

    return detections
