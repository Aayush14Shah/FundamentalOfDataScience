"""
data_utils.py — GeoTIFF I/O and patch extraction
=================================================
Uses rasterio to read real GeoTIFF files (e.g., Sentinel-2 / Landsat).
Falls back to synthetic data generation for demonstration purposes.
"""

import numpy as np
import os

try:
    import rasterio
    from rasterio.transform import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False


# ── GeoTIFF loading ───────────────────────────────────────────────────────────

def load_geotiff(path: str) -> tuple[np.ndarray, dict]:
    """
    Loads a GeoTIFF and returns:
      - image_array: float32 numpy array of shape (H, W, bands), normalised [0, 1]
      - meta: dict with rasterio metadata (CRS, transform, etc.)

    If rasterio is unavailable (shouldn't happen in Colab), falls back to
    generating a synthetic image so the app still runs.
    """
    if not os.path.exists(path):
        # Fallback for environments without rasterio: check for .npy version
        if os.path.exists(path + ".npy"):
            return np.load(path + ".npy"), {}
        raise FileNotFoundError(f"GeoTIFF not found: {path}")

    if HAS_RASTERIO:
        with rasterio.open(path) as src:
            # Read first 3 bands (RGB or first 3 multispectral bands)
            n_bands = min(src.count, 3)
            data = src.read(list(range(1, n_bands + 1)))   # shape: (bands, H, W)
            meta = src.meta.copy()

        # Transpose to (H, W, bands)
        image_array = np.transpose(data, (1, 2, 0)).astype(np.float32)

        # Normalise to [0, 1] per-band (handle all-zero edge case)
        for b in range(image_array.shape[2]):
            band = image_array[:, :, b]
            bmax = band.max()
            if bmax > 0:
                image_array[:, :, b] = band / bmax

        # Ensure exactly 3 channels
        if image_array.shape[2] == 1:
            image_array = np.repeat(image_array, 3, axis=2)
        elif image_array.shape[2] == 2:
            image_array = np.concatenate(
                [image_array, image_array[:, :, :1]], axis=2
            )

        return image_array, meta

    else:
        # Fallback: synthetic image
        print("[WARN] rasterio not available — using synthetic image.")
        image_array = _synthetic_image(256, 256)
        return image_array, {}


def generate_mock_geotiff(path: str, width: int = 256, height: int = 256, bands: int = 3) -> None:
    """
    Writes a realistic-looking synthetic GeoTIFF to `path`.
    Used when real satellite data is not available.

    The image contains:
      - Smooth background (ocean / vegetation noise)
      - Several "anomaly blobs" simulating infrastructure or vessel clusters
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    image = _synthetic_image(height, width, bands)          # (H, W, bands)
    data  = (image * 10000).astype(np.uint16)               # scale to uint16

    if HAS_RASTERIO:
        transform = from_bounds(
            west=0, south=0, east=1, north=1,
            width=width, height=height
        )
        with rasterio.open(
            path,
            mode="w",
            driver="GTiff",
            height=height,
            width=width,
            count=bands,
            dtype="uint16",
            crs="EPSG:4326",
            transform=transform,
        ) as dst:
            for b in range(bands):
                dst.write(data[:, :, b], b + 1)
    else:
        # Save as raw numpy binary with .tif extension (app will read it back)
        np.save(path + ".npy", image)


# ── Patch extraction ──────────────────────────────────────────────────────────

def extract_patches(image_array: np.ndarray, patch_size: int = 32) -> np.ndarray:
    """
    Splits the image into non-overlapping square patches.

    Returns:
        patches: float32 array of shape (N, patch_size, patch_size, bands)
    """
    H, W, C = image_array.shape
    patches = []

    for y in range(0, H - patch_size + 1, patch_size):
        for x in range(0, W - patch_size + 1, patch_size):
            patch = image_array[y:y + patch_size, x:x + patch_size, :]
            patches.append(patch)

    if len(patches) == 0:
        # Image smaller than one patch — return the whole image resized
        from PIL import Image as PILImage
        resized = np.array(
            PILImage.fromarray((image_array * 255).astype(np.uint8)).resize(
                (patch_size, patch_size)
            )
        ) / 255.0
        return np.expand_dims(resized.astype(np.float32), 0)

    return np.array(patches, dtype=np.float32)


# ── Private helpers ───────────────────────────────────────────────────────────

def _synthetic_image(height: int, width: int, bands: int = 3) -> np.ndarray:
    """
    Generates a synthetic satellite-like image:
      - Perlin-noise-like background via layered sinusoids
      - Gaussian "anomaly blobs" planted at random positions
    """
    rng = np.random.default_rng(42)
    image = np.zeros((height, width, bands), dtype=np.float32)

    # Background: smooth gradient + low-frequency noise
    for b in range(bands):
        freq = rng.uniform(0.02, 0.06)
        phase = rng.uniform(0, np.pi)
        xs = np.linspace(0, 2 * np.pi, width)
        ys = np.linspace(0, 2 * np.pi, height)
        xx, yy = np.meshgrid(xs, ys)
        bg = (np.sin(freq * 20 * xx + phase) + np.cos(freq * 20 * yy)) * 0.15 + 0.3
        noise = rng.normal(0, 0.03, (height, width))
        image[:, :, b] = np.clip(bg + noise, 0, 1)

    # Plant anomaly blobs (simulate infrastructure / vessels)
    n_anomalies = rng.integers(5, 15)
    for _ in range(n_anomalies):
        cy = rng.integers(10, height - 10)
        cx = rng.integers(10, width - 10)
        sigma = rng.uniform(3, 12)
        intensity = rng.uniform(0.3, 0.7)
        ys_g = np.arange(height)
        xs_g = np.arange(width)
        yy, xx = np.meshgrid(ys_g, xs_g, indexing="ij")
        blob = intensity * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2))
        # Plant on a random band subset to create colour anomaly
        b_choice = rng.integers(0, bands)
        image[:, :, b_choice] = np.clip(image[:, :, b_choice] + blob, 0, 1)

    return image
