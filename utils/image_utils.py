"""
============================================================
    BRAIN TUMOR DETECTION — Image Utilities
============================================================
Handles MRI image preprocessing for the CNN model.
"""

import numpy as np
import io
import base64
from PIL import Image


IMG_SIZE = (224, 224)


def preprocess_image(img_bytes: bytes):
    """
    Preprocess an MRI image for CNN input.

    Steps:
      1. Open image from bytes
      2. Convert to RGB (handles grayscale MRI scans)
      3. Resize to 224x224
      4. Normalize pixel values to 0-1
      5. Add batch dimension → shape (1, 224, 224, 3)

    Args:
        img_bytes: raw image bytes

    Returns:
        (img_array, img_display) — preprocessed array + PIL image for display
    """
    img = Image.open(io.BytesIO(img_bytes))

    # Convert grayscale MRI scans to RGB
    if img.mode != "RGB":
        img = img.convert("RGB")

    # Resize for display (keep original aspect)
    display_img = img.copy()
    display_img.thumbnail((400, 400))

    # Resize for model input
    img_resized = img.resize(IMG_SIZE)
    img_array   = np.array(img_resized, dtype=np.float32)

    # Normalize: 0-255 → 0-1
    img_array = img_array / 255.0

    # Add batch dimension: (224,224,3) → (1,224,224,3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array, display_img


def image_to_base64(pil_image: Image.Image) -> str:
    """Convert PIL image to base64 string for frontend display."""
    buffer = io.BytesIO()
    pil_image.save(buffer, format="JPEG", quality=85)
    img_bytes = buffer.getvalue()
    return base64.b64encode(img_bytes).decode("utf-8")


def apply_simple_heatmap(img_array: np.ndarray) -> np.ndarray:
    """
    Create a simple brightness-based attention map.
    In a real project, use Grad-CAM for proper visualization.

    Args:
        img_array: (1, 224, 224, 3) normalized array

    Returns:
        heatmap as numpy array (224, 224)
    """
    # Use channel-wise mean as pseudo-attention map
    img = img_array[0]
    heatmap = np.mean(img, axis=-1)

    # Normalize to 0-255
    heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
    return (heatmap * 255).astype(np.uint8)
