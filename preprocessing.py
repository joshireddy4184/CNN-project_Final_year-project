"""
Preprocessing and augmentation for stress detection.
- Histogram equalization and sharpening (for robustness to lighting/ethnicity).
- Resize 48x48, grayscale, normalize [0,1].
- Augmentation: rotation, horizontal flip.
"""
import cv2
import numpy as np
import tensorflow as tf
import config

def hist_eq_and_sharpen(img):
    """Histogram equalization and light sharpening. img: (H,W) or (H,W,1) float [0,1] or uint8."""
    if img.dtype == np.float32 or img.dtype == np.float64:
        img_u8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    else:
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    if img_u8.ndim == 3:
        img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    img_u8 = cv2.equalizeHist(img_u8)
    # Sharpen
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32) / 9.0
    img_u8 = np.clip(cv2.filter2D(img_u8, -1, kernel), 0, 255).astype(np.uint8)
    return img_u8.astype(np.float32) / 255.0

def augment_image(img, label, rotation_range=15, horizontal_flip=True, seed=None):
    """Apply rotation and horizontal flip. img: (H,W,C). Returns img, label."""
    rng = np.random.default_rng(seed)
    out = img
    if rotation_range and rotation_range > 0:
        angle = rng.uniform(-rotation_range, rotation_range)
        h, w = out.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(
            (out * 255).astype(np.uint8) if out.dtype == np.float32 else out,
            M, (w, h), borderMode=cv2.BORDER_REPLICATE
        )
        if out.dtype == np.uint8:
            out = out.astype(np.float32) / 255.0
    if horizontal_flip and rng.random() > 0.5:
        out = np.flip(out, axis=1).copy()
    return out, label

def get_training_datagen():
    """ImageDataGenerator for on-the-fly augmentation (rotation, flip)."""
    return tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=config.ROTATION_RANGE,
        horizontal_flip=config.HORIZONTAL_FLIP,
        fill_mode="nearest",
    )

def preprocess_for_inference(frame_roi):
    """Resize to 48x48, grayscale, normalize [0,1], optional hist eq. For real-time."""
    if frame_roi.ndim == 3:
        gray = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame_roi
    resized = cv2.resize(gray, (config.IMG_SIZE, config.IMG_SIZE))
    resized = hist_eq_and_sharpen(resized)
    x = resized.astype(np.float32).reshape(1, config.IMG_SIZE, config.IMG_SIZE, 1)
    return x
