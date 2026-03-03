"""
Load FER2013 (and optionally CK+) and map emotions to stress levels.
Preprocessing: 48x48, grayscale, normalize [0,1].
"""
import os
import numpy as np
import pandas as pd
from pathlib import Path
import config

def find_fer2013_csv():
    """Locate fer2013.csv under data dir."""
    for root, _, files in os.walk(config.DATA_DIR):
        if "fer2013.csv" in files:
            return os.path.join(root, "fer2013.csv")
    return os.path.join(config.DATA_DIR, "fer2013.csv")

def load_fer2013():
    """Load FER2013, return (X, y_stress, usage) with stress labels 0/1/2."""
    path = find_fer2013_csv()
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"FER2013 not found at {path}. Run download_data.py first "
            "(and ensure Kaggle API is set up)."
        )
    df = pd.read_csv(path)
    # columns: emotion, pixels, Usage (or usage)
    emotion_col = "emotion" if "emotion" in df.columns else df.columns[0]
    pixels_col = "pixels" if "pixels" in df.columns else df.columns[1]
    usage_col = None
    for c in df.columns:
        if str(c).lower() == "usage":
            usage_col = c
            break
    if usage_col is None and len(df.columns) > 2:
        usage_col = df.columns[2]

    X_list = []
    for pixels_str in df[pixels_col]:
        arr = np.array([int(x) for x in str(pixels_str).split()], dtype=np.float32)
        arr = arr.reshape(48, 48)
        X_list.append(arr)
    X = np.stack(X_list, axis=0)
    emotions = df[emotion_col].values.astype(int)
    # Map to stress: 0=Relaxed, 1=Moderate, 2=High
    y = np.array([config.EMOTION_TO_STRESS.get(e, 0) for e in emotions], dtype=np.int32)
    usage = df[usage_col].values if usage_col is not None else np.array(["Training"] * len(X))
    return X, y, usage

def normalize(X):
    """Normalize pixel values to [0, 1]."""
    X = X.astype(np.float32) / 255.0
    return X

def load_ck_images_if_present():
    """Load CK+ images if folder structure exists; return (X, y) or (None, None)."""
    base = Path(config.CK_DIR)
    if not base.exists():
        return None, None
    # Common layout: Emotion_Sorted/anger/..., or images with emotion labels in filename/folder
    X_list, y_list = [], []
    emotion_to_stress = {"anger": 2, "disgust": 1, "fear": 1, "happy": 0, "sadness": 2, "surprise": 0, "contempt": 1, "neutral": 0}
    for emotion_name, stress_id in emotion_to_stress.items():
        for folder in [base, base / "images", base / "Emotion_Sorted", base / "ck+"]:
            d = folder / emotion_name
            if not d.is_dir():
                d = folder / emotion_name.lower()
            if not d.is_dir():
                continue
            for ext in ["*.png", "*.jpg"]:
                for f in d.glob(ext):
                    try:
                        from PIL import Image
                        img = Image.open(f).convert("L")
                        img = img.resize((config.IMG_SIZE, config.IMG_SIZE))
                        X_list.append(np.array(img, dtype=np.float32))
                        y_list.append(stress_id)
                    except Exception:
                        pass
    if not X_list:
        return None, None
    return np.stack(X_list), np.array(y_list, dtype=np.int32)

def get_fer2013_splits():
    """Load FER2013, normalize, and return train/val/test splits by Usage."""
    X, y, usage = load_fer2013()
    X = X[..., np.newaxis]  # (N, 48, 48, 1)
    X = normalize(X)

    u = np.asarray(usage).astype(str)
    train_idx = np.where(u == "Training")[0]
    val_idx = np.where(u == "PublicTest")[0]
    test_idx = np.where(u == "PrivateTest")[0]
    if len(val_idx) == 0:
        from sklearn.model_selection import train_test_split
        train_idx, val_idx = train_test_split(train_idx, test_size=config.VALIDATION_SPLIT, stratify=y[train_idx], random_state=config.RANDOM_SEED)

    return (
        (X[train_idx], y[train_idx]),
        (X[val_idx], y[val_idx]) if len(val_idx) else (X[train_idx[:100]], y[train_idx[:100]]),
        (X[test_idx], y[test_idx]) if len(test_idx) else (X[train_idx[:100]], y[train_idx[:100]]),
    )
