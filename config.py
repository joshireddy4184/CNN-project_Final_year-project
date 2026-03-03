"""Configuration for stress detection project."""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FER2013_DIR = os.path.join(DATA_DIR, "fer2013")
CK_DIR = os.path.join(DATA_DIR, "ck+")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# Image
IMG_SIZE = 48
NUM_CHANNELS = 1  # grayscale
INPUT_SHAPE = (IMG_SIZE, IMG_SIZE, NUM_CHANNELS)

# Stress levels (model output)
STRESS_CLASSES = ["Relaxed", "Moderate", "High"]
NUM_STRESS_CLASSES = 3

# FER2013 emotion indices (standard order)
# 0=Anger, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprise, 6=Neutral
EMOTION_TO_STRESS = {
    0: 2,   # Anger -> High
    1: 1,   # Disgust -> Moderate
    2: 1,   # Fear -> Moderate
    3: 0,   # Happy -> Relaxed
    4: 2,   # Sad -> High
    5: 0,   # Surprise -> Relaxed
    6: 0,   # Neutral -> Relaxed
}

# Training
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Augmentation
ROTATION_RANGE = 15
HORIZONTAL_FLIP = True

# Create dirs
for d in (DATA_DIR, FER2013_DIR, CK_DIR, MODELS_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)
