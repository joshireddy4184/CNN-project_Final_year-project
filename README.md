# Real-Time Stress Detection from Facial Cues

Automated, non-invasive stress detection using a standard camera: **Haar Cascade** for face localization and a **Modified Deep CNN with Spatial Attention** for stress-level classification (Relaxed / Moderate / High).

## Requirements

- Python 3.7+
- TensorFlow/Keras, OpenCV, MediaPipe (see `requirements.txt`)

## Setup

1. **Create environment and install dependencies**
   ```bash
   python -m venv venv
   venv\Scripts\activate   # Windows
   pip install -r requirements.txt
   ```

2. **Kaggle API (for dataset download)**
   - Create a Kaggle account and go to Account → Create New API Token (downloads `kaggle.json`).
   - Place `kaggle.json` in `C:\Users\<You>\.kaggle\` (Windows) or `~/.kaggle/` (Linux/Mac).

## Datasets

- **FER2013**: 35,887 grayscale 48×48 images, 7 emotion classes (mapped to 3 stress levels).
- **CK+**: Optional; script will use it if present under `data/ck+`.

## Usage

1. **Download datasets**
   ```bash
   python download_data.py
   ```
   This downloads FER2013 (and optionally CK+) from Kaggle into `data/`.

2. **Train the model**
   ```bash
   python train.py
   ```
   Saves best model to `models/stress_cnn_best.keras` and final to `models/stress_cnn_final.keras`.

3. **Real-time inference (webcam)**
   ```bash
   python inference.py
   ```
   Uses Haar Cascade for face detection, then the trained CNN for stress level and Softmax probability. Press `q` to quit.

## Project structure

- `config.py` – Paths, image size, emotion→stress mapping, training hyperparameters.
- `download_data.py` – FER2013 + CK+ download via Kaggle API.
- `data_loader.py` – Load FER2013/CK+, map emotions to stress, 48×48 grayscale, normalize [0,1].
- `preprocessing.py` – Histogram equalization, sharpening, augmentation (rotation, flip).
- `model.py` – Modified Deep CNN with Spatial Attention; 3-class Softmax output.
- `train.py` – Training with augmentation and callbacks.
- `utils.py` – Haar Cascade face detection.
- `inference.py` – Webcam real-time stress detection.

## Stress mapping (FER2013 emotions → levels)

- **Relaxed**: Happy, Neutral, Surprise  
- **Moderate**: Disgust, Fear  
- **High**: Anger, Sadness  

## Framework (from spec)

- **Detection**: Rapid face localization (Haar Cascade).
- **Preprocessing**: Histogram equalization and sharpening for lighting/ethnicity robustness.
- **Feature extraction**: CNN learns patterns from facial regions (eyes, mouth, brows).
- **Spatial attention**: Weights stress-sensitive regions.
- **Output**: Relaxed / Moderate / High via Softmax probability.
