"""
Utilities: Haar Cascade face detection for rapid localization (framework requirement).
Used for real-time pipeline: detect face -> crop -> preprocess -> CNN -> stress level.
"""
import cv2
import numpy as np
import config

# Haar cascade path (bundled with OpenCV)
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def get_face_detector():
    """Return Haar Cascade classifier for face detection."""
    return cv2.CascadeClassifier(HAAR_PATH)

def detect_face_roi(frame, detector=None, min_size=(48, 48)):
    """
    Rapid identification of facial region in a frame.
    Returns (x, y, w, h) or None if no face.
    """
    if detector is None:
        detector = get_face_detector()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    faces = detector.detectMultiScale(gray, 1.1, 5, minSize=min_size)
    if len(faces) == 0:
        return None
    # Return largest face
    (x, y, w, h) = max(faces, key=lambda r: r[2] * r[3])
    return (x, y, w, h)

def crop_face(frame, roi):
    """Crop frame to face ROI. roi = (x, y, w, h)."""
    x, y, w, h = roi
    return frame[y : y + h, x : x + w]
