"""
Real-time stress detection from webcam using Haar Cascade + trained CNN.
Pipeline: Detection (face) -> Preprocessing (hist eq, sharpen, 48x48) -> CNN -> Stress level.
"""
import os
import cv2
import numpy as np
import tensorflow as tf

import config
from model import build_stress_cnn
from preprocessing import preprocess_for_inference
from utils import get_face_detector, detect_face_roi, crop_face

def load_model(path=None):
    path = path or os.path.join(config.MODELS_DIR, "stress_cnn_best.keras")
    if not os.path.exists(path):
        path = os.path.join(config.MODELS_DIR, "stress_cnn_final.keras")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No trained model at {path}. Run train.py first.")
    return tf.keras.models.load_model(path)

def run_realtime(model_path=None):
    model = load_model(model_path)
    detector = get_face_detector()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return
    print("Press 'q' to quit. Showing stress level (Relaxed / Moderate / High).")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        roi = detect_face_roi(frame, detector)
        if roi is not None:
            face = crop_face(frame, roi)
            x = preprocess_for_inference(face)
            proba = model.predict(x, verbose=0)[0]
            idx = int(np.argmax(proba))
            label = config.STRESS_CLASSES[idx]
            conf = float(proba[idx])
            cv2.rectangle(frame, (roi[0], roi[1]), (roi[0] + roi[2], roi[1] + roi[3]), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({conf:.2f})", (roi[0], roi[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Stress Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_realtime()
