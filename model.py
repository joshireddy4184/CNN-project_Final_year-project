"""
Modified Deep CNN with Spatial Attention Module for stress detection.
- CNN optimized for subtle emotional/stress cues (eyes, mouth).
- Spatial Attention assigns high weights to stress-sensitive regions.
- Output: 3 classes (Relaxed, Moderate, High) via Softmax.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import config

def spatial_attention_module(x, name="spatial_attention"):
    """
    Spatial attention to stress-sensitive regions (eyes, mouth, brows).
    Learns where to attend; high weights on discriminative regions.
    """
    # Channel-wise pooling to get spatial map
    avg_out = tf.reduce_mean(x, axis=-1, keepdims=True)
    max_out = tf.reduce_max(x, axis=-1, keepdims=True)
    concat = layers.Concatenate(axis=-1)([avg_out, max_out])
    # Conv to produce single-channel attention map
    att = layers.Conv2D(1, 7, padding="same", activation="sigmoid", name=f"{name}_conv")(concat)
    return layers.Multiply(name=f"{name}_out")([x, att])

def build_stress_cnn(input_shape=None, num_classes=3):
    """Build Modified Deep CNN with Spatial Attention for stress level classification."""
    input_shape = input_shape or config.INPUT_SHAPE
    inp = keras.Input(shape=input_shape, name="input_face")

    # Block 1
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv1")(inp)
    x = layers.BatchNormalization(name="bn1")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", name="conv2")(x)
    x = layers.BatchNormalization(name="bn2")(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    x = layers.Dropout(0.25, name="drop1")(x)

    # Block 2
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv3")(x)
    x = layers.BatchNormalization(name="bn3")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", name="conv4")(x)
    x = layers.BatchNormalization(name="bn4")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    x = layers.Dropout(0.25, name="drop2")(x)

    # Spatial Attention (stress-sensitive regions: eyes, mouth, brows)
    x = spatial_attention_module(x, name="spatial_att")

    # Block 3
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="conv5")(x)
    x = layers.BatchNormalization(name="bn5")(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu", name="conv6")(x)
    x = layers.BatchNormalization(name="bn6")(x)
    x = layers.MaxPooling2D(2, name="pool3")(x)
    x = layers.Dropout(0.35, name="drop3")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(128, activation="relu", name="fc1")(x)
    x = layers.Dropout(0.4, name="drop_fc")(x)
    out = layers.Dense(num_classes, activation="softmax", name="stress_out")(x)

    model = keras.Model(inp, out, name="stress_cnn")
    return model

if __name__ == "__main__":
    model = build_stress_cnn()
    model.summary()
