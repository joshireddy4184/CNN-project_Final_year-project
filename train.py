"""
Train the stress detection model on FER2013 (emotions mapped to stress levels).
Uses preprocessing (48x48, grayscale, normalize), augmentation (rotation, flip),
and the Modified Deep CNN with Spatial Attention.
"""
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras

import config
from data_loader import get_fer2013_splits
from model import build_stress_cnn
from preprocessing import get_training_datagen

def main():
    tf.keras.utils.set_random_seed(config.RANDOM_SEED)

    print("Loading FER2013 and mapping emotions to stress levels...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = get_fer2013_splits()
    print(f"Train: {X_train.shape[0]}, Val: {y_val.shape[0]}, Test: {y_test.shape[0]}")

    # Optional: apply histogram equalization + sharpening to training data (can improve robustness)
    # For speed we skip here; use at inference for real-time. Uncomment to enable:
    # from preprocessing import hist_eq_and_sharpen
    # X_train = np.array([hist_eq_and_sharpen(x[..., 0])[..., np.newaxis] for x in X_train])

    datagen = get_training_datagen()
    train_flow = datagen.flow(X_train, y_train, batch_size=config.BATCH_SIZE, seed=config.RANDOM_SEED)

    model = build_stress_cnn(num_classes=config.NUM_STRESS_CLASSES)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    steps_per_epoch = max(1, len(X_train) // config.BATCH_SIZE)
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            os.path.join(config.MODELS_DIR, "stress_cnn_best.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print("Training...")
    model.fit(
        train_flow,
        steps_per_epoch=steps_per_epoch,
        epochs=config.EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
    )

    # Final save and test evaluation
    model.save(os.path.join(config.MODELS_DIR, "stress_cnn_final.keras"))
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=1)
    print(f"Test accuracy: {test_acc:.4f}, Test loss: {test_loss:.4f}")
    print("Classes:", config.STRESS_CLASSES)

if __name__ == "__main__":
    main()
