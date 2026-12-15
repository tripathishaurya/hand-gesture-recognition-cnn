
from pathlib import Path
import numpy as np
import tensorflow as tf
from model import build_cnn_model

# Reproducibility
tf.keras.utils.set_random_seed(42)

# Paths
DATA_PATH = Path("data/processed/gesture_dataset.npz")
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results/metrics")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load processed dataset
print("Loading processed dataset...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# Build and compile model
model = build_cnn_model()

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Training callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_hand_gesture_cnn.keras"),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
        verbose=1
    )
]

# Train model
print("\nStarting CNN training...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# Save training history
history_path = RESULTS_DIR / "training_history.npz"

np.savez(
    history_path,
    accuracy=history.history["accuracy"],
    val_accuracy=history.history["val_accuracy"],
    loss=history.history["loss"],
    val_loss=history.history["val_loss"]
)

print("\nTRAINING COMPLETED")
print("---------------------------")
print("Epochs completed:", len(history.history["loss"]))
print("Best validation accuracy:", max(history.history["val_accuracy"]))
print("Best validation loss:", min(history.history["val_loss"]))
print("Best model saved:", MODEL_DIR / "best_hand_gesture_cnn.keras")
print("Training history saved:", history_path)
