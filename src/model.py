
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)

# Reproducibility
tf.keras.utils.set_random_seed(42)

# CNN architecture
def build_cnn_model():

    model = Sequential([
        Input(shape=(128, 128, 1)),

        # First convolution block
        Conv2D(32, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(pool_size=(2, 2)),

        # Second convolution block
        Conv2D(64, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(pool_size=(2, 2)),

        # Third convolution block
        Conv2D(128, (3, 3), activation="relu", padding="same"),
        MaxPooling2D(pool_size=(2, 2)),

        # Classification layers
        Flatten(),
        Dense(128, activation="relu"),
        Dropout(0.5),

        # Ten gesture categories
        Dense(10, activation="softmax")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn_model()

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("\nCNN MODEL SUMMARY")
    print("---------------------------")

    model.summary()

    print("\nModel compiled successfully.")
