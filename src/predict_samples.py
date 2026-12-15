
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# Paths
DATA_PATH = Path("data/processed/gesture_dataset.npz")
MODEL_PATH = Path("models/best_hand_gesture_cnn.keras")
OUTPUT_PATH = Path("results/figures")

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Load test data
data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]
class_names = data["classes"]

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Select 10 sample test images
np.random.seed(42)
indices = np.random.choice(
    len(X_test),
    size=10,
    replace=False
)

sample_images = X_test[indices]
actual_labels = y_test[indices]

# Generate predictions
probabilities = model.predict(
    sample_images,
    verbose=0
)

predicted_labels = np.argmax(probabilities, axis=1)
confidences = np.max(probabilities, axis=1)

# Plot predictions
fig, axes = plt.subplots(2, 5, figsize=(17, 8))
axes = axes.flatten()

for i, ax in enumerate(axes):

    actual = class_names[actual_labels[i]]
    predicted = class_names[predicted_labels[i]]
    confidence = confidences[i] * 100

    ax.imshow(sample_images[i].squeeze(), cmap="gray")

    ax.set_title(
        f"Actual: {actual}\n"
        f"Predicted: {predicted}\n"
        f"Confidence: {confidence:.2f}%",
        fontsize=9
    )

    ax.axis("off")

plt.suptitle(
    "Hand Gesture Recognition - Sample Predictions",
    fontsize=15
)

plt.tight_layout()

# Save visualization
plt.savefig(
    OUTPUT_PATH / "sample_predictions.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Print predictions
print("\nSAMPLE PREDICTIONS")
print("---------------------------")

for i in range(len(indices)):
    print(
        f"Actual: {class_names[actual_labels[i]]:15} | "
        f"Predicted: {class_names[predicted_labels[i]]:15} | "
        f"Confidence: {confidences[i] * 100:.2f}%"
    )

print("\nPrediction visualization saved successfully.")

