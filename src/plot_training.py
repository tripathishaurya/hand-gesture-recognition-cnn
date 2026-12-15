
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Load training history
history_path = Path("results/metrics/training_history.npz")
history = np.load(history_path)

accuracy = history["accuracy"]
val_accuracy = history["val_accuracy"]
loss = history["loss"]
val_loss = history["val_loss"]

epochs = range(1, len(accuracy) + 1)

output_path = Path("results/figures")
output_path.mkdir(parents=True, exist_ok=True)

# Accuracy graph
plt.figure(figsize=(10, 6))

plt.plot(epochs, accuracy, label="Training Accuracy")
plt.plot(epochs, val_accuracy, label="Validation Accuracy")

plt.title("CNN Training and Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    output_path / "training_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Loss graph
plt.figure(figsize=(10, 6))

plt.plot(epochs, loss, label="Training Loss")
plt.plot(epochs, val_loss, label="Validation Loss")

plt.title("CNN Training and Validation Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    output_path / "training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Training accuracy graph saved.")
print("Training loss graph saved.")
