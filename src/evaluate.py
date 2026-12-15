
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Paths
DATA_PATH = Path("data/processed/gesture_dataset.npz")
MODEL_PATH = Path("models/best_hand_gesture_cnn.keras")
OUTPUT_PATH = Path("results")

METRICS_PATH = OUTPUT_PATH / "metrics"
FIGURES_PATH = OUTPUT_PATH / "figures"

METRICS_PATH.mkdir(parents=True, exist_ok=True)
FIGURES_PATH.mkdir(parents=True, exist_ok=True)

# Load test dataset
print("Loading test dataset...")

data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = data["y_test"]
class_names = data["classes"]

print("Test samples:", len(X_test))

# Load trained model
print("\nLoading best CNN model...")

model = tf.keras.models.load_model(MODEL_PATH)

# Generate predictions
print("\nGenerating predictions...")

probabilities = model.predict(
    X_test,
    batch_size=32,
    verbose=1
)

y_pred = np.argmax(probabilities, axis=1)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test, y_pred,
    average="weighted",
    zero_division=0
)

# Classification report
report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
)

print("\nFINAL TEST RESULTS")
print("---------------------------")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("---------------------------")
print(report)

# Save classification report
with open(
    METRICS_PATH / "classification_report.txt",
    "w"
) as file:
    file.write(report)

# Save numerical metrics
np.savez(
    METRICS_PATH / "evaluation_metrics.npz",
    accuracy=accuracy,
    precision=precision,
    recall=recall,
    f1_score=f1
)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 10))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("Hand Gesture Recognition - Confusion Matrix")
plt.xlabel("Predicted Gesture")
plt.ylabel("Actual Gesture")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()

plt.savefig(
    FIGURES_PATH / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# Save actual predictions
np.savez_compressed(
    METRICS_PATH / "test_predictions.npz",
    y_true=y_test,
    y_pred=y_pred,
    probabilities=probabilities,
    class_names=class_names
)

print("\nEvaluation completed successfully.")
print("Metrics saved in:", METRICS_PATH)
print("Confusion matrix saved in:", FIGURES_PATH)
