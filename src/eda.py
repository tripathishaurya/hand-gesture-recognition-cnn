
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

# Dataset directory
DATASET_PATH = Path("data/raw/leapgestrecog")

# Gesture categories
gesture_classes = sorted([
    folder.name
    for folder in (DATASET_PATH / "00").iterdir()
    if folder.is_dir()
])

# Display one sample image from each gesture
fig, axes = plt.subplots(2, 5, figsize=(16, 7))
axes = axes.flatten()

for index, gesture in enumerate(gesture_classes):
    image_path = next(
        (DATASET_PATH / "00" / gesture).glob("*.png")
    )

    image = Image.open(image_path)

    axes[index].imshow(image, cmap="gray")
    axes[index].set_title(gesture)
    axes[index].axis("off")

plt.suptitle("LeapGestRecog - Sample Images of 10 Hand Gestures")
plt.tight_layout()

# Save visualization
output_path = Path("results/figures")
output_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_path / "sample_gestures.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Sample gesture visualization saved successfully.")
