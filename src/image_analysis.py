
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# Dataset directory
DATASET_PATH = Path("data/raw/leapgestrecog")

# Collect image paths
image_paths = sorted(DATASET_PATH.rglob("*.png"))

# Analyse a representative sample
sample_paths = image_paths[::max(1, len(image_paths) // 500)][:500]

dimensions = []
pixel_means = []
pixel_stds = []

for image_path in sample_paths:
    with Image.open(image_path) as img:
        grayscale = img.convert("L")
        image_array = np.array(grayscale)

        dimensions.append(grayscale.size)
        pixel_means.append(image_array.mean())
        pixel_stds.append(image_array.std())

# Dimension analysis
unique_dimensions = set(dimensions)

print("IMAGE ANALYSIS")
print("---------------------------")
print("Total dataset images:", len(image_paths))
print("Images analysed:", len(sample_paths))
print("Unique dimensions in sample:", unique_dimensions)
print("Average pixel intensity:", np.mean(pixel_means))
print("Average pixel intensity std:", np.mean(pixel_stds))

# Pixel intensity distribution
plt.figure(figsize=(10, 5))

plt.hist(
    pixel_means,
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of Average Grayscale Pixel Intensity")
plt.xlabel("Average Pixel Intensity (0-255)")
plt.ylabel("Number of Images")

plt.tight_layout()

# Save visualization
output_path = Path("results/figures")
output_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_path / "pixel_intensity_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nImage analysis visualization saved successfully.")
