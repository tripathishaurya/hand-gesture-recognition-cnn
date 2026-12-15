from pathlib import Path
import matplotlib.pyplot as plt

DATASET_PATH = Path("data/raw/leapgestrecog")

subjects = sorted(
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
)

class_counts = {}

for gesture_folder in sorted(
    (DATASET_PATH / subjects[0].name).iterdir()
):
    if gesture_folder.is_dir():
        gesture = gesture_folder.name

        count = sum(
            len(list((subject / gesture).glob("*.png")))
            for subject in subjects
        )

        class_counts[gesture] = count

print("Dataset Class Distribution")
print("---------------------------")

for gesture, count in class_counts.items():
    print(f"{gesture}: {count}")

print(f"\nTotal images: {sum(class_counts.values())}")

plt.figure(figsize=(12, 6))

bars = plt.bar(
    class_counts.keys(),
    class_counts.values()
)

plt.title("LeapGestRecog - Class Distribution")
plt.xlabel("Gesture Categories")
plt.ylabel("Number of Images")
plt.xticks(rotation=45, ha="right")

for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        str(int(height)),
        ha="center",
        va="bottom"
    )

plt.tight_layout()

output_path = Path("results/figures")
output_path.mkdir(parents=True, exist_ok=True)

plt.savefig(
    output_path / "class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nVisualization saved successfully.")