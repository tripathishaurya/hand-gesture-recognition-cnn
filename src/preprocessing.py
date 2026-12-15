
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Configuration
DATASET_PATH = Path("data/raw/leapgestrecog")
OUTPUT_PATH = Path("data/processed")
IMAGE_SIZE = (128, 128)
RANDOM_STATE = 42

# Collect image paths and labels
image_paths = []
labels = []

for subject_folder in sorted(DATASET_PATH.iterdir()):
    if not subject_folder.is_dir():
        continue

    for gesture_folder in sorted(subject_folder.iterdir()):
        if not gesture_folder.is_dir():
            continue

        for image_path in sorted(gesture_folder.glob("*.png")):
            image_paths.append(image_path)
            labels.append(gesture_folder.name)

print("Total images found:", len(image_paths))

# Encode labels
label_encoder = LabelEncoder()
encoded_labels = label_encoder.fit_transform(labels)

# Load and preprocess images
images = []

for index, image_path in enumerate(image_paths):
    with Image.open(image_path) as img:
        img = img.convert("L")
        img = img.resize(IMAGE_SIZE)
        images.append(np.array(img, dtype=np.float32) / 255.0)

    if (index + 1) % 2000 == 0:
        print(f"Processed {index + 1}/{len(image_paths)} images")

# Convert to NumPy arrays
X = np.array(images, dtype=np.float32)
X = X[..., np.newaxis]

y = np.array(encoded_labels, dtype=np.int64)

# Split: 70% training, 15% validation, 15% testing
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

# Save processed datasets
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT_PATH / "gesture_dataset.npz",
    X_train=X_train,
    X_val=X_val,
    X_test=X_test,
    y_train=y_train,
    y_val=y_val,
    y_test=y_test,
    classes=label_encoder.classes_
)

# Save class names and encoding reference
np.save(
    OUTPUT_PATH / "class_names.npy",
    label_encoder.classes_
)

# Display dataset information
print("\nPREPROCESSING SUMMARY")
print("---------------------------")
print("Image shape:", X.shape)
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
print("Number of classes:", len(label_encoder.classes_))
print("Classes:", label_encoder.classes_)
print("Pixel range:", X.min(), "to", X.max())

print("\nProcessed dataset saved successfully.")
