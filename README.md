# Hand Gesture Recognition Using Deep Learning

A CNN-based image classification project that recognizes 10 different hand gestures from grayscale images using TensorFlow and Keras.

## Project Overview

This project implements an end-to-end deep learning pipeline covering:
- Exploratory Data Analysis (EDA)
- Image preprocessing
- CNN architecture development
- Model training and validation
- Model evaluation
- Sample predictions

## Dataset

**Source:** [LeapGestRecog Dataset – Kaggle](https://www.kaggle.com/datasets/gti-upm/leapgestrecog)

- Total images: 20,000
- Subjects: 10
- Gesture classes: 10
- Images per class: 2,000
- Original image format: Grayscale PNG
- Original sample dimensions: 640 × 240 pixels

### Gesture Classes

Palm, L, Fist, Fist Moved, Thumb, Index, OK, Palm Moved, C, Down.

## Technologies

- Python 3.11
- TensorFlow / Keras
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pillow

## Project Structure

\`\`\`text
hand-gesture-recognition-cnn/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── eda.py
│   ├── class_distribution.py
│   ├── image_analysis.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── plot_training.py
│   ├── evaluate.py
│   └── predict_samples.py
├── models/
├── notebooks/
├── results/
│   ├── figures/
│   └── metrics/
├── requirements.txt
├── .gitignore
└── README.md
\`\`\`

## Data Preprocessing

The following steps were applied:

1. Loaded the dataset images.
2. Converted images to grayscale.
3. Resized images to 128 × 128 pixels.
4. Normalized pixel values to the range [0, 1].
5. Encoded gesture labels using LabelEncoder.
6. Divided the dataset using stratified sampling.

### Dataset Split

| Dataset | Images | Percentage |
|---|---:|---:|
| Training | 14,000 | 70% |
| Validation | 3,000 | 15% |
| Testing | 3,000 | 15% |
| **Total** | **20,000** | **100%** |

## CNN Architecture

The project uses a Sequential Convolutional Neural Network with:

1. Input layer: 128 × 128 × 1
2. Conv2D: 32 filters, 3 × 3 kernel, ReLU
3. MaxPooling2D: 2 × 2
4. Conv2D: 64 filters, 3 × 3 kernel, ReLU
5. MaxPooling2D: 2 × 2
6. Conv2D: 128 filters, 3 × 3 kernel, ReLU
7. MaxPooling2D: 2 × 2
8. Flatten layer
9. Dense layer: 128 neurons, ReLU
10. Dropout: 0.5
11. Output layer: 10 neurons, Softmax

**Total trainable parameters:** 4,288,394

### Model Compilation

- Optimizer: Adam
- Loss function: Sparse Categorical Crossentropy
- Metric: Accuracy

## Model Training

- Maximum epochs: 30
- Batch size: 32
- Learning rate: 0.001
- Early Stopping
- Model Checkpoint
- Reduce Learning Rate on Plateau

Training stopped after 25 epochs through Early Stopping. The best validation accuracy achieved was 100%.

## Model Evaluation

The trained model was evaluated on 3,000 held-out test images.

| Metric | Result |
|---|---:|
| Test Accuracy | 99.97% |
| Weighted Precision | 99.97% |
| Weighted Recall | 99.97% |
| Weighted F1-score | 99.97% |

The model correctly classified **2,999 out of 3,000 test images**. One Thumb image was incorrectly classified as Fist.

## Results and Visualizations

### Sample Gesture Images
![Sample Gestures](results/figures/sample_gestures.png)

### Class Distribution
![Class Distribution](results/figures/class_distribution.png)

### Pixel Intensity Distribution
![Pixel Intensity Distribution](results/figures/pixel_intensity_distribution.png)

### Training Accuracy
![Training Accuracy](results/figures/training_accuracy.png)

### Training Loss
![Training Loss](results/figures/training_loss.png)

### Confusion Matrix
![Confusion Matrix](results/figures/confusion_matrix.png)

### Sample Predictions
![Sample Predictions](results/figures/sample_predictions.png)

[View the detailed classification report](results/metrics/classification_report.txt)

## Limitations and Future Improvements

- The current split is image-level stratified. Images from the same subjects may appear in training, validation, and testing sets. Therefore, the test result does not establish performance on completely unseen subjects.
- Evaluate using a subject-independent data split.
- Explore data augmentation to improve robustness.
- Test predictions using real-time camera input.
- Experiment with alternative CNN architectures.

## How to Run

### 1. Clone the repository

\`\`\`bash
git clone https://github.com/tripathishaurya/hand-gesture-recognition-cnn.git
cd hand-gesture-recognition-cnn
\`\`\`

### 2. Create and activate a virtual environment

\`\`\`bash
python3.11 -m venv .venv
source .venv/bin/activate
\`\`\`

### 3. Install dependencies

\`\`\`bash
pip install -r requirements.txt
\`\`\`

### 4. Download the dataset

Download LeapGestRecog from:
https://www.kaggle.com/datasets/gti-upm/leapgestrecog

Extract it under \`data/raw/leapgestrecog/\`, with subject folders \`00\` to \`09\` directly inside that directory.

### 5. Run the project scripts

Run commands from the project root:

\`\`\`bash
python src/eda.py
python src/class_distribution.py
python src/image_analysis.py
python src/preprocessing.py
python src/model.py
python src/train.py
python src/plot_training.py
python src/evaluate.py
python src/predict_samples.py
\`\`\`

## Acknowledgements

Dataset: LeapGestRecog, available through Kaggle.

---

**Project:** Hand Gesture Recognition Using Deep Learning  
**Model:** Convolutional Neural Network (CNN)

## Author

**Shaurya Tripathi**
