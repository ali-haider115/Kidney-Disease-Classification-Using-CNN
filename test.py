
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Configuration
IMG_SIZE = 128
BATCH_SIZE = 32
SEED = 42

DATASET_DIR = "dataset"
MODEL_PATH = "models/kidney_cnn_model.keras"

class_names = ["Cyst", "Normal", "Stone", "Tumor"]

# Load Dataset Paths
image_paths = []
labels = []

for label, class_name in enumerate(class_names):

    folder = os.path.join(DATASET_DIR, class_name)

    for filename in os.listdir(folder):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):
            image_paths.append(os.path.join(folder, filename))
            labels.append(label)

# Split Dataset (Same as Training)
X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths, labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Total Test Images:", len(X_test))

# Load and Preprocess Images
def load_image(path, label):

    image = tf.io.read_file(path)
    image = tf.io.decode_image(image, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    image = image / 255.0

    return image, label


test_ds = tf.data.Dataset.from_tensor_slices(
    (X_test, y_test)
)

test_ds = test_ds.map(load_image)
test_ds = test_ds.batch(BATCH_SIZE)

# Load Trained Model
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate Model
loss, accuracy = model.evaluate(test_ds)

# Predictions
predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Calculate Metrics
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n========== TEST RESULTS ==========")

print(f"Test Loss      : {loss:.4f}")
print(f"Test Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1 Score       : {f1:.4f}")

# Classification Report
print("\n========== CLASSIFICATION REPORT ==========")

report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    digits=4
)

print(report)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", values_format="d")

plt.title("Kidney Disease Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Save Classification Report
with open("classification_report.txt", "w") as file:
    file.write("Kidney Disease Classification Report\n\n")
    file.write(report)

print("\nEvaluation completed successfully!")
print("Classification report saved!")
print("Confusion matrix saved!")
