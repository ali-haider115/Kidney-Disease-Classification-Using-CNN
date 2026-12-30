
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

# ==========================================
# CONFIGURATION
# ==========================================

IMG_SIZE = 128
BATCH_SIZE = 32
SEED = 42

DATASET_DIR = "dataset"
MODEL_PATH = "models/kidney_cnn_model.keras"
HISTORY_PATH = "models/training_history.npz"

class_names = ["Cyst", "Normal", "Stone", "Tumor"]

os.makedirs("results", exist_ok=True)

# ==========================================
# LOAD TRAINING HISTORY
# ==========================================

history_data = np.load(HISTORY_PATH)

history = {
    "accuracy": history_data["accuracy"],
    "val_accuracy": history_data["val_accuracy"],
    "loss": history_data["loss"],
    "val_loss": history_data["val_loss"]
}

# ==========================================
# LOAD DATASET PATHS
# ==========================================

image_paths = []
labels = []

for label, class_name in enumerate(class_names):

    folder = os.path.join(DATASET_DIR, class_name)

    for filename in sorted(os.listdir(folder)):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            image_paths.append(
                os.path.join(folder, filename)
            )

            labels.append(label)

print("\n========== DATASET INFORMATION ==========")

# ==========================================
# SPLIT DATASET
# ==========================================

X_train, X_temp, y_train, y_temp = train_test_split(
    image_paths,
    labels,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp
)

print("Training Images  :", len(X_train))
print("Validation Images:", len(X_val))
print("Testing Images   :", len(X_test))

# ==========================================
# LOAD AND PREPROCESS IMAGES
# ==========================================

def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(
        image,
        [IMG_SIZE, IMG_SIZE]
    )

    image = image / 255.0

    return image, label


def create_dataset(paths, labels):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(load_image)

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


val_ds = create_dataset(X_val, y_val)
test_ds = create_dataset(X_test, y_test)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = tf.keras.models.load_model(MODEL_PATH)

# ==========================================
# VALIDATION EVALUATION
# ==========================================

print("\n========== VALIDATION RESULTS ==========")

val_loss, val_accuracy = model.evaluate(
    val_ds,
    verbose=1
)

print(f"\nValidation Loss     : {val_loss:.4f}")
print(f"Validation Accuracy : {val_accuracy * 100:.2f}%")

# ==========================================
# TEST EVALUATION
# ==========================================

print("\n========== TEST RESULTS ==========")

test_loss, test_accuracy = model.evaluate(
    test_ds,
    verbose=1
)

print(f"\nTest Loss     : {test_loss:.4f}")
print(f"Test Accuracy : {test_accuracy * 100:.2f}%")

# ==========================================
# TEST PREDICTIONS
# ==========================================

predictions = model.predict(
    test_ds,
    verbose=1
)

y_pred = np.argmax(predictions, axis=1)

# ==========================================
# PERFORMANCE METRICS
# ==========================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("\n========== FINAL PERFORMANCE ==========")

print(f"Test Loss      : {test_loss:.4f}")
print(f"Test Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision      : {precision:.4f}")
print(f"Recall         : {recall:.4f}")
print(f"F1 Score       : {f1:.4f}")

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    digits=4
)

print("\n========== CLASSIFICATION REPORT ==========")
print(report)

# Save Classification Report

with open("results/classification_report.txt", "w") as file:

    file.write("KIDNEY DISEASE CLASSIFICATION REPORT\n\n")

    file.write(f"Validation Loss     : {val_loss:.4f}\n")
    file.write(f"Validation Accuracy : {val_accuracy * 100:.2f}%\n\n")

    file.write(f"Test Loss           : {test_loss:.4f}\n")
    file.write(f"Test Accuracy       : {accuracy * 100:.2f}%\n")
    file.write(f"Precision           : {precision:.4f}\n")
    file.write(f"Recall              : {recall:.4f}\n")
    file.write(f"F1 Score            : {f1:.4f}\n\n")

    file.write("CLASSIFICATION REPORT\n\n")
    file.write(report)

# ==========================================
# TRAINING AND VALIDATION ACCURACY GRAPH
# ==========================================

epochs = range(1, len(history["accuracy"]) + 1)

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["accuracy"],
    label="Training Accuracy",
    marker="o"
)

plt.plot(
    epochs,
    history["val_accuracy"],
    label="Validation Accuracy",
    marker="o"
)

plt.title("Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("results/accuracy_graph.png", dpi=300)
plt.show()

# ==========================================
# TRAINING AND VALIDATION LOSS GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    history["loss"],
    label="Training Loss",
    marker="o"
)

plt.plot(
    epochs,
    history["val_loss"],
    label="Validation Loss",
    marker="o"
)

plt.title("Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("results/loss_graph.png", dpi=300)
plt.show()

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

fig, ax = plt.subplots(figsize=(8, 6))

display.plot(
    cmap="Blues",
    values_format="d",
    ax=ax
)

plt.title("Kidney Disease Classification - Confusion Matrix")
plt.tight_layout()

plt.savefig("results/confusion_matrix.png", dpi=300)
plt.show()

# ==========================================
# COMPLETION MESSAGE
# ==========================================

print("\n=======================================")
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("=======================================")

print("\nSaved Results:")

print("1. accuracy_graph.png")
print("2. loss_graph.png")
print("3. confusion_matrix.png")
print("4. classification_report.txt")

print("\nAll files saved in the results folder.")
