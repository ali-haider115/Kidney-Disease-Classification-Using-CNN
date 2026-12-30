
import os
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split

# Configuration
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 30
SEED = 42

DATASET_DIR = "dataset"

class_names = ["Cyst", "Normal", "Stone", "Tumor"]

# Create Models Folder
os.makedirs("models", exist_ok=True)

# Load Dataset Paths
image_paths = []
labels = []

for label, class_name in enumerate(class_names):

    folder = os.path.join(DATASET_DIR, class_name)

    for filename in os.listdir(folder):

        if filename.lower().endswith((".jpg", ".jpeg", ".png")):

            image_paths.append(os.path.join(folder, filename))
            labels.append(label)

print("Total Images:", len(image_paths))

# Split Dataset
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

print("Training Images:", len(X_train))
print("Validation Images:", len(X_val))
print("Testing Images:", len(X_test))

# Load and Preprocess Images
def load_image(path, label):

    image = tf.io.read_file(path)

    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])

    image = image / 255.0

    return image, label


# Create Dataset
def create_dataset(paths, labels):

    dataset = tf.data.Dataset.from_tensor_slices(
        (paths, labels)
    )

    dataset = dataset.map(load_image)

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(X_train, y_train)
val_ds = create_dataset(X_val, y_val)

# CNN Model
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),

    tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(128, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Conv2D(256, (3, 3), activation="relu"),
    tf.keras.layers.MaxPooling2D(2, 2),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(4, activation="softmax")
])

# Compile Model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Train Model
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# Save Model
model.save("models/kidney_cnn_model.keras")

# Save Training History
np.savez(
    "models/training_history.npz",
    accuracy=history.history["accuracy"],
    val_accuracy=history.history["val_accuracy"],
    loss=history.history["loss"],
    val_loss=history.history["val_loss"]
)

print("\nTraining completed successfully!")
print("Model saved successfully!")
print("Training history saved successfully!")
