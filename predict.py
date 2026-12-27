
import numpy as np
import tensorflow as tf
from PIL import Image
import os

# Load trained model
model = tf.keras.models.load_model(
    "models/kidney_cnn_model.keras"
)

# Class names
class_names = ["Cyst", "Normal", "Stone", "Tumor"]

# Image path
image_path = "cyst.jpg"

# Check image
if not os.path.isfile(image_path):
    print("Error: Image not found.")
    exit()

# Load image (Same as Streamlit)
image = Image.open(image_path).convert("RGB")
image = image.resize((128, 128))

# Preprocess image
img_array = np.array(image, dtype=np.float32)
img_array = img_array / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Prediction
predictions = model.predict(img_array, verbose=0)[0]

predicted_class = np.argmax(predictions)
confidence = predictions[predicted_class] * 100

# Display results
print("\n========== PREDICTION RESULTS ==========")

for i, class_name in enumerate(class_names):
    print(f"{class_name:10}: {predictions[i] * 100:.2f}%")

print("\nPredicted Disease :", class_names[predicted_class])
print(f"Confidence        : {confidence:.2f}%")
print("========================================")
