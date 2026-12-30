
import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Page Configuration
st.set_page_config(
    page_title="Kidney Disease Classification",
    page_icon="🩺",
    layout="centered"
)

# Configuration
IMG_SIZE = 128
MODEL_PATH = "models/kidney_cnn_model.keras"

class_names = ["Cyst", "Normal", "Stone", "Tumor"]

# Load Model
@st.cache_resource
def load_cnn_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_cnn_model()

# Application Title
st.title("Kidney Disease Classification")
st.write(
    "Upload a kidney CT scan image to classify it "
    "into one of four categories using a CNN model."
)

st.divider()

# Image Upload
uploaded_file = st.file_uploader(
    "Upload Kidney CT Scan Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded CT Scan Image",
        use_container_width=True
    )

    if st.button("Predict", use_container_width=True):

        with st.spinner("Analyzing image..."):

            # Preprocess Image
            img = image.resize((IMG_SIZE, IMG_SIZE))

            img_array = np.array(img, dtype=np.float32)
            img_array = img_array / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            # Prediction
            predictions = model.predict(
                img_array,
                verbose=0
            )[0]

            predicted_class = np.argmax(predictions)
            confidence = predictions[predicted_class] * 100

        # Display Results
        st.divider()
        st.subheader("Prediction Results")

        st.success(
            f"Predicted Class: {class_names[predicted_class]}"
        )

        st.metric(
            "Prediction Confidence",
            f"{confidence:.2f}%"
        )

        # Class Probabilities
        st.subheader("Class Probabilities")

        for i, name in enumerate(class_names):

            probability = float(predictions[i] * 100)

            st.write(f"**{name}: {probability:.2f}%**")

            st.progress(
                min(probability / 100, 1.0)
            )

st.divider()

st.caption(
    "Kidney Disease Classification using Convolutional Neural Networks (CNN)"
)

