# Kidney Disease Classification Using CNN

## Overview

Kidney Disease Classification is a Deep Learning project that uses a Convolutional Neural Network (CNN) to classify kidney CT scan images into four different categories.

The model analyzes medical images and predicts whether the scan belongs to one of the following classes:

- **Cyst**
- **Normal**
- **Stone**
- **Tumor**

The project uses image preprocessing, CNN-based feature extraction, and image classification to identify different kidney conditions.

## Technologies Used

- Python
- TensorFlow / Keras
- Convolutional Neural Network (CNN)
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pillow

## Dataset

The project uses the **CT Kidney Dataset (Normal, Cyst, Tumor, and Stone)**, containing approximately 12,446 CT scan images across four categories.

| Class | Description |
|---|---|
| Cyst | Kidney cyst |
| Normal | Healthy kidney |
| Stone | Kidney stone |
| Tumor | Kidney tumor |

**Dataset Source:** Kaggle

**Dataset Link:** [CT Kidney Dataset – Kaggle](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

## Model Architecture

A Convolutional Neural Network (CNN) is used for image classification.

The model learns important visual features from CT scan images through convolutional and pooling layers, followed by fully connected layers for classification.

## Model Performance

The trained model achieved the following results on the test dataset:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 92.82% |
| Precision | 93.79% |
| Recall | 92.82% |
| F1-Score | 92.85% |
| Test Loss | 0.2981 |

## Project Structure

```text
Kidney-Disease-Classification/
│
├── dataset/
│
├── models/
│   └── kidney_cnn_model.keras
│
├── train.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/USERNAME/REPOSITORY-NAME.git
```

Navigate to the project directory:

```bash
cd REPOSITORY-NAME
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Upload a kidney CT scan image to get the model's predicted classification.

## Prediction Using Python

You can also run predictions directly using:

```bash
python predict.py
```

## Key Features

- Kidney CT scan image classification.
- Four-class classification: Cyst, Normal, Stone, and Tumor.
- CNN-based image recognition.
- Model evaluation using standard classification metrics.
- Interactive Streamlit web application.
- Individual image prediction using Python.

## Future Improvements

- Improve model accuracy through advanced CNN architectures.
- Experiment with transfer learning.
- Expand the dataset with additional medical images.
- Optimize the model for faster predictions.

## Author

**Ali Haider**

## License

This project is developed for educational and academic purposes.