# 🧠 Brain Tumor Detection System

> **Tech Stack:** Python · Flask · TensorFlow · Keras · CNN · Pillow

A Deep Learning based Brain Tumor Detection system that classifies MRI brain scan images into four categories using a custom Convolutional Neural Network (CNN) built with TensorFlow/Keras.

---

## 🔬 Tumor Classes

| Class | Severity | Description |
|---|---|---|
| **Glioma** | 🔴 High | Tumor originating in glial cells of brain/spine |
| **Meningioma** | 🟡 Moderate | Tumor on brain/spinal cord membranes, usually benign |
| **Pituitary Tumor** | 🟠 Moderate | Growth in pituitary gland affecting hormones |
| **No Tumor** | 🟢 None | No tumor detected in MRI scan |

---

## 🧠 CNN Architecture

```
Input (224 × 224 × 3 RGB MRI image)
    ↓
Conv2D(32, 3×3) + BatchNorm + MaxPool(2×2)
    ↓
Conv2D(64, 3×3) + BatchNorm + MaxPool(2×2)
    ↓
Conv2D(128, 3×3) + BatchNorm + MaxPool(2×2)
    ↓
Conv2D(256, 3×3) + BatchNorm + MaxPool(2×2)
    ↓
GlobalAveragePooling2D
    ↓
Dense(512) + ReLU + Dropout(0.5)
    ↓
Dense(4) + Softmax
    ↓
Output: [Glioma, Meningioma, No Tumor, Pituitary] probabilities
```

---

## ✨ Features

- Upload any MRI brain scan image (JPG, PNG, BMP, TIFF)
- Drag and drop image upload support
- Real-time CNN-based tumor classification
- Confidence percentage for prediction
- All 4 class probabilities shown as bar chart
- Severity level indicator
- Medical description and advice for each tumor type
- Clean dark-themed medical UI

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.8+ |
| Web Framework | Flask |
| Deep Learning | TensorFlow 2.x / Keras |
| Image Processing | Pillow (PIL) |
| Numerical Computing | NumPy |
| Frontend | HTML, CSS, JavaScript |
| CNN Architecture | Custom 4-Block CNN + Dense |

---

## 📁 Project Structure

```
BrainTumorDetection/
├── app.py                        ← Flask server and routes
├── requirements.txt
├── README.md
├── utils/
│   ├── tumor_detector.py         ← CNN model definition and prediction
│   └── image_utils.py            ← Image preprocessing (resize, normalize)
└── templates/
    └── index.html                ← Full-featured upload and result UI
```

---

## 🚀 How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py

# Open browser
http://127.0.0.1:5001
```

---

## 📦 Dataset

Download the dataset from Kaggle:
**Brain Tumor MRI Dataset** by Masoud Nickparvar
- Link: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- 7023 MRI images across 4 classes
- Split: Training (5712) + Testing (1311)

To train with real data, add this to `tumor_detector.py`:
```python
# Load and train
train_ds = tf.keras.utils.image_dataset_from_directory("dataset/Training", image_size=(224,224))
model.fit(train_ds, epochs=20)
model.save("model/brain_tumor_model.h5")

# Load trained weights
model.load_weights("model/brain_tumor_model.h5")
```

---

## 📊 Resume Points

1. Developed a Brain Tumor Detection system using a custom 4-block CNN architecture built with TensorFlow and Keras that classifies MRI scans into Glioma, Meningioma, Pituitary Tumor and No Tumor
2. Implemented complete image preprocessing pipeline using Pillow including RGB conversion, 224x224 resizing, pixel normalization and batch dimension expansion for CNN input compatibility
3. Designed a Flask web application with drag-and-drop MRI image upload, real-time prediction display, confidence percentage and probability bars for all tumor classes
4. Applied Batch Normalization after each Conv2D layer and Dropout of 0.5 in the Dense layer to reduce overfitting and improve generalization on unseen MRI scan data
5. Mapped the full deep learning workflow from data preprocessing to model inference to web deployment demonstrating end-to-end medical image classification skills

---

## ⚠️ Disclaimer

This project is for educational and research purposes only. It is NOT a medical device. Always consult a qualified radiologist or neurosurgeon for MRI interpretation.
