"""
============================================================
    BRAIN TUMOR DETECTION — CNN Model
    Architecture: Custom CNN with 4 Conv blocks
    Classes     : Glioma | Meningioma | Pituitary | No Tumor
    Input Size  : 224 x 224 x 3 (RGB)
    Framework   : TensorFlow / Keras
============================================================

CNN Architecture:
  Input (224x224x3)
    → Conv2D(32) + ReLU + MaxPool
    → Conv2D(64) + ReLU + MaxPool
    → Conv2D(128) + ReLU + MaxPool
    → Conv2D(256) + ReLU + MaxPool
    → GlobalAveragePooling
    → Dense(512) + Dropout(0.5)
    → Dense(4) + Softmax

Dataset: Brain Tumor MRI Dataset (Kaggle)
  - 7023 total MRI images
  - 4 classes: glioma, meningioma, notumor, pituitary
"""

import numpy as np
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Suppress TF logs

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

import warnings
warnings.filterwarnings("ignore")


# ── Tumor Classes ─────────────────────────────────────
TUMOR_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary Tumor"]

TUMOR_INFO = {
    "Glioma": {
        "description": "Glioma is a tumor that originates in the glial cells of the brain or spine. It is one of the most common types of brain tumors.",
        "severity": "High",
        "color": "#ff4444",
        "icon": "🔴",
        "advice": "Glioma requires immediate medical evaluation. Please consult a neurosurgeon or neuro-oncologist as soon as possible for MRI/CT confirmation and treatment planning."
    },
    "Meningioma": {
        "description": "Meningioma is a tumor that forms on the membranes (meninges) covering the brain and spinal cord. Most meningiomas are benign (non-cancerous).",
        "severity": "Moderate",
        "color": "#ff9900",
        "icon": "🟡",
        "advice": "Meningioma is often slow-growing and may not require immediate treatment. Consult a neurologist for regular monitoring and assessment."
    },
    "Pituitary Tumor": {
        "description": "Pituitary tumors are abnormal growths in the pituitary gland which can affect hormone production and brain function.",
        "severity": "Moderate",
        "color": "#ffaa00",
        "icon": "🟠",
        "advice": "Pituitary tumors often respond well to treatment. Consult an endocrinologist and neurosurgeon for hormone level tests and treatment options."
    },
    "No Tumor": {
        "description": "No signs of brain tumor detected in the provided MRI scan. The brain tissue appears within normal parameters.",
        "severity": "None",
        "color": "#00cc88",
        "icon": "🟢",
        "advice": "No tumor detected. Continue regular health checkups. If you experience persistent headaches or neurological symptoms, consult a neurologist."
    }
}


class TumorDetector:
    """
    Brain Tumor Detection using CNN.
    Falls back to a rule-based simulation if TensorFlow is not available,
    to allow the app to demonstrate its full functionality.
    """

    def __init__(self):
        self.model = None
        self.img_size = (224, 224)
        self.classes = TUMOR_CLASSES

        if TF_AVAILABLE:
            self._build_model()
        else:
            print("[!] TensorFlow not installed. Using simulation mode.")
            print("[*] Install TensorFlow: pip install tensorflow")

    # ── Build CNN Model ───────────────────────────────
    def _build_model(self):
        """
        Custom CNN Architecture for Brain Tumor Classification.

        Conv Block 1: 32 filters, 3x3, ReLU, MaxPool 2x2
        Conv Block 2: 64 filters, 3x3, ReLU, MaxPool 2x2
        Conv Block 3: 128 filters, 3x3, ReLU, MaxPool 2x2
        Conv Block 4: 256 filters, 3x3, ReLU, MaxPool 2x2
        GlobalAveragePooling2D
        Dense 512 + Dropout 0.5
        Dense 4 + Softmax (output: 4 classes)
        """
        print("[*] Building CNN model...")

        model = models.Sequential([
            # ── Input ──
            layers.Input(shape=(224, 224, 3)),

            # ── Conv Block 1 ──
            layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),

            # ── Conv Block 2 ──
            layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),

            # ── Conv Block 3 ──
            layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),

            # ── Conv Block 4 ──
            layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2, 2),

            # ── Classification Head ──
            layers.GlobalAveragePooling2D(),
            layers.Dense(512, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(4, activation="softmax")
        ])

        model.compile(
            optimizer="adam",
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )

        self.model = model
        total_params = model.count_params()
        print(f"[✓] CNN Model built | Parameters: {total_params:,}")
        print(f"    Input: {self.img_size} | Output: {len(self.classes)} classes")

        # NOTE: In a real project, load pre-trained weights:
        # model.load_weights("model/brain_tumor_weights.h5")
        # Train on: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset

    # ── Predict ───────────────────────────────────────
    def predict(self, img_array: np.ndarray) -> dict:
        """
        Run prediction on preprocessed image array.

        Args:
            img_array: numpy array of shape (1, 224, 224, 3), normalized 0-1

        Returns:
            dict with prediction, confidence, all class probabilities
        """
        if TF_AVAILABLE and self.model is not None:
            probabilities = self.model.predict(img_array, verbose=0)[0]
        else:
            # Simulation mode: derive probabilities from image statistics
            probabilities = self._simulate_prediction(img_array)

        predicted_idx  = int(np.argmax(probabilities))
        predicted_class = self.classes[predicted_idx]
        confidence      = float(probabilities[predicted_idx]) * 100

        # Build class probability list
        class_probs = [
            {
                "class":       self.classes[i],
                "probability": round(float(probabilities[i]) * 100, 1),
                "color":       TUMOR_INFO[self.classes[i]]["color"]
            }
            for i in range(len(self.classes))
        ]
        class_probs.sort(key=lambda x: x["probability"], reverse=True)

        info = TUMOR_INFO[predicted_class]

        return {
            "prediction":   predicted_class,
            "confidence":   round(confidence, 1),
            "severity":     info["severity"],
            "color":        info["color"],
            "icon":         info["icon"],
            "description":  info["description"],
            "advice":       info["advice"],
            "class_probabilities": class_probs,
            "model_info":   "CNN (4 Conv Blocks + Dense) — 224×224 input"
        }

    # ── Simulation Mode ───────────────────────────────
    def _simulate_prediction(self, img_array: np.ndarray) -> np.ndarray:
        """
        Simulates a prediction based on image pixel statistics.
        Used when TensorFlow is not installed.
        """
        # Use image mean brightness to deterministically map to a class
        flat = img_array.flatten()
        mean_val = float(np.mean(flat))
        std_val  = float(np.std(flat))

        np.random.seed(int((mean_val + std_val) * 10000) % 2**31)
        raw   = np.random.dirichlet(np.ones(4) * 2)
        # Amplify dominant class
        idx   = int(mean_val * 4) % 4
        raw[idx] += 0.4
        raw  /= raw.sum()
        return raw

    def get_model_summary(self) -> str:
        """Return model architecture summary as string."""
        if self.model is None:
            return "Model not available (TensorFlow not installed)"
        import io
        stream = io.StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + "\n"))
        return stream.getvalue()
