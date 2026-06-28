"""
============================================================
    BRAIN TUMOR DETECTION SYSTEM
    Subject  : Deep Learning / Medical Image Analysis
    Tech     : Python, Flask, TensorFlow/Keras, CNN
    Input    : MRI brain scan image (JPG/PNG)
    Output   : Tumor type + confidence + heatmap
    Classes  : Glioma, Meningioma, Pituitary Tumor, No Tumor
============================================================

Run:
    pip install -r requirements.txt
    python app.py
    Open: http://127.0.0.1:5001
"""

from flask import Flask, render_template, request, jsonify
import os
import base64
import numpy as np
from utils.tumor_detector import TumorDetector
from utils.image_utils import preprocess_image, image_to_base64

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max upload

detector = TumorDetector()

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Routes ────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    allowed = {"jpg", "jpeg", "png", "bmp", "tiff"}
    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in allowed:
        return jsonify({"error": f"Invalid file type. Allowed: {', '.join(allowed)}"}), 400

    try:
        # Read and preprocess image
        img_bytes = file.read()
        img_array, img_display = preprocess_image(img_bytes)

        # Run prediction
        result = detector.predict(img_array)

        # Convert display image to base64 for frontend
        result["image_b64"] = image_to_base64(img_display)

        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
