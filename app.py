import io
import json
import os
import threading
import webbrowser
from datetime import datetime

import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

# Base directory of the project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "retinopathy_model.keras")
CLASS_INDICES_PATH = os.path.join(BASE_DIR, "class_indices.json")

IMG_SIZE = 224
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)
# Limit uploaded image size to 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

# Load trained model and class mapping once at startup
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trained model not found at: {MODEL_PATH}")

print("Loading trained MobileNetV2 Fine-Tuned model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.")

if os.path.exists(CLASS_INDICES_PATH):
    with open(CLASS_INDICES_PATH, "r", encoding="utf-8") as f:
        class_indices = json.load(f)
else:
    class_indices = {"0": 0, "1": 1, "2": 2}

# Reverse mapping: model output index -> encoded class label
idx_to_class = {int(v): str(k) for k, v in class_indices.items()}

# In-memory prediction history for the current session
prediction_history = []


def is_allowed_file(filename):
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTENSIONS


def preprocess_image(image_bytes):
    """Load image bytes as RGB, resize to 224x224, and apply MobileNetV2 preprocessing."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    # Use nearest-neighbour resize to match Keras flow_from_dataframe
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    img_array = np.array(img, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(img_batch)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file was uploaded."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Please select an image file before predicting."}), 400

    if not is_allowed_file(file.filename):
        return jsonify({
            "error": "Unsupported file format. Please upload a JPG, JPEG, PNG, BMP, or WEBP image."
        }), 400

    try:
        image_bytes = file.read()
        if not image_bytes:
            return jsonify({"error": "The uploaded file is empty."}), 400

        # Preprocess and run inference with the actual trained model
        img_input = preprocess_image(image_bytes)
        probs = model.predict(img_input, verbose=0)[0]

        pred_idx = int(np.argmax(probs))
        pred_label = f"Class {idx_to_class.get(pred_idx, str(pred_idx))}"
        confidence = round(float(probs[pred_idx]) * 100, 2)

        class_probs = {}
        for i in range(len(probs)):
            label = f"Class {idx_to_class.get(i, str(i))}"
            class_probs[label] = round(float(probs[i]) * 100, 2)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        record = {
            "filename": file.filename,
            "predicted_class": pred_label,
            "confidence": confidence,
            "timestamp": timestamp,
        }
        prediction_history.insert(0, record)
        if len(prediction_history) > 50:
            prediction_history.pop()

        return jsonify({
            "predicted_class": pred_label,
            "confidence": confidence,
            "probabilities": class_probs,
            "timestamp": timestamp,
            "history": prediction_history,
        })

    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Invalid or corrupted image file. Please try another retina scan."}), 400
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {str(exc)}"}), 500


@app.route("/history", methods=["GET"])
def get_history():
    return jsonify({"history": prediction_history})


@app.errorhandler(413)
def file_too_large(error):
    return jsonify({"error": "File is too large. Please upload an image under 10 MB."}), 413


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")


if __name__ == "__main__":
    # Open the default browser shortly after the Flask server starts
    threading.Timer(1.2, open_browser).start()
    print("Starting local server at http://127.0.0.1:5000 (Press Ctrl+C to stop)")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
