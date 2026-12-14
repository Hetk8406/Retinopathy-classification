# Retinopathy Classification

Deep learning project for classifying retinal scan images into three encoded retinopathy categories (`Class 0`, `Class 1`, `Class 2`), including an end-to-end Jupyter notebook and a local Flask web dashboard for interactive predictions.

---

## Project Overview

- **Objective:** Train and compare deep learning models to classify retinal fundus images, then serve the best model through a clean local web dashboard.
- **Dataset:** 1,764 retinal scan images (`images/` + `data_all.csv`) across 3 encoded classes (`0`: 811, `1`: 569, `2`: 384; original CSV labels `1, 2, 3` shifted to `0, 1, 2`, with no class names provided in the CSV).
- **Split:** Stratified 70% train (1,234) / 15% validation (265) / 15% test (265).
- **Selected Model:** **MobileNetV2 (Fine-Tuned)** (`retinopathy_model.keras`) — ImageNet-pretrained MobileNetV2 with the last 25 layers unfrozen and fine-tuned at `lr=1e-5` using `224x224` RGB inputs, `mobilenet_v2.preprocess_input`, and training class weights.

---

## Model Evaluation Results (Test Set: 265 Images)

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Simple CNN (from scratch) | 69.06% | 0.5898 | 0.6012 | 0.5828 | 0.6049 |
| MobileNetV2 (Frozen Base) | 83.77% | 0.8151 | 0.7922 | 0.8000 | 0.3616 |
| **MobileNetV2 (Fine-Tuned)** | **84.15%** | **0.8150** | **0.7961** | **0.8025** | **0.3572** |

### Class-Wise Performance (MobileNetV2 Fine-Tuned)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Class 0 (CSV label 1) | 0.94 | 0.98 | 0.96 | 122 |
| Class 1 (CSV label 2) | 0.74 | 0.79 | 0.76 | 86 |
| Class 2 (CSV label 3) | 0.76 | 0.61 | 0.68 | 57 |

---

## Local Web Dashboard Features

Built with **Python Flask**, **HTML**, **CSS**, **JavaScript**, and a locally bundled **Chart.js** (`static/chart.umd.min.js`) so it runs offline:

- **Overview:** Key evaluation metrics and final model summary.
- **Retinal Image Prediction:** Upload or drag-and-drop a retina scan (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, up to 10 MB), preview the image, and run inference with `retinopathy_model.keras` to view the predicted class, confidence score, and class probability breakdown.
- **Model & Class-Wise Performance:** Interactive bar charts and evaluation tables.
- **Session Prediction History:** Tracks predictions made during the current local server session.
- **Project Information:** Summarizes the dataset, preprocessing, model selection, and current limitations.

---

## Project Structure

```text
Retinopathy-classification/
│
├── app.py                              # Flask backend & single entry point
├── retinopathy_classification.ipynb    # Full EDA, cleaning, training, evaluation & Grad-CAM notebook
├── retinopathy_model.keras             # Final trained MobileNetV2 Fine-Tuned model
├── class_indices.json                  # Encoded class index mapping
├── data_all.csv                        # (Not tracked) Image filenames and encoded labels from course dataset
├── requirements.txt                    # Python dependencies for the dashboard
├── requirements-notebook.txt           # Extra dependencies for re-running the notebook
├── images/                             # (Not tracked) Retina scan dataset (1,764 images) from course dataset
├── templates/
│   └── index.html                      # Dashboard HTML
└── static/
    ├── style.css                       # Dashboard styling
    ├── script.js                       # Frontend upload, prediction & charts
    └── chart.umd.min.js                # Local Chart.js bundle (offline support)
```

---

## Setup & Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the dashboard (works out of the box, no dataset required):**
   ```bash
   python app.py
   ```

3. **Optional — Re-run the training notebook:**
   The dataset (`images/` and `data_all.csv`) is not included in this repository. Download the dataset from your course project link, place `data_all.csv` and `images/` in the project root, and install the extra notebook packages (`pandas`, `matplotlib`, `seaborn`, `opencv-python`, `scikit-learn`):
   ```bash
   pip install -r requirements-notebook.txt
   ```

4. The Flask server starts at `http://127.0.0.1:5000` and opens automatically in your default browser. Press `Ctrl+C` in the terminal to stop it.

---

## Disclaimer

This tool is developed for educational and research purposes only. Its predictions are not a medical diagnosis and should not replace professional examination by a qualified eye-care specialist.
